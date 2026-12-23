// engine/metal/src/muse/muse_bpe.h - Self-contained GPT-2 byte-BPE tokenizer (pre=inkling2/gpt-4o, ignore_merges=true)
// + Muse-Glimmer ATEM chat template formatter & channel/tool output parser.
#pragma once

#include "muse_config.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace muse {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON object string
};

struct ChatMsg {
    std::string role;                 // "system"/"developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;    // optional assistant thinking (to=self)
    std::string tool_call_id;         // for role == "tool"
    std::string name;                 // optional tool name for role == "tool"
    std::vector<ToolCall> tool_calls; // for role == "assistant"
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_json; // JSON schema object string
};

class MuseBpe {
public:
    int32_t bos_id = 200000;
    int32_t eos_id = 200001;
    int32_t eom_id = 200007;
    int32_t eot_id = 200008;
    int32_t pad_id = 200018;
    int32_t start_id = 200022;
    int32_t message_id = 200023;
    int32_t mask_id = 201818;

    bool load(const gguf::File& f, std::string& err) {
        init_byte_tables();
        auto num = [&](const char* k, int32_t def) -> int32_t {
            auto it = f.meta_num.find(k);
            return it == f.meta_num.end() ? def : (int32_t)it->second;
        };
        bos_id = num("tokenizer.ggml.bos_token_id", 200000);
        eos_id = num("tokenizer.ggml.eos_token_id", 200001);
        eot_id = num("tokenizer.ggml.eot_token_id", 200008);
        pad_id = num("tokenizer.ggml.padding_token_id", 200018);

        detail::GgufReader r{(const uint8_t*)f.map, (const uint8_t*)f.map + f.file_bytes};
        if (r.get<uint32_t>() != 0x46554747u || r.get<uint32_t>() != 3) {
            err = "muse-bpe: invalid GGUF header";
            return false;
        }
        (void)r.get<uint64_t>();
        const uint64_t n_kv = r.get<uint64_t>();
        std::vector<int32_t> token_types;
        std::vector<std::string> merges;
        for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
            const std::string key = r.str();
            const uint32_t vt = r.get<uint32_t>();
            if (vt == 9 && key == "tokenizer.ggml.tokens") {
                const uint32_t et = r.get<uint32_t>();
                const uint64_t n = r.get<uint64_t>();
                if (et != 8) { err = "muse-bpe: tokens not string array"; return false; }
                tokens_.reserve((size_t)n);
                for (uint64_t k = 0; k < n && r.ok; ++k) tokens_.push_back(r.str());
            } else if (vt == 9 && key == "tokenizer.ggml.merges") {
                const uint32_t et = r.get<uint32_t>();
                const uint64_t n = r.get<uint64_t>();
                if (et != 8) { err = "muse-bpe: merges not string array"; return false; }
                merges.reserve((size_t)n);
                for (uint64_t k = 0; k < n && r.ok; ++k) merges.push_back(r.str());
            } else if (vt == 9 && key == "tokenizer.ggml.token_type") {
                const uint32_t et = r.get<uint32_t>();
                const uint64_t n = r.get<uint64_t>();
                token_types = r.read_i32_arr(et, n);
            } else {
                r.skip(vt);
            }
        }
        if (!r.ok || tokens_.empty()) {
            err = "muse-bpe: failed reading tokenizer metadata";
            return false;
        }
        piece_to_id_.reserve(tokens_.size() * 2);
        decoded_.resize(tokens_.size());
        for (size_t i = 0; i < tokens_.size(); ++i) {
            const bool is_ctrl = (i < token_types.size()) && (token_types[i] == 3 || token_types[i] == 4);
            if (!is_ctrl) {
                piece_to_id_.emplace(tokens_[i], (int32_t)i);
                decoded_[i] = decode_gpt2_piece(tokens_[i]);
            } else {
                decoded_[i] = tokens_[i];
                if (tokens_[i].size() >= 4 && tokens_[i].compare(0, 2, "<|") == 0 &&
                    tokens_[i].find("reserved_special_token") == std::string::npos) {
                    specials_.push_back({tokens_[i], (int32_t)i});
                }
            }
            if (tokens_[i] == "<|eom|>") eom_id = (int32_t)i;
            else if (tokens_[i] == "<|eot|>") eot_id = (int32_t)i;
            else if (tokens_[i] == "<|start|>") start_id = (int32_t)i;
            else if (tokens_[i] == "<|message|>") message_id = (int32_t)i;
            else if (tokens_[i] == "<|begin_of_text|>") bos_id = (int32_t)i;
            else if (tokens_[i] == "<|end_of_text|>") eos_id = (int32_t)i;
        }
        // Longest-first matching for special tokens
        std::sort(specials_.begin(), specials_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // Build merge rank table: pieceA + ' ' + pieceB -> rank
        bpe_ranks_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            bpe_ranks_.emplace(merges[i], (int32_t)i);
        }
        return true;
    }

    size_t vocab_size() const { return tokens_.size(); }

    const std::string& decode_token(int32_t id) const {
        static const std::string empty;
        if (id < 0 || (size_t)id >= decoded_.size()) return empty;
        return decoded_[id];
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    bool is_stop_token(int32_t id) const {
        return id == eos_id || id == eot_id;
    }

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (add_bos) out.push_back(bos_id);
        size_t pos = 0;
        while (pos < text.size()) {
            if (parse_special && text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
                bool matched = false;
                for (const auto& sp : specials_) {
                    if (text.compare(pos, sp.first.size(), sp.first) == 0) {
                        out.push_back(sp.second);
                        pos += sp.first.size();
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            size_t next_sp = parse_special ? text.find("<|", pos) : std::string::npos;
            if (next_sp == pos) {
                // Unknown <| sequence, encode one byte/char chunk past it
                next_sp = text.find("<|", pos + 2);
            }
            const size_t seg_end = (next_sp == std::string::npos) ? text.size() : next_sp;
            encode_segment(text.data() + pos, seg_end - pos, out);
            pos = seg_end;
        }
        return out;
    }

    static std::string esc_atem(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (s.compare(i, 2, "<|") == 0) { out += "< |"; i += 2; }
            else if (s.compare(i, 7, "<image>") == 0) { out += "< image>"; i += 7; }
            else if (s.compare(i, 7, "<video>") == 0) { out += "< video>"; i += 7; }
            else { out.push_back(s[i++]); }
        }
        return out;
    }

    static std::string esc_header(const std::string& s) {
        std::string out = esc_atem(s);
        for (char& c : out) if (c == '\r' || c == '\n') c = ' ';
        return out;
    }

    static std::string esc_attr(const std::string& s) {
        std::string h = esc_header(s);
        std::string out;
        out.reserve(h.size());
        for (char c : h) {
            switch (c) {
                case '&': out += "&amp;"; break;
                case '"': out += "&quot;"; break;
                case '\'': out += "&#39;"; break;
                case '<': out += "&lt;"; break;
                case '>': out += "&gt;"; break;
                default: out.push_back(c); break;
            }
        }
        return out;
    }

    static std::string json_str(const std::string& s) {
        std::string out = "\"";
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else out.push_back((char)c);
            }
        }
        out += "\"";
        return out;
    }

    static std::string replace_all(std::string s, const std::string& from, const std::string& to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
        return s;
    }

    static std::string to_lower(std::string s) {
        for (char& c : s) c = (char)std::tolower((unsigned char)c);
        return s;
    }

    static int reasoning_strength_for(const std::string& effort) {
        const std::string e = to_lower(effort);
        if (e == "off" || e == "low" || e == "none" || e == "minimal") return 8;
        if (e == "medium") return 32;
        if (e == "high") return 256;
        return 512; // xhigh / max (template default)
    }

    // Exact Muse-Glimmer ATEM chat template formatting.
    std::string format_chat_text(const std::vector<ChatMsg>& messages,
                                 const std::vector<ToolDef>& tools,
                                 const std::string& reasoning_effort = "xhigh",
                                 bool add_generation_prompt = true) const {
        std::string instructions;
        size_t start_idx = 0;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
            instructions = esc_atem(messages[0].content);
            instructions = replace_all(instructions, "Reasoning effort", "Reasoning strength");
            instructions = replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
            instructions = replace_all(instructions, "reasoning effort", "reasoning strength");
            instructions = replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
            start_idx = 1;
        }

        std::vector<std::string> sys_parts;
        sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
        sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
        if (!instructions.empty()) sys_parts.push_back(instructions);

        if (!tools.empty()) {
            std::string td;
            td += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
            td += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
            td += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
            td += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
            td += "</atem:invoke>\n</atem:function_calls>\n\n";
            td += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. ";
            td += "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
            td += "Here are the functions available in JSONSchema format:\n";
            td += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
            for (const auto& tool : tools) {
                std::string p = tool.parameters_json.empty()
                    ? "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                    : tool.parameters_json;
                td += "\n{\"name\": " + esc_atem(json_str(tool.name)) +
                      ", \"description\": " + esc_atem(json_str(tool.description)) +
                      ", \"parameters\": " + esc_atem(p) + "}";
            }
            td += "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
            td += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
            td += "to=example_tool_name_1.example_function_name_1\n\n";
            td += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
            td += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
            td += "</atem:invoke>\n</atem:function_calls>\n\n";
            td += "to=example_tool_name_2.example_function_name_2\n\n";
            td += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
            td += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
            td += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
            td += "</atem:invoke>\n</atem:function_calls>\n\n";
            td += "Tool Use Constraints:\n";
            td += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
            sys_parts.push_back(td);
        }

        if (to_lower(instructions).find("reasoning strength:") == std::string::npos) {
            sys_parts.push_back("Reasoning strength: " + std::to_string(reasoning_strength_for(reasoning_effort)) + ".");
        }

        // Valid recipients block
        std::string rec = "Use the appropriate recipient for each message:\n\n";
        rec += "- \"self\": private reasoning and tool planning.\n";
        rec += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
        std::string valid_list = "\"self\", \"commentary\"";
        if (!tools.empty()) {
            rec += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
            valid_list += ", \"[func_name] (e.g., " + esc_header(tools[0].name) + ")\"";
        }
        rec += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
        rec += "\n# Valid recipients: " + valid_list + ", \"user\".";
        sys_parts.push_back(rec);

        std::string out = "<|begin_of_text|><|start|>system<|message|>";
        for (size_t i = 0; i < sys_parts.size(); ++i) {
            if (i) out += "\n\n";
            out += sys_parts[i];
        }
        out += "<|eot|>";

        for (size_t i = start_idx; i < messages.size(); ++i) {
            const auto& m = messages[i];
            const bool same_next = (i + 1 < messages.size() && messages[i + 1].role == m.role);
            const char* end_tok = same_next ? "<|eom|>" : "<|eot|>";

            if (m.role == "system" || m.role == "developer") {
                out += "<|start|>" + m.role + "<|message|>" + esc_atem(m.content) + "<|eot|>";
            } else if (m.role == "user") {
                out += "<|start|>user<|message|>" + esc_atem(m.content) + "<|eot|>";
            } else if (m.role == "tool") {
                std::string tname = m.name;
                if (tname.empty() && !m.tool_call_id.empty()) {
                    for (size_t p = i; p-- > 0 && tname.empty();) {
                        for (const auto& tc : messages[p].tool_calls) {
                            if (tc.id == m.tool_call_id) { tname = tc.name; break; }
                        }
                    }
                }
                if (tname.empty()) tname = m.tool_call_id;
                out += "<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" +
                       esc_attr(tname) + "\">\n" + esc_atem(m.content) + "\n</tool_output><|eot|>";
            } else if (m.role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    out += "<|start|>assistant to=self<|message|>" + esc_atem(m.reasoning_content) + "<|eom|>";
                }
                if (!m.tool_calls.empty()) {
                    if (!m.content.empty()) {
                        out += "<|start|>assistant to=commentary<|message|>" + esc_atem(m.content) + "<|eom|>";
                    }
                    for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                        const auto& tc = m.tool_calls[j];
                        out += "<|start|>assistant to=" + esc_header(tc.name) + "<|message|>";
                        out += render_atem_call(tc);
                        out += (j + 1 == m.tool_calls.size()) ? end_tok : "<|eom|>";
                    }
                } else if (!m.content.empty() || m.reasoning_content.empty()) {
                    out += "<|start|>assistant to=user<|message|>" + esc_atem(m.content) + "<|eot|>";
                }
            }
        }
        if (add_generation_prompt) out += "<|start|>assistant";
        return out;
    }

    std::vector<int32_t> format_chat(const std::vector<ChatMsg>& messages,
                                     const std::vector<ToolDef>& tools = {},
                                     const std::string& reasoning_effort = "xhigh",
                                     bool add_generation_prompt = true) const {
        return encode(format_chat_text(messages, tools, reasoning_effort, add_generation_prompt), false, true);
    }

    using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

    struct ParsedOutput {
        std::string reasoning_content;
        std::string content;
        std::vector<ToolCall> tool_calls;
    };

    // Parse Muse-Glimmer ATEM assistant output into reasoning (to=self), content (to=user/commentary), and tool calls.
    static ParsedOutput parse_assistant_output(const std::string& raw, const ToolSchemaMap* schemas = nullptr) {
        ParsedOutput res;
        size_t pos = 0;
        int tc_idx = 0;
        // Normal stream starts right after "<|start|>assistant" so first header is " to=<recipient><|message|>"
        std::string s = raw;
        while (pos < s.size()) {
            // Skip optional <|start|>assistant or whitespace
            if (s.compare(pos, 18, "<|start|>assistant") == 0) pos += 18;
            const size_t msg_tag = s.find("<|message|>", pos);
            if (msg_tag == std::string::npos) {
                // No message header left; append trailing text to content if non-empty and not a partial header
                std::string tail = s.substr(pos);
                strip_special_ends(tail);
                if (!tail.empty() && tail.compare(0, 4, " to=") != 0 && tail.compare(0, 3, "to=") != 0 &&
                    tail.compare(0, 9, "<|start|>") != 0) {
                    res.content += tail;
                }
                break;
            }
            std::string header = s.substr(pos, msg_tag - pos);
            std::string recipient = "user";
            const size_t to_pos = header.find("to=");
            if (to_pos != std::string::npos) {
                recipient = header.substr(to_pos + 3);
                while (!recipient.empty() && std::isspace((unsigned char)recipient.back())) recipient.pop_back();
            }
            const size_t body_beg = msg_tag + 11;
            const size_t eom_pos = s.find("<|eom|>", body_beg);
            const size_t eot_pos = s.find("<|eot|>", body_beg);
            const size_t eos_pos = s.find("<|end_of_text|>", body_beg);
            size_t body_end = std::min({eom_pos, eot_pos, eos_pos});
            std::string body = (body_end == std::string::npos)
                ? s.substr(body_beg)
                : s.substr(body_beg, body_end - body_beg);

            if (recipient == "self") {
                if (!res.reasoning_content.empty()) res.reasoning_content += "\n";
                res.reasoning_content += body;
            } else if (body.find("<atem:function_calls>") != std::string::npos) {
                parse_atem_calls(body, res.tool_calls, tc_idx, schemas);
                if (recipient == "user" || recipient == "commentary") {
                    std::string cleaned = body;
                    size_t fc_beg;
                    while ((fc_beg = cleaned.find("<atem:function_calls>")) != std::string::npos) {
                        const size_t fc_end = cleaned.find("</atem:function_calls>", fc_beg);
                        if (fc_end == std::string::npos) { cleaned.erase(fc_beg); break; }
                        cleaned.erase(fc_beg, (fc_end + 22) - fc_beg);
                    }
                    if (!cleaned.empty()) {
                        if (!res.content.empty() && recipient == "commentary") res.content += "\n";
                        res.content += cleaned;
                    }
                }
            } else if (recipient == "user" || recipient == "commentary") {
                if (!body.empty()) {
                    if (!res.content.empty() && recipient == "commentary") res.content += "\n";
                    res.content += body;
                }
            } else if (!body.empty()) {
                res.content += body;
            }

            if (body_end == std::string::npos) break;
            if (body_end == eos_pos) pos = body_end + 15;
            else pos = body_end + 7; // <|eom|> or <|eot|>
        }
        return res;
    }

private:
    std::vector<std::string> tokens_;
    std::vector<std::string> decoded_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    std::array<std::string, 256> byte_to_gpt2_;
    std::unordered_map<std::string, uint8_t> gpt2_to_byte_;

    static void strip_special_ends(std::string& s) {
        for (const char* tag : {"<|eot|>", "<|eom|>", "<|end_of_text|>"}) {
            size_t p;
            while ((p = s.find(tag)) != std::string::npos) s.erase(p, std::strlen(tag));
        }
    }

    static std::string render_atem_call(const ToolCall& tc) {
        // Best-effort lightweight rendering of flat JSON object arguments
        std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(tc.name) + "\">\n";
        const std::string& a = tc.arguments;
        size_t i = a.find('{');
        if (i != std::string::npos) {
            ++i;
            while (i < a.size()) {
                while (i < a.size() && (std::isspace((unsigned char)a[i]) || a[i] == ',')) ++i;
                if (i >= a.size() || a[i] == '}') break;
                if (a[i] != '"') break;
                std::string k = read_json_str(a, i);
                while (i < a.size() && std::isspace((unsigned char)a[i])) ++i;
                if (i >= a.size() || a[i] != ':') break;
                ++i;
                while (i < a.size() && std::isspace((unsigned char)a[i])) ++i;
                std::string v;
                if (i < a.size() && a[i] == '"') {
                    v = read_json_str(a, i);
                } else {
                    size_t vb = i;
                    int depth = 0;
                    bool in_q = false, esc = false;
                    while (i < a.size()) {
                        char c = a[i];
                        if (in_q) {
                            if (esc) esc = false;
                            else if (c == '\\') esc = true;
                            else if (c == '"') in_q = false;
                        } else {
                            if (c == '"') in_q = true;
                            else if (c == '{' || c == '[') ++depth;
                            else if (c == '}' || c == ']') { if (depth == 0) break; --depth; }
                            else if (c == ',' && depth == 0) break;
                        }
                        ++i;
                    }
                    v = a.substr(vb, i - vb);
                    while (!v.empty() && std::isspace((unsigned char)v.back())) v.pop_back();
                }
                out += "<atem:parameter name=\"" + esc_attr(k) + "\">" + esc_atem(v) + "</atem:parameter>\n";
            }
        }
        out += "</atem:invoke>\n</atem:function_calls>";
        return out;
    }

    static std::string read_json_str(const std::string& s, size_t& i) {
        std::string out;
        if (i >= s.size() || s[i] != '"') return out;
        ++i;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') break;
            if (c == '\\' && i < s.size()) {
                char e = s[i++];
                switch (e) {
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else out.push_back(c);
        }
        return out;
    }

    static bool is_json_number(const std::string& s) {
        if (s.empty()) return false;
        size_t i = 0;
        if (s[i] == '-') { ++i; if (i >= s.size()) return false; }
        if (s[i] == '0') { ++i; }
        else if (s[i] >= '1' && s[i] <= '9') { while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i; }
        else return false;
        if (i < s.size() && s[i] == '.') {
            ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        return i == s.size();
    }

    static std::string trim_ws(const std::string& s) {
        size_t b = 0, e = s.size();
        while (b < e && std::isspace((unsigned char)s[b])) ++b;
        while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
        return s.substr(b, e - b);
    }

    static void parse_atem_calls(const std::string& body, std::vector<ToolCall>& out, int& tc_idx,
                                 const ToolSchemaMap* schemas = nullptr) {
        size_t pos = 0;
        while ((pos = body.find("<atem:invoke name=\"", pos)) != std::string::npos) {
            pos += 19;
            const size_t name_end = body.find('"', pos);
            if (name_end == std::string::npos) break;
            std::string name = body.substr(pos, name_end - pos);
            const size_t inv_end = body.find("</atem:invoke>", name_end);
            std::string block = (inv_end == std::string::npos)
                ? body.substr(name_end)
                : body.substr(name_end, inv_end - name_end);
            std::string args = "{";
            bool first = true;
            size_t p = 0;
            const auto* tschema = (schemas && schemas->count(name)) ? &schemas->at(name) : nullptr;
            while ((p = block.find("<atem:parameter name=\"", p)) != std::string::npos) {
                p += 22;
                const size_t pe = block.find('"', p);
                if (pe == std::string::npos) break;
                std::string k = block.substr(p, pe - p);
                const size_t gt = block.find('>', pe);
                if (gt == std::string::npos) break;
                const size_t ve = block.find("</atem:parameter>", gt + 1);
                if (ve == std::string::npos) break;
                std::string v = block.substr(gt + 1, ve - (gt + 1));
                if (!first) args += ", ";
                first = false;
                args += json_str(k) + ": ";
                std::string ptype;
                if (tschema) {
                    if (auto it = tschema->find(k); it != tschema->end()) ptype = it->second;
                }
                const std::string vt = trim_ws(v);
                if (ptype == "string") {
                    args += json_str(v);
                } else if (ptype == "integer" || ptype == "number") {
                    args += is_json_number(vt) ? vt : json_str(v);
                } else if (ptype == "boolean") {
                    args += (vt == "true" || vt == "false") ? vt : json_str(v);
                } else if (ptype == "object" || ptype == "array") {
                    args += (!vt.empty() && (vt[0] == '{' || vt[0] == '[')) ? vt : json_str(v);
                } else if (vt == "true" || vt == "false" || vt == "null" || is_json_number(vt) ||
                           (!vt.empty() && (vt[0] == '{' || vt[0] == '['))) {
                    args += vt;
                } else {
                    args += json_str(v);
                }
                p = ve + 17;
            }
            args += "}";
            out.push_back({"call_" + std::to_string(++tc_idx), std::move(name), std::move(args)});
            if (inv_end == std::string::npos) break;
            pos = inv_end + 14;
        }
    }

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else { s.push_back((char)(0xC0 | (cp >> 6))); s.push_back((char)(0x80 | (cp & 0x3F))); }
        return s;
    }

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? (uint32_t)b : (256u + n++);
            byte_to_gpt2_[b] = cp_to_utf8(cp);
            gpt2_to_byte_.emplace(byte_to_gpt2_[b], (uint8_t)b);
        }
    }

    std::string decode_gpt2_piece(const std::string& p) const {
        std::string out;
        out.reserve(p.size());
        for (size_t i = 0; i < p.size();) {
            const unsigned char c = (unsigned char)p[i];
            const size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len <= p.size()) {
                auto it = gpt2_to_byte_.find(p.substr(i, len));
                if (it != gpt2_to_byte_.end()) out.push_back((char)it->second);
                else out.append(p, i, len);
                i += len;
            } else {
                out.push_back((char)c);
                ++i;
            }
        }
        return out;
    }

    // Minimal UTF-8 decoding helper for o200k/gpt-4o pre-tokenizer
    static uint32_t next_cp(const char* s, size_t n, size_t& i) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { ++i; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F));
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                          ((uint32_t)((unsigned char)s[i + 2] & 0x3F));
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                          ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | ((uint32_t)((unsigned char)s[i + 3] & 0x3F));
            i += 4; return cp;
        }
        ++i; return c;
    }

    static bool is_ws(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
    }
    static bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }
    static bool is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool is_upper(uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE);
    }
    static bool is_lower(uint32_t cp) {
        return (cp >= 'a' && cp <= 'z') || (cp >= 0xDF && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFF);
    }
    static bool is_other_letter(uint32_t cp) {
        // Basic Unicode letters beyond Latin-1 (Greek, Cyrillic, CJK, accented Latin-ext, etc.)
        return (cp >= 0x100 && cp <= 0x2AF) || (cp >= 0x370 && cp <= 0x52F) ||
               (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
               (cp >= 0xAC00 && cp <= 0xD7AF);
    }
    static bool is_letter(uint32_t cp) { return is_upper(cp) || is_lower(cp) || is_other_letter(cp); }

    static bool match_contraction(const char* s, size_t n, size_t i, size_t& end) {
        if (i + 1 >= n || s[i] != '\'') return false;
        const char c1 = (char)std::tolower((unsigned char)s[i + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { end = i + 2; return true; }
        if (i + 2 < n) {
            const char c2 = (char)std::tolower((unsigned char)s[i + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                end = i + 3; return true;
            }
        }
        return false;
    }

    // Approximate gpt-4o/o200k pre-tokenizer regex:
    //   tekken_words(?i:'s|'t|'re|'ve|'m|'ll|'d)? | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    void encode_segment(const char* s, size_t n, std::vector<int32_t>& out) const {
        size_t i = 0;
        while (i < n) {
            size_t j = i;
            const uint32_t c0 = next_cp(s, n, j);

            auto try_word = [&](size_t wstart) -> size_t {
                size_t k = wstart;
                if (k >= n) return 0;
                size_t k1 = k;
                uint32_t ch = next_cp(s, n, k1);
                // Branch 1: upper* lower+
                bool matched = false;
                size_t best_end = 0;
                if (is_upper(ch) || is_other_letter(ch)) {
                    size_t t = k1;
                    while (t < n) {
                        size_t t1 = t;
                        uint32_t cc = next_cp(s, n, t1);
                        if (!is_upper(cc) && !is_other_letter(cc)) break;
                        t = t1;
                    }
                    size_t lo = t;
                    int n_lo = 0;
                    while (lo < n) {
                        size_t t1 = lo;
                        uint32_t cc = next_cp(s, n, t1);
                        if (!is_lower(cc) && !is_other_letter(cc)) break;
                        lo = t1; ++n_lo;
                    }
                    if (n_lo > 0) { matched = true; best_end = lo; }
                    else { matched = true; best_end = t; } // upper+ lower*
                } else if (is_lower(ch)) {
                    size_t lo = k1;
                    while (lo < n) {
                        size_t t1 = lo;
                        uint32_t cc = next_cp(s, n, t1);
                        if (!is_lower(cc) && !is_other_letter(cc)) break;
                        lo = t1;
                    }
                    matched = true;
                    best_end = lo;
                }
                if (!matched) return 0;
                size_t cend = best_end;
                if (match_contraction(s, n, best_end, cend)) best_end = cend;
                return best_end;
            };

            // 1. Word with optional non-crlf non-letter non-digit prefix
            size_t end = 0;
            if (!is_crlf(c0) && !is_letter(c0) && !is_digit(c0)) {
                end = try_word(j);
            }
            if (end == 0 && is_letter(c0)) {
                end = try_word(i);
            }
            if (end > i) {
                bpe_piece(s + i, end - i, out);
                i = end;
                continue;
            }

            // 2. Digits {1,3}
            if (is_digit(c0)) {
                size_t d = j;
                for (int cnt = 1; cnt < 3 && d < n && is_digit((unsigned char)s[d]); ++cnt) ++d;
                bpe_piece(s + i, d - i, out);
                i = d;
                continue;
            }

            // 3. Optional single space + punct/symbol+ + [\r\n/]*
            if (!is_ws(c0) && !is_letter(c0) && !is_digit(c0)) {
                size_t p = j;
                while (p < n) {
                    size_t p1 = p;
                    uint32_t cc = next_cp(s, n, p1);
                    if (is_ws(cc) || is_letter(cc) || is_digit(cc)) break;
                    p = p1;
                }
                while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
                bpe_piece(s + i, p - i, out);
                i = p;
                continue;
            }
            if (c0 == ' ' && j < n) {
                size_t j1 = j;
                uint32_t c1 = next_cp(s, n, j1);
                if (!is_ws(c1) && !is_letter(c1) && !is_digit(c1)) {
                    size_t p = j1;
                    while (p < n) {
                        size_t p1 = p;
                        uint32_t cc = next_cp(s, n, p1);
                        if (is_ws(cc) || is_letter(cc) || is_digit(cc)) break;
                        p = p1;
                    }
                    while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
                    bpe_piece(s + i, p - i, out);
                    i = p;
                    continue;
                }
            }

            // 4. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_ws(c0)) {
                size_t w = j;
                size_t last_crlf = is_crlf(c0) ? j : 0;
                while (w < n) {
                    size_t w1 = w;
                    uint32_t cc = next_cp(s, n, w1);
                    if (!is_ws(cc)) break;
                    w = w1;
                    if (is_crlf(cc)) last_crlf = w;
                }
                if (last_crlf > i) {
                    bpe_piece(s + i, last_crlf - i, out);
                    i = last_crlf;
                } else if (w < n && (w - i) > 1) {
                    // \s+(?!\S): keep trailing single space with next token
                    bpe_piece(s + i, (w - i) - 1, out);
                    i = w - 1;
                } else {
                    bpe_piece(s + i, w - i, out);
                    i = w;
                }
                continue;
            }

            bpe_piece(s + i, j - i, out);
            i = j;
        }
    }

    void bpe_piece(const char* s, size_t n, std::vector<int32_t>& out) const {
        if (n == 0) return;
        std::string g;
        g.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) g += byte_to_gpt2_[(unsigned char)s[i]];

        // inkling2 sets ignore_merges = true: if the whole pre-tokenized piece exists as a token, emit directly!
        if (auto it = piece_to_id_.find(g); it != piece_to_id_.end()) {
            out.push_back(it->second);
            return;
        }

        std::vector<std::string> syms;
        syms.reserve(n);
        for (size_t i = 0; i < n; ++i) syms.push_back(byte_to_gpt2_[(unsigned char)s[i]]);

        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair;
                pair.reserve(syms[i].size() + 1 + syms[i + 1].size());
                pair += syms[i];
                pair.push_back(' ');
                pair += syms[i + 1];
                auto it = bpe_ranks_.find(pair);
                if (it != bpe_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_rank == std::numeric_limits<int32_t>::max()) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }

        for (const auto& sym : syms) {
            if (auto it = piece_to_id_.find(sym); it != piece_to_id_.end()) {
                out.push_back(it->second);
            }
        }
    }
};

}  // namespace muse
