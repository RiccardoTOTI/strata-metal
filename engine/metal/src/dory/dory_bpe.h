// engine/metal/src/dory/dory_bpe.h - Self-contained GPT-2 byte-level BPE tokenizer (pixtral pre-tokenizer)
// + Dory 2.0 ChatML template formatter & streaming <think> / XML <tool_call> parser.
#pragma once

#include "dory_config.h"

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

namespace dory {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON object string
};

struct ChatMsg {
    std::string role;                 // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;    // optional assistant thinking
    std::string tool_call_id;
    std::string name;
    std::vector<ToolCall> tool_calls;
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_json; // JSON schema object string
};

class DoryBpe {
public:
    int32_t unk_id = 0;
    int32_t bos_id = 1;
    int32_t eos_alt_id = 2;  // </s> (generation_config.json lists [2, 11])
    int32_t im_start_id = 10;
    int32_t eos_id = 11;     // <|im_end|>
    int32_t pad_id = 11;
    int32_t think_open_id = 12;
    int32_t think_close_id = 13;

    bool load(const gguf::File& f, std::string& err) {
        init_byte_tables();
        auto num = [&](const char* k, int32_t def) -> int32_t {
            auto it = f.meta_num.find(k);
            return it == f.meta_num.end() ? def : (int32_t)it->second;
        };
        unk_id = num("tokenizer.ggml.unknown_token_id", 0);
        bos_id = num("tokenizer.ggml.bos_token_id", 1);
        eos_id = num("tokenizer.ggml.eos_token_id", 11);
        pad_id = num("tokenizer.ggml.padding_token_id", 11);

        detail::GgufReader r{(const uint8_t*)f.map, (const uint8_t*)f.map + f.file_bytes};
        if (r.get<uint32_t>() != 0x46554747u || r.get<uint32_t>() != 3) {
            err = "dory-bpe: invalid GGUF header";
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
                if (et != 8) { err = "dory-bpe: tokens not string array"; return false; }
                tokens_.reserve((size_t)n);
                for (uint64_t k = 0; k < n && r.ok; ++k) tokens_.push_back(r.str());
            } else if (vt == 9 && key == "tokenizer.ggml.merges") {
                const uint32_t et = r.get<uint32_t>();
                const uint64_t n = r.get<uint64_t>();
                if (et != 8) { err = "dory-bpe: merges not string array"; return false; }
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
            err = "dory-bpe: failed reading tokenizer metadata";
            return false;
        }
        piece_to_id_.reserve(tokens_.size() * 2);
        decoded_.resize(tokens_.size());
        for (size_t i = 0; i < tokens_.size(); ++i) {
            const std::string& tok = tokens_[i];
            const int32_t tt = (i < token_types.size()) ? token_types[i] : 1;
            const bool is_ctrl = (tt == 3 || tt == 4);
            // In Dory 2.0 tokenizer_config.json, tokens 12..17 (<think>, </think>, <tool_call>,
            // </tool_call>, <tool_response>, </tool_response>) are added tokens (special:false)
            // that must still be matched as single tokens!
            const bool is_added_tag =
                tok == "<think>" || tok == "</think>" ||
                tok == "<tool_call>" || tok == "</tool_call>" ||
                tok == "<tool_response>" || tok == "</tool_response>";
            if (!is_ctrl) {
                piece_to_id_.emplace(tok, (int32_t)i);
                decoded_[i] = is_added_tag ? tok : decode_gpt2_piece(tok);
            } else {
                decoded_[i] = tok;
            }
            if ((is_ctrl && tok.size() >= 3 && tok.find("<SPECIAL_") == std::string::npos) || is_added_tag) {
                specials_.push_back({tok, (int32_t)i});
            }
            if (tok == "<s>") bos_id = (int32_t)i;
            else if (tok == "</s>") eos_alt_id = (int32_t)i;
            else if (tok == "<|im_start|>") im_start_id = (int32_t)i;
            else if (tok == "<|im_end|>") eos_id = (int32_t)i;
            else if (tok == "<think>") think_open_id = (int32_t)i;
            else if (tok == "</think>") think_close_id = (int32_t)i;
        }
        // Longest-first matching for special/added tokens
        std::sort(specials_.begin(), specials_.end(), [](const auto& a, const auto& b) {
            if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
            return a.second < b.second;
        });
        merges_.reserve(merges.size() * 2);
        for (size_t rnk = 0; rnk < merges.size(); ++rnk) {
            const size_t sp = merges[rnk].find(' ');
            if (sp == std::string::npos) continue;
            std::string key;
            key.reserve(merges[rnk].size() + 1);
            key.append(merges[rnk], 0, sp);
            key.push_back('\x01');
            key.append(merges[rnk], sp + 1, std::string::npos);
            merges_.emplace(std::move(key), (int)rnk);
        }
        return true;
    }

    size_t vocab_size() const { return tokens_.size(); }

    bool is_stop_token(int32_t id) const {
        return id == eos_id || id == eos_alt_id;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= decoded_.size()) return {};
        return decoded_[(size_t)id];
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (text.empty()) return out;
        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            if (parse_special && text[pos] == '<' || (parse_special && text[pos] == '[')) {
                int32_t matched_id = -1;
                size_t matched_len = 0;
                for (const auto& sp : specials_) {
                    const size_t sl = sp.first.size();
                    if (pos + sl <= n && std::memcmp(text.data() + pos, sp.first.data(), sl) == 0) {
                        matched_id = sp.second;
                        matched_len = sl;
                        break;
                    }
                }
                if (matched_id >= 0) {
                    out.push_back(matched_id);
                    pos += matched_len;
                    continue;
                }
            }
            size_t next_sp = n;
            if (parse_special) {
                for (size_t p = pos + 1; p < n; ++p) {
                    if (text[p] == '<' || text[p] == '[') {
                        bool hit = false;
                        for (const auto& sp : specials_) {
                            const size_t sl = sp.first.size();
                            if (p + sl <= n && std::memcmp(text.data() + p, sp.first.data(), sl) == 0) {
                                hit = true;
                                break;
                            }
                        }
                        if (hit) { next_sp = p; break; }
                    }
                }
            }
            encode_plain(std::string_view(text.data() + pos, next_sp - pos), out);
            pos = next_sp;
        }
        return out;
    }

    // Minimal JSON helpers for rendering tool schemas & arguments verbatim to Dory's XML template
    struct MiniJson {
        enum Type { Null, Bool, Num, Str, Arr, Obj };
        Type type = Null;
        bool b = false;
        std::string raw_num;
        std::string s;
        std::vector<MiniJson> arr;
        std::vector<std::pair<std::string, MiniJson>> obj;
        const MiniJson* get(const std::string& k) const {
            if (type != Obj) return nullptr;
            for (const auto& kv : obj) if (kv.first == k) return &kv.second;
            return nullptr;
        }
        static std::string esc(const std::string& in) {
            std::string o;
            for (unsigned char c : in) {
                switch (c) {
                    case '"': o += "\\\""; break;
                    case '\\': o += "\\\\"; break;
                    case '\b': o += "\\b"; break;
                    case '\f': o += "\\f"; break;
                    case '\n': o += "\\n"; break;
                    case '\r': o += "\\r"; break;
                    case '\t': o += "\\t"; break;
                    default:
                        if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                        else o.push_back((char)c);
                }
            }
            return o;
        }
        std::string dump() const {
            switch (type) {
                case Null: return "null";
                case Bool: return b ? "true" : "false";
                case Num: return raw_num;
                case Str: return "\"" + esc(s) + "\"";
                case Arr: {
                    std::string o = "[";
                    for (size_t i = 0; i < arr.size(); ++i) { if (i) o += ", "; o += arr[i].dump(); }
                    o += "]"; return o;
                }
                case Obj: {
                    std::string o = "{";
                    for (size_t i = 0; i < obj.size(); ++i) {
                        if (i) o += ", ";
                        o += "\"" + esc(obj[i].first) + "\": " + obj[i].second.dump();
                    }
                    o += "}"; return o;
                }
            }
            return "null";
        }
        std::string as_template_str() const {
            if (type == Str) return s;
            if (type == Obj || type == Arr) return dump();
            if (type == Bool) return b ? "True" : "False";
            if (type == Num) return raw_num;
            return "None";
        }
    };

    static void append_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o.push_back((char)cp);
        else if (cp < 0x800) { o.push_back((char)(0xC0 | (cp >> 6))); o.push_back((char)(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) {
            o.push_back((char)(0xE0 | (cp >> 12)));
            o.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            o.push_back((char)(0xF0 | (cp >> 18)));
            o.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            o.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    static bool parse_mini_json(const std::string& src, MiniJson& out) {
        size_t i = 0, n = src.size();
        auto ws = [&]() { while (i < n && std::isspace((unsigned char)src[i])) ++i; };
        auto parse_str = [&](std::string& dst) -> bool {
            if (i >= n || src[i] != '"') return false;
            ++i; dst.clear();
            while (i < n && src[i] != '"') {
                char c = src[i++];
                if (c == '\\' && i < n) {
                    char e = src[i++];
                    if (e == '"' || e == '\\' || e == '/') dst.push_back(e);
                    else if (e == 'b') dst.push_back('\b');
                    else if (e == 'f') dst.push_back('\f');
                    else if (e == 'n') dst.push_back('\n');
                    else if (e == 'r') dst.push_back('\r');
                    else if (e == 't') dst.push_back('\t');
                    else if (e == 'u' && i + 4 <= n) {
                        uint32_t cp = (uint32_t)std::strtoul(src.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= n && src[i] == '\\' && src[i + 1] == 'u') {
                            uint32_t lo = (uint32_t)std::strtoul(src.substr(i + 2, 4).c_str(), nullptr, 16);
                            i += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(dst, cp);
                    } else dst.push_back(e);
                } else dst.push_back(c);
            }
            if (i >= n || src[i] != '"') return false;
            ++i; return true;
        };
        auto parse_val = [&](auto& self, MiniJson& v) -> bool {
            ws();
            if (i >= n) return false;
            char c = src[i];
            if (c == '"') { v.type = MiniJson::Str; return parse_str(v.s); }
            if (c == '{') {
                v.type = MiniJson::Obj; ++i; ws();
                if (i < n && src[i] == '}') { ++i; return true; }
                for (;;) {
                    ws(); std::string k; if (!parse_str(k)) return false;
                    ws(); if (i >= n || src[i] != ':') return false; ++i;
                    MiniJson val; if (!self(self, val)) return false;
                    v.obj.emplace_back(std::move(k), std::move(val));
                    ws(); if (i < n && src[i] == ',') { ++i; continue; }
                    if (i < n && src[i] == '}') { ++i; return true; }
                    return false;
                }
            }
            if (c == '[') {
                v.type = MiniJson::Arr; ++i; ws();
                if (i < n && src[i] == ']') { ++i; return true; }
                for (;;) {
                    MiniJson el; if (!self(self, el)) return false;
                    v.arr.push_back(std::move(el));
                    ws(); if (i < n && src[i] == ',') { ++i; continue; }
                    if (i < n && src[i] == ']') { ++i; return true; }
                    return false;
                }
            }
            if (src.compare(i, 4, "true") == 0) { v.type = MiniJson::Bool; v.b = true; i += 4; return true; }
            if (src.compare(i, 5, "false") == 0) { v.type = MiniJson::Bool; v.b = false; i += 5; return true; }
            if (src.compare(i, 4, "null") == 0) { v.type = MiniJson::Null; i += 4; return true; }
            size_t st = i;
            if (src[i] == '-') ++i;
            while (i < n && (std::isdigit((unsigned char)src[i]) || src[i] == '.' || src[i] == 'e' || src[i] == 'E' || src[i] == '+' || src[i] == '-')) ++i;
            if (i == st) return false;
            v.type = MiniJson::Num;
            v.raw_num = src.substr(st, i - st);
            return true;
        };
        return parse_val(parse_val, out);
    }

    static std::string trim_ws(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && std::isspace((unsigned char)s[a])) ++a;
        while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
        return s.substr(a, b - a);
    }

    static void render_extra_keys(std::string& out, const MiniJson& obj, const std::vector<std::string>& handled) {
        if (obj.type != MiniJson::Obj) return;
        for (const auto& kv : obj.obj) {
            bool skip = false;
            for (const auto& h : handled) if (kv.first == h) { skip = true; break; }
            if (skip) continue;
            out += "\n<" + kv.first + ">";
            if (kv.second.type == MiniJson::Obj || kv.second.type == MiniJson::Arr) out += kv.second.dump();
            else out += kv.second.type == MiniJson::Str ? kv.second.s : kv.second.as_template_str();
            out += "</" + kv.first + ">";
        }
    }

    // Exact match to NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/chat_template.jinja
    std::string format_chat_text(const std::vector<ChatMsg>& messages,
                                 const std::vector<ToolDef>& tools,
                                 bool add_generation_prompt,
                                 bool enable_thinking = true,
                                 bool medium_effort = false,
                                 bool truncate_history_thinking = true) const {
        std::string system_message;
        size_t start_idx = 0;
        if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
            system_message = messages[0].content;
            start_idx = 1;
        }
        int last_user_idx = -1;
        for (size_t i = start_idx; i < messages.size(); ++i) {
            if (messages[i].role == "user") last_user_idx = (int)(i - start_idx);
        }

        std::string out;
        out.reserve(messages.size() * 256 + tools.size() * 512 + 256);

        // Matches chat_template.jinja: system_message is always defined ("" if absent)
        out += "<|im_start|>system\n";
        out += system_message;
        if (!tools.empty()) {
            if (!system_message.empty()) out += "\n\n";
            out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& t : tools) {
                out += "\n<function>\n<name>" + t.name + "</name>";
                if (!t.description.empty()) {
                    out += "\n<description>" + trim_ws(t.description) + "</description>";
                }
                out += "\n<parameters>";
                MiniJson schema;
                if (!t.parameters_json.empty() && parse_mini_json(t.parameters_json, schema) && schema.type == MiniJson::Obj) {
                    if (const auto* props = schema.get("properties"); props && props->type == MiniJson::Obj) {
                        for (const auto& pkv : props->obj) {
                            out += "\n<parameter>\n<name>" + pkv.first + "</name>";
                            if (const auto* ty = pkv.second.get("type")) {
                                out += "\n<type>" + (ty->type == MiniJson::Str ? ty->s : ty->dump()) + "</type>";
                            }
                            if (const auto* ds = pkv.second.get("description")) {
                                out += "\n<description>" + trim_ws(ds->type == MiniJson::Str ? ds->s : ds->dump()) + "</description>";
                            }
                            if (const auto* en = pkv.second.get("enum")) {
                                out += "\n<enum>" + en->dump() + "</enum>";
                            }
                            render_extra_keys(out, pkv.second, {"name", "type", "description", "enum"});
                            out += "\n</parameter>";
                        }
                    }
                    render_extra_keys(out, schema, {"type", "properties", "required"});
                    if (const auto* req = schema.get("required")) {
                        out += "\n<required>" + req->dump() + "</required>";
                    }
                }
                out += "\n</parameters>\n</function>";
            }
            out += "\n</tools>";
            out += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                   "<tool_call>\n<function=example_function_name>\n"
                   "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                   "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
                   "</function>\n</tool_call>\n\n"
                   "<IMPORTANT>\nReminder:\n"
                   "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                   "- Required parameters MUST be specified\n"
                   "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                   "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                   "</IMPORTANT>";
        }
        out += "<|im_end|>\n";

        for (size_t i = start_idx; i < messages.size(); ++i) {
            const auto& m = messages[i];
            const int lidx = (int)(i - start_idx);
            if (m.role == "assistant") {
                std::string content;
                if (!m.reasoning_content.empty() && !trim_ws(m.reasoning_content).empty()) {
                    content = "<think>\n" + m.reasoning_content + "</think>" + m.content;
                } else {
                    content = m.content;
                    if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                        content = "<think></think>" + content;
                    }
                }
                const bool truncate = truncate_history_thinking && (lidx < last_user_idx);
                if (!m.tool_calls.empty()) {
                    out += "<|im_start|>assistant\n";
                    if (!trim_ws(content).empty()) {
                        if (!truncate) {
                            out += trim_ws(content) + "\n";
                        } else {
                            std::string c = content;
                            size_t te = c.rfind("</think>");
                            if (te != std::string::npos) c = c.substr(te + 8);
                            else {
                                size_t ts = c.find("<think>");
                                if (ts != std::string::npos) c = c.substr(0, ts);
                            }
                            c = trim_ws("<think></think>" + c);
                            out += c + "\n";
                        }
                    } else {
                        out += "<think></think>";
                    }
                    for (const auto& tc : m.tool_calls) {
                        out += "<tool_call>\n<function=" + tc.name + ">\n";
                        MiniJson args;
                        if (!tc.arguments.empty() && parse_mini_json(tc.arguments, args) && args.type == MiniJson::Obj) {
                            for (const auto& akv : args.obj) {
                                out += "<parameter=" + akv.first + ">\n";
                                if (akv.second.type == MiniJson::Obj || akv.second.type == MiniJson::Arr)
                                    out += akv.second.dump();
                                else if (akv.second.type == MiniJson::Str)
                                    out += akv.second.s;
                                else if (akv.second.type == MiniJson::Bool)
                                    out += akv.second.b ? "true" : "false";
                                else if (akv.second.type == MiniJson::Num)
                                    out += akv.second.raw_num;
                                else
                                    out += "null";
                                out += "\n</parameter>\n";
                            }
                        }
                        out += "</function>\n</tool_call>\n";
                    }
                    out += "<|im_end|>\n";
                } else {
                    if (!truncate) {
                        out += "<|im_start|>assistant\n" + trim_ws(content) + "<|im_end|>\n";
                    } else {
                        std::string c = content;
                        size_t ts = c.find("<think>");
                        size_t te = c.rfind("</think>");
                        if (ts != std::string::npos && te != std::string::npos && te > ts) {
                            c = "<think></think>" + c.substr(te + 8);
                        }
                        c = trim_ws(c);
                        if (!c.empty()) out += "<|im_start|>assistant\n" + c + "<|im_end|>\n";
                        else out += "<|im_start|>assistant\n<|im_end|>\n";
                    }
                }
            } else if (m.role == "user" || m.role == "system" || m.role == "developer") {
                const std::string r = (m.role == "developer") ? "system" : m.role;
                out += "<|im_start|>" + r + "\n" + m.content;
                if (m.role == "user" && medium_effort) {
                    out += "\n\n{reasoning effort: efficient}";
                }
                out += "<|im_end|>\n";
            } else if (m.role == "tool") {
                const bool prev_tool = (i > start_idx && messages[i - 1].role == "tool");
                const bool next_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
                if (!prev_tool) out += "<|im_start|>user\n";
                out += "<tool_response>\n" + m.content + "\n</tool_response>\n";
                if (!next_tool) out += "<|im_end|>\n";
            } else {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
        }

        if (add_generation_prompt) {
            if (enable_thinking) out += "<|im_start|>assistant\n<think>\n";
            else out += "<|im_start|>assistant\n<think></think>";
        }
        return out;
    }

    std::vector<int32_t> format_chat(const std::vector<ChatMsg>& messages,
                                     bool add_generation_prompt = true,
                                     const std::vector<ToolDef>& tools = {},
                                     bool enable_thinking = true,
                                     bool medium_effort = false) const {
        return encode(format_chat_text(messages, tools, add_generation_prompt, enable_thinking, medium_effort), true);
    }

    // Extract JSON-schema parameter types map for a tool name: param_name -> type string
    static std::unordered_map<std::string, std::string> tool_param_types(const std::vector<ToolDef>& tools,
                                                                         const std::string& fn_name) {
        std::unordered_map<std::string, std::string> out;
        for (const auto& t : tools) {
            if (t.name != fn_name) continue;
            MiniJson schema;
            if (!t.parameters_json.empty() && parse_mini_json(t.parameters_json, schema)) {
                if (const auto* props = schema.get("properties"); props && props->type == MiniJson::Obj) {
                    for (const auto& kv : props->obj) {
                        if (const auto* ty = kv.second.get("type"); ty && ty->type == MiniJson::Str) {
                            out[kv.first] = ty->s;
                        }
                    }
                }
            }
            break;
        }
        return out;
    }

    static std::string coerce_param_json(const std::string& raw, const std::string& type_hint) {
        const std::string tr = trim_ws(raw);
        if (type_hint == "integer" || type_hint == "number") {
            char* endp = nullptr;
            (void)std::strtod(tr.c_str(), &endp);
            if (!tr.empty() && endp && *endp == '\0') return tr;
        } else if (type_hint == "boolean") {
            if (tr == "true" || tr == "True") return "true";
            if (tr == "false" || tr == "False") return "false";
        } else if (type_hint == "array" || type_hint == "object") {
            MiniJson parsed;
            if (!tr.empty() && (tr[0] == '[' || tr[0] == '{') && parse_mini_json(tr, parsed)) {
                return parsed.dump();
            }
        } else if (type_hint.empty()) {
            // No schema hint: leave valid strings as JSON strings
            if (tr == "true" || tr == "false" || tr == "null") return tr;
        }
        return "\"" + MiniJson::esc(raw) + "\"";
    }

    // Parse Dory 2.0 XML <tool_call> blocks out of final content string
    static void parse_tool_calls(const std::string& text,
                                 const std::vector<ToolDef>& tools,
                                 std::string& clean_content,
                                 std::vector<ToolCall>& out_calls,
                                 uint64_t id_seed = 1) {
        out_calls.clear();
        clean_content.clear();
        size_t pos = 0;
        uint64_t idx = 0;
        while (pos < text.size()) {
            const size_t open = text.find("<tool_call>", pos);
            if (open == std::string::npos) {
                clean_content.append(text, pos, std::string::npos);
                break;
            }
            clean_content.append(text, pos, open - pos);
            const size_t close = text.find("</tool_call>", open + 11);
            if (close == std::string::npos) {
                clean_content.append(text, open, std::string::npos);
                break;
            }
            const std::string body = text.substr(open + 11, close - (open + 11));
            pos = close + 12;

            // Parse <function=NAME> ... </function>
            const size_t fn_open = body.find("<function=");
            const size_t fn_close = body.find("</function>");
            if (fn_open == std::string::npos) continue;
            const size_t fn_gt = body.find('>', fn_open + 10);
            if (fn_gt == std::string::npos) continue;
            const std::string fn_name = trim_ws(body.substr(fn_open + 10, fn_gt - (fn_open + 10)));
            const size_t fn_end = (fn_close != std::string::npos && fn_close > fn_gt) ? fn_close : body.size();
            const std::string fn_body = body.substr(fn_gt + 1, fn_end - (fn_gt + 1));

            const auto ptypes = tool_param_types(tools, fn_name);
            std::string args_json = "{";
            bool first_arg = true;
            size_t pp = 0;
            while (pp < fn_body.size()) {
                const size_t p_open = fn_body.find("<parameter=", pp);
                if (p_open == std::string::npos) break;
                const size_t p_gt = fn_body.find('>', p_open + 11);
                if (p_gt == std::string::npos) break;
                const std::string pname = trim_ws(fn_body.substr(p_open + 11, p_gt - (p_open + 11)));
                const size_t p_close = fn_body.find("</parameter>", p_gt + 1);
                if (p_close == std::string::npos) break;
                std::string pval = fn_body.substr(p_gt + 1, p_close - (p_gt + 1));
                // Strip the single leading and trailing newline emitted by Dory's XML template
                if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
                else if (pval.size() >= 2 && pval[0] == '\r' && pval[1] == '\n') pval.erase(0, 2);
                if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                if (!pval.empty() && pval.back() == '\r') pval.pop_back();
                pp = p_close + 12;

                if (!first_arg) args_json += ", ";
                first_arg = false;
                auto it = ptypes.find(pname);
                const std::string hint = (it != ptypes.end()) ? it->second : std::string();
                args_json += "\"" + MiniJson::esc(pname) + "\": " + coerce_param_json(pval, hint);
            }
            args_json += "}";
            ToolCall tc;
            tc.id = "call_" + std::to_string(id_seed) + "_" + std::to_string(++idx);
            tc.name = fn_name;
            tc.arguments = std::move(args_json);
            out_calls.push_back(std::move(tc));
        }
        clean_content = trim_ws(clean_content);
    }

private:
    std::vector<std::string> tokens_;
    std::vector<std::string> decoded_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int> merges_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    std::array<std::string, 256> byte_to_utf8_{};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    void init_byte_tables() {
        std::array<bool, 256> bs{};
        for (int b = '!'; b <= '~'; ++b) bs[(size_t)b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) bs[(size_t)b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) bs[(size_t)b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = bs[(size_t)b] ? (uint32_t)b : (uint32_t)(256 + n++);
            cp_to_byte_[cp] = (uint8_t)b;
            std::string s;
            append_utf8(s, cp);
            byte_to_utf8_[(size_t)b] = std::move(s);
        }
    }

    std::string decode_gpt2_piece(const std::string& piece) const {
        std::string out;
        out.reserve(piece.size());
        size_t i = 0;
        while (i < piece.size()) {
            uint32_t cp = 0;
            unsigned char c = (unsigned char)piece[i];
            size_t len = 1;
            if (c < 0x80) { cp = c; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < piece.size()) {
                cp = ((c & 0x1Fu) << 6) | ((unsigned char)piece[i + 1] & 0x3Fu); len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < piece.size()) {
                cp = ((c & 0x0Fu) << 12) | (((unsigned char)piece[i + 1] & 0x3Fu) << 6) |
                     ((unsigned char)piece[i + 2] & 0x3Fu); len = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < piece.size()) {
                cp = ((c & 0x07u) << 18) | (((unsigned char)piece[i + 1] & 0x3Fu) << 12) |
                     (((unsigned char)piece[i + 2] & 0x3Fu) << 6) | ((unsigned char)piece[i + 3] & 0x3Fu); len = 4;
            } else {
                out.push_back((char)c); ++i; continue;
            }
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) out.push_back((char)it->second);
            else out.append(piece, i, len);
            i += len;
        }
        return out;
    }

    // Minimal UTF-8 decoder with Unicode category classification for Dory 2.0's pixtral pre-tokenizer:
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|
    // \p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    enum CharCat : uint8_t { CC_WS = 0, CC_NL, CC_NUM, CC_LOWER, CC_UPPER, CC_OTHER_L, CC_MARK, CC_PUNCT };

    static uint32_t next_cp(std::string_view s, size_t& pos) {
        const unsigned char c = (unsigned char)s[pos];
        if (c < 0x80) { ++pos; return c; }
        if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
            uint32_t cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[pos + 1] & 0x3Fu);
            pos += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
            uint32_t cp = ((c & 0x0Fu) << 12) | (((unsigned char)s[pos + 1] & 0x3Fu) << 6) |
                          ((unsigned char)s[pos + 2] & 0x3Fu);
            pos += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
            uint32_t cp = ((c & 0x07u) << 18) | (((unsigned char)s[pos + 1] & 0x3Fu) << 12) |
                          (((unsigned char)s[pos + 2] & 0x3Fu) << 6) | ((unsigned char)s[pos + 3] & 0x3Fu);
            pos += 4; return cp;
        }
        ++pos; return c;
    }

    static bool is_ws_cp(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == '\r' || cp == '\n' ||
               cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 ||
               (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
               cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }

    static CharCat classify_cp(uint32_t cp) {
        if (cp == '\r' || cp == '\n') return CC_NL;
        if (is_ws_cp(cp)) return CC_WS;
        if (cp < 128) {
            if (cp >= '0' && cp <= '9') return CC_NUM;
            if (cp >= 'a' && cp <= 'z') return CC_LOWER;
            if (cp >= 'A' && cp <= 'Z') return CC_UPPER;
            return CC_PUNCT;
        }
        // Combining marks (common BMP ranges)
        if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
            (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
            (cp >= 0xFE20 && cp <= 0xFE2F)) return CC_MARK;
        // Latin-1 / Latin Extended letters
        if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return CC_UPPER;
        if ((cp >= 0x00DF && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF)) return CC_LOWER;
        if (cp >= 0x0100 && cp <= 0x024F) return ((cp & 1u) == 0u) ? CC_UPPER : CC_LOWER;
        // Greek
        if (cp >= 0x0391 && cp <= 0x03A9) return CC_UPPER;
        if (cp >= 0x03B1 && cp <= 0x03C9) return CC_LOWER;
        // Cyrillic
        if (cp >= 0x0400 && cp <= 0x042F) return CC_UPPER;
        if (cp >= 0x0430 && cp <= 0x045F) return CC_LOWER;
        // Common scripts (Lo) & CJK / Hangul / Hiragana / Katakana / Arabic / Hebrew / Indic
        if ((cp >= 0x0590 && cp <= 0x05FF) || (cp >= 0x0600 && cp <= 0x06FF) ||
            (cp >= 0x0900 && cp <= 0x0DFF) || (cp >= 0x0E00 && cp <= 0x0E7F) ||
            (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) ||
            (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF)) return CC_OTHER_L;
        // General punctuation / symbols / emoji
        if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x2190 && cp <= 0x2BFF) || cp >= 0x1F000) return CC_PUNCT;
        // Unicode digits (Arabic-Indic, etc.)
        if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9)) return CC_NUM;
        return CC_PUNCT;
    }

    static bool is_letter(CharCat c) { return c == CC_LOWER || c == CC_UPPER || c == CC_OTHER_L; }
    static bool is_word_head(CharCat c) { return c == CC_UPPER || c == CC_OTHER_L || c == CC_MARK; }
    static bool is_word_tail(CharCat c) { return c == CC_LOWER || c == CC_OTHER_L || c == CC_MARK; }
    static bool is_not_lnr(CharCat c) { return c != CC_NL && !is_letter(c) && c != CC_NUM; }
    static bool is_not_sln(CharCat c) { return c != CC_WS && c != CC_NL && !is_letter(c) && c != CC_NUM; }

    void encode_plain(std::string_view sv, std::vector<int32_t>& out) const {
        struct Cp { size_t off; CharCat cat; };
        std::vector<Cp> cps;
        cps.reserve(sv.size());
        size_t p = 0;
        while (p < sv.size()) {
            const size_t st = p;
            const uint32_t cp = next_cp(sv, p);
            cps.push_back({st, classify_cp(cp)});
        }
        const size_t N = cps.size();
        auto cp_end = [&](size_t idx) -> size_t { return idx < N ? cps[idx].off : sv.size(); };

        size_t i = 0;
        while (i < N) {
            size_t j = i;
            bool matched = false;

            // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
            // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
            {
                size_t k = i;
                if (k < N && is_not_lnr(cps[k].cat)) ++k;
                size_t h_end = k;
                while (h_end < N && is_word_head(cps[h_end].cat)) ++h_end;
                size_t t1_end = h_end;
                while (t1_end < N && is_word_tail(cps[t1_end].cat)) ++t1_end;
                // Greedy Alt 1 tries longest head* then tail+
                size_t alt1 = 0;
                if (t1_end > h_end) {
                    alt1 = t1_end;
                } else {
                    // Backtrack head in case all chars are Lm/Lo/M (both head and tail)
                    size_t b = h_end;
                    while (b > k && is_word_tail(cps[b - 1].cat)) --b;
                    if (h_end > b) alt1 = h_end;
                }
                if (alt1 > i) { j = alt1; matched = true; }
                else if (h_end > k) { j = t1_end; matched = true; }
            }
            // Alt 3: \p{N} (single digit!)
            if (!matched && cps[i].cat == CC_NUM) {
                j = i + 1;
                matched = true;
            }
            // Alt 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
            if (!matched) {
                size_t k = i;
                if (k < N && sv[cps[k].off] == ' ') ++k;
                size_t pe = k;
                while (pe < N && is_not_sln(cps[pe].cat)) ++pe;
                if (pe > k) {
                    while (pe < N && (cps[pe].cat == CC_NL || sv[cps[pe].off] == '/')) ++pe;
                    j = pe;
                    matched = true;
                }
            }
            // Alt 5: \s*[\r\n]+
            if (!matched) {
                size_t k = i;
                while (k < N && (cps[k].cat == CC_WS || cps[k].cat == CC_NL)) ++k;
                size_t last_nl = i;
                bool has_nl = false;
                for (size_t q = i; q < k; ++q) {
                    if (cps[q].cat == CC_NL) { last_nl = q + 1; has_nl = true; }
                }
                if (has_nl) { j = last_nl; matched = true; }
            }
            // Alt 6: \s+(?!\S)  |  Alt 7: \s+
            if (!matched && (cps[i].cat == CC_WS || cps[i].cat == CC_NL)) {
                size_t k = i;
                while (k < N && cps[k].cat == CC_WS) ++k;
                if (k < N && k > i + 1) j = k - 1;
                else j = k;
                matched = true;
            }
            if (!matched) j = i + 1;
            bpe_encode_chunk(sv.substr(cps[i].off, cp_end(j) - cps[i].off), out);
            i = j;
        }
    }

    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        std::string mapped;
        mapped.reserve(chunk.size() * 2);
        for (unsigned char b : chunk) mapped += byte_to_utf8_[(size_t)b];
        if (auto it = piece_to_id_.find(mapped); it != piece_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
        for (unsigned char b : chunk) syms.push_back(byte_to_utf8_[(size_t)b]);
        while (syms.size() > 1) {
            int best_rank = std::numeric_limits<int>::max();
            size_t best_idx = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key;
                key.reserve(syms[i].size() + 1 + syms[i + 1].size());
                key += syms[i];
                key.push_back('\x01');
                key += syms[i + 1];
                auto it = merges_.find(key);
                if (it != merges_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == syms.size()) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }
        for (const auto& s : syms) {
            auto it = piece_to_id_.find(s);
            if (it != piece_to_id_.end()) out.push_back(it->second);
            else out.push_back(unk_id);
        }
    }
};

// Streaming router splitting <think>...</think> into reasoning_content vs content (buffering <tool_call> tags cleanly)
struct DoryStreamRouter {
    bool in_think = false;
    bool in_tool_call = false;
    bool buffer_tool_calls = true;
    bool strip_lead_nl_after_think = false;
    std::string pending;
    std::string raw_content; // full visible content (including <tool_call> blocks) for end-of-stream parsing

    explicit DoryStreamRouter(bool start_in_think = true, bool allow_tool_calls = true)
        : in_think(start_in_think), buffer_tool_calls(allow_tool_calls) {}

    static size_t safe_prefix(const std::string& s, const char* tag) {
        const size_t tlen = std::strlen(tag);
        if (s.size() < 1) return 0;
        const size_t max_check = std::min(s.size(), tlen - 1);
        for (size_t k = max_check; k > 0; --k) {
            if (std::memcmp(s.data() + s.size() - k, tag, k) == 0) {
                return s.size() - k;
            }
        }
        return s.size();
    }

    template <typename EmitRc, typename EmitCt>
    void feed(const std::string& piece, EmitRc&& emit_rc, EmitCt&& emit_ct) {
        pending += piece;
        for (;;) {
            if (pending.empty()) break;
            if (in_think) {
                const size_t p = pending.find("</think>");
                if (p != std::string::npos) {
                    if (p > 0) emit_rc(pending.substr(0, p));
                    pending.erase(0, p + 8);
                    in_think = false;
                    strip_lead_nl_after_think = true;
                    continue;
                }
                const size_t safe = safe_prefix(pending, "</think>");
                if (safe > 0) {
                    emit_rc(pending.substr(0, safe));
                    pending.erase(0, safe);
                }
                break;
            }
            if (strip_lead_nl_after_think) {
                while (!pending.empty() && (pending[0] == '\n' || pending[0] == '\r')) {
                    pending.erase(0, 1);
                }
                if (!pending.empty()) strip_lead_nl_after_think = false;
                else break;
            }
            if (in_tool_call) {
                const size_t p = pending.find("</tool_call>");
                if (p != std::string::npos) {
                    raw_content.append(pending, 0, p + 12);
                    pending.erase(0, p + 12);
                    in_tool_call = false;
                    continue;
                }
                break; // keep buffering until closing tag
            }
            const size_t t_open = pending.find("<think>");
            const size_t tc_open = buffer_tool_calls ? pending.find("<tool_call>") : std::string::npos;
            if (t_open != std::string::npos && (tc_open == std::string::npos || t_open < tc_open)) {
                if (t_open > 0) {
                    std::string c = pending.substr(0, t_open);
                    raw_content += c;
                    emit_ct(c);
                }
                pending.erase(0, t_open + 7);
                in_think = true;
                continue;
            }
            if (tc_open != std::string::npos) {
                if (tc_open > 0) {
                    std::string c = pending.substr(0, tc_open);
                    raw_content += c;
                    emit_ct(c);
                }
                pending.erase(0, tc_open);
                in_tool_call = true;
                continue;
            }
            const size_t s1 = safe_prefix(pending, "<think>");
            const size_t s2 = buffer_tool_calls ? safe_prefix(pending, "<tool_call>") : pending.size();
            const size_t safe = std::min(s1, s2);
            if (safe > 0) {
                std::string c = pending.substr(0, safe);
                raw_content += c;
                emit_ct(c);
                pending.erase(0, safe);
            }
            break;
        }
    }

    template <typename EmitRc, typename EmitCt>
    void flush(EmitRc&& emit_rc, EmitCt&& emit_ct) {
        if (pending.empty()) return;
        if (in_think) emit_rc(pending);
        else if (in_tool_call) raw_content += pending;
        else { raw_content += pending; emit_ct(pending); }
        pending.clear();
    }
};

}  // namespace dory
