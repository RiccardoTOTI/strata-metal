// engine/metal/src/nemochonk/nc_tekken.h - Self-contained Tekken (tekken-num3 / GPT-2 byte-BPE) tokenizer.
// Reads tokenizer.ggml.{tokens, merges, token_type, bos/eos_token_id} directly from gguf::File::map.
#pragma once

#include "nc_config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nc {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON string
};

struct ChatMsg {
    std::string role;              // "system"/"developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content; // optional assistant thinking
    std::string tool_call_id;      // for role == "tool"
    std::vector<ToolCall> tool_calls; // for role == "assistant"
};

class Tekken {
public:
    int32_t bos_id = 1;
    int32_t eos_id = 2;
    int32_t inst_start = 3;
    int32_t inst_end = 4;
    int32_t avail_tools_start = 5;
    int32_t avail_tools_end = 6;
    int32_t tool_res_start = 7;
    int32_t tool_res_end = 8;
    int32_t tool_calls_id = 9;
    int32_t sys_start = 17;
    int32_t sys_end = 18;
    int32_t args_id = 32;
    int32_t think_start = 34;
    int32_t think_end = 35;
    int32_t model_settings_start = 36;
    int32_t model_settings_end = 37;

    bool load(const gguf::File& f, std::string& err) {
        init_byte_tables();
        if (auto it = f.meta_num.find("tokenizer.ggml.bos_token_id"); it != f.meta_num.end())
            bos_id = (int32_t)it->second;
        if (auto it = f.meta_num.find("tokenizer.ggml.eos_token_id"); it != f.meta_num.end())
            eos_id = (int32_t)it->second;

        detail::GgufReader r{(const uint8_t*)f.map, (const uint8_t*)f.map + f.file_bytes};
        if (r.get<uint32_t>() != 0x46554747u || r.get<uint32_t>() != 3) {
            err = "tekken: invalid GGUF header";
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
                if (et != 8) { err = "tekken: tokens not string array"; return false; }
                tokens_.reserve((size_t)n);
                for (uint64_t k = 0; k < n && r.ok; ++k) tokens_.push_back(r.str());
            } else if (vt == 9 && key == "tokenizer.ggml.merges") {
                const uint32_t et = r.get<uint32_t>();
                const uint64_t n = r.get<uint64_t>();
                if (et != 8) { err = "tekken: merges not string array"; return false; }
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
            err = "tekken: failed reading tokenizer metadata";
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
                if (tokens_[i].size() >= 3 && tokens_[i][0] == '[') {
                    specials_.push_back({tokens_[i], (int32_t)i});
                } else if (tokens_[i] == "<s>" || tokens_[i] == "</s>") {
                    specials_.push_back({tokens_[i], (int32_t)i});
                }
            }
            if (tokens_[i] == "[INST]") inst_start = (int32_t)i;
            else if (tokens_[i] == "[/INST]") inst_end = (int32_t)i;
            else if (tokens_[i] == "[AVAILABLE_TOOLS]") avail_tools_start = (int32_t)i;
            else if (tokens_[i] == "[/AVAILABLE_TOOLS]") avail_tools_end = (int32_t)i;
            else if (tokens_[i] == "[TOOL_RESULTS]") tool_res_start = (int32_t)i;
            else if (tokens_[i] == "[/TOOL_RESULTS]") tool_res_end = (int32_t)i;
            else if (tokens_[i] == "[TOOL_CALLS]") tool_calls_id = (int32_t)i;
            else if (tokens_[i] == "[SYSTEM_PROMPT]") sys_start = (int32_t)i;
            else if (tokens_[i] == "[/SYSTEM_PROMPT]") sys_end = (int32_t)i;
            else if (tokens_[i] == "[ARGS]") args_id = (int32_t)i;
            else if (tokens_[i] == "[THINK]") think_start = (int32_t)i;
            else if (tokens_[i] == "[/THINK]") think_end = (int32_t)i;
            else if (tokens_[i] == "[MODEL_SETTINGS]") model_settings_start = (int32_t)i;
            else if (tokens_[i] == "[/MODEL_SETTINGS]") model_settings_end = (int32_t)i;
        }
        // Longest special token first for greedy match
        std::sort(specials_.begin(), specials_.end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });
        ranks_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            const auto& m = merges[i];
            const size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            auto ita = piece_to_id_.find(m.substr(0, sp));
            auto itb = piece_to_id_.find(m.substr(sp + 1));
            if (ita == piece_to_id_.end() || itb == piece_to_id_.end()) continue;
            const uint64_t key = (uint64_t(uint32_t(ita->second)) << 32) | uint32_t(itb->second);
            ranks_.emplace(key, (uint32_t)i);
        }
        return true;
    }

    size_t vocab_size() const { return tokens_.size(); }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= decoded_.size()) return {};
        return decoded_[(size_t)id];
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    // Format Mistral Tekken v15 chat messages into token IDs (matching GGUF tokenizer.chat_template).
    std::vector<int32_t> format_chat(const std::vector<ChatMsg>& msgs, bool add_bos = true,
                                     const std::string& tools_json = "",
                                     const std::string& reasoning_effort = "high") const {
        std::vector<int32_t> out;
        if (add_bos) out.push_back(bos_id);

        std::string eff = reasoning_effort;
        if (eff != "low" && eff != "high" && eff != "max") eff = "high";

        auto norm_role = [](const std::string& r) -> std::string {
            return (r == "developer") ? "system" : r;
        };

        bool first_user = true;
        bool has_text = false;
        std::vector<ToolCall> pending_calls;
        std::vector<const ChatMsg*> pending_results;

        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            const std::string role = norm_role(m.role);
            const bool first = (i == 0) || (norm_role(msgs[i - 1].role) != role);
            const bool last = (i + 1 == msgs.size()) || (norm_role(msgs[i + 1].role) != role);

            if (first || role == "system") has_text = false;

            if (role == "system") {
                out.push_back(sys_start);
                if (!m.content.empty()) {
                    encode_text(m.content, out);
                    has_text = true;
                }
                out.push_back(sys_end);
            } else if (role == "user") {
                if (first_user) {
                    first_user = false;
                    if (!tools_json.empty()) {
                        out.push_back(avail_tools_start);
                        encode_text(tools_json, out);
                        out.push_back(avail_tools_end);
                    }
                    out.push_back(model_settings_start);
                    encode_text("{\"reasoning_effort\": \"" + eff + "\"}", out);
                    out.push_back(model_settings_end);
                }
                if (first) out.push_back(inst_start);
                if (!m.content.empty()) {
                    if (has_text) encode_text("\n\n" + m.content, out);
                    else encode_text(m.content, out);
                    has_text = true;
                }
                if (last) out.push_back(inst_end);
            } else if (role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    out.push_back(think_start);
                    encode_text(m.reasoning_content, out);
                    out.push_back(think_end);
                    has_text = false;
                }
                if (!m.content.empty()) {
                    if (has_text) encode_text("\n\n" + m.content, out);
                    else encode_text(m.content, out);
                    has_text = true;
                }
                if (first) pending_calls.clear();
                for (const auto& tc : m.tool_calls) pending_calls.push_back(tc);
                if (last) {
                    for (const auto& tc : pending_calls) {
                        out.push_back(tool_calls_id);
                        encode_text(tc.name, out);
                        out.push_back(args_id);
                        encode_text(tc.arguments.empty() ? "{}" : tc.arguments, out);
                    }
                    out.push_back(eos_id);
                }
            } else if (role == "tool") {
                pending_results.push_back(&m);
                if (last) {
                    std::vector<bool> emitted(pending_results.size(), false);
                    for (const auto& tc : pending_calls) {
                        if (tc.id.empty()) continue;
                        for (size_t ri = 0; ri < pending_results.size(); ++ri) {
                            if (!emitted[ri] && pending_results[ri]->tool_call_id == tc.id) {
                                emitted[ri] = true;
                                out.push_back(tool_res_start);
                                if (!pending_results[ri]->content.empty())
                                    encode_text(pending_results[ri]->content, out);
                                out.push_back(tool_res_end);
                            }
                        }
                    }
                    for (size_t ri = 0; ri < pending_results.size(); ++ri) {
                        if (!emitted[ri]) {
                            out.push_back(tool_res_start);
                            if (!pending_results[ri]->content.empty())
                                encode_text(pending_results[ri]->content, out);
                            out.push_back(tool_res_end);
                        }
                    }
                    pending_results.clear();
                    pending_calls.clear();
                }
            }
        }
        return out;
    }

    std::vector<int32_t> encode(std::string_view text, bool add_bos = true) const {
        std::vector<int32_t> out;
        if (add_bos) out.push_back(bos_id);
        encode_text(text, out);
        return out;
    }

    void encode_text(std::string_view text, std::vector<int32_t>& out) const {
        size_t pos = 0;
        while (pos < text.size()) {
            // Check special tokens only on '[' or '<'
            if (text[pos] == '[' || text[pos] == '<') {
                bool matched = false;
                for (const auto& sp : specials_) {
                    if (text.substr(pos, sp.first.size()) == sp.first) {
                        out.push_back(sp.second);
                        pos += sp.first.size();
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            // Find next potential special token boundary
            size_t end = text.size();
            for (size_t p = pos + 1; p < text.size(); ++p) {
                if (text[p] == '[' || text[p] == '<') {
                    for (const auto& sp : specials_) {
                        if (text.substr(p, sp.first.size()) == sp.first) { end = p; goto found_end; }
                    }
                }
            }
        found_end:
            encode_plain(text.substr(pos, end - pos), out);
            pos = end;
        }
    }

private:
    std::vector<std::string> tokens_;
    std::vector<std::string> decoded_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, uint32_t> ranks_;
    std::vector<std::pair<std::string, int32_t>> specials_;
    std::array<std::string, 256> b2u_;
    std::unordered_map<uint32_t, uint8_t> u2b_;

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? uint32_t(b) : (256u + n++);
            b2u_[b] = encode_utf8(cp);
            u2b_[cp] = uint8_t(b);
        }
    }

    static std::string encode_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static uint32_t decode_utf8(std::string_view s, size_t& i) {
        const uint8_t c0 = (uint8_t)s[i++];
        if (c0 < 0x80) return c0;
        if ((c0 & 0xE0) == 0xC0 && i < s.size()) {
            const uint8_t c1 = (uint8_t)s[i++];
            return ((uint32_t)(c0 & 0x1F) << 6) | (c1 & 0x3F);
        }
        if ((c0 & 0xF0) == 0xE0 && i + 1 < s.size()) {
            const uint8_t c1 = (uint8_t)s[i++], c2 = (uint8_t)s[i++];
            return ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)(c1 & 0x3F) << 6) | (c2 & 0x3F);
        }
        if ((c0 & 0xF8) == 0xF0 && i + 2 < s.size()) {
            const uint8_t c1 = (uint8_t)s[i++], c2 = (uint8_t)s[i++], c3 = (uint8_t)s[i++];
            return ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)(c1 & 0x3F) << 12) |
                   ((uint32_t)(c2 & 0x3F) << 6) | (c3 & 0x3F);
        }
        return c0;
    }

    std::string decode_gpt2_piece(const std::string& p) const {
        std::string out;
        out.reserve(p.size());
        size_t i = 0;
        while (i < p.size()) {
            const uint32_t cp = decode_utf8(p, i);
            auto it = u2b_.find(cp);
            if (it != u2b_.end()) out.push_back((char)it->second);
            else out += encode_utf8(cp);
        }
        return out;
    }

    // tekken-num3 pre-tokenization (ASCII + UTF-8 letters/numbers/punctuation/whitespace)
    static bool is_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
    static bool is_nl(uint8_t c) { return c == '\n' || c == '\r'; }
    static bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
    static bool is_upper(uint8_t c) { return c >= 'A' && c <= 'Z'; }
    static bool is_lower(uint8_t c) { return c >= 'a' && c <= 'z'; }
    static bool is_letter(uint8_t c) { return is_upper(c) || is_lower(c) || c >= 0x80; }
    static bool is_punct(uint8_t c) { return c < 0x80 && !is_ws(c) && !is_digit(c) && !is_letter(c); }

    void encode_plain(std::string_view s, std::vector<int32_t>& out) const {
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            size_t j = i;
            const uint8_t c0 = (uint8_t)s[i];
            if (is_digit(c0)) {
                // tekken-num3: right-aligned groups of 3 digits
                size_t d_end = i;
                while (d_end < n && is_digit((uint8_t)s[d_end])) ++d_end;
                size_t rem = d_end - i;
                size_t first = rem % 3;
                if (first == 0) first = 3;
                j = i + first;
                bpe_piece(s.substr(i, j - i), out);
                i = j;
                continue;
            }
            if (is_letter(c0) || (!is_nl(c0) && !is_digit(c0) && i + 1 < n && is_letter((uint8_t)s[i + 1]))) {
                // Optional leading non-letter/non-digit/non-newline + letters (tekken_words)
                size_t k = i;
                if (!is_letter((uint8_t)s[k])) ++k;
                if (k < n && is_letter((uint8_t)s[k])) {
                    while (k < n && is_upper((uint8_t)s[k])) ++k;
                    if (k < n && (is_lower((uint8_t)s[k]) || (uint8_t)s[k] >= 0x80)) {
                        while (k < n && (is_lower((uint8_t)s[k]) || (uint8_t)s[k] >= 0x80)) ++k;
                    }
                    bpe_piece(s.substr(i, k - i), out);
                    i = k;
                    continue;
                }
            }
            if (is_punct(c0) || (c0 == ' ' && i + 1 < n && is_punct((uint8_t)s[i + 1]))) {
                size_t k = i;
                if (s[k] == ' ') ++k;
                while (k < n && is_punct((uint8_t)s[k])) ++k;
                while (k < n && (s[k] == '\r' || s[k] == '\n' || s[k] == '/')) ++k;
                bpe_piece(s.substr(i, k - i), out);
                i = k;
                continue;
            }
            if (is_ws(c0)) {
                size_t k = i;
                while (k < n && is_ws((uint8_t)s[k]) && !is_nl((uint8_t)s[k])) ++k;
                if (k < n && is_nl((uint8_t)s[k])) {
                    while (k < n && is_nl((uint8_t)s[k])) ++k;
                } else if (k < n && k - i > 1) {
                    // \s+(?!\S) -> leave last space to attach to next word/punct
                    --k;
                }
                bpe_piece(s.substr(i, k - i), out);
                i = k;
                continue;
            }
            // Fallback single byte
            bpe_piece(s.substr(i, 1), out);
            ++i;
        }
    }

    void bpe_piece(std::string_view raw, std::vector<int32_t>& out) const {
        if (raw.empty()) return;
        std::string g;
        g.reserve(raw.size() * 2);
        for (unsigned char c : raw) g += b2u_[c];

        // Tekken ignore_merges = true: exact vocab hit skips BPE
        if (auto it = piece_to_id_.find(g); it != piece_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
        std::vector<int32_t> syms;
        syms.reserve(raw.size());
        for (unsigned char c : raw) {
            auto it = piece_to_id_.find(b2u_[c]);
            syms.push_back(it != piece_to_id_.end() ? it->second : 0);
        }
        while (syms.size() >= 2) {
            uint32_t best_r = std::numeric_limits<uint32_t>::max();
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                const uint64_t key = (uint64_t(uint32_t(syms[i])) << 32) | uint32_t(syms[i + 1]);
                auto it = ranks_.find(key);
                if (it != ranks_.end() && it->second < best_r) {
                    best_r = it->second;
                    best_i = i;
                }
            }
            if (best_r == std::numeric_limits<uint32_t>::max()) break;
            const std::string merged = tokens_[(size_t)syms[best_i]] + tokens_[(size_t)syms[best_i + 1]];
            auto it = piece_to_id_.find(merged);
            if (it == piece_to_id_.end()) break;
            syms[best_i] = it->second;
            syms.erase(syms.begin() + (long)best_i + 1);
        }
        for (int32_t id : syms) out.push_back(id);
    }
};

}  // namespace nc
