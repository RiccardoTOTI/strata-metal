// engine/metal/src/nemochonk/nc_http.h - OpenAI-compatible HTTP/SSE server for strata-nemochonk.
// Supports /health, /metrics, /v1/models, and /v1/chat/completions (streaming SSE & non-streaming JSON,
// string & array content parts, developer/system/user/assistant/tool roles, Mistral v15 tools & tool_calls,
// max_completion_tokens, reasoning_effort, up to 32 MiB bodies).
#pragma once

#include "nc_engine.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace nc {

struct ServeDefaults {
    float temp = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
};

namespace http_detail {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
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
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj };
    Type type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const char* key) const {
        if (type != Obj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string dump() const {
        switch (type) {
            case Null: return "null";
            case Bool: return b ? "true" : "false";
            case Num: {
                if (n == (double)(int64_t)n && n >= -9e15 && n <= 9e15) {
                    return std::to_string((int64_t)n);
                }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", n);
                return buf;
            }
            case Str: return "\"" + json_escape(s) + "\"";
            case Arr: {
                std::string out = "[";
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i) out += ",";
                    out += arr[i].dump();
                }
                out += "]";
                return out;
            }
            case Obj: {
                std::string out = "{";
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i) out += ",";
                    out += "\"" + json_escape(obj[i].first) + "\":" + obj[i].second.dump();
                }
                out += "}";
                return out;
            }
        }
        return "null";
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_val(out, 0)) return false;
        return true;
    }

private:
    static constexpr int kMaxDepth = 64;
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && std::isspace((unsigned char)s_[i_])) ++i_;
    }

    bool parse_hex4(uint32_t& cp) {
        if (i_ + 4 > s_.size()) return false;
        cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        out.clear();
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                const char e = s_[i_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 2 <= s_.size() &&
                            s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            const size_t saved = i_;
                            i_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                i_ = saved;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_num(double& out) {
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        out = std::strtod(start, &end);
        if (end == start) return false;
        i_ = (size_t)(end - s_.c_str());
        return true;
    }

    bool parse_val(JsonVal& out, int depth) {
        if (depth > kMaxDepth) return false;
        skip_ws();
        if (i_ >= s_.size()) return false;
        const char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::Str;
            return parse_str(out.s);
        }
        if (c == '{') {
            out.type = JsonVal::Obj;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            while (i_ < s_.size()) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') return false;
                ++i_;
                JsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (i_ >= s_.size()) return false;
                if (s_[i_] == ',') { ++i_; continue; }
                if (s_[i_] == '}') { ++i_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::Arr;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            while (i_ < s_.size()) {
                JsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (i_ >= s_.size()) return false;
                if (s_[i_] == ',') { ++i_; continue; }
                if (s_[i_] == ']') { ++i_; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && s_.compare(i_, 4, "true") == 0) {
            out.type = JsonVal::Bool; out.b = true; i_ += 4; return true;
        }
        if (c == 'f' && s_.compare(i_, 5, "false") == 0) {
            out.type = JsonVal::Bool; out.b = false; i_ += 5; return true;
        }
        if (c == 'n' && s_.compare(i_, 4, "null") == 0) {
            out.type = JsonVal::Null; i_ += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.type = JsonVal::Num;
            return parse_num(out.n);
        }
        return false;
    }
};

struct ChatRequest {
    std::vector<ChatMsg> messages;
    std::string tools_json;       // Mistral v15 normalized JSON array string (empty if no tools)
    std::string reasoning_effort = "high";
    int max_tokens = 4096;
    float temp = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    uint64_t seed = 0;
    bool has_seed = false;
    bool stream = false;
};

inline bool parse_chat_request(const std::string& body, ChatRequest& req, std::string& err) {
    JsonVal root;
    JsonParser p(body);
    if (!p.parse(root) || root.type != JsonVal::Obj) {
        err = "invalid JSON body";
        return false;
    }

    if (const auto* v = root.get("max_completion_tokens"); v && v->type == JsonVal::Num) {
        req.max_tokens = std::max(1, (int)v->n);
    } else if (const auto* v2 = root.get("max_tokens"); v2 && v2->type == JsonVal::Num) {
        req.max_tokens = std::max(1, (int)v2->n);
    }
    if (const auto* v = root.get("temperature"); v && v->type == JsonVal::Num) req.temp = (float)v->n;
    if (const auto* v = root.get("top_p"); v && v->type == JsonVal::Num) req.top_p = (float)v->n;
    if (const auto* v = root.get("min_p"); v && v->type == JsonVal::Num) req.min_p = (float)v->n;
    if (const auto* v = root.get("seed"); v && v->type == JsonVal::Num && v->n >= 0) {
        req.seed = (uint64_t)v->n;
        req.has_seed = true;
    }
    if (const auto* v = root.get("stream"); v && v->type == JsonVal::Bool) req.stream = v->b;

    if (const auto* v = root.get("reasoning_effort"); v && v->type == JsonVal::Str) {
        req.reasoning_effort = v->s;
    } else if (const auto* ro = root.get("reasoning"); ro && ro->type == JsonVal::Obj) {
        if (const auto* ef = ro->get("effort"); ef && ef->type == JsonVal::Str) {
            req.reasoning_effort = ef->s;
        }
    }

    // Normalize OpenAI tools array into Mistral v15 [AVAILABLE_TOOLS] JSON format
    if (const auto* tools = root.get("tools"); tools && tools->type == JsonVal::Arr && !tools->arr.empty()) {
        std::string tjson = "[";
        size_t added = 0;
        for (const auto& t : tools->arr) {
            if (t.type != JsonVal::Obj) continue;
            const JsonVal* fn = t.get("function");
            if (!fn || fn->type != JsonVal::Obj) continue;
            const auto* name_v = fn->get("name");
            if (!name_v || name_v->type != JsonVal::Str || name_v->s.empty()) continue;
            const auto* desc_v = fn->get("description");
            const auto* param_v = fn->get("parameters");
            if (added++) tjson += ", ";
            tjson += "{\"type\": \"function\", \"function\": {\"name\": \"" + json_escape(name_v->s) +
                     "\", \"description\": \"" + json_escape((desc_v && desc_v->type == JsonVal::Str) ? desc_v->s : "") +
                     "\", \"parameters\": " + ((param_v && param_v->type == JsonVal::Obj) ? param_v->dump() : "{}") + "}}";
        }
        tjson += "]";
        if (added > 0) req.tools_json = std::move(tjson);
    }

    if (const auto* msgs = root.get("messages"); msgs && msgs->type == JsonVal::Arr) {
        req.messages.reserve(msgs->arr.size());
        for (const auto& mv : msgs->arr) {
            if (mv.type != JsonVal::Obj) continue;
            const auto* role_v = mv.get("role");
            if (!role_v || role_v->type != JsonVal::Str || role_v->s.empty()) continue;
            ChatMsg m;
            m.role = role_v->s;

            if (const auto* rc = mv.get("reasoning_content"); rc && rc->type == JsonVal::Str) {
                m.reasoning_content = rc->s;
            } else if (const auto* r = mv.get("reasoning"); r && r->type == JsonVal::Str) {
                m.reasoning_content = r->s;
            }
            if (const auto* tid = mv.get("tool_call_id"); tid && tid->type == JsonVal::Str) {
                m.tool_call_id = tid->s;
            }

            if (const auto* cv = mv.get("content")) {
                if (cv->type == JsonVal::Str) {
                    m.content = cv->s;
                } else if (cv->type == JsonVal::Arr) {
                    for (const auto& part : cv->arr) {
                        if (part.type != JsonVal::Obj) continue;
                        const auto* pt = part.get("type");
                        const std::string ptype = (pt && pt->type == JsonVal::Str) ? pt->s : "text";
                        if (ptype == "text") {
                            if (const auto* tv = part.get("text"); tv && tv->type == JsonVal::Str && !tv->s.empty()) {
                                m.content += tv->s;
                            }
                        } else if (ptype == "thinking") {
                            if (const auto* th = part.get("thinking"); th && th->type == JsonVal::Str && !th->s.empty()) {
                                m.reasoning_content += th->s;
                            }
                        }
                    }
                }
            }

            if (const auto* tcs = mv.get("tool_calls"); tcs && tcs->type == JsonVal::Arr) {
                for (const auto& tcv : tcs->arr) {
                    if (tcv.type != JsonVal::Obj) continue;
                    const auto* fn = tcv.get("function");
                    if (!fn || fn->type != JsonVal::Obj) continue;
                    const auto* name_v = fn->get("name");
                    if (!name_v || name_v->type != JsonVal::Str || name_v->s.empty()) continue;
                    ToolCall tc;
                    if (const auto* id_v = tcv.get("id"); id_v && id_v->type == JsonVal::Str) tc.id = id_v->s;
                    tc.name = name_v->s;
                    if (const auto* args_v = fn->get("arguments")) {
                        if (args_v->type == JsonVal::Str) tc.arguments = args_v->s;
                        else if (args_v->type == JsonVal::Obj) tc.arguments = args_v->dump();
                    }
                    m.tool_calls.push_back(std::move(tc));
                }
            }

            req.messages.push_back(std::move(m));
        }
    }
    return true;
}

inline size_t parse_content_length(const std::string& hdrs) {
    size_t line_start = 0;
    while (line_start < hdrs.size()) {
        size_t line_end = hdrs.find("\r\n", line_start);
        if (line_end == std::string::npos) line_end = hdrs.size();
        const size_t colon = hdrs.find(':', line_start);
        if (colon != std::string::npos && colon < line_end && (colon - line_start) == 14) {
            bool match = true;
            const char* target = "content-length";
            for (size_t k = 0; k < 14; ++k) {
                if (std::tolower((unsigned char)hdrs[line_start + k]) != target[k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return (size_t)std::strtoull(hdrs.c_str() + colon + 1, nullptr, 10);
            }
        }
        line_start = line_end + 2;
    }
    return 0;
}

inline void send_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
        if (n <= 0) return;
        off += (size_t)n;
    }
}

}  // namespace http_detail

inline int serve_http(Engine& eng, const std::string& host, int port, const std::string& model_id,
                      ServeDefaults defaults = {}) {
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) { std::perror("bind"); ::close(srv); return 1; }
    if (::listen(srv, 16) != 0) { std::perror("listen"); ::close(srv); return 1; }

    std::fprintf(stderr, "strata-nemochonk: listening on http://%s:%d (model=%s, max_context=%u)\n",
        host.c_str(), port, model_id.c_str(), eng.opts().max_ctx);

    uint64_t req_seq = 0;
    double tot_prompt_tokens = 0.0, tot_output_tokens = 0.0;
    double tot_prompt_ms = 0.0, tot_decode_ms = 0.0;
    double last_prefill_tok_s = 0.0, last_decode_tok_s = 0.0;
    int last_prompt_tokens = 0;

    for (;;) {
        const int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;

        std::string req_raw;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req_raw.size() < 65536) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req_raw.append(buf, (size_t)n);
            hdr_end = req_raw.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) { ::close(fd); continue; }
        const std::string hdrs = req_raw.substr(0, hdr_end);
        std::string body = req_raw.substr(hdr_end + 4);

        const size_t cl = http_detail::parse_content_length(hdrs);
        const size_t max_body = 32u * 1024u * 1024u;
        while (body.size() < cl && body.size() < max_body) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, (size_t)n);
        }

        const size_t sp1 = hdrs.find(' ');
        const size_t sp2 = sp1 == std::string::npos ? std::string::npos : hdrs.find(' ', sp1 + 1);
        const std::string method = sp1 == std::string::npos ? "" : hdrs.substr(0, sp1);
        const std::string path = (sp1 == std::string::npos || sp2 == std::string::npos) ? "" : hdrs.substr(sp1 + 1, sp2 - sp1 - 1);

        if (method == "GET" && path == "/health") {
            std::string b = "{\"status\":\"ok\",\"model\":\"" + http_detail::json_escape(model_id) +
                            "\",\"max_context\":" + std::to_string(eng.opts().max_ctx) + "}";
            http_detail::send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
            ::close(fd);
            continue;
        }
        if (method == "GET" && path == "/metrics") {
            std::ostringstream ms;
            ms << "{\"engine\":{\"max_context\":" << eng.opts().max_ctx << "}"
               << ",\"live\":{\"tok_s\":" << last_decode_tok_s
               << ",\"prefill_tok_s_mean\":" << last_prefill_tok_s
               << ",\"prompt_tokens\":" << last_prompt_tokens << "}"
               << ",\"totals\":{\"prompt_tokens\":" << (int64_t)tot_prompt_tokens
               << ",\"output_tokens\":" << (int64_t)tot_output_tokens
               << ",\"prompt_ms\":" << tot_prompt_ms
               << ",\"decode_ms\":" << tot_decode_ms << "}}";
            const std::string b = ms.str();
            http_detail::send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
            ::close(fd);
            continue;
        }
        if (method == "GET" && path == "/v1/models") {
            std::string b = "{\"object\":\"list\",\"data\":[{\"id\":\"" + http_detail::json_escape(model_id) +
                            "\",\"object\":\"model\"}]}";
            http_detail::send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
            ::close(fd);
            continue;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            ++req_seq;
            const int64_t created = (int64_t)std::time(nullptr);
            http_detail::ChatRequest creq;
            creq.temp = defaults.temp;
            creq.top_p = defaults.top_p;
            creq.min_p = defaults.min_p;
            std::string perr;
            if (!http_detail::parse_chat_request(body, creq, perr)) {
                std::string b = "{\"error\":\"" + http_detail::json_escape(perr) + "\"}";
                http_detail::send_all(fd, "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
                ::close(fd);
                continue;
            }

            const auto prompt_ids = eng.tok().format_chat(creq.messages, true, creq.tools_json, creq.reasoning_effort);
            GenStats stats;
            std::string err;

            enum OutMode { OUT_TEXT, OUT_THINK, OUT_TC_NAME, OUT_TC_ARGS };
            OutMode mode = OUT_TEXT;
            int reasoning_tokens = 0;
            bool hit_eos = false;
            std::string content_acc, reason_acc;
            std::vector<ToolCall> emitted_calls;

            const std::string id_prefix = "call_nc_" + std::to_string(req_seq) + "_";
            const std::string resp_id = "chatcmpl-nc-" + std::to_string(req_seq);
            const std::string esc_model = http_detail::json_escape(model_id);

            auto send_sse_delta = [&](const std::string& delta_json) {
                std::string chunk = "data: {\"id\":\"" + resp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                    std::to_string(created) + ",\"model\":\"" + esc_model +
                                    "\",\"choices\":[{\"index\":0,\"delta\":" + delta_json + "}]}\n\n";
                http_detail::send_all(fd, chunk);
            };

            if (creq.stream) {
                http_detail::send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                send_sse_delta("{\"role\":\"assistant\"}");
            }

            auto on_tok = [&](int32_t id) -> bool {
                if (id == eng.tok().eos_id) { hit_eos = true; return false; }
                if (id == eng.tok().think_start) { mode = OUT_THINK; ++reasoning_tokens; return true; }
                if (id == eng.tok().think_end)   { mode = OUT_TEXT; ++reasoning_tokens; return true; }
                if (id == eng.tok().tool_calls_id) {
                    ToolCall tc;
                    tc.id = id_prefix + std::to_string(emitted_calls.size());
                    emitted_calls.push_back(std::move(tc));
                    mode = OUT_TC_NAME;
                    return true;
                }
                if (id == eng.tok().args_id) {
                    if (!emitted_calls.empty()) {
                        auto& tc = emitted_calls.back();
                        tc.name = http_detail::trim_ws(tc.name);
                        mode = OUT_TC_ARGS;
                        if (creq.stream) {
                            const size_t idx = emitted_calls.size() - 1;
                            send_sse_delta("{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                                           ",\"id\":\"" + http_detail::json_escape(tc.id) +
                                           "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                           http_detail::json_escape(tc.name) + "\",\"arguments\":\"\"}}]}");
                        }
                    }
                    return true;
                }

                const std::string piece = eng.tok().decode_token(id);
                switch (mode) {
                    case OUT_THINK:
                        ++reasoning_tokens;
                        reason_acc += piece;
                        if (creq.stream) send_sse_delta("{\"reasoning_content\":\"" + http_detail::json_escape(piece) + "\"}");
                        break;
                    case OUT_TEXT:
                        content_acc += piece;
                        if (creq.stream) send_sse_delta("{\"content\":\"" + http_detail::json_escape(piece) + "\"}");
                        break;
                    case OUT_TC_NAME:
                        if (!emitted_calls.empty()) emitted_calls.back().name += piece;
                        break;
                    case OUT_TC_ARGS:
                        if (!emitted_calls.empty()) {
                            emitted_calls.back().arguments += piece;
                            if (creq.stream) {
                                const size_t idx = emitted_calls.size() - 1;
                                send_sse_delta("{\"tool_calls\":[{\"index\":" + std::to_string(idx) +
                                               ",\"function\":{\"arguments\":\"" + http_detail::json_escape(piece) + "\"}}]}");
                            }
                        }
                        break;
                }
                return true;
            };

            const uint64_t req_seed = creq.has_seed
                ? creq.seed
                : ((uint64_t)created ^ (req_seq * 0x9E3779B97F4A7C15ull) ^ (uint64_t)std::clock());
            eng.generate(prompt_ids, creq.max_tokens, creq.temp, creq.top_p, creq.min_p, req_seed, on_tok, stats, err);
            if (!err.empty()) {
                if (!creq.stream) {
                    std::string b = "{\"error\":\"" + http_detail::json_escape(err) + "\"}";
                    http_detail::send_all(fd, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: " +
                                          std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
                } else {
                    http_detail::send_all(fd, "data: {\"error\":\"" + http_detail::json_escape(err) + "\"}\n\ndata: [DONE]\n\n");
                }
                ::close(fd);
                continue;
            }

            // Update /metrics counters
            tot_prompt_tokens += (double)stats.new_prompt_tokens;
            tot_output_tokens += (double)stats.completion_tokens;
            tot_prompt_ms += stats.prompt_ms;
            tot_decode_ms += stats.decode_ms;
            if (stats.prefill_tok_s > 0.0) last_prefill_tok_s = stats.prefill_tok_s;
            if (stats.decode_tok_s > 0.0) last_decode_tok_s = stats.decode_tok_s;
            last_prompt_tokens = stats.prompt_tokens;

            const char* finish_reason = !emitted_calls.empty()
                ? "tool_calls"
                : ((!hit_eos && stats.completion_tokens >= creq.max_tokens) ? "length" : "stop");

            std::ostringstream js;
            js << "{\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.completion_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens)
               << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}"
               << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << reasoning_tokens << "}}"
               << ",\"timings\":{\"cache_n\":" << stats.cached_tokens
               << ",\"prompt_n\":" << stats.new_prompt_tokens
               << ",\"prompt_ms\":" << stats.prompt_ms
               << ",\"prompt_per_second\":" << stats.prefill_tok_s
               << ",\"predicted_n\":" << stats.completion_tokens
               << ",\"predicted_ms\":" << stats.decode_ms
               << ",\"predicted_per_second\":" << stats.decode_tok_s << "}}";

            if (creq.stream) {
                std::string fin = "data: {\"id\":\"" + resp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                  std::to_string(created) + ",\"model\":\"" + esc_model +
                                  "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason +
                                  "\"}]," + js.str().substr(1) + "\n\ndata: [DONE]\n\n";
                http_detail::send_all(fd, fin);
            } else {
                std::string tc_json;
                if (!emitted_calls.empty()) {
                    tc_json = ",\"tool_calls\":[";
                    for (size_t i = 0; i < emitted_calls.size(); ++i) {
                        if (i) tc_json += ",";
                        const auto& tc = emitted_calls[i];
                        tc_json += "{\"id\":\"" + http_detail::json_escape(tc.id) +
                                   "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                   http_detail::json_escape(http_detail::trim_ws(tc.name)) +
                                   "\",\"arguments\":\"" +
                                   http_detail::json_escape(tc.arguments.empty() ? "{}" : tc.arguments) + "\"}}";
                    }
                    tc_json += "]";
                }
                std::string b = "{\"id\":\"" + resp_id + "\",\"object\":\"chat.completion\",\"created\":" +
                                std::to_string(created) + ",\"model\":\"" + esc_model +
                                "\",\"choices\":[{\"index\":0,\"finish_reason\":\"" + finish_reason +
                                "\",\"message\":{\"role\":\"assistant\",\"content\":\"" +
                                http_detail::json_escape(content_acc) + "\",\"reasoning_content\":\"" +
                                http_detail::json_escape(reason_acc) + "\"" + tc_json + "}}]," + js.str().substr(1);
                http_detail::send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                      std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
            }
            if (eng.opts().profile) eng.print_profile();
            if (!eng.opts().dump_profile_path.empty()) eng.dump_profile(eng.opts().dump_profile_path);
            ::close(fd);
            continue;
        }

        http_detail::send_all(fd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        ::close(fd);
    }
}

}  // namespace nc
