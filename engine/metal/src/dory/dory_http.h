// engine/metal/src/dory/dory_http.h - OpenAI-compatible HTTP/SSE server for strata-dory.
// Supports /health, /status, /metrics, /v1/models, and /v1/chat/completions (streaming SSE & JSON,
// <think> reasoning_content, XML <tool_call> parsing, per-request loop_passes/n_recurrent_loops,
// chat_template_kwargs.enable_thinking & reasoning_effort).
#pragma once

#include "dory_engine.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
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

namespace dory {

struct ServeDefaults {
    float temp = 1.0f;
    float top_p = 0.95f;
    int top_k = 0;
    float min_p = 0.0f;
    bool enable_thinking = true;
    bool medium_effort = false;
    int reasoning_budget = -1;
    std::string reasoning_budget_message = "\n\nOkay, I have thought enough. Time to respond.\n";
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
                } else out.push_back((char)c);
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
    DoryBpe::append_utf8(out, cp);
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
        for (const auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    std::string dump() const {
        switch (type) {
            case Null: return "null";
            case Bool: return b ? "true" : "false";
            case Num: {
                if (n == (double)(int64_t)n && n >= -9e15 && n <= 9e15) return std::to_string((int64_t)n);
                char buf[64]; std::snprintf(buf, sizeof(buf), "%.17g", n); return buf;
            }
            case Str: return "\"" + json_escape(s) + "\"";
            case Arr: {
                std::string o = "[";
                for (size_t i = 0; i < arr.size(); ++i) { if (i) o += ","; o += arr[i].dump(); }
                o += "]"; return o;
            }
            case Obj: {
                std::string o = "{";
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i) o += ",";
                    o += "\"" + json_escape(obj[i].first) + "\":" + obj[i].second.dump();
                }
                o += "}"; return o;
            }
        }
        return "null";
    }
};

inline bool parse_json(const std::string& src, JsonVal& out) {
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
    auto parse_val = [&](auto& self, JsonVal& v) -> bool {
        ws();
        if (i >= n) return false;
        char c = src[i];
        if (c == '"') { v.type = JsonVal::Str; return parse_str(v.s); }
        if (c == '{') {
            v.type = JsonVal::Obj; ++i; ws();
            if (i < n && src[i] == '}') { ++i; return true; }
            for (;;) {
                ws(); std::string k; if (!parse_str(k)) return false;
                ws(); if (i >= n || src[i] != ':') return false; ++i;
                JsonVal val; if (!self(self, val)) return false;
                v.obj.emplace_back(std::move(k), std::move(val));
                ws(); if (i < n && src[i] == ',') { ++i; continue; }
                if (i < n && src[i] == '}') { ++i; return true; }
                return false;
            }
        }
        if (c == '[') {
            v.type = JsonVal::Arr; ++i; ws();
            if (i < n && src[i] == ']') { ++i; return true; }
            for (;;) {
                JsonVal el; if (!self(self, el)) return false;
                v.arr.push_back(std::move(el));
                ws(); if (i < n && src[i] == ',') { ++i; continue; }
                if (i < n && src[i] == ']') { ++i; return true; }
                return false;
            }
        }
        if (src.compare(i, 4, "true") == 0) { v.type = JsonVal::Bool; v.b = true; i += 4; return true; }
        if (src.compare(i, 5, "false") == 0) { v.type = JsonVal::Bool; v.b = false; i += 5; return true; }
        if (src.compare(i, 4, "null") == 0) { v.type = JsonVal::Null; i += 4; return true; }
        char* endp = nullptr;
        const double num = std::strtod(src.c_str() + i, &endp);
        if (endp == src.c_str() + i) return false;
        v.type = JsonVal::Num; v.n = num; i = (size_t)(endp - src.c_str());
        return true;
    };
    return parse_val(parse_val, out);
}

inline std::string content_to_string(const JsonVal* cv) {
    if (!cv) return {};
    if (cv->type == JsonVal::Str) return cv->s;
    if (cv->type == JsonVal::Arr) {
        std::string out;
        for (const auto& el : cv->arr) {
            if (el.type == JsonVal::Str) out += el.s;
            else if (el.type == JsonVal::Obj) {
                if (const auto* tx = el.get("text"); tx && tx->type == JsonVal::Str) out += tx->s;
            }
        }
        return out;
    }
    return {};
}

inline bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

inline bool client_disconnected(int fd) {
    char b = 0;
    const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0) return (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
    return false;
}

inline void send_http(int fd, int code, const char* status, const std::string& body,
                      const char* ctype = "application/json") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    send_str(fd, oss.str());
    send_str(fd, body);
}

inline std::string lower_str(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

inline bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t header_end = std::string::npos;
    bool sent_100 = false;
    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 65536u && header_end == std::string::npos) return false;
    }
    const std::string hdr = buf.substr(0, header_end);
    body = buf.substr(header_end + 4);
    const size_t sp1 = hdr.find(' ');
    const size_t sp2 = sp1 != std::string::npos ? hdr.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = hdr.substr(0, sp1);
    path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
    if (const size_t q = path.find('?'); q != std::string::npos) path.resize(q);

    const std::string hlow = lower_str(hdr);
    if (hlow.find("expect: 100-continue") != std::string::npos && !sent_100) {
        send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
        sent_100 = true;
    }

    const bool is_chunked = (hlow.find("transfer-encoding:") != std::string::npos &&
                             hlow.find("chunked") != std::string::npos);
    size_t cl = 0;
    if (const size_t p = hlow.find("content-length:"); p != std::string::npos) {
        cl = (size_t)std::strtoull(hlow.c_str() + p + 15, nullptr, 10);
    }
    if (cl > 32u * 1024u * 1024u) return false;

    if (is_chunked) {
        std::string raw = body;
        std::string decoded;
        size_t pos = 0;
        for (;;) {
            size_t crlf = raw.find("\r\n", pos);
            while (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
                crlf = raw.find("\r\n", pos);
            }
            const size_t sz = (size_t)std::strtoull(raw.substr(pos, crlf - pos).c_str(), nullptr, 16);
            pos = crlf + 2;
            if (sz == 0) break;
            while (raw.size() < pos + sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
            }
            decoded.append(raw, pos, sz);
            pos += sz + 2;
        }
        body = std::move(decoded);
    } else {
        while (body.size() < cl) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            body.append(tmp, (size_t)n);
        }
        if (cl > 0) body.resize(cl);
    }
    return true;
}

}  // namespace http_detail

inline int serve_http(Engine& eng, const std::string& host, int port,
                      const std::string& model_id, const ServeDefaults& defs) {
    std::signal(SIGPIPE, SIG_IGN);
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) { std::perror("bind"); ::close(srv); return 1; }
    if (::listen(srv, 16) != 0) { std::perror("listen"); ::close(srv); return 1; }

    const char* think_lbl = !defs.enable_thinking ? "off" : (defs.medium_effort ? "medium" : "on");
    std::fprintf(stderr,
        "strata-dory: listening on http://%s:%d (model=%s, loops=%u, kv=%s, max_ctx=%u, think=%s, budget=%d)\n",
        host.c_str(), port, model_id.c_str(), eng.n_loops(),
        eng.kv_cache_mode() == KvCacheMode::LastLoop ? "last_loop" : "per_loop",
        eng.opts().max_ctx, think_lbl, defs.reasoning_budget);

    uint64_t req_seq = 0;
    for (;;) {
        int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;
        std::string method, path, body;
        if (!http_detail::read_http_request(fd, method, path, body)) { ::close(fd); continue; }
        if (method == "OPTIONS") { http_detail::send_http(fd, 204, "No Content", ""); ::close(fd); continue; }

        if (method == "GET" && (path == "/health" || path == "/status")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"model\":\"" << http_detail::json_escape(model_id)
                << "\",\"engine\":\"strata-dory\",\"n_loops\":" << eng.n_loops()
                << ",\"kv_cache_mode\":\"" << (eng.kv_cache_mode() == KvCacheMode::LastLoop ? "last_loop" : "per_loop")
                << "\",\"max_ctx\":" << eng.opts().max_ctx
                << ",\"kv_len\":" << eng.kv_len() << "}";
            http_detail::send_http(fd, 200, "OK", oss.str());
            ::close(fd);
            continue;
        }
        if (method == "GET" && path == "/metrics") {
            const auto& pr = eng.stage_profile();
            std::ostringstream oss;
            oss << "# TYPE dory_prefill_tokens_total counter\ndory_prefill_tokens_total " << pr.prefill_tokens << "\n"
                << "# TYPE dory_decode_steps_total counter\ndory_decode_steps_total " << pr.decode_steps << "\n";
            http_detail::send_http(fd, 200, "OK", oss.str(), "text/plain");
            ::close(fd);
            continue;
        }
        if (method == "GET" && path == "/v1/models") {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << http_detail::json_escape(model_id)
                << "\",\"object\":\"model\",\"owned_by\":\"strata-dory\",\"context_window\":"
                << eng.opts().max_ctx << "}]}";
            http_detail::send_http(fd, 200, "OK", oss.str());
            ::close(fd);
            continue;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            http_detail::JsonVal req;
            if (!http_detail::parse_json(body, req) || req.type != http_detail::JsonVal::Obj) {
                http_detail::send_http(fd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid JSON\"}}");
                ::close(fd);
                continue;
            }
            const auto* msgs_v = req.get("messages");
            if (!msgs_v || msgs_v->type != http_detail::JsonVal::Arr) {
                http_detail::send_http(fd, 400, "Bad Request", "{\"error\":{\"message\":\"missing messages\"}}");
                ::close(fd);
                continue;
            }
            std::vector<ChatMsg> msgs;
            for (const auto& mv : msgs_v->arr) {
                ChatMsg cm;
                if (const auto* rv = mv.get("role"); rv && rv->type == http_detail::JsonVal::Str) cm.role = rv->s;
                cm.content = http_detail::content_to_string(mv.get("content"));
                if (const auto* rcv = mv.get("reasoning_content"); rcv && rcv->type == http_detail::JsonVal::Str)
                    cm.reasoning_content = rcv->s;
                if (const auto* tid = mv.get("tool_call_id"); tid && tid->type == http_detail::JsonVal::Str)
                    cm.tool_call_id = tid->s;
                if (const auto* tcs = mv.get("tool_calls"); tcs && tcs->type == http_detail::JsonVal::Arr) {
                    for (const auto& tv : tcs->arr) {
                        ToolCall tc;
                        if (const auto* idv = tv.get("id"); idv && idv->type == http_detail::JsonVal::Str) tc.id = idv->s;
                        const auto* fn = tv.get("function");
                        if (fn && fn->type == http_detail::JsonVal::Obj) {
                            if (const auto* nm = fn->get("name"); nm && nm->type == http_detail::JsonVal::Str) tc.name = nm->s;
                            if (const auto* ag = fn->get("arguments")) {
                                tc.arguments = (ag->type == http_detail::JsonVal::Str) ? ag->s : ag->dump();
                            }
                        }
                        if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
                    }
                }
                msgs.push_back(std::move(cm));
            }

            std::vector<ToolDef> tools;
            if (const auto* tv = req.get("tools"); tv && tv->type == http_detail::JsonVal::Arr) {
                for (const auto& t : tv->arr) {
                    const auto* fn = t.get("function") ? t.get("function") : &t;
                    if (fn->type != http_detail::JsonVal::Obj) continue;
                    ToolDef td;
                    if (const auto* nm = fn->get("name"); nm && nm->type == http_detail::JsonVal::Str) td.name = nm->s;
                    if (const auto* ds = fn->get("description"); ds && ds->type == http_detail::JsonVal::Str) td.description = ds->s;
                    if (const auto* pm = fn->get("parameters")) td.parameters_json = pm->dump();
                    if (!td.name.empty()) tools.push_back(std::move(td));
                }
            }

            bool stream = false;
            if (const auto* sv = req.get("stream"); sv && sv->type == http_detail::JsonVal::Bool) stream = sv->b;
            int max_tokens = 2048;
            if (const auto* mv = req.get("max_completion_tokens"); mv && mv->type == http_detail::JsonVal::Num)
                max_tokens = std::max(1, (int)mv->n);
            else if (const auto* mv2 = req.get("max_tokens"); mv2 && mv2->type == http_detail::JsonVal::Num)
                max_tokens = std::max(1, (int)mv2->n);

            float temp = defs.temp, top_p = defs.top_p, min_p = defs.min_p;
            int top_k = defs.top_k;
            uint64_t seed = 42ull + req_seq;
            if (const auto* v = req.get("temperature"); v && v->type == http_detail::JsonVal::Num) temp = (float)v->n;
            if (const auto* v = req.get("top_p"); v && v->type == http_detail::JsonVal::Num) top_p = (float)v->n;
            if (const auto* v = req.get("top_k"); v && v->type == http_detail::JsonVal::Num) top_k = (int)v->n;
            if (const auto* v = req.get("min_p"); v && v->type == http_detail::JsonVal::Num) min_p = (float)v->n;
            if (const auto* v = req.get("seed"); v && v->type == http_detail::JsonVal::Num) seed = (uint64_t)v->n;

            uint32_t loop_override = 0;
            if (const auto* v = req.get("loop_passes"); v && v->type == http_detail::JsonVal::Num)
                loop_override = (uint32_t)std::max(1, (int)v->n);
            else if (const auto* v2 = req.get("n_recurrent_loops"); v2 && v2->type == http_detail::JsonVal::Num)
                loop_override = (uint32_t)std::max(1, (int)v2->n);

            bool enable_thinking = defs.enable_thinking;
            bool medium_effort = defs.medium_effort;
            int reasoning_budget = defs.reasoning_budget;
            std::string reasoning_budget_msg = defs.reasoning_budget_message;
            auto apply_effort = [&](const std::string& raw) {
                const std::string r = http_detail::lower_str(raw);
                if (r == "none" || r == "off" || r == "minimal") {
                    enable_thinking = false;
                    medium_effort = false;
                } else if (r == "medium" || r == "low") {
                    enable_thinking = true;
                    medium_effort = true;
                } else {
                    enable_thinking = true;
                    medium_effort = false;
                }
            };
            if (const auto* kw = req.get("chat_template_kwargs"); kw && kw->type == http_detail::JsonVal::Obj) {
                if (const auto* et = kw->get("enable_thinking"); et && et->type == http_detail::JsonVal::Bool) {
                    enable_thinking = et->b;
                    if (!enable_thinking) medium_effort = false;
                }
                if (const auto* re = kw->get("reasoning_effort"); re && re->type == http_detail::JsonVal::Str) {
                    apply_effort(re->s);
                }
            }
            if (const auto* re = req.get("reasoning_effort"); re && re->type == http_detail::JsonVal::Str) {
                apply_effort(re->s);
            }
            if (const auto* rb = req.get("reasoning_budget"); rb && rb->type == http_detail::JsonVal::Num) {
                reasoning_budget = (int)rb->n;
            } else if (const auto* tb = req.get("thinking_token_budget"); tb && tb->type == http_detail::JsonVal::Num) {
                reasoning_budget = (int)tb->n;
            }
            if (const auto* rbm = req.get("reasoning_budget_message"); rbm && rbm->type == http_detail::JsonVal::Str) {
                reasoning_budget_msg = rbm->s;
            }
            if (reasoning_budget == 0) {
                enable_thinking = false;
                medium_effort = false;
            }

            const std::string prompt_text = eng.tok().format_chat_text(msgs, tools, true, enable_thinking, medium_effort);
            const auto prompt_ids = eng.tok().encode(prompt_text, true);
            const uint64_t my_id = ++req_seq;
            const std::string cid = "chatcmpl-dory-" + std::to_string(my_id);
            const long created = (long)std::time(nullptr);

            DoryStreamRouter router(enable_thinking, !tools.empty());
            std::string acc_rc, acc_ct;
            GenStats stats;
            std::string err;

            bool disconnected = false;
            auto on_prefill = [&](uint32_t, uint32_t) -> bool {
                if (disconnected || http_detail::client_disconnected(fd)) {
                    disconnected = true;
                    return false;
                }
                return true;
            };

            if (stream) {
                std::ostringstream hdr;
                hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "Access-Control-Allow-Origin: *\r\n"
                    << "Connection: close\r\n\r\n";
                if (!http_detail::send_str(fd, hdr.str())) disconnected = true;

                auto send_delta = [&](const char* field, const std::string& text) {
                    if (text.empty() || disconnected) return;
                    std::ostringstream d;
                    d << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                      << created << ",\"model\":\"" << http_detail::json_escape(model_id)
                      << "\",\"choices\":[{\"index\":0,\"delta\":{\"" << field << "\":\""
                      << http_detail::json_escape(text) << "\"},\"finish_reason\":null}]}\n\n";
                    if (!http_detail::send_str(fd, d.str())) disconnected = true;
                };
                auto emit_rc = [&](const std::string& s) { acc_rc += s; send_delta("reasoning_content", s); };
                auto emit_ct = [&](const std::string& s) { acc_ct += s; send_delta("content", s); };

                const auto gen = eng.generate(prompt_ids, max_tokens, temp, top_p, top_k, min_p, seed,
                    [&](int32_t id) -> bool {
                        if (disconnected || http_detail::client_disconnected(fd)) {
                            disconnected = true;
                            return false;
                        }
                        if (eng.tok().is_stop_token(id)) return false;
                        router.feed(eng.tok().decode_token(id), emit_rc, emit_ct);
                        return !disconnected;
                    }, stats, err, loop_override, on_prefill, reasoning_budget, reasoning_budget_msg);

                if (disconnected) {
                    std::fprintf(stderr,
                        "[req %llu] k=%d prompt=%d (cached=%d) new=%d (%.1f t/s) gen=%d (%.1f t/s) think=%d%s (client disconnected)\n",
                        (unsigned long long)my_id, stats.n_loops, stats.prompt_tokens, stats.cached_tokens,
                        stats.new_prompt_tokens, stats.prefill_tok_s, stats.completion_tokens, stats.decode_tok_s,
                        stats.reasoning_tokens, stats.reasoning_budget_hit ? " [budget]" : "");
                    ::close(fd);
                    continue;
                }
                router.flush(emit_rc, emit_ct);

                std::string clean_ct;
                std::vector<ToolCall> calls;
                if (!tools.empty() && router.raw_content.find("<tool_call>") != std::string::npos) {
                    DoryBpe::parse_tool_calls(router.raw_content, tools, clean_ct, calls, my_id);
                }
                if (!calls.empty() && !disconnected) {
                    for (size_t i = 0; i < calls.size(); ++i) {
                        std::ostringstream d;
                        d << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                          << created << ",\"model\":\"" << http_detail::json_escape(model_id)
                          << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << i
                          << ",\"id\":\"" << http_detail::json_escape(calls[i].id)
                          << "\",\"type\":\"function\",\"function\":{\"name\":\""
                          << http_detail::json_escape(calls[i].name) << "\",\"arguments\":\""
                          << http_detail::json_escape(calls[i].arguments)
                          << "\"}}]},\"finish_reason\":null}]}\n\n";
                        if (!http_detail::send_str(fd, d.str())) { disconnected = true; break; }
                    }
                }
                if (!disconnected) {
                    const char* fr = !calls.empty() ? "tool_calls"
                        : (stats.completion_tokens >= max_tokens && (gen.empty() || !eng.tok().is_stop_token(gen.back())) ? "length" : "stop");
                    std::ostringstream end;
                    end << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                        << created << ",\"model\":\"" << http_detail::json_escape(model_id)
                        << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fr << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                        << ",\"completion_tokens\":" << stats.completion_tokens
                        << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}},"
                        << "\"timings\":{\"prompt_n\":" << stats.new_prompt_tokens
                        << ",\"cache_n\":" << stats.cached_tokens
                        << ",\"prompt_ms\":" << stats.prompt_ms
                        << ",\"prompt_per_second\":" << stats.prefill_tok_s
                        << ",\"predicted_n\":" << stats.completion_tokens
                        << ",\"predicted_ms\":" << stats.decode_ms
                        << ",\"predicted_per_second\":" << stats.decode_tok_s
                        << ",\"n_loops\":" << stats.n_loops << "}}\n\ndata: [DONE]\n\n";
                    if (!http_detail::send_str(fd, end.str())) disconnected = true;
                }
            } else {
                auto emit_rc = [&](const std::string& s) { acc_rc += s; };
                auto emit_ct = [&](const std::string& s) { acc_ct += s; };
                const auto gen = eng.generate(prompt_ids, max_tokens, temp, top_p, top_k, min_p, seed,
                    [&](int32_t id) -> bool {
                        if (disconnected || http_detail::client_disconnected(fd)) {
                            disconnected = true;
                            return false;
                        }
                        if (eng.tok().is_stop_token(id)) return false;
                        router.feed(eng.tok().decode_token(id), emit_rc, emit_ct);
                        return true;
                    }, stats, err, loop_override, on_prefill, reasoning_budget, reasoning_budget_msg);

                if (disconnected) {
                    std::fprintf(stderr,
                        "[req %llu] k=%d prompt=%d (cached=%d) new=%d (%.1f t/s) gen=%d (%.1f t/s) think=%d%s (client disconnected)\n",
                        (unsigned long long)my_id, stats.n_loops, stats.prompt_tokens, stats.cached_tokens,
                        stats.new_prompt_tokens, stats.prefill_tok_s, stats.completion_tokens, stats.decode_tok_s,
                        stats.reasoning_tokens, stats.reasoning_budget_hit ? " [budget]" : "");
                    ::close(fd);
                    continue;
                }
                router.flush(emit_rc, emit_ct);

                if (!err.empty()) {
                    http_detail::send_http(fd, 500, "Internal Server Error",
                        "{\"error\":{\"message\":\"" + http_detail::json_escape(err) + "\"}}");
                    ::close(fd);
                    continue;
                }
                std::string clean_ct = acc_ct;
                std::vector<ToolCall> calls;
                if (!tools.empty() && router.raw_content.find("<tool_call>") != std::string::npos) {
                    DoryBpe::parse_tool_calls(router.raw_content, tools, clean_ct, calls, my_id);
                }
                const char* fr = !calls.empty() ? "tool_calls"
                    : (stats.completion_tokens >= max_tokens && (gen.empty() || !eng.tok().is_stop_token(gen.back())) ? "length" : "stop");

                std::ostringstream oss;
                oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
                    << ",\"model\":\"" << http_detail::json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                    << http_detail::json_escape(clean_ct) << "\"";
                if (!acc_rc.empty()) oss << ",\"reasoning_content\":\"" << http_detail::json_escape(acc_rc) << "\"";
                if (!calls.empty()) {
                    oss << ",\"tool_calls\":[";
                    for (size_t i = 0; i < calls.size(); ++i) {
                        if (i) oss << ",";
                        oss << "{\"id\":\"" << http_detail::json_escape(calls[i].id)
                            << "\",\"type\":\"function\",\"function\":{\"name\":\""
                            << http_detail::json_escape(calls[i].name) << "\",\"arguments\":\""
                            << http_detail::json_escape(calls[i].arguments) << "\"}}";
                    }
                    oss << "]";
                }
                oss << "},\"finish_reason\":\"" << fr << "\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                    << ",\"completion_tokens\":" << stats.completion_tokens
                    << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens)
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}},"
                    << "\"timings\":{\"prompt_n\":" << stats.new_prompt_tokens
                    << ",\"cache_n\":" << stats.cached_tokens
                    << ",\"prompt_ms\":" << stats.prompt_ms
                    << ",\"prompt_per_second\":" << stats.prefill_tok_s
                    << ",\"predicted_n\":" << stats.completion_tokens
                    << ",\"predicted_ms\":" << stats.decode_ms
                    << ",\"predicted_per_second\":" << stats.decode_tok_s
                    << ",\"n_loops\":" << stats.n_loops << "}}";
                http_detail::send_http(fd, 200, "OK", oss.str());
            }

            std::fprintf(stderr,
                "[req %llu] k=%d prompt=%d (cached=%d) new=%d (%.1f t/s) gen=%d (%.1f t/s) think=%d%s%s\n",
                (unsigned long long)my_id, stats.n_loops, stats.prompt_tokens, stats.cached_tokens,
                stats.new_prompt_tokens, stats.prefill_tok_s, stats.completion_tokens, stats.decode_tok_s,
                stats.reasoning_tokens, stats.reasoning_budget_hit ? " [budget]" : "",
                disconnected ? " (client disconnected)" : "");
            ::close(fd);
            continue;
        }
        http_detail::send_http(fd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
        ::close(fd);
    }
    ::close(srv);
    return 0;
}

}  // namespace dory
