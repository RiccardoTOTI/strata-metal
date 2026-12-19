// engine/metal/src/nemochonk/nc_http.h - Minimal OpenAI-compatible HTTP/SSE server for strata-nemochonk.
// Supports /health, /v1/models, and /v1/chat/completions (streaming SSE & non-streaming JSON, up to 8 MiB bodies).
#pragma once

#include "nc_engine.h"

#include <arpa/inet.h>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace nc {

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

inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
}

inline bool parse_str(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i + 4 <= s.size()) {
                        unsigned cp = (unsigned)std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool find_key_pos(const std::string& s, const char* key, size_t& pos) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = 0;
    while ((p = s.find(pat, p)) != std::string::npos) {
        size_t q = p + pat.size();
        skip_ws(s, q);
        if (q < s.size() && s[q] == ':') {
            pos = q + 1;
            skip_ws(s, pos);
            return true;
        }
        p += pat.size();
    }
    return false;
}

inline std::vector<ChatMsg> parse_messages(const std::string& body) {
    std::vector<ChatMsg> out;
    size_t p = 0;
    if (!find_key_pos(body, "messages", p) || p >= body.size() || body[p] != '[') return out;
    ++p;
    while (p < body.size()) {
        skip_ws(body, p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] != '{') break;
        ++p;
        ChatMsg m;
        int depth = 1;
        while (p < body.size() && depth > 0) {
            skip_ws(body, p);
            if (body[p] == '}') { ++p; --depth; break; }
            if (body[p] == ',') { ++p; continue; }
            std::string k;
            if (!parse_str(body, p, k)) break;
            skip_ws(body, p);
            if (p < body.size() && body[p] == ':') ++p;
            skip_ws(body, p);
            if (body[p] == '"') {
                std::string v;
                parse_str(body, p, v);
                if (k == "role") m.role = std::move(v);
                else if (k == "content") m.content = std::move(v);
            } else {
                // Skip nested value
                int d = 0;
                bool in_s = false;
                while (p < body.size()) {
                    char c = body[p++];
                    if (in_s) { if (c == '\\') ++p; else if (c == '"') in_s = false; }
                    else if (c == '"') in_s = true;
                    else if (c == '{' || c == '[') ++d;
                    else if (c == '}' || c == ']') { if (d == 0) { --p; break; } --d; }
                    else if (c == ',' && d == 0) { --p; break; }
                }
            }
        }
        if (!m.role.empty()) out.push_back(std::move(m));
    }
    return out;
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

inline int serve_http(Engine& eng, const std::string& host, int port, const std::string& model_id) {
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

    for (;;) {
        const int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;

        // Read HTTP headers
        std::string req;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < 65536) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            hdr_end = req.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) { ::close(fd); continue; }
        const std::string hdrs = req.substr(0, hdr_end);
        std::string body = req.substr(hdr_end + 4);

        size_t cl = 0;
        if (auto p = hdrs.find("Content-Length:"); p != std::string::npos) cl = std::strtoul(hdrs.c_str() + p + 15, nullptr, 10);
        else if (auto p2 = hdrs.find("content-length:"); p2 != std::string::npos) cl = std::strtoul(hdrs.c_str() + p2 + 15, nullptr, 10);
        while (body.size() < cl && body.size() < 8 * 1024 * 1024) {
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
        if (method == "GET" && path == "/v1/models") {
            std::string b = "{\"object\":\"list\",\"data\":[{\"id\":\"" + http_detail::json_escape(model_id) +
                            "\",\"object\":\"model\"}]}";
            http_detail::send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
            ::close(fd);
            continue;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            auto msgs = http_detail::parse_messages(body);
            int max_tokens = 256;
            float temp = 0.0f, top_p = 0.95f;
            uint64_t seed = 42;
            bool stream = false;
            size_t pos = 0;
            if (http_detail::find_key_pos(body, "max_tokens", pos)) max_tokens = std::atoi(body.c_str() + pos);
            if (http_detail::find_key_pos(body, "temperature", pos)) temp = (float)std::atof(body.c_str() + pos);
            if (http_detail::find_key_pos(body, "top_p", pos)) top_p = (float)std::atof(body.c_str() + pos);
            if (http_detail::find_key_pos(body, "seed", pos)) seed = (uint64_t)std::strtoull(body.c_str() + pos, nullptr, 10);
            if (http_detail::find_key_pos(body, "stream", pos)) stream = (body.compare(pos, 4, "true") == 0);

            const auto prompt_ids = eng.tok().format_chat(msgs, true);
            GenStats stats;
            std::string err;
            bool in_think = false;
            std::string content_acc, reason_acc;

            if (stream) {
                http_detail::send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            }
            auto on_tok = [&](int32_t id) -> bool {
                if (id == eng.tok().eos_id) return false;
                if (id == eng.tok().think_start) { in_think = true; return true; }
                if (id == eng.tok().think_end)   { in_think = false; return true; }
                const std::string piece = eng.tok().decode_token(id);
                if (in_think) reason_acc += piece;
                else content_acc += piece;
                if (stream) {
                    const char* field = in_think ? "reasoning_content" : "content";
                    std::string chunk = "data: {\"id\":\"nc\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"" +
                                        std::string(field) + "\":\"" + http_detail::json_escape(piece) + "\"}}]}\n\n";
                    http_detail::send_all(fd, chunk);
                }
                return true;
            };
            eng.generate(prompt_ids, max_tokens, temp, top_p, seed, on_tok, stats, err);
            if (!err.empty()) {
                if (!stream) {
                    std::string b = "{\"error\":\"" + http_detail::json_escape(err) + "\"}";
                    http_detail::send_all(fd, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: " +
                                          std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
                } else {
                    http_detail::send_all(fd, "data: [DONE]\n\n");
                }
                ::close(fd);
                continue;
            }
            std::ostringstream js;
            js << "{\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
               << ",\"completion_tokens\":" << stats.completion_tokens
               << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens)
               << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}}"
               << ",\"timings\":{\"cache_n\":" << stats.cached_tokens
               << ",\"prompt_n\":" << stats.new_prompt_tokens
               << ",\"prompt_ms\":" << stats.prompt_ms
               << ",\"prompt_per_second\":" << stats.prefill_tok_s
               << ",\"predicted_n\":" << stats.completion_tokens
               << ",\"predicted_ms\":" << stats.decode_ms
               << ",\"predicted_per_second\":" << stats.decode_tok_s << "}}";
            if (stream) {
                http_detail::send_all(fd, "data: {\"id\":\"nc\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]," +
                                      js.str().substr(1) + "\n\ndata: [DONE]\n\n");
            } else {
                std::string b = "{\"id\":\"nc\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"finish_reason\":\"stop\",\"message\":{\"role\":\"assistant\",\"content\":\"" +
                                http_detail::json_escape(content_acc) + "\",\"reasoning_content\":\"" +
                                http_detail::json_escape(reason_acc) + "\"}}]," + js.str().substr(1);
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
