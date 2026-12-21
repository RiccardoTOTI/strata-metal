// engine/metal/src/muse/muse_http.h - OpenAI-compatible HTTP/SSE server for strata-muse.
// Supports /health, /metrics, /v1/models, and /v1/chat/completions (streaming SSE & JSON,
// Muse-Glimmer ATEM channels self/commentary/user + tool_calls, reasoning_effort low|medium|high|xhigh,
// Meta defaults temp=1.0, top_p=0.95, top_k=64).
#pragma once

#include "muse_engine.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace muse {

struct ServeDefaults {
    float temp = 1.0f;
    float top_p = 0.95f;
    int top_k = 64;
    float min_p = 0.0f;
    std::string reasoning_effort = "xhigh";
};

namespace http_detail {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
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
            ++i;
        } else {
            // Validate UTF-8 multibyte sequence; replace invalid/truncated bytes with '?'
            size_t len = 0;
            if ((c & 0xE0) == 0xC0 && c >= 0xC2) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0 && c <= 0xF4) len = 4;
            bool ok = (len > 0 && i + len <= s.size());
            for (size_t k = 1; ok && k < len; ++k) {
                if (((unsigned char)s[i + k] & 0xC0) != 0x80) ok = false;
            }
            if (ok) {
                out.append(s, i, len);
                i += len;
            } else {
                out.push_back('?');
                ++i;
            }
        }
    }
    return out;
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) {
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

inline size_t utf8_safe_prefix(const std::string& s, size_t n) {
    // Do not cut through an incomplete trailing UTF-8 multibyte sequence (max 3 trailing bytes).
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t need = 1;
        if ((c & 0xE0) == 0xC0 && c >= 0xC2) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0 && c <= 0xF4) need = 4;
        if (back < need) return n - back;
        break;
    }
    return n;
}

inline size_t safe_tag_prefix(const std::string& s) {
    // Hold back any trailing suffix starting with '<' that is a prefix of a special ATEM end tag.
    static const char* kTags[] = {"<|eom|>", "<|eot|>", "<|end_of_text|>"};
    size_t safe = s.size();
    const size_t scan_beg = (s.size() > 15) ? (s.size() - 15) : 0;
    for (size_t i = s.size(); i > scan_beg; --i) {
        const size_t pos = i - 1;
        if (s[pos] != '<') continue;
        const size_t rem = s.size() - pos;
        for (const char* tag : kTags) {
            const size_t tlen = std::strlen(tag);
            if (rem < tlen && std::strncmp(s.data() + pos, tag, rem) == 0) {
                safe = std::min(safe, pos);
                break;
            }
        }
    }
    return utf8_safe_prefix(s, safe);
}

struct AtemStreamRouter {
    enum State { Header, Body };
    State st = Header;
    std::string pending;
    std::string channel;
    bool had_reasoning_block = false;
    bool need_rc_nl = false;
    bool had_content_block = false;
    bool need_ct_nl = false;

    template <typename EmitRc, typename EmitCt>
    void emit_body(const std::string& chunk, EmitRc&& emit_rc, EmitCt&& emit_ct) {
        if (chunk.empty()) return;
        if (channel == "self") {
            if (need_rc_nl) { emit_rc("\n"); need_rc_nl = false; }
            emit_rc(chunk);
            had_reasoning_block = true;
        } else if (channel == "user" || channel == "commentary") {
            if (need_ct_nl) { emit_ct("\n"); need_ct_nl = false; }
            emit_ct(chunk);
            had_content_block = true;
        }
        // Other channels (tool call names) are buffered in `acc` and emitted as tool_calls at end.
    }

    template <typename EmitRc, typename EmitCt>
    void feed(const std::string& piece, EmitRc&& emit_rc, EmitCt&& emit_ct) {
        pending += piece;
        for (;;) {
            if (st == Header) {
                if (pending.compare(0, 18, "<|start|>assistant") == 0) {
                    pending.erase(0, 18);
                }
                const size_t msg_pos = pending.find("<|message|>");
                if (msg_pos == std::string::npos) {
                    if (pending.size() > 160 && pending.find("to=") == std::string::npos &&
                        !pending.empty() && pending[0] != '<' && !std::isspace((unsigned char)pending[0])) {
                        channel = "user";
                        need_ct_nl = false;
                        st = Body;
                        continue;
                    }
                    break;
                }
                const std::string hdr = pending.substr(0, msg_pos);
                channel = "user";
                const size_t to_pos = hdr.find("to=");
                if (to_pos != std::string::npos) {
                    channel = hdr.substr(to_pos + 3);
                    const size_t sp = channel.find_first_of(" \t\r\n");
                    if (sp != std::string::npos) channel.resize(sp);
                }
                need_rc_nl = (channel == "self" && had_reasoning_block);
                need_ct_nl = (channel == "commentary" && had_content_block);
                pending.erase(0, msg_pos + 11);
                st = Body;
            } else {
                const size_t eom_pos = pending.find("<|eom|>");
                const size_t eot_pos = pending.find("<|eot|>");
                const size_t eos_pos = pending.find("<|end_of_text|>");
                size_t end_pos = std::min({eom_pos, eot_pos, eos_pos});
                if (end_pos != std::string::npos) {
                    emit_body(pending.substr(0, end_pos), emit_rc, emit_ct);
                    const size_t tlen = (end_pos == eos_pos) ? 15u : 7u;
                    pending.erase(0, end_pos + tlen);
                    channel.clear();
                    st = Header;
                    continue;
                }
                const size_t safe = safe_tag_prefix(pending);
                if (safe > 0) {
                    emit_body(pending.substr(0, safe), emit_rc, emit_ct);
                    pending.erase(0, safe);
                }
                break;
            }
        }
    }

    template <typename EmitRc, typename EmitCt>
    void flush(EmitRc&& emit_rc, EmitCt&& emit_ct) {
        if (st == Body && !pending.empty()) {
            for (const char* tag : {"<|eot|>", "<|eom|>", "<|end_of_text|>"}) {
                size_t p;
                while ((p = pending.find(tag)) != std::string::npos) pending.erase(p, std::strlen(tag));
            }
            emit_body(pending, emit_rc, emit_ct);
        }
        pending.clear();
    }
};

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
                return o + "]";
            }
            case Obj: {
                std::string o = "{";
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i) o += ",";
                    o += "\"" + json_escape(obj[i].first) + "\":" + obj[i].second.dump();
                }
                return o + "}";
            }
        }
        return "null";
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}
    bool parse(JsonVal& out) { skip_ws(); return parse_val(out, 0); }
private:
    const std::string& s_;
    size_t i_ = 0;
    void skip_ws() { while (i_ < s_.size() && std::isspace((unsigned char)s_[i_])) ++i_; }
    bool hex4(uint32_t& cp) {
        if (i_ + 4 > s_.size()) return false;
        cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++]; cp <<= 4;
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
        ++i_; out.clear();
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
                        uint32_t cp = 0; if (!hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 2 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            const size_t saved = i_; i_ += 2; uint32_t lo = 0;
                            if (hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            else i_ = saved;
                        }
                        append_utf8(out, cp); break;
                    }
                    default: out.push_back(e); break;
                }
            } else out.push_back(c);
        }
        return false;
    }
    bool parse_val(JsonVal& out, int depth) {
        if (depth > 64) return false;
        skip_ws(); if (i_ >= s_.size()) return false;
        const char c = s_[i_];
        if (c == '"') { out.type = JsonVal::Str; return parse_str(out.s); }
        if (c == '{') {
            out.type = JsonVal::Obj; ++i_; skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            while (i_ < s_.size()) {
                std::string k; if (!parse_str(k)) return false;
                skip_ws(); if (i_ >= s_.size() || s_[i_] != ':') return false; ++i_;
                JsonVal v; if (!parse_val(v, depth + 1)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws(); if (i_ >= s_.size()) return false;
                if (s_[i_] == ',') { ++i_; continue; }
                if (s_[i_] == '}') { ++i_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::Arr; ++i_; skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            while (i_ < s_.size()) {
                JsonVal v; if (!parse_val(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws(); if (i_ >= s_.size()) return false;
                if (s_[i_] == ',') { ++i_; continue; }
                if (s_[i_] == ']') { ++i_; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && s_.compare(i_, 4, "true") == 0) { out.type = JsonVal::Bool; out.b = true; i_ += 4; return true; }
        if (c == 'f' && s_.compare(i_, 5, "false") == 0) { out.type = JsonVal::Bool; out.b = false; i_ += 5; return true; }
        if (c == 'n' && s_.compare(i_, 4, "null") == 0) { out.type = JsonVal::Null; i_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.type = JsonVal::Num;
            const char* st = s_.c_str() + i_; char* end = nullptr;
            out.n = std::strtod(st, &end);
            if (end == st) return false;
            i_ = (size_t)(end - s_.c_str()); return true;
        }
        return false;
    }
};

inline bool send_all(int fd, const char* p, size_t n) {
    while (n > 0) {
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) return false;
        p += w; n -= (size_t)w;
    }
    return true;
}
inline bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

inline void send_http(int fd, int code, const char* status, const char* ctype, const std::string& body) {
    char hdr[256];
    const int n = std::snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n\r\n", code, status, ctype, body.size());
    send_all(fd, hdr, (size_t)n);
    send_str(fd, body);
}

inline void extract_content_and_thinking(const JsonVal* v, std::string& out_content, std::string& out_thinking) {
    if (!v) return;
    if (v->type == JsonVal::Str) { out_content += v->s; return; }
    if (v->type == JsonVal::Arr) {
        for (const auto& p : v->arr) {
            if (p.type != JsonVal::Obj) continue;
            const auto* tp = p.get("type");
            const std::string ptype = (tp && tp->type == JsonVal::Str) ? tp->s : "text";
            if (ptype == "thinking") {
                if (const auto* th = p.get("thinking"); th && th->type == JsonVal::Str) out_thinking += th->s;
            } else {
                if (const auto* t = p.get("text"); t && t->type == JsonVal::Str) out_content += t->s;
            }
        }
    }
}

inline std::string decode_chunked_body(int fd, std::string raw, char* tmp, size_t tmp_sz) {
    std::string out;
    size_t pos = 0;
    const size_t max_body = 32u * 1024u * 1024u;
    auto ensure = [&](size_t need) -> bool {
        while (raw.size() < need && out.size() < max_body) {
            const ssize_t r = ::recv(fd, tmp, tmp_sz, 0);
            if (r <= 0) return false;
            raw.append(tmp, (size_t)r);
        }
        return raw.size() >= need;
    };
    for (;;) {
        size_t le = std::string::npos;
        while ((le = raw.find("\r\n", pos)) == std::string::npos) {
            const ssize_t r = ::recv(fd, tmp, tmp_sz, 0);
            if (r <= 0) return out;
            raw.append(tmp, (size_t)r);
            if (raw.size() > max_body) return out;
        }
        std::string sz_line = raw.substr(pos, le - pos);
        if (const size_t sc = sz_line.find(';'); sc != std::string::npos) sz_line.resize(sc);
        const size_t csz = (size_t)std::strtoull(sz_line.c_str(), nullptr, 16);
        pos = le + 2;
        if (csz == 0) break;
        if (out.size() + csz > max_body) break;
        if (!ensure(pos + csz + 2)) break;
        out.append(raw, pos, csz);
        pos += csz + 2;
    }
    return out;
}

inline bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string buf; buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 32u * 1024u * 1024u) return false;
        hdr_end = buf.find("\r\n\r\n");
    }
    const std::string hdr = buf.substr(0, hdr_end);
    const size_t sp1 = hdr.find(' ');
    const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : hdr.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = hdr.substr(0, sp1);
    path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
    if (const size_t q = path.find('?'); q != std::string::npos) path.resize(q);
    const std::string lh = [&]() {
        std::string c = hdr;
        for (char& ch : c) ch = (char)std::tolower((unsigned char)ch);
        return c;
    }();
    if (lh.find("\r\nexpect: 100-continue") != std::string::npos) {
        const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(fd, cont, std::strlen(cont));
    }
    const bool is_chunked = (lh.find("\r\ntransfer-encoding:") != std::string::npos &&
                             lh.find("chunked", lh.find("\r\ntransfer-encoding:")) != std::string::npos);
    if (is_chunked) {
        body = decode_chunked_body(fd, buf.substr(hdr_end + 4), tmp, sizeof(tmp));
        return true;
    }
    size_t clen = 0;
    if (const size_t cl = lh.find("\r\ncontent-length:"); cl != std::string::npos) {
        clen = (size_t)std::strtoull(hdr.c_str() + cl + 17, nullptr, 10);
    }
    if (clen > 32u * 1024u * 1024u) return false;
    body = buf.substr(hdr_end + 4);
    while (body.size() < clen) {
        const ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        body.append(tmp, (size_t)r);
    }
    if (body.size() > clen) body.resize(clen);
    return true;
}

}  // namespace http_detail

inline int serve_http(Engine& eng, const std::string& host, int port, const std::string& model_id,
                      const ServeDefaults& defaults = ServeDefaults{}) {
    std::signal(SIGPIPE, SIG_IGN);
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "strata-muse: invalid bind host %s\n", host.c_str());
        ::close(srv);
        return 1;
    }
    if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0) { std::perror("bind"); ::close(srv); return 1; }
    if (::listen(srv, 16) < 0) { std::perror("listen"); ::close(srv); return 1; }
    std::fprintf(stderr, "strata-muse: listening on http://%s:%d (model=%s, temp=%.2f, top_p=%.2f, top_k=%d, spec=%d)\n",
        host.c_str(), port, model_id.c_str(), defaults.temp, defaults.top_p, defaults.top_k, eng.opts().spec_k);

    struct FdGuard {
        int fd;
        explicit FdGuard(int f) : fd(f) {}
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    };

    struct LiveMetrics {
        bool busy = false;
        uint32_t max_context = 0;
        uint32_t kv_used = 0;
        uint32_t prefill_done = 0;
        uint32_t prefill_total = 0;
        double live_tok_s = 0.0;
        double live_prefill_tok_s = 0.0;
        uint64_t total_prompt_tokens = 0;
        uint64_t total_output_tokens = 0;
        double total_prompt_ms = 0.0;
        double total_decode_ms = 0.0;
        StageProfile stage_prof{};
    };

    std::mutex eng_mtx;
    std::mutex metrics_mtx;
    LiveMetrics live_metrics;
    live_metrics.max_context = eng.opts().max_ctx;
    std::atomic<uint64_t> req_seq{0};

    for (;;) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        std::thread([cfd, &eng, &eng_mtx, &metrics_mtx, &live_metrics, &req_seq, &model_id, &defaults]() {
            FdGuard guard(cfd);
            std::string method, path, body;
            if (!http_detail::read_http_request(cfd, method, path, body)) return;

            if (method == "OPTIONS") {
                const char* resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                                   "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                                   "Connection: close\r\n\r\n";
                http_detail::send_all(cfd, resp, std::strlen(resp));
                return;
            }
            if (path == "/health" || path == "/v1/health") {
                http_detail::send_http(cfd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
                return;
            }
            if (path == "/v1/models") {
                const std::string out = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                    http_detail::json_escape(model_id) + "\",\"object\":\"model\",\"owned_by\":\"strata-metal\"}]}";
                http_detail::send_http(cfd, 200, "OK", "application/json", out);
                return;
            }
            if (path == "/metrics") {
                LiveMetrics snap;
                {
                    std::lock_guard<std::mutex> mlock(metrics_mtx);
                    snap = live_metrics;
                }
                const auto& p = snap.stage_prof;
                char buf[1024];
                std::snprintf(buf, sizeof(buf),
                    "{\"engine\":{\"name\":\"strata-muse\",\"max_context\":%u,\"busy\":%s},"
                    "\"live\":{\"tok_s\":%.2f,\"prefill_tok_s_mean\":%.2f,\"prompt_tokens\":%u,"
                    "\"kv_used\":%u,\"prefill_done\":%u,\"prefill_total\":%u},"
                    "\"totals\":{\"prompt_tokens\":%llu,\"prompt_ms\":%.2f,\"output_tokens\":%llu,\"decode_ms\":%.2f},"
                    "\"muse_profile\":{\"prefill_ms\":%.2f,\"prefill_tokens\":%llu,\"verify_ms\":%.2f,"
                    "\"verify_steps\":%llu,\"dflash_inject_ms\":%.2f,\"dflash_draft_ms\":%.2f,"
                    "\"spec_rounds\":%llu,\"spec_drafted\":%llu,\"spec_accepted\":%llu}}",
                    snap.max_context, snap.busy ? "true" : "false",
                    snap.live_tok_s, snap.live_prefill_tok_s, snap.kv_used,
                    snap.kv_used, snap.prefill_done, snap.prefill_total,
                    (unsigned long long)snap.total_prompt_tokens, snap.total_prompt_ms,
                    (unsigned long long)snap.total_output_tokens, snap.total_decode_ms,
                    p.target_prefill_ms, (unsigned long long)p.prefill_tokens,
                    p.target_verify_ms, (unsigned long long)p.verify_steps,
                    p.dflash_inject_ms, p.dflash_draft_ms,
                    (unsigned long long)p.spec_rounds, (unsigned long long)p.spec_drafted,
                    (unsigned long long)p.spec_accepted);
                http_detail::send_http(cfd, 200, "OK", "application/json", buf);
                return;
            }
            if (path != "/v1/chat/completions" || method != "POST") {
                http_detail::send_http(cfd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
                return;
            }

            http_detail::JsonVal root;
            http_detail::JsonParser parser(body);
            if (!parser.parse(root) || root.type != http_detail::JsonVal::Obj) {
                http_detail::send_http(cfd, 400, "Bad Request", "application/json", "{\"error\":\"invalid json\"}");
                return;
            }

            std::vector<ChatMsg> msgs;
            if (const auto* mv = root.get("messages"); mv && mv->type == http_detail::JsonVal::Arr) {
                for (const auto& m : mv->arr) {
                    ChatMsg cm;
                    if (const auto* r = m.get("role"); r && r->type == http_detail::JsonVal::Str) cm.role = r->s;
                    http_detail::extract_content_and_thinking(m.get("content"), cm.content, cm.reasoning_content);
                    if (const auto* rc = m.get("reasoning_content"); rc && rc->type == http_detail::JsonVal::Str)
                        cm.reasoning_content += rc->s;
                    else if (const auto* rsn = m.get("reasoning"); rsn && rsn->type == http_detail::JsonVal::Str)
                        cm.reasoning_content += rsn->s;
                    if (const auto* tcid = m.get("tool_call_id"); tcid && tcid->type == http_detail::JsonVal::Str)
                        cm.tool_call_id = tcid->s;
                    if (const auto* nm = m.get("name"); nm && nm->type == http_detail::JsonVal::Str)
                        cm.name = nm->s;
                    if (const auto* tcs = m.get("tool_calls"); tcs && tcs->type == http_detail::JsonVal::Arr) {
                        for (const auto& tc : tcs->arr) {
                            ToolCall out_tc;
                            if (const auto* id = tc.get("id"); id && id->type == http_detail::JsonVal::Str) out_tc.id = id->s;
                            if (const auto* fn = tc.get("function"); fn && fn->type == http_detail::JsonVal::Obj) {
                                if (const auto* nm2 = fn->get("name"); nm2 && nm2->type == http_detail::JsonVal::Str) out_tc.name = nm2->s;
                                if (const auto* ag = fn->get("arguments"))
                                    out_tc.arguments = (ag->type == http_detail::JsonVal::Str) ? ag->s : ag->dump();
                            }
                            if (!out_tc.name.empty()) cm.tool_calls.push_back(std::move(out_tc));
                        }
                    }
                    if (!cm.role.empty()) msgs.push_back(std::move(cm));
                }
            }

            std::vector<ToolDef> tools;
            MuseBpe::ToolSchemaMap tool_schemas;
            if (const auto* tv = root.get("tools"); tv && tv->type == http_detail::JsonVal::Arr) {
                for (const auto& t : tv->arr) {
                    const auto* fn = t.get("function") ? t.get("function") : &t;
                    ToolDef td;
                    if (const auto* nm = fn->get("name"); nm && nm->type == http_detail::JsonVal::Str) td.name = nm->s;
                    if (const auto* ds = fn->get("description"); ds && ds->type == http_detail::JsonVal::Str) td.description = ds->s;
                    if (const auto* pm = fn->get("parameters")) {
                        td.parameters_json = pm->dump();
                        if (!td.name.empty() && pm->type == http_detail::JsonVal::Obj) {
                            if (const auto* props = pm->get("properties"); props && props->type == http_detail::JsonVal::Obj) {
                                auto& smap = tool_schemas[td.name];
                                for (const auto& kv : props->obj) {
                                    if (kv.second.type != http_detail::JsonVal::Obj) continue;
                                    if (const auto* ty = kv.second.get("type")) {
                                        if (ty->type == http_detail::JsonVal::Str) {
                                            smap[kv.first] = ty->s;
                                        } else if (ty->type == http_detail::JsonVal::Arr) {
                                            for (const auto& el : ty->arr) {
                                                if (el.type == http_detail::JsonVal::Str && el.s != "null") {
                                                    smap[kv.first] = el.s;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!td.name.empty()) tools.push_back(std::move(td));
                }
            }

            float temp = defaults.temp, top_p = defaults.top_p, min_p = defaults.min_p;
            int top_k = defaults.top_k, max_tokens = 4096;
            bool stream = false;
            std::string effort = defaults.reasoning_effort;
            uint64_t seed = 0;

            if (const auto* v = root.get("temperature"); v && v->type == http_detail::JsonVal::Num) temp = (float)v->n;
            if (const auto* v = root.get("top_p"); v && v->type == http_detail::JsonVal::Num) top_p = (float)v->n;
            if (const auto* v = root.get("top_k"); v && v->type == http_detail::JsonVal::Num) top_k = (int)v->n;
            if (const auto* v = root.get("min_p"); v && v->type == http_detail::JsonVal::Num) min_p = (float)v->n;
            if (const auto* v = root.get("max_tokens"); v && v->type == http_detail::JsonVal::Num) max_tokens = (int)v->n;
            if (const auto* v = root.get("max_completion_tokens"); v && v->type == http_detail::JsonVal::Num) max_tokens = (int)v->n;
            if (const auto* v = root.get("stream"); v && v->type == http_detail::JsonVal::Bool) stream = v->b;
            if (const auto* v = root.get("reasoning_effort"); v && v->type == http_detail::JsonVal::Str) effort = v->s;
            else if (const auto* ro = root.get("reasoning"); ro && ro->type == http_detail::JsonVal::Obj) {
                if (const auto* ef = ro->get("effort"); ef && ef->type == http_detail::JsonVal::Str) effort = ef->s;
            }
            if (const auto* v = root.get("seed"); v && v->type == http_detail::JsonVal::Num) seed = (uint64_t)v->n;
            if (const auto* ct = root.get("chat_template_kwargs"); ct && ct->type == http_detail::JsonVal::Obj) {
                if (const auto* et = ct->get("enable_thinking"); et && et->type == http_detail::JsonVal::Bool && !et->b) {
                    effort = "low";
                }
                if (const auto* re = ct->get("reasoning_effort"); re && re->type == http_detail::JsonVal::Str) effort = re->s;
            }

            const uint64_t my_req = ++req_seq;
            if (seed == 0) {
                static std::random_device rd;
                seed = ((uint64_t)rd() << 32) ^ (uint64_t)rd() ^ (my_req * 0x9e3779b97f4a7c15ull);
            }
            const std::string cid = "chatcmpl-" + std::to_string(my_req);
            const long created = (long)std::time(nullptr);

            std::lock_guard<std::mutex> lock(eng_mtx);
            const auto prompt_ids = eng.tok().format_chat(msgs, tools, effort, true);
            const uint32_t prompt_total = (uint32_t)prompt_ids.size();
            const auto t_req0 = std::chrono::steady_clock::now();
            auto t_dec0 = t_req0;
            bool dec_started = false;
            uint32_t gen_count = 0;

            {
                std::lock_guard<std::mutex> mlock(metrics_mtx);
                live_metrics.busy = true;
                live_metrics.prefill_done = 0;
                live_metrics.prefill_total = prompt_total;
            }

            auto finish_metrics = [&](const GenStats& stats) {
                std::lock_guard<std::mutex> mlock(metrics_mtx);
                live_metrics.busy = false;
                live_metrics.kv_used = eng.kv_len();
                live_metrics.stage_prof = eng.stage_profile();
                live_metrics.total_prompt_tokens += (uint64_t)std::max(0, stats.new_prompt_tokens);
                live_metrics.total_prompt_ms += stats.prompt_ms;
                live_metrics.total_output_tokens += (uint64_t)std::max(0, stats.completion_tokens);
                live_metrics.total_decode_ms += stats.decode_ms;
                if (stats.prefill_tok_s > 0.0) live_metrics.live_prefill_tok_s = stats.prefill_tok_s;
                if (stats.decode_tok_s > 0.0) live_metrics.live_tok_s = stats.decode_tok_s;
            };

            GenStats stats;
            std::string err;
            std::string raw_out;
            int reasoning_tok_est = 0;

            if (!stream) {
                auto on_prefill = [&](uint32_t done, uint32_t total) -> bool {
                    const double el_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_req0).count();
                    std::lock_guard<std::mutex> mlock(metrics_mtx);
                    live_metrics.prefill_done = done;
                    live_metrics.prefill_total = total;
                    live_metrics.kv_used = done;
                    if (el_ms > 0.0 && done > 0) live_metrics.live_prefill_tok_s = (1000.0 * done) / el_ms;
                    return true;
                };
                const auto gen = eng.generate(prompt_ids, max_tokens, temp, top_p, top_k, min_p, seed,
                    [&](int32_t id) -> bool {
                        raw_out += eng.tok().decode_token(id);
                        return true;
                    }, stats, err, on_prefill);
                finish_metrics(stats);
                if (!err.empty()) {
                    http_detail::send_http(cfd, 500, "Internal Server Error", "application/json",
                        "{\"error\":\"" + http_detail::json_escape(err) + "\"}");
                    return;
                }
                auto parsed = MuseBpe::parse_assistant_output(raw_out, &tool_schemas);
                if (!parsed.reasoning_content.empty()) {
                    reasoning_tok_est = (int)eng.tok().encode(parsed.reasoning_content, false, false).size();
                }
                std::string finish = !parsed.tool_calls.empty() ? "tool_calls"
                                   : ((int)gen.size() >= max_tokens ? "length" : "stop");
                std::fprintf(stderr, "strata-muse: req #%llu stream=0 prompt=%d (cached=%d) gen=%d tools=%zu finish=%s effort=%s pref=%.1ft/s dec=%.1ft/s\n",
                    (unsigned long long)my_req, stats.prompt_tokens, stats.cached_tokens,
                    stats.completion_tokens, parsed.tool_calls.size(), finish.c_str(), effort.c_str(),
                    stats.prefill_tok_s, stats.decode_tok_s);
                std::ostringstream oss;
                oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
                    << ",\"model\":\"" << http_detail::json_escape(model_id) << "\",\"choices\":[{\"index\":0,"
                    << "\"message\":{\"role\":\"assistant\",\"content\":\"" << http_detail::json_escape(parsed.content) << "\"";
                if (!parsed.reasoning_content.empty()) {
                    oss << ",\"reasoning_content\":\"" << http_detail::json_escape(parsed.reasoning_content) << "\"";
                }
                if (!parsed.tool_calls.empty()) {
                    oss << ",\"tool_calls\":[";
                    for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                        const auto& tc = parsed.tool_calls[i];
                        if (i) oss << ",";
                        oss << "{\"id\":\"" << http_detail::json_escape(tc.id) << "\",\"type\":\"function\","
                            << "\"function\":{\"name\":\"" << http_detail::json_escape(tc.name)
                            << "\",\"arguments\":\"" << http_detail::json_escape(tc.arguments) << "\"}}";
                    }
                    oss << "]";
                }
                oss << "},\"finish_reason\":\"" << finish << "\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                    << ",\"completion_tokens\":" << stats.completion_tokens
                    << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens)
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}"
                    << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << reasoning_tok_est << "}},"
                    << "\"timings\":{\"prompt_n\":" << stats.new_prompt_tokens
                    << ",\"cache_n\":" << stats.cached_tokens
                    << ",\"prompt_ms\":" << stats.prompt_ms
                    << ",\"prompt_per_second\":" << stats.prefill_tok_s
                    << ",\"predicted_n\":" << stats.completion_tokens
                    << ",\"predicted_ms\":" << stats.decode_ms
                    << ",\"predicted_per_second\":" << stats.decode_tok_s
                    << ",\"draft_n\":" << stats.spec_drafted
                    << ",\"draft_n_accepted\":" << stats.spec_accepted << "}}";
                http_detail::send_http(cfd, 200, "OK", "application/json", oss.str());
            } else {
                const char* hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                  "Connection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
                if (!http_detail::send_all(cfd, hdr, std::strlen(hdr))) {
                    std::lock_guard<std::mutex> mlock(metrics_mtx);
                    live_metrics.busy = false;
                    return;
                }

                auto send_chunk = [&](const std::string& delta_json, const char* finish_reason = nullptr) -> bool {
                    std::ostringstream oss;
                    oss << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                        << ",\"model\":\"" << http_detail::json_escape(model_id) << "\",\"choices\":[{\"index\":0,\"delta\":"
                        << delta_json << ",\"finish_reason\":"
                        << (finish_reason ? (std::string("\"") + finish_reason + "\"") : "null") << "}]}\n\n";
                    return http_detail::send_str(cfd, oss.str());
                };
                bool alive = send_chunk("{\"role\":\"assistant\",\"content\":\"\"}");

                // Stateful O(1) streaming ATEM channel router (self -> reasoning_content, user/commentary -> content)
                std::string acc;
                http_detail::AtemStreamRouter router;
                auto emit_rc = [&](const std::string& d) {
                    if (alive && !d.empty())
                        alive = send_chunk("{\"reasoning_content\":\"" + http_detail::json_escape(d) + "\"}");
                };
                auto emit_ct = [&](const std::string& d) {
                    if (alive && !d.empty())
                        alive = send_chunk("{\"content\":\"" + http_detail::json_escape(d) + "\"}");
                };
                auto on_prefill = [&](uint32_t done, uint32_t total) -> bool {
                    const double el_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_req0).count();
                    {
                        std::lock_guard<std::mutex> mlock(metrics_mtx);
                        live_metrics.prefill_done = done;
                        live_metrics.prefill_total = total;
                        live_metrics.kv_used = done;
                        if (el_ms > 0.0 && done > 0) live_metrics.live_prefill_tok_s = (1000.0 * done) / el_ms;
                    }
                    if (!alive || !http_detail::send_str(cfd, ": keepalive\n\n")) {
                        alive = false;
                        return false;
                    }
                    return true;
                };
                const auto gen = eng.generate(prompt_ids, max_tokens, temp, top_p, top_k, min_p, seed,
                    [&](int32_t id) -> bool {
                        if (!dec_started) {
                            dec_started = true;
                            t_dec0 = std::chrono::steady_clock::now();
                        }
                        ++gen_count;
                        if (gen_count == 1 || (gen_count % 8) == 0) {
                            const double el_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_dec0).count();
                            std::lock_guard<std::mutex> mlock(metrics_mtx);
                            live_metrics.kv_used = prompt_total + gen_count;
                            if (el_ms > 0.0) live_metrics.live_tok_s = (1000.0 * gen_count) / el_ms;
                        }
                        const std::string piece = eng.tok().decode_token(id);
                        acc += piece;
                        router.feed(piece, emit_rc, emit_ct);
                        return alive;
                    }, stats, err, on_prefill);
                finish_metrics(stats);
                if (!alive) {
                    std::fprintf(stderr, "strata-muse: req #%llu stream=1 prompt=%d (cached=%d) gen=%d aborted=1 effort=%s pref=%.1ft/s dec=%.1ft/s\n",
                        (unsigned long long)my_req, stats.prompt_tokens, stats.cached_tokens,
                        stats.completion_tokens, effort.c_str(),
                        stats.prefill_tok_s, stats.decode_tok_s);
                    return;
                }
                router.flush(emit_rc, emit_ct);
                auto final_p = MuseBpe::parse_assistant_output(acc, &tool_schemas);
                if (!final_p.reasoning_content.empty()) {
                    reasoning_tok_est = (int)eng.tok().encode(final_p.reasoning_content, false, false).size();
                }
                if (alive && !final_p.tool_calls.empty()) {
                    std::ostringstream tcoss;
                    tcoss << "{\"tool_calls\":[";
                    for (size_t i = 0; i < final_p.tool_calls.size(); ++i) {
                        const auto& tc = final_p.tool_calls[i];
                        if (i) tcoss << ",";
                        tcoss << "{\"index\":" << i << ",\"id\":\"" << http_detail::json_escape(tc.id)
                              << "\",\"type\":\"function\",\"function\":{\"name\":\"" << http_detail::json_escape(tc.name)
                              << "\",\"arguments\":\"" << http_detail::json_escape(tc.arguments) << "\"}}";
                    }
                    tcoss << "]}";
                    send_chunk(tcoss.str());
                }
                const char* finish = !final_p.tool_calls.empty() ? "tool_calls"
                                   : ((int)gen.size() >= max_tokens ? "length" : "stop");
                std::fprintf(stderr, "strata-muse: req #%llu stream=1 prompt=%d (cached=%d) gen=%d tools=%zu finish=%s effort=%s pref=%.1ft/s dec=%.1ft/s\n",
                    (unsigned long long)my_req, stats.prompt_tokens, stats.cached_tokens,
                    stats.completion_tokens, final_p.tool_calls.size(), finish, effort.c_str(),
                    stats.prefill_tok_s, stats.decode_tok_s);
                send_chunk("{}", finish);
                // Final usage + timings chunk
                std::ostringstream uoss;
                uoss << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                     << ",\"model\":\"" << http_detail::json_escape(model_id) << "\",\"choices\":[],"
                     << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                     << ",\"completion_tokens\":" << stats.completion_tokens
                     << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens)
                     << ",\"prompt_tokens_details\":{\"cached_tokens\":" << stats.cached_tokens << "}"
                     << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << reasoning_tok_est << "}},"
                     << "\"timings\":{\"prompt_n\":" << stats.new_prompt_tokens
                     << ",\"cache_n\":" << stats.cached_tokens
                     << ",\"prompt_ms\":" << stats.prompt_ms
                     << ",\"prompt_per_second\":" << stats.prefill_tok_s
                     << ",\"predicted_n\":" << stats.completion_tokens
                     << ",\"predicted_ms\":" << stats.decode_ms
                     << ",\"predicted_per_second\":" << stats.decode_tok_s
                     << ",\"draft_n\":" << stats.spec_drafted
                     << ",\"draft_n_accepted\":" << stats.spec_accepted << "}}\n\n"
                     << "data: [DONE]\n\n";
                http_detail::send_str(cfd, uoss.str());
            }
        }).detach();
    }
    ::close(srv);
    return 0;
}

}  // namespace muse
