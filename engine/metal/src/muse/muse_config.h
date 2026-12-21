// engine/metal/src/muse/muse_config.h - Muse-Glimmer-1.5-30B & DFlash-2 GGUF config + sampling.
#pragma once

#include "gguf_lite.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace muse {

namespace detail {
struct GgufReader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (p + sizeof(T) > end) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || p + n > end) { ok = false; return {}; }
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
    static size_t scalar_sz(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
        }
        return 0;
    }
    void skip(uint32_t t) {
        if (t == 8) { (void)str(); return; }
        if (t == 9) {
            const uint32_t et = get<uint32_t>();
            const uint64_t n = get<uint64_t>();
            if (et == 8) { for (uint64_t i = 0; i < n && ok; ++i) (void)str(); }
            else {
                const size_t sz = scalar_sz(et);
                if (!sz || p + n * sz > end) { ok = false; return; }
                p += n * sz;
            }
            return;
        }
        const size_t sz = scalar_sz(t);
        if (!sz || p + sz > end) { ok = false; return; }
        p += sz;
    }
    std::vector<int32_t> read_i32_arr(uint32_t et, uint64_t n) {
        std::vector<int32_t> out(n, 0);
        for (uint64_t i = 0; i < n && ok; ++i) {
            if (et == 5) out[i] = get<int32_t>();
            else if (et == 4) out[i] = (int32_t)get<uint32_t>();
            else if (et == 10) out[i] = (int32_t)get<uint64_t>();
            else if (et == 11) out[i] = (int32_t)get<int64_t>();
            else { ok = false; break; }
        }
        return out;
    }
    std::vector<bool> read_bool_arr(uint32_t et, uint64_t n) {
        std::vector<bool> out(n, false);
        for (uint64_t i = 0; i < n && ok; ++i) {
            if (et == 7) out[i] = (get<uint8_t>() != 0);
            else if (et == 0) out[i] = (get<uint8_t>() != 0);
            else if (et == 5) out[i] = (get<int32_t>() != 0);
            else if (et == 4) out[i] = (get<uint32_t>() != 0);
            else { ok = false; break; }
        }
        return out;
    }
};
}  // namespace detail

struct Config {
    uint32_t n_layer = 52;
    uint32_t n_embd = 6656;
    uint32_t n_ff = 19968;
    uint32_t n_vocab = 202048;
    uint32_t n_head = 32;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 128;
    uint32_t sliding_window = 2048;
    uint32_t swa_ring = 2080; // >= 2048 + 32 slack for speculative verify without evicting active window
    float rope_theta = 500000.0f;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f; // muse-glimmer.cpp: attn_post_norm & ffn_post_norm use 1e-8f
    float logit_scale = 0.1961161345243454f;
    float final_logit_softcap = 20.0f;
    std::vector<bool> is_swa;

    uint32_t n_swa_layers() const {
        uint32_t c = 0;
        for (bool b : is_swa) if (b) ++c;
        return c;
    }
    uint32_t n_global_layers() const {
        return (uint32_t)is_swa.size() - n_swa_layers();
    }
};

struct DFlashConfig {
    uint32_t n_layer = 5;
    uint32_t n_embd = 6656;
    uint32_t n_ff = 19968;
    uint32_t n_head = 32;
    uint32_t n_head_kv = 8;
    uint32_t head_dim = 128;
    uint32_t sliding_window = 2048;
    uint32_t swa_ring = 2080;
    float rope_theta = 500000.0f;
    float rms_eps = 1e-5f;
    uint32_t block_size = 16;
    uint32_t conv_kernel = 2;
    uint32_t conv_group = 16;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;
    int32_t mask_token_id = 201818;
    float logit_scale = 0.0f;
    float final_logit_softcap = 0.0f;
    bool softcap_post = false;
    std::vector<int32_t> target_layers; // e.g. [2, 14, 26, 38, 50]
};

inline bool load_config(const gguf::File& f, Config& cfg, std::string& err) {
    auto arch_it = f.meta_str.find("general.architecture");
    if (arch_it == f.meta_str.end() || arch_it->second != "muse-glimmer") {
        err = "muse: expected general.architecture == 'muse-glimmer', got '" +
              (arch_it == f.meta_str.end() ? "<missing>" : arch_it->second) + "'";
        return false;
    }
    auto num = [&](const char* k, double def) -> double {
        auto it = f.meta_num.find(k);
        return it == f.meta_num.end() ? def : it->second;
    };
    cfg.n_layer = (uint32_t)num("muse-glimmer.block_count", 52);
    cfg.n_embd = (uint32_t)num("muse-glimmer.embedding_length", 6656);
    cfg.n_ff = (uint32_t)num("muse-glimmer.feed_forward_length", 19968);
    cfg.n_head = (uint32_t)num("muse-glimmer.attention.head_count", 32);
    cfg.n_head_kv = (uint32_t)num("muse-glimmer.attention.head_count_kv", 2);
    cfg.head_dim = (uint32_t)num("muse-glimmer.attention.key_length", 128);
    cfg.sliding_window = (uint32_t)num("muse-glimmer.attention.sliding_window", 2048);
    cfg.swa_ring = cfg.sliding_window + 32u;
    cfg.rope_theta = (float)num("muse-glimmer.rope.freq_base", 500000.0);
    cfg.rms_eps = (float)num("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    cfg.post_norm_eps = 1e-8f;
    cfg.logit_scale = (float)num("muse-glimmer.logit_scale", 0.1961161345243454);
    cfg.final_logit_softcap = (float)num("muse-glimmer.final_logit_softcapping", 20.0);

    if (const auto* te = f.find("token_embd.weight"); te && te->shape.size() >= 2) {
        cfg.n_vocab = (uint32_t)te->shape[1];
    }

    // Read sliding_window_pattern array directly from GGUF header
    cfg.is_swa.assign(cfg.n_layer, true);
    bool got_pattern = false;
    detail::GgufReader r{(const uint8_t*)f.map, (const uint8_t*)f.map + f.file_bytes};
    if (r.get<uint32_t>() == 0x46554747u && r.get<uint32_t>() == 3) {
        (void)r.get<uint64_t>();
        const uint64_t n_kv = r.get<uint64_t>();
        for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
            const std::string key = r.str();
            const uint32_t vt = r.get<uint32_t>();
            if (vt == 9 && key == "muse-glimmer.attention.sliding_window_pattern") {
                const uint32_t et = r.get<uint32_t>();
                const uint64_t n = r.get<uint64_t>();
                auto arr = r.read_bool_arr(et, n);
                if (arr.size() == cfg.n_layer) {
                    cfg.is_swa = std::move(arr);
                    got_pattern = true;
                }
            } else {
                r.skip(vt);
            }
        }
    }
    if (!got_pattern) {
        for (uint32_t i = 0; i < cfg.n_layer; ++i) cfg.is_swa[i] = ((i % 4u) != 3u);
    }
    return true;
}

inline bool load_dflash_config(const gguf::File& f, DFlashConfig& cfg, std::string& err) {
    auto arch_it = f.meta_str.find("general.architecture");
    if (arch_it == f.meta_str.end() || arch_it->second != "dflash") {
        err = "muse-dflash: expected general.architecture == 'dflash', got '" +
              (arch_it == f.meta_str.end() ? "<missing>" : arch_it->second) + "'";
        return false;
    }
    auto num = [&](const char* k, double def) -> double {
        auto it = f.meta_num.find(k);
        return it == f.meta_num.end() ? def : it->second;
    };
    cfg.n_layer = (uint32_t)num("dflash.block_count", 5);
    cfg.n_embd = (uint32_t)num("dflash.embedding_length", 6656);
    cfg.n_ff = (uint32_t)num("dflash.feed_forward_length", 19968);
    cfg.n_head = (uint32_t)num("dflash.attention.head_count", 32);
    cfg.n_head_kv = (uint32_t)num("dflash.attention.head_count_kv", 8);
    cfg.head_dim = (uint32_t)num("dflash.attention.key_length", 128);
    cfg.sliding_window = (uint32_t)num("dflash.attention.sliding_window", 2048);
    cfg.swa_ring = cfg.sliding_window + 32u;
    cfg.rope_theta = (float)num("dflash.rope.freq_base", 500000.0);
    cfg.rms_eps = (float)num("dflash.attention.layer_norm_rms_epsilon", 1e-5);
    cfg.block_size = (uint32_t)num("dflash.block_size", 16);
    cfg.conv_kernel = (uint32_t)num("dflash.conv_kernel_size", 2);
    cfg.conv_group = (uint32_t)num("dflash.conv_group_size", 16);
    cfg.selector_rank = (uint32_t)num("dflash.selector_rank", 256);
    cfg.selector_top_k = (uint32_t)num("dflash.selector_top_k", 16);
    cfg.mask_token_id = (int32_t)num("tokenizer.ggml.mask_token_id", 201818);
    cfg.logit_scale = (float)num("dflash.logit_scale", 0.0);
    cfg.final_logit_softcap = (float)num("dflash.final_logit_softcapping", 0.0);
    cfg.softcap_post = num("dflash.selector_softcap_after_correction", 0.0) != 0.0;

    cfg.target_layers.clear();
    detail::GgufReader r{(const uint8_t*)f.map, (const uint8_t*)f.map + f.file_bytes};
    if (r.get<uint32_t>() == 0x46554747u && r.get<uint32_t>() == 3) {
        (void)r.get<uint64_t>();
        const uint64_t n_kv = r.get<uint64_t>();
        for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
            const std::string key = r.str();
            const uint32_t vt = r.get<uint32_t>();
            if (vt == 9 && key == "dflash.target_layers") {
                const uint32_t et = r.get<uint32_t>();
                const uint64_t n = r.get<uint64_t>();
                cfg.target_layers = r.read_i32_arr(et, n);
            } else {
                r.skip(vt);
            }
        }
    }
    if (cfg.target_layers.empty()) {
        err = "muse-dflash: missing dflash.target_layers";
        return false;
    }
    return true;
}

inline uint64_t xorshift64(uint64_t& s) {
    if (s == 0) s = 0x9e3779b97f4a7c15ull;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline double rng_uniform(uint64_t& s) {
    return (double)(xorshift64(s) >> 11) * (1.0 / (double)(1ull << 53));
}

// Compute filtered distribution (top_k -> top_p -> min_p -> temp) over top candidates.
// Returns vector of (token_id, prob) sorted by descending probability, normalized to sum=1.
inline void compute_filtered_probs(const float* logits, int V, float temp, float top_p, int top_k, float min_p,
                                   std::vector<std::pair<int32_t, float>>& out) {
    out.clear();
    if (V <= 0) return;
    if (temp <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        out.push_back({best, 1.0f});
        return;
    }

    // Fast path: keep top-K (if top_k > 0) or all within z > -18
    const int k_cap = (top_k > 0 && top_k < V) ? top_k : 0;
    if (k_cap > 0 && k_cap <= 256) {
        // Maintain top-k via partial_sort-like min-heap on small fixed buffer
        struct Entry { float v; int32_t id; };
        std::vector<Entry> heap;
        heap.reserve((size_t)k_cap);
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if ((int)heap.size() < k_cap) {
                heap.push_back({v, i});
                if ((int)heap.size() == k_cap) {
                    std::make_heap(heap.begin(), heap.end(), [](const Entry& a, const Entry& b) { return a.v > b.v; });
                }
            } else if (v > heap[0].v) {
                std::pop_heap(heap.begin(), heap.end(), [](const Entry& a, const Entry& b) { return a.v > b.v; });
                heap.back() = {v, i};
                std::push_heap(heap.begin(), heap.end(), [](const Entry& a, const Entry& b) { return a.v > b.v; });
            }
        }
        std::sort(heap.begin(), heap.end(), [](const Entry& a, const Entry& b) { return a.v > b.v; });
        const float mx = heap[0].v;
        const float inv_t = 1.0f / temp;
        double sum = 0.0;
        out.reserve(heap.size());
        for (const auto& e : heap) {
            const float p = std::exp((e.v - mx) * inv_t);
            if (min_p > 0.0f && p < min_p && !out.empty()) continue;
            out.push_back({e.id, p});
            sum += p;
        }
        if (sum <= 0.0) { out.assign({{heap[0].id, 1.0f}}); return; }
        for (auto& kv : out) kv.second = (float)(kv.second / sum);
    } else {
        float mx = logits[0];
        for (int i = 1; i < V; ++i) if (logits[i] > mx) mx = logits[i];
        const float inv_t = 1.0f / temp;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(256);
        for (int i = 0; i < V; ++i) {
            const float z = (logits[i] - mx) * inv_t;
            if (z > -18.0f) {
                const float p = std::exp(z);
                if (min_p <= 0.0f || p >= min_p) cand.push_back({p, i});
            }
        }
        if (cand.empty()) {
            int32_t best = 0;
            for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
            out.push_back({best, 1.0f});
            return;
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (k_cap > 0 && (int)cand.size() > k_cap) cand.resize((size_t)k_cap);
        double sum = 0.0;
        for (const auto& c : cand) sum += c.first;
        out.reserve(cand.size());
        for (const auto& c : cand) out.push_back({c.second, (float)(c.first / sum)});
    }

    if (top_p > 0.0f && top_p < 1.0f && out.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        while (keep < out.size() && (cum < top_p || keep == 0)) {
            cum += out[keep].second;
            ++keep;
        }
        out.resize(keep);
        if (cum > 0.0) {
            for (auto& kv : out) kv.second = (float)(kv.second / cum);
        }
    }
}

inline int32_t sample_logits(const float* logits, int V, float temp, float top_p, int top_k, float min_p,
                             uint64_t& rng_state) {
    if (V <= 0) return 0;
    if (temp <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    thread_local std::vector<std::pair<int32_t, float>> dist;
    compute_filtered_probs(logits, V, temp, top_p, top_k, min_p, dist);
    if (dist.empty()) return 0;
    const double u = rng_uniform(rng_state);
    double acc = 0.0;
    for (const auto& kv : dist) {
        acc += kv.second;
        if (acc >= u) return kv.first;
    }
    return dist[0].first;
}

}  // namespace muse
