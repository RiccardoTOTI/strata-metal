// engine/metal/src/dory/dory_config.h - Dory 2.0 GGUF hyperparameter parser & sampling helpers.
// Reads dory2.* scalars/strings/bools straight from gguf::File::map without touching gguf_lite.cpp.
#pragma once

#include "gguf_lite.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace dory {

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
};
}  // namespace detail

enum class KvCacheMode { PerLoop, LastLoop };

struct Config {
    uint32_t n_embd = 3072;
    uint32_t n_vocab = 131072;
    uint32_t n_layer_physical = 52;
    uint32_t n_input = 14;
    uint32_t n_recurrent = 24;
    uint32_t n_output = 14;
    uint32_t n_loops_default = 4;
    uint32_t max_loops = 4;
    uint32_t n_cond = 256;
    uint32_t adapter_rank = 256;
    bool input_mixing = true;
    std::string pattern;
    KvCacheMode kv_cache_mode = KvCacheMode::PerLoop;

    uint32_t n_head = 24;
    uint32_t n_head_kv = 8;
    uint32_t head_dim = 128;
    uint32_t n_ff = 12288;
    uint32_t max_ctx_train = 262144;
    float rms_eps = 1e-5f;

    uint32_t ssm_d_conv = 4;
    uint32_t ssm_d_inner = 3072;    // vd = sv * hv
    uint32_t ssm_d_state = 64;      // sk
    uint32_t ssm_dt_rank = 96;      // hv
    uint32_t ssm_n_group = 8;       // hk
    uint32_t ssm_householder = 3;   // m

    // Derived GDP dimensions
    uint32_t sv() const { return ssm_d_inner / ssm_dt_rank; }              // 32
    uint32_t kd() const { return ssm_d_state * ssm_n_group; }              // 512
    uint32_t vd() const { return ssm_d_inner; }                            // 3072
    uint32_t cd() const { return ssm_householder * vd() + (ssm_householder + 1u) * kd(); } // 11264
    uint32_t qdim() const { return n_head * head_dim; }                    // 3072
    uint32_t kvdim() const { return n_head_kv * head_dim; }                // 1024

    bool is_recurrent_phys(uint32_t p) const {
        return p >= n_input && p < n_input + n_recurrent;
    }
    uint32_t n_virtual_layers(uint32_t n_loops) const {
        return n_input + n_recurrent * n_loops + n_output;
    }
};

inline bool load_config(const gguf::File& f, Config& cfg, std::string& err) {
    auto arch_it = f.meta_str.find("general.architecture");
    if (arch_it == f.meta_str.end() || arch_it->second != "dory2") {
        err = "dory: expected general.architecture == 'dory2', got '" +
              (arch_it == f.meta_str.end() ? "<missing>" : arch_it->second) + "'";
        return false;
    }
    auto num = [&](const char* k, double def) -> double {
        auto it = f.meta_num.find(k);
        return it == f.meta_num.end() ? def : it->second;
    };
    auto str = [&](const char* k, const std::string& def) -> std::string {
        auto it = f.meta_str.find(k);
        return it == f.meta_str.end() ? def : it->second;
    };

    cfg.n_layer_physical = (uint32_t)num("dory2.block_count", 52);
    cfg.n_embd           = (uint32_t)num("dory2.embedding_length", 3072);
    cfg.n_ff             = (uint32_t)num("dory2.feed_forward_length", 12288);
    cfg.max_ctx_train    = (uint32_t)num("dory2.context_length", 262144);
    cfg.n_head           = (uint32_t)num("dory2.attention.head_count", 24);
    cfg.n_head_kv        = (uint32_t)num("dory2.attention.head_count_kv", 8);
    cfg.head_dim         = (uint32_t)num("dory2.attention.key_length", cfg.n_embd / cfg.n_head);
    cfg.rms_eps          = (float)num("dory2.attention.layer_norm_rms_epsilon", 1e-5);

    cfg.n_input          = (uint32_t)num("dory2.input_layer_count", 14);
    cfg.n_recurrent      = (uint32_t)num("dory2.recurrent_layer_count", 24);
    cfg.n_output         = (uint32_t)num("dory2.output_layer_count", 14);
    cfg.n_loops_default  = (uint32_t)num("dory2.num_loops", 4);
    cfg.n_cond           = (uint32_t)num("dory2.loop_conditioning.hidden_size", 256);
    cfg.max_loops        = (uint32_t)num("dory2.loop_conditioning.max_loops", 4);
    cfg.adapter_rank     = (uint32_t)num("dory2.loop_adapter_rank", 256);
    cfg.pattern          = str("dory2.layer_pattern", "");
    const std::string cm = str("dory2.recurrent_kv_cache_mode", "per_loop");
    if (cm == "last_loop") cfg.kv_cache_mode = KvCacheMode::LastLoop;
    else if (cm == "per_loop") cfg.kv_cache_mode = KvCacheMode::PerLoop;
    else { err = "dory: invalid recurrent_kv_cache_mode '" + cm + "'"; return false; }

    cfg.ssm_d_conv       = (uint32_t)num("dory2.ssm.conv_kernel", 4);
    cfg.ssm_d_inner      = (uint32_t)num("dory2.ssm.inner_size", 3072);
    cfg.ssm_d_state      = (uint32_t)num("dory2.ssm.state_size", 64);
    cfg.ssm_dt_rank      = (uint32_t)num("dory2.ssm.time_step_rank", 96);
    cfg.ssm_n_group      = (uint32_t)num("dory2.ssm.group_count", 8);
    cfg.ssm_householder  = (uint32_t)num("dory2.ssm.householder_count", 3);

    // Read bool metadata dory2.loop_input_mixing directly from GGUF KV section (gguf_lite skips bool into meta_num or ignores)
    if (auto it = f.meta_num.find("dory2.loop_input_mixing"); it != f.meta_num.end()) {
        cfg.input_mixing = (it->second != 0.0);
    } else if (f.map != nullptr && f.file_bytes >= 24) {
        detail::GgufReader r{(const uint8_t*)f.map, (const uint8_t*)f.map + f.file_bytes};
        if (r.get<uint32_t>() == 0x46554747u && r.get<uint32_t>() == 3) {
            (void)r.get<uint64_t>();
            const uint64_t n_kv = r.get<uint64_t>();
            for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
                const std::string key = r.str();
                const uint32_t vt = r.get<uint32_t>();
                if (key == "dory2.loop_input_mixing" && vt == 7) {
                    cfg.input_mixing = (r.get<uint8_t>() != 0);
                    break;
                }
                r.skip(vt);
            }
        }
    }

    if (const auto* te = f.find("token_embd.weight"); te && te->shape.size() >= 2) {
        cfg.n_vocab = (uint32_t)te->shape[1];
    }

    // Validate architectural invariants
    if (cfg.n_input + cfg.n_recurrent + cfg.n_output != cfg.n_layer_physical) {
        err = "dory: n_input + n_recurrent + n_output != n_layer_physical";
        return false;
    }
    if (cfg.pattern.size() != cfg.n_layer_physical ||
        cfg.pattern.find_first_not_of("M*-") != std::string::npos) {
        err = "dory: invalid layer_pattern";
        return false;
    }
    if (!cfg.n_recurrent || !cfg.n_loops_default || !cfg.max_loops ||
        !cfg.n_cond || (cfg.n_cond & 1u) || cfg.n_cond > cfg.n_embd ||
        cfg.adapter_rank > cfg.n_embd) {
        err = "dory: invalid loop conditioning metadata";
        return false;
    }
    if (!cfg.n_head || !cfg.n_head_kv || (cfg.n_head % cfg.n_head_kv) != 0 ||
        !cfg.n_ff || !cfg.head_dim ||
        !cfg.ssm_dt_rank || !cfg.ssm_n_group || (cfg.ssm_dt_rank % cfg.ssm_n_group) != 0 ||
        !cfg.ssm_d_inner || (cfg.ssm_d_inner % cfg.ssm_dt_rank) != 0 ||
        !cfg.ssm_d_state || !cfg.ssm_householder || cfg.ssm_householder > 16u ||
        cfg.ssm_d_conv < 2u || !(cfg.rms_eps > 0.0f && std::isfinite(cfg.rms_eps))) {
        err = "dory: invalid attention/GDP dimensions";
        return false;
    }
    return true;
}

inline int sample_logits(const float* logits, uint32_t V, float temp, float top_p,
                         int top_k, float min_p, uint64_t& rng_state) {
    auto next_u01 = [&]() -> float {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        return (float)((rng_state >> 40) * (1.0 / 16777216.0));
    };
    if (temp <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = (int)i; }
        }
        return best;
    }
    const float inv_t = 1.0f / temp;
    float mx = -1e30f;
    for (uint32_t i = 0; i < V; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    // Keep candidates above a conservative cutoff for speed
    const int k_cap = (top_k > 0 && (uint32_t)top_k < V) ? top_k : 256;
    std::vector<std::pair<float, int>> cand;
    cand.reserve((size_t)std::min<uint32_t>(V, 1024u));
    const float lmin = (min_p > 0.0f) ? std::log(min_p) : -18.0f;
    const float thresh = mx + lmin * temp;
    for (uint32_t i = 0; i < V; ++i) {
        if (logits[i] >= thresh) cand.emplace_back(logits[i], (int)i);
    }
    if (cand.empty()) {
        int best = 0;
        for (uint32_t i = 1; i < V; ++i) if (logits[i] > logits[best]) best = (int)i;
        return best;
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    if ((int)cand.size() > k_cap && (top_k > 0 || top_p < 1.0f)) {
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
    }
    std::vector<float> probs(cand.size());
    double sum = 0.0;
    const float top_l = cand[0].first;
    for (size_t i = 0; i < cand.size(); ++i) {
        const float p = std::exp((cand[i].first - top_l) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0) return cand[0].second;
    for (float& p : probs) p = (float)(p / sum);
    if (min_p > 0.0f) {
        const float pmin = probs[0] * min_p;
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= pmin) ++keep;
        probs.resize(keep);
        cand.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        while (keep < probs.size()) {
            cum += probs[keep++];
            if (cum >= top_p) break;
        }
        probs.resize(keep);
        cand.resize(keep);
    }
    double norm = 0.0;
    for (float p : probs) norm += p;
    const double u = next_u01() * norm;
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (acc >= u) return cand[i].second;
    }
    return cand.back().second;
}

}  // namespace dory
