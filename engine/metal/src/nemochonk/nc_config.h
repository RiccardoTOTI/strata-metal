// engine/metal/src/nemochonk/nc_config.h - NemoChonk GGUF hyperparameter & layer-map parser.
// Reads nemochonk.* scalars and arrays straight from gguf::File::map without changing gguf_lite.cpp.
#pragma once

#include "gguf_lite.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nc {

struct LayerDesc {
    int index = 0;
    bool is_recr = false;       // true = Gated DeltaProduct, false = DSA MQA
    bool has_dense_ffn = false; // layers 0, 1, 38, 39
    bool has_moe = false;       // 28 Latent Shortcut MoE layers
    int moe_ord = -1;           // 0..27 ordinal inside ExpertStream
    int n_head_kv = 0;
    int n_ff = 0;
    int n_ff_exp = 0;
    std::string prefix;         // "blk.<index>."
};

struct Config {
    uint32_t n_layer = 40;
    uint32_t n_embd = 3072;
    uint32_t n_vocab = 262144;
    uint32_t n_head = 16;
    uint32_t head_dim_k = 256;
    uint32_t head_dim_v = 256;
    uint32_t idx_n_head = 4;
    uint32_t idx_head_dim = 128;
    uint32_t idx_top_k = 2048;
    uint32_t ssm_n_group = 24;
    uint32_t ssm_d_state = 128;
    uint32_t ssm_d_inner = 1536;
    uint32_t ssm_d_conv = 4;
    uint32_t ssm_r = 3;
    float ssm_decay_min = 0.0f;
    uint32_t hc_mult = 3;
    uint32_t n_expert = 512;
    uint32_t n_expert_used = 10;
    uint32_t moe_latent = 768;
    float expert_w_scale = 3.16f;
    bool expert_w_norm = true;
    bool router_bias_on_logits = false;
    float rms_eps = 1e-5f;
    float ln_eps = 1e-6f;
    float relu_clamp = 16.0f;

    std::vector<LayerDesc> layers;
    std::vector<std::string> moe_prefixes; // size = 28

    int n_moe_layers() const { return (int)moe_prefixes.size(); }
    int n_recr_layers() const {
        int c = 0;
        for (const auto& l : layers) if (l.is_recr) ++c;
        return c;
    }
    int n_attn_layers() const { return (int)n_layer - n_recr_layers(); }
};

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

inline bool load_config(const gguf::File& f, Config& cfg, std::string& err) {
    auto s_it = f.meta_str.find("general.architecture");
    if (s_it == f.meta_str.end() || s_it->second != "nemochonk") {
        err = "expected general.architecture=nemochonk";
        return false;
    }
    auto num = [&](const char* k, double def) -> double {
        auto it = f.meta_num.find(k);
        return it != f.meta_num.end() ? it->second : def;
    };
    cfg.n_layer       = (uint32_t)num("nemochonk.block_count", 40);
    cfg.n_embd        = (uint32_t)num("nemochonk.embedding_length", 3072);
    cfg.n_vocab       = (uint32_t)num("nemochonk.vocab_size", 262144);
    cfg.n_head        = (uint32_t)num("nemochonk.attention.head_count", 16);
    cfg.head_dim_k    = (uint32_t)num("nemochonk.attention.key_length", 256);
    cfg.head_dim_v    = (uint32_t)num("nemochonk.attention.value_length", 256);
    cfg.idx_n_head    = (uint32_t)num("nemochonk.attention.indexer.head_count", 4);
    cfg.idx_head_dim  = (uint32_t)num("nemochonk.attention.indexer.key_length", 128);
    cfg.idx_top_k     = (uint32_t)num("nemochonk.attention.indexer.top_k", 2048);
    cfg.ssm_n_group   = (uint32_t)num("nemochonk.ssm.group_count", 24);
    cfg.ssm_d_state   = (uint32_t)num("nemochonk.ssm.state_size", 128);
    cfg.ssm_d_inner   = (uint32_t)num("nemochonk.ssm.inner_size", 1536);
    cfg.ssm_d_conv    = (uint32_t)num("nemochonk.ssm.conv_kernel", 4);
    cfg.ssm_decay_min = (float)num("nemochonk.ssm.decay_min", 0.0);
    cfg.hc_mult       = (uint32_t)num("nemochonk.hyper_connection.count", 3);
    cfg.n_expert      = (uint32_t)num("nemochonk.expert_count", 512);
    cfg.n_expert_used = (uint32_t)num("nemochonk.expert_used_count", 10);
    cfg.moe_latent    = (uint32_t)num("nemochonk.moe_latent_size", 768);
    cfg.expert_w_scale = (float)num("nemochonk.expert_weights_scale", 3.16);
    cfg.expert_w_norm = num("nemochonk.expert_weights_norm", 1.0) != 0.0;
    cfg.rms_eps       = (float)num("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    cfg.ln_eps        = (float)num("nemochonk.attention.layer_norm_epsilon", 1e-6);

    if (auto it = f.meta_str.find("nemochonk.router_bias_space"); it != f.meta_str.end()) {
        cfg.router_bias_on_logits = (it->second == "logit");
    }

    // Parse per-layer arrays straight from the mmap header
    std::vector<int32_t> head_kv, ff_len, ff_exp;
    detail::GgufReader r{(const uint8_t*)f.map, (const uint8_t*)f.map + f.file_bytes};
    if (r.get<uint32_t>() != 0x46554747u || r.get<uint32_t>() != 3) {
        err = "invalid GGUF header";
        return false;
    }
    (void)r.get<uint64_t>(); // n_tensors
    const uint64_t n_kv = r.get<uint64_t>();
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t vt = r.get<uint32_t>();
        if (vt == 9 && (key == "nemochonk.attention.head_count_kv" ||
                        key == "nemochonk.feed_forward_length" ||
                        key == "nemochonk.expert_feed_forward_length")) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            auto arr = r.read_i32_arr(et, n);
            if (key == "nemochonk.attention.head_count_kv") head_kv = std::move(arr);
            else if (key == "nemochonk.feed_forward_length") ff_len = std::move(arr);
            else ff_exp = std::move(arr);
        } else {
            r.skip(vt);
        }
    }
    if (!r.ok || head_kv.size() < cfg.n_layer || ff_len.size() < cfg.n_layer || ff_exp.size() < cfg.n_layer) {
        err = "missing per-layer nemochonk metadata arrays";
        return false;
    }

    cfg.layers.clear();
    cfg.moe_prefixes.clear();
    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        LayerDesc l;
        l.index = (int)il;
        l.n_head_kv = head_kv[il];
        l.n_ff = ff_len[il];
        l.n_ff_exp = ff_exp[il];
        l.is_recr = (l.n_head_kv == 0);
        l.has_moe = (l.n_ff_exp > 0);
        l.has_dense_ffn = (!l.has_moe && l.n_ff > 0);
        l.prefix = "blk." + std::to_string(il) + ".";
        if (l.has_moe) {
            l.moe_ord = (int)cfg.moe_prefixes.size();
            cfg.moe_prefixes.push_back(l.prefix);
        }
        cfg.layers.push_back(std::move(l));
    }
    if (cfg.hc_mult != 3 || cfg.ssm_d_state != 128 || cfg.ssm_d_inner != 64u * cfg.ssm_n_group) {
        err = "unsupported NemoChonk shape for current Metal kernels";
        return false;
    }
    return true;
}

}  // namespace nc
