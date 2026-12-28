// engine/metal/src/nemochonk/nc_engine.cpp - Standalone Metal 4 NemoChonk-Nano-95B inference engine.

#include "nc_engine.h"

#include "engine/arena_budget.h"
#include "engine/sysmem.h"
#include "ref_quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sys/stat.h>
#include <unistd.h>

namespace nc {

namespace {

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

struct GdpStepArgs {
    uint32_t H, D, V, R, C, T, commit;
    float decay_min, l2_eps, out_scale;
};

struct DsaAttnArgs {
    uint32_t n_kv, pos0, top_k, use_topk, n_splits;
    float scale;
};

struct NcMoeArgs {
    uint32_t n_in, n_out, row_bytes, mat_off, top_k, layer_ord, n_exp, use_smap;
    uint64_t mat_stride;
    float relu_limit;
};

struct NcMoeGrpArgs {
    uint32_t n_in, n_out, row_bytes, mat_off, top_k, layer_ord, n_exp, use_smap, max_ent, pad;
    uint64_t mat_stride;
    float relu_limit;
};

struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct DqArgs   { uint32_t n_in, n_out, row_bytes, perm; };
struct GemmArgs { int M, N, K, pad; };

inline int xprep_plane(int t) {
    if (t == ref::Q2_0) return 1;
    if (t == ref::Q4_K || t == ref::Q5_K) return 2;
    if (t == ref::Q6_K || t == ref::Q3_K || t == ref::Q2_K) return 3;
    return 0;
}

inline int dq_unit(int t) {
    return (t == ref::Q2_0 || t == ref::NVFP4 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 ||
            t == ref::IQ3_XXS || t == ref::IQ2_XXS || t == ref::IQ2_XS || t == ref::IQ2_S ||
            t == ref::IQ1_M || t == ref::IQ1_S)
        ? 16 : 32;
}

const char* type_sfx_mv(int t) {
    switch (t) {
        case ref::F32:    return "f32";
        case ref::BF16:   return "bf16";
        case ref::Q8_0:   return "q80";
        case ref::Q4_K:   return "q4k";
        case ref::Q5_K:   return "q5k";
        case ref::Q6_K:   return "q6k";
        case ref::IQ4_XS: return "iq4xs";
        case ref::IQ1_S:  return "iq1s";
        case ref::IQ1_M:  return "iq1m";
        case ref::IQ2_XXS: return "iq2xxs";
        case ref::IQ2_XS:  return "iq2xs";
        case ref::IQ2_S:   return "iq2s";
        case ref::IQ3_XXS: return "iq3xxs";
        case ref::IQ3_S:   return "iq3s";
        default: return nullptr;
    }
}

const char* type_sfx_moe(int t) {
    switch (t) {
        case ref::IQ1_S:   return "iq1s";
        case ref::IQ1_M:   return "iq1m";
        case ref::IQ2_XXS: return "iq2xxs";
        case ref::IQ2_XS:  return "iq2xs";
        case ref::IQ2_S:   return "iq2s";
        case ref::IQ3_XXS: return "iq3xxs";
        case ref::IQ3_S:   return "iq3s";
        case ref::Q3_K:    return "q3k";
        case ref::Q4_K:    return "q4k";
        case ref::Q5_K:    return "q5k";
        case ref::Q6_K:    return "q6k";
        case ref::Q8_0:    return "q80";
        case ref::MXFP4:   return "mxfp4";
        default: return nullptr;
    }
}

const char* type_sfx_emb(int t) {
    switch (t) {
        case ref::Q4_K: return "q4k";
        case ref::Q5_K: return "q5k";
        case ref::Q6_K: return "q6k";
        case ref::Q8_0: return "q80";
        case ref::BF16: return "bf16";
        case ref::F32:  return "f32";
        default: return nullptr;
    }
}

inline int x16_kind(int t) {
    // Data-driven M4 Pro (Apple9) dispatch from nc_kbench2:
    // - Q8_0 (240 GB/s, prescaled 2^-7 in Dec16), IQ1_M (70 GB/s vs 58), IQ4_XS, Q2_0, Q2_K..Q6_K win on gemv16.
    // - IQ3_S/XXS, IQ2_S/XXS/XS, and BF16 are 16-24% faster on FP32 gemv (avoids Dec16 half4 unpack overhead).
    switch (t) {
        case ref::IQ4_XS: case ref::Q8_0: case ref::IQ1_M: return 0;
        case ref::Q2_0: return 1;
        case ref::Q2_K: case ref::Q3_K: case ref::Q4_K: case ref::Q5_K: case ref::Q6_K: return 2;
        default: return -1;
    }
}

// Host callback context for segmented run_graph_seg execution
struct CutCtx {
    mtl::Context* cx = nullptr;
    strata::metal_engine::ExpertStream* stream = nullptr;
    const int32_t* ids = nullptr;
    const float* pred_scores = nullptr; // optional [512] scores for next MoE layer read-ahead
    uint32_t* pend_mask = nullptr;      // [n_moe * top_k] for Split-MoE
    const int* ord_map = nullptr;       // cut s -> moe_ord
    uint32_t T = 1;
    uint32_t top_k = 10;
    int n_moe = 28;
    bool split_moe = false;
    double cut_total_ms = 0.0;
};

void at_moe_cut(void* user, int s) {
    auto* c = static_cast<CutCtx*>(user);
    const double t0 = now_ms();
    const int ord = c->ord_map[s];
    if (c->split_moe) {
        if ((s & 1) == 0) {
            const bool do_pred = (c->pred_scores != nullptr && ord + 1 < c->n_moe);
            c->stream->begin_layer(ord, 1, (int)c->top_k, c->ids,
                                   do_pred ? c->pred_scores : nullptr, nullptr,
                                   do_pred ? (ord + 1) : -1);
            uint32_t* pm = c->pend_mask + (size_t)ord * (size_t)c->top_k;
            for (uint32_t k = 0; k < c->top_k; ++k) {
                pm[k] = c->stream->pending(ord, c->ids[k]) ? 1u : 0u;
            }
            if (!c->stream->has_pending()) c->cx->seg_skip_next();
        } else {
            c->stream->finish_layer();
        }
    } else {
        const bool do_pred = (c->T == 1 && c->pred_scores != nullptr && ord + 1 < c->n_moe);
        c->stream->at_layer(ord, (int)c->T, (int)c->top_k, c->ids,
                            do_pred ? c->pred_scores : nullptr, nullptr,
                            do_pred ? (ord + 1) : -1);
    }
    c->cut_total_ms += now_ms() - t0;
}

}  // namespace

Engine::WeightRef Engine::wref(const std::string& name, bool required) const {
    const gguf::Tensor* t = gguf_.find(name);
    if (!t) {
        if (required) {
            std::fprintf(stderr, "strata-nemochonk: missing required tensor %s\n", name.c_str());
            std::exit(2);
        }
        return {};
    }
    WeightRef w;
    w.offset = t->offset;
    w.type = t->type;
    w.cols = t->shape.size() >= 1 ? (uint32_t)t->shape[0] : 1;
    w.rows = t->shape.size() >= 2 ? (uint32_t)t->shape[1] : 1;
    w.row_bytes = (uint32_t)ref::row_bytes(t->type, (int)w.cols);
    return w;
}

const mtl::Pipeline& Engine::mv_pipe(int t) {
    auto it = p_mv_.find(t);
    if (it != p_mv_.end()) return it->second;
    const char* sfx = type_sfx_mv(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported dense matvec type %d\n", t); std::exit(2); }
    auto [ins, _] = p_mv_.emplace(t, cx_.pipeline(lib_, std::string("nc_matvec_f32_") + sfx));
    return ins->second;
}

const mtl::Pipeline& Engine::gemv_pipe(int t, bool wide, int ntok) {
    const std::string name = "gemv_" + std::to_string(t) + (wide ? "_8_2_4_1" : "_32_1_4_1");
    const std::string key = name + "_t" + std::to_string(ntok);
    auto it = p_gemv_.find(key);
    if (it != p_gemv_.end()) return it->second;
    mtl::Constants c; c.i(0, ntok);
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_gemv_.emplace(key, cx_.pipeline(lib_dense_, name, c));
    return ins->second;
}

const mtl::Pipeline& Engine::gemv16_pipe(int t, int lpr, int nr, int sg, int ks, int ntok) {
    const std::string name = "gemv16_" + std::to_string(t) + "_" + std::to_string(lpr) + "_" +
                             std::to_string(nr) + "_" + std::to_string(sg) + "_" + std::to_string(ks);
    const std::string key = name + "_t" + std::to_string(ntok);
    auto it = p_gemv16_.find(key);
    if (it != p_gemv16_.end()) return it->second;
    mtl::Constants c; c.i(0, ntok);
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_gemv16_.emplace(key, cx_.pipeline(lib_dense_, name, c));
    return ins->second;
}

const mtl::Pipeline& Engine::dq_f16_pipe(int t) {
    auto it = p_dq_f16_.find(t);
    if (it != p_dq_f16_.end()) return it->second;
    auto [ins, _] = p_dq_f16_.emplace(t, cx_.pipeline(lib_dense_, "dq_f16_" + std::to_string(t)));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_up_d1_pipe(int t) {
    auto it = p_moe_up_d1_.find(t);
    if (it != p_moe_up_d1_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE up_d1 type %d\n", t); std::exit(2); }
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_moe_up_d1_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_up_relu2_d1_") + sfx, c));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_dn_part_pipe(int t) {
    auto it = p_moe_dn_part_.find(t);
    if (it != p_moe_dn_part_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE dn_part type %d\n", t); std::exit(2); }
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_moe_dn_part_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_down_part_") + sfx, c));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_up_grp_pipe(int t) {
    auto it = p_moe_up_grp_.find(t);
    if (it != p_moe_up_grp_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE up_grp type %d\n", t); std::exit(2); }
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_moe_up_grp_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_up_grouped_") + sfx, c));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_dn_grp_pipe(int t) {
    auto it = p_moe_dn_grp_.find(t);
    if (it != p_moe_dn_grp_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE dn_grp type %d\n", t); std::exit(2); }
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_moe_dn_grp_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_down_grouped_") + sfx, c));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_up_mm_pipe(int t) {
    auto it = p_moe_up_mm_.find(t);
    if (it != p_moe_up_mm_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE up_mm type %d\n", t); std::exit(2); }
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_moe_up_mm_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_up_mm_") + sfx, c));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_dn_mm_pipe(int t) {
    auto it = p_moe_dn_mm_.find(t);
    if (it != p_moe_dn_mm_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE dn_mm type %d\n", t); std::exit(2); }
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_moe_dn_mm_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_down_mm_") + sfx, c));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_up_pipe(int t) {
    auto it = p_moe_up_.find(t);
    if (it != p_moe_up_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE up type %d\n", t); std::exit(2); }
    auto [ins, _] = p_moe_up_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_up_relu2_") + sfx));
    return ins->second;
}

const mtl::Pipeline& Engine::moe_dn_pipe(int t) {
    auto it = p_moe_dn_.find(t);
    if (it != p_moe_dn_.end()) return it->second;
    const char* sfx = type_sfx_moe(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported MoE down type %d\n", t); std::exit(2); }
    auto [ins, _] = p_moe_dn_.emplace(t, cx_.pipeline(lib_, std::string("nc_moe_down_sum_") + sfx));
    return ins->second;
}

const mtl::Pipeline& Engine::emb_pipe(int t) {
    auto it = p_emb_.find(t);
    if (it != p_emb_.end()) return it->second;
    const char* sfx = type_sfx_emb(t);
    if (!sfx) { std::fprintf(stderr, "strata-nemochonk: unsupported embed type %d\n", t); std::exit(2); }
    auto [ins, _] = p_emb_.emplace(t, cx_.pipeline(lib_, std::string("nc_embed_init_") + sfx));
    return ins->second;
}

bool Engine::init(const EngineOpts& opts, std::string& err) {
    opts_ = opts;
    if (const char* ec = std::getenv("STRATA_METAL_PROMPT_CHUNK"); ec && *ec) {
        opts_.prompt_chunk = (uint32_t)std::max(1, std::atoi(ec));
    }
    if (const char* ef = std::getenv("STRATA_METAL_F16"); ef && *ef) {
        f16_decode_ = (std::atoi(ef) != 0);
    }
    if (const char* et = std::getenv("STRATA_METAL_CTAB"); et && *et) {
        use_ctab_ = (std::atoi(et) != 0);
    }
    if (const char* es = std::getenv("STRATA_METAL_SPLIT_MOE"); es && *es) {
        use_split_moe_ = (std::atoi(es) != 0);
    }
    if (const char* emm = std::getenv("STRATA_METAL_MOE_MM"); emm && *emm) {
        use_moe_mm_ = (std::atoi(emm) != 0);
    }
    if (const char* esp = std::getenv("STRATA_METAL_SPEC"); esp && *esp) {
        opts_.spec_k = std::atoi(esp);
    }
    opts_.spec_k = std::clamp(opts_.spec_k, 0, 7);
    if (const char* ew = std::getenv("STRATA_METAL_GEMV16_WIDE"); ew && *ew) {
        const int v = std::atoi(ew);
        if (v == 8 || v == 16) gemv16_wide_lpr_ = v;
    }
    if (const char* en = std::getenv("STRATA_METAL_NFCHECK"); en && *en && std::atoi(en) != 0) {
        opts_.nfcheck = true;
    }

    const double t0 = now_ms();
    if (!gguf_.open(opts_.model_path, err)) return false;
    if (!load_config(gguf_, cfg_, err)) return false;
    if (!tok_.load(gguf_, err)) return false;

    std::fprintf(stderr,
        "strata-nemochonk: loaded %s | %u layers (%d GDP + %d DSA, %d MoE) | vocab=%zu | max_ctx=%u | %.1f ms\n",
        opts_.model_path.c_str(), cfg_.n_layer, cfg_.n_recr_layers(), cfg_.n_attn_layers(),
        cfg_.n_moe_layers(), tok_.vocab_size(), opts_.max_ctx, now_ms() - t0);

    // Do NOT enable MTLResidencySet here: run_graph_seg never commits it, and committing lazy 128K KV /
    // b_scores_ buffers via fold_gdp()'s run_graph() wires >16 GiB into GPU residency on 24 GB Macs,
    // causing severe post-fold wired-memory stalls.
    std::fprintf(stderr, "strata-nemochonk: device=%s | RAM=%.1f GiB | working_set=%.1f GiB\n",
        cx_.device_name().c_str(),
        (double)cx_.physical_memory_bytes() / (1024.0 * 1024.0 * 1024.0),
        (double)cx_.recommended_working_set() / (1024.0 * 1024.0 * 1024.0));

    // Open ExpertStream over the 28 MoE ordinals (2-matrix mode: up + down)
    if (!stream_.open(gguf_, cfg_.moe_prefixes, err)) return false;
    stream_.set_ahead_before_wait(true);

    // Build list of routed expert tensor names to skip from dense_ buffer
    // Also keep uncompressed BF16/F32 token_embd.weight in the GGUF mmap (1.50 GiB saved in GPU RAM on ISTA).
    std::vector<std::string> skip;
    skip.reserve(cfg_.moe_prefixes.size() * 2 + 1);
    for (const auto& p : cfg_.moe_prefixes) {
        skip.push_back(p + "ffn_up_exps.weight");
        skip.push_back(p + "ffn_down_exps.weight");
    }
    tok_embd_mmap_ = false;
    tok_embd_file_off_ = 0;
    const bool mmap_emb_env = [] {
        const char* e = std::getenv("STRATA_METAL_MMAP_EMBD");
        return !(e && *e && std::atoi(e) == 0);
    }();
    if (mmap_emb_env && gguf_.map != nullptr) {
        if (const auto* te = gguf_.find("token_embd.weight");
            te && (te->type == ref::BF16 || te->type == ref::F32)) {
            tok_embd_mmap_ = true;
            tok_embd_file_off_ = te->offset;
            skip.push_back("token_embd.weight");
        }
    }

    // Record expert tensor quant types BEFORE load_dense rewrites offsets
    lw_.resize(cfg_.n_layer);
    moe_ord_to_layer_.assign(cfg_.n_moe_layers(), -1);
    for (const auto& l : cfg_.layers) {
        if (l.has_moe) {
            moe_ord_to_layer_[l.moe_ord] = (int)l.index;
            const auto* up = gguf_.find(l.prefix + "ffn_up_exps.weight");
            const auto* dn = gguf_.find(l.prefix + "ffn_down_exps.weight");
            lw_[l.index].up_exp_type = up->type;
            lw_[l.index].dn_exp_type = dn->type;
            lw_[l.index].up_exp_rb = (uint32_t)ref::row_bytes(up->type, (int)cfg_.moe_latent);
            lw_[l.index].dn_exp_rb = (uint32_t)ref::row_bytes(dn->type, (int)l.n_ff_exp);
        }
    }

    // Load dense trunk once into resident Metal buffer
    const double td = now_ms();
    if (!stream_.load_dense(gguf_, cx_, skip, dense_, err)) return false;
    std::fprintf(stderr, "strata-nemochonk: dense trunk=%.2f GiB in %.1f ms\n",
        (double)dense_.bytes / (1024.0 * 1024.0 * 1024.0), now_ms() - td);

    // Bind dense weight offsets
    w_tok_embd_ = wref("token_embd.weight");
    w_output_ = wref("output.weight");
    w_output_norm_ = wref("output_norm.weight");
    w_hc_head_read_ = wref("hc_head_read.weight");
    for (const auto& l : cfg_.layers) {
        auto& w = lw_[l.index];
        const std::string& p = l.prefix;
        w.attn_norm     = wref(p + "attn_norm.weight");
        w.hc_attn_read  = wref(p + "hc_attn_read.weight");
        w.hc_attn_write = wref(p + "hc_attn_write.weight");
        w.hc_attn_mix   = wref(p + "hc_attn_mix.weight");
        w.wq = wref(p + "attn_q.weight");
        w.wk = wref(p + "attn_k.weight");
        w.wv = wref(p + "attn_v.weight");
        w.wo = wref(p + "attn_output.weight");
        if (l.is_recr) {
            w.wg         = wref(p + "attn_gate.weight");
            w.ssm_conv1d = wref(p + "ssm_conv1d.weight");
            w.ssm_alpha  = wref(p + "ssm_alpha.weight");
            w.ssm_beta   = wref(p + "ssm_beta.weight");
            w.ssm_a      = wref(p + "ssm_a.weight");
            w.ssm_dt_b   = wref(p + "ssm_dt.bias");
            w.ssm_norm   = wref(p + "ssm_norm.weight");
        } else {
            w.idx_q_norm   = wref(p + "indexer.q_norm.weight");
            w.idx_q_norm_b = wref(p + "indexer.q_norm.bias");
            w.idx_k_norm   = wref(p + "indexer.k_norm.weight");
            w.idx_k_norm_b = wref(p + "indexer.k_norm.bias");
            w.idx_attn_q_b = wref(p + "indexer.attn_q_b.weight");
            w.idx_attn_k   = wref(p + "indexer.attn_k.weight");
            w.idx_proj     = wref(p + "indexer.proj.weight");
        }
        if (l.has_dense_ffn || l.has_moe) {
            w.ffn_norm     = wref(p + "ffn_norm.weight");
            w.hc_ffn_read  = wref(p + "hc_ffn_read.weight");
            w.hc_ffn_write = wref(p + "hc_ffn_write.weight");
            w.hc_ffn_mix   = wref(p + "hc_ffn_mix.weight");
        }
        if (l.has_dense_ffn) {
            w.ffn_up   = wref(p + "ffn_up.weight");
            w.ffn_down = wref(p + "ffn_down.weight");
        } else if (l.has_moe) {
            w.hc_moe_read      = wref(p + "hc_moe_read.weight");
            w.ffn_pre_exp_norm = wref(p + "ffn_pre_exp_norm.weight");
            w.ffn_gate_inp     = wref(p + "ffn_gate_inp.weight");
            w.ffn_exp_probs_b  = wref(p + "exp_probs_b.bias");
            w.ffn_latent_down  = wref(p + "ffn_latent_down.weight");
            w.ffn_latent_up    = wref(p + "ffn_latent_up.weight");
            w.ffn_routed_norm  = wref(p + "ffn_routed_norm.weight");
            w.ffn_up_shexp     = wref(p + "ffn_up_shexp.weight");
            w.ffn_down_shexp   = wref(p + "ffn_down_shexp.weight");
        }
    }

    // Optional REAP expert mask (file: 28 * 512 bytes, 0 = pruned, non-zero = active OR STRM header)
    mask_buf_ = cx_.alloc(cfg_.n_expert);
    std::memset(mask_buf_.ptr, 1, cfg_.n_expert);
    if (opts_.mask_path.empty()) {
        if (const char* em = std::getenv("STRATA_METAL_EXPERT_MASK"); em && *em) opts_.mask_path = em;
    }
    if (!opts_.mask_path.empty()) {
        FILE* fp = std::fopen(opts_.mask_path.c_str(), "rb");
        if (!fp) { err = "cannot open expert mask: " + opts_.mask_path; return false; }
        const size_t nbytes = (size_t)cfg_.n_moe_layers() * cfg_.n_expert;
        std::vector<uint8_t> raw(nbytes, 1);
        const size_t got = std::fread(raw.data(), 1, nbytes, fp);
        std::fclose(fp);
        if (got == nbytes) {
            std::vector<uint8_t> pruned(nbytes, 0);
            for (size_t i = 0; i < nbytes; ++i) pruned[i] = raw[i] == 0 ? 1 : 0;
            stream_.set_expert_mask(pruned);
            std::fprintf(stderr, "strata-nemochonk: loaded REAP mask %s\n", opts_.mask_path.c_str());
        }
    }

    // Allocate persistent GDP states (32 layers, ~25 MB) + lazy DSA FP16 KV caches (~1.25 GiB at 128K)
    gdp_ord_.assign(cfg_.n_layer, -1);
    dsa_ord_.assign(cfg_.n_layer, -1);
    const uint32_t C = cfg_.ssm_n_group * (cfg_.ssm_d_state + cfg_.ssm_r * (cfg_.ssm_d_state + 64u));
    for (const auto& l : cfg_.layers) {
        if (l.is_recr) {
            gdp_ord_[l.index] = (int)gdp_conv_.size();
            gdp_conv_.push_back(cx_.alloc((size_t)(cfg_.ssm_d_conv - 1) * C * sizeof(float)));
            gdp_state_.push_back(cx_.alloc((size_t)cfg_.ssm_n_group * 64u * cfg_.ssm_d_state * sizeof(float)));
        } else {
            dsa_ord_[l.index] = (int)dsa_k_.size();
            dsa_k_.push_back(cx_.alloc_lazy((size_t)opts_.max_ctx * cfg_.head_dim_k * sizeof(uint16_t)));
            dsa_v_.push_back(cx_.alloc_lazy((size_t)opts_.max_ctx * cfg_.head_dim_v * sizeof(uint16_t)));
            dsa_kidx_.push_back(cx_.alloc_lazy((size_t)opts_.max_ctx * cfg_.idx_head_dim * sizeof(uint16_t)));
        }
    }
    snaps_.clear();
    if (opts_.spec_k > 0) {
        const size_t max_vt = 8u;
        const size_t dq_v = (size_t)cfg_.ssm_n_group * cfg_.ssm_d_state;
        const size_t dk_v = (size_t)cfg_.ssm_r * dq_v;
        const size_t dv_v = (size_t)cfg_.ssm_r * cfg_.ssm_d_inner;
        const size_t n_gdp = gdp_conv_.size();
        v_q_.reserve(n_gdp); v_k_.reserve(n_gdp); v_v_.reserve(n_gdp);
        v_alpha_.reserve(n_gdp); v_beta_.reserve(n_gdp);
        for (size_t g = 0; g < n_gdp; ++g) {
            v_q_.push_back(cx_.alloc(max_vt * dq_v * 4u));
            v_k_.push_back(cx_.alloc(max_vt * dk_v * 4u));
            v_v_.push_back(cx_.alloc(max_vt * dv_v * 4u));
            v_alpha_.push_back(cx_.alloc(max_vt * cfg_.ssm_n_group * 4u));
            v_beta_.push_back(cx_.alloc(max_vt * cfg_.ssm_r * cfg_.ssm_n_group * 4u));
        }
    }

    // Size SSD-streaming expert arena cleanly using arena_budget.h
    double arena_gb = opts_.arena_gb;
    if (arena_gb < 0.0) {
        if (const char* ea = std::getenv("STRATA_METAL_ARENA_GB"); ea && *ea) arena_gb = std::atof(ea);
    }
    uint64_t budget = 0;
    if (arena_gb > 0.0) {
        budget = (uint64_t)(arena_gb * 1e9);
    } else {
        strata::metal_engine::ArenaMem m;
        m.phys = (double)cx_.physical_memory_bytes();
        m.working_set = (double)cx_.recommended_working_set();
        m.allocated = (double)cx_.allocated();
        m.available = strata::metal_engine::sys_avail(m.phys * 0.4);
        m.keep_gb = 7.0;
        const double cap = std::min(m.working_set - m.allocated - 2.0e9, m.phys - m.allocated - 7.5e9);
        const double max_auto = tok_embd_mmap_ ? 12.5e9 : 11.0e9;
        budget = (uint64_t)std::max(1.5e9, std::min(cap, max_auto));
    }
    const int min_slots = std::max(64, (int)std::min<uint32_t>(576, cfg_.n_expert));
    const double ta = now_ms();
    if (!stream_.make_arena(cx_, budget, opts_.profile_path, min_slots, err)) return false;
    std::fprintf(stderr, "strata-nemochonk: expert arena=%.2f GiB (min_slots=%d) in %.1f ms\n",
        (double)stream_.arena_used_bytes() / (1024.0 * 1024.0 * 1024.0), min_slots, now_ms() - ta);

    // Compile Metal libraries & core pipelines (reuses gemv.metal + dense_mm.metal unchanged!)
    lib_ = cx_.compile({"quant.metal", "nemochonk.metal"});
    lib_dense_ = cx_.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "gemv.metal"},
                             f16_decode_ ? "#define STRATA_METAL_F16 1\n" : "");
    p_xprep_           = cx_.pipeline(lib_dense_, "xprep", f16_decode_ ? mtl::Constants().b(25, true) : mtl::Constants());
    p_act_f16_         = cx_.pipeline(lib_dense_, "act_f16");
    p_gemm_f16_        = cx_.pipeline(lib_dense_, "gemm_f16_64_64_4");
    p_hc_rn_           = cx_.pipeline(lib_, "nc_hc_read_norm");
    p_hc_wm_           = cx_.pipeline(lib_, "nc_hc_write_mix");
    p_rmsnorm_         = cx_.pipeline(lib_, "nc_rmsnorm");
    p_layernorm_       = cx_.pipeline(lib_, "nc_layernorm");
    p_relu2_           = cx_.pipeline(lib_, "nc_relu2_clamp");
    p_add_             = cx_.pipeline(lib_, "nc_add_inplace");
    p_add_rms_         = cx_.pipeline(lib_, "nc_add_norm_rmsnorm");
    p_gdp_conv_        = cx_.pipeline(lib_, "nc_gdp_conv_silu");
    p_gdp_step_        = cx_.pipeline(lib_, "nc_gdp_step");
    p_gdp_step_v4_     = cx_.pipeline(lib_, "nc_gdp_step_v4");
    p_gdp_gn_          = cx_.pipeline(lib_, "nc_gdp_gate_norm");
    p_dsa_kv_          = cx_.pipeline(lib_, "nc_dsa_kv_append");
    p_dsa_score_       = cx_.pipeline(lib_, "nc_dsa_indexer_score");
    p_dsa_score_tiled_ = cx_.pipeline(lib_, "nc_dsa_indexer_score_tiled");
    p_dsa_topk_        = cx_.pipeline(lib_, "nc_dsa_topk");
    p_topk_zero_       = cx_.pipeline(lib_, "nc_dsa_topk_zero");
    p_topk_hist_       = cx_.pipeline(lib_, "nc_dsa_topk_hist12");
    p_topk_find_       = cx_.pipeline(lib_, "nc_dsa_topk_find12");
    p_topk_collect_    = cx_.pipeline(lib_, "nc_dsa_topk_collect12");
    p_topk_finish_     = cx_.pipeline(lib_, "nc_dsa_topk_finish12");
    p_dsa_attn_        = cx_.pipeline(lib_, "nc_dsa_mqa_attn");
    p_dsa_attn_fused_  = cx_.pipeline(lib_, "nc_dsa_mqa_attn_fused");
    p_dsa_merge_       = cx_.pipeline(lib_, "nc_dsa_mqa_merge");
    p_router_          = cx_.pipeline(lib_, "nc_router_sigmoid_topk");
    p_router_pred_     = cx_.pipeline(lib_, "nc_router_pred_scores");
    p_moe_reduce_      = cx_.pipeline(lib_, "nc_moe_reduce");
    p_moe_plan_        = cx_.pipeline(lib_, "nc_moe_plan");
    p_moe_combine_     = cx_.pipeline(lib_, "nc_moe_combine_grouped");

    // Pre-warm type-specialized pipelines
    auto warm_dense = [&](const WeightRef& w) {
        (void)mv_pipe(w.type);
        if (f16_decode_ && x16_kind(w.type) >= 0) {
            if (w.cols >= 6144u) (void)gemv16_pipe(w.type, 32, 1, 8, 2);
            else if (w.rows < 128u || w.type == ref::Q8_0 || w.type == ref::IQ1_M) (void)gemv16_pipe(w.type, 32, 1, 4, 1);
            else (void)gemv16_pipe(w.type, gemv16_wide_lpr_, 2, 4, 1);
        } else {
            (void)gemv_pipe(w.type, w.rows >= 128);
        }
        if (w.rows >= 32) (void)dq_f16_pipe(w.type);
    };
    if (tok_embd_mmap_) {
        std::fprintf(stderr, "strata-nemochonk: token_embd.weight kept in GGUF mmap (saved %.2f GiB GPU RAM)\n",
                     (double)w_tok_embd_.rows * (double)w_tok_embd_.row_bytes / (1024.0 * 1024.0 * 1024.0));
    } else {
        (void)emb_pipe(w_tok_embd_.type);
    }
    if (f16_decode_ && x16_kind(w_output_.type) >= 0) (void)gemv16_pipe(w_output_.type, gemv16_wide_lpr_, 2, 4, 1);
    else (void)gemv_pipe(w_output_.type, true);
    for (const auto& l : cfg_.layers) {
        const auto& w = lw_[l.index];
        warm_dense(w.wq); warm_dense(w.wk); warm_dense(w.wv); warm_dense(w.wo);
        if (l.is_recr) {
            warm_dense(w.wg); warm_dense(w.ssm_alpha); warm_dense(w.ssm_beta);
        } else {
            warm_dense(w.idx_attn_q_b); warm_dense(w.idx_attn_k); warm_dense(w.idx_proj);
        }
        if (l.has_dense_ffn) { warm_dense(w.ffn_up); warm_dense(w.ffn_down); }
        if (l.has_moe) {
            warm_dense(w.ffn_gate_inp);
            warm_dense(w.ffn_latent_down);
            warm_dense(w.ffn_latent_up);
            warm_dense(w.ffn_up_shexp);
            warm_dense(w.ffn_down_shexp);
            (void)moe_up_d1_pipe(w.up_exp_type);
            (void)moe_dn_part_pipe(w.dn_exp_type);
            (void)moe_up_grp_pipe(w.up_exp_type);
            (void)moe_dn_grp_pipe(w.dn_exp_type);
            if (use_moe_mm_) {
                (void)moe_up_mm_pipe(w.up_exp_type);
                (void)moe_dn_mm_pipe(w.dn_exp_type);
            }
        }
    }

    dummy_ = cx_.alloc(64);
    const size_t xp_plane_max = 8u * 12288u;
    b_xp_ = cx_.alloc((4u * xp_plane_max + xp_plane_max / 16u + (3u * xp_plane_max + 1u) / 2u) * 4u);
    b_topk_hist_ = cx_.alloc((size_t)8 * 4096 * 4);
    b_topk_meta_ = cx_.alloc((size_t)8 * 6 * 4);
    b_topk_ckey_ = cx_.alloc((size_t)8 * 32768 * 4);
    b_topk_cidx_ = cx_.alloc((size_t)8 * 32768 * 4);
    b_pend_ = cx_.alloc((size_t)std::max(1, cfg_.n_moe_layers()) * cfg_.n_expert_used * 4);
    b_pred_logits_ = cx_.alloc((size_t)cfg_.n_expert * 4);
    b_pred_scores_ = cx_.alloc((size_t)cfg_.n_expert * 4);
    const size_t logit_rows = opts_.spec_k > 0 ? (size_t)(opts_.spec_k + 1) : 1u;
    b_logits_ = cx_.alloc(logit_rows * (size_t)cfg_.n_vocab * sizeof(float));
    ensure_scratch(std::max<uint32_t>(opts_.spec_k > 0 ? 8u : 1u, opts_.prompt_chunk));
    reset_cache();
    if (const std::string ferr = cx_.set_seg_fill(1); !ferr.empty()) {
        std::fprintf(stderr, "strata-nemochonk: seg_fill disabled (%s)\n", ferr.c_str());
    }
    std::fprintf(stderr, "strata-nemochonk: opts f16_decode=%d ctab=%d split_moe=%d moe_mm=%d spec=%d gemv16_wide=%d prompt_chunk=%u\n",
                 (int)f16_decode_, (int)use_ctab_, (int)use_split_moe_, (int)use_moe_mm_, opts_.spec_k, gemv16_wide_lpr_, opts_.prompt_chunk);
    return true;
}

void Engine::ensure_scratch(uint32_t T) {
    if (T <= cap_T_) return;
    cap_T_ = T;
    const uint32_t D = cfg_.n_embd;
    const uint32_t C = cfg_.ssm_n_group * (cfg_.ssm_d_state + cfg_.ssm_r * (cfg_.ssm_d_state + 64u));
    const size_t part_rows = std::max<size_t>(16, (size_t)T * (T >= 16 ? 4u : 8u));

    b_toks_          = cx_.alloc((size_t)T * 4);
    b_streams_       = cx_.alloc((size_t)T * cfg_.hc_mult * D * 4);
    b_x_             = cx_.alloc((size_t)T * D * 4);
    b_x2_            = cx_.alloc((size_t)T * D * 4);
    b_routed_        = cx_.alloc((size_t)T * D * 4);
    b_q_             = cx_.alloc((size_t)T * std::max(cfg_.n_head * cfg_.head_dim_k, cfg_.ssm_n_group * cfg_.ssm_d_state) * 4);
    b_k_             = cx_.alloc((size_t)T * cfg_.ssm_r * cfg_.ssm_n_group * cfg_.ssm_d_state * 4);
    b_v_             = cx_.alloc((size_t)T * cfg_.ssm_r * cfg_.ssm_d_inner * 4);
    b_gate_          = cx_.alloc((size_t)T * cfg_.ssm_d_inner * 4);
    b_mixed_         = cx_.alloc((size_t)T * C * 4);
    b_alpha_         = cx_.alloc((size_t)T * cfg_.ssm_n_group * 4);
    b_beta_          = cx_.alloc((size_t)T * cfg_.ssm_r * cfg_.ssm_n_group * 4);
    b_gdp_y_         = cx_.alloc((size_t)T * cfg_.ssm_d_inner * 4);
    b_out_           = cx_.alloc((size_t)T * cfg_.n_head * cfg_.head_dim_v * 4);
    b_qidx_          = cx_.alloc((size_t)T * cfg_.idx_n_head * cfg_.idx_head_dim * 4);
    b_kidx_          = cx_.alloc((size_t)T * cfg_.idx_head_dim * 4);
    b_widx_          = cx_.alloc((size_t)T * cfg_.idx_n_head * 4);
    b_scores_        = cx_.alloc_lazy((size_t)T * opts_.max_ctx * 4);
    b_topk_          = cx_.alloc((size_t)T * cfg_.idx_top_k * 4);
    b_part_o_        = cx_.alloc(part_rows * cfg_.n_head * cfg_.head_dim_v * 4);
    b_part_m_        = cx_.alloc(part_rows * cfg_.n_head * 4);
    b_part_l_        = cx_.alloc(part_rows * cfg_.n_head * 4);
    b_ff_h_          = cx_.alloc((size_t)T * 12288u * 4);
    b_router_logits_ = cx_.alloc((size_t)T * cfg_.n_expert * 4);
    b_exp_ids_       = cx_.alloc((size_t)T * cfg_.n_expert_used * 4);
    b_exp_w_         = cx_.alloc((size_t)T * cfg_.n_expert_used * 4);
    b_lat_           = cx_.alloc((size_t)T * cfg_.moe_latent * 4);
    b_moe_h_         = cx_.alloc((size_t)T * cfg_.n_expert_used * 4096u * 4);
    b_moe_part_      = cx_.alloc((size_t)T * cfg_.n_expert_used * cfg_.moe_latent * 4);
    const uint32_t max_ent_alloc = T * cfg_.n_expert_used;
    const size_t max_tiles_alloc = (size_t)max_ent_alloc / 16u + cfg_.n_expert + 16u;
    b_moe_plan_      = cx_.alloc((size_t)(1026u + 3u * max_ent_alloc + 7u + 3u * max_tiles_alloc) * 4u);
    b_moe_y_         = cx_.alloc((size_t)T * cfg_.moe_latent * 4);
    b_shexp_h_       = cx_.alloc((size_t)T * 4096u * 4);
    b_shexp_y_       = cx_.alloc((size_t)T * D * 4);
    if (T >= 16) {
        if (!b_wh_.ptr) b_wh_ = cx_.alloc((size_t)12288u * 3072u * 2);
        b_xh_ = cx_.alloc((size_t)T * 12288u * 2);
    }
}

void Engine::reset_cache() {
    for (auto& b : gdp_conv_)  std::memset(b.ptr, 0, b.bytes);
    for (auto& b : gdp_state_) std::memset(b.ptr, 0, b.bytes);
    cached_tokens_.clear();
    snaps_.clear();
    drafter_.reset();
}

void Engine::push_gdp_snapshot(const int32_t* toks, size_t n) {
    GdpSnapshot snap;
    snap.tokens.assign(toks, toks + n);
    snap.conv.resize(gdp_conv_.size());
    snap.state.resize(gdp_state_.size());
    for (size_t i = 0; i < gdp_conv_.size(); ++i) {
        const size_t nc = gdp_conv_[i].bytes / 4;
        snap.conv[i].assign(gdp_conv_[i].as<float>(), gdp_conv_[i].as<float>() + nc);
        const size_t ns = gdp_state_[i].bytes / 4;
        snap.state[i].assign(gdp_state_[i].as<float>(), gdp_state_[i].as<float>() + ns);
    }
    snaps_.push_back(std::move(snap));
}

void Engine::restore_gdp_snapshot(const GdpSnapshot& snap) {
    for (size_t i = 0; i < gdp_conv_.size(); ++i) {
        std::memcpy(gdp_conv_[i].ptr, snap.conv[i].data(), gdp_conv_[i].bytes);
        std::memcpy(gdp_state_[i].ptr, snap.state[i].data(), gdp_state_[i].bytes);
    }
}

bool Engine::has_nonfinite(const float* p, size_t n) const {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return true;
    }
    return false;
}

void Engine::fold_gdp(uint32_t n_accept) {
    if (n_accept == 0u) return;
    const uint32_t dq = cfg_.ssm_n_group * cfg_.ssm_d_state;
    const uint32_t dk = cfg_.ssm_r * dq;
    const uint32_t dv = cfg_.ssm_r * cfg_.ssm_d_inner;
    const uint32_t C = dq + dk + dv;
    std::vector<mtl::Dispatch> fold_ds;
    fold_ds.reserve(gdp_conv_.size() * 2u);
    for (const auto& l : cfg_.layers) {
        if (!l.is_recr) continue;
        const auto& w = lw_[l.index];
        const int g_ord = gdp_ord_[l.index];
        {
            mtl::Dispatch d;
            d.p = &p_gdp_conv_; d.grid[0] = (C + 255u) / 256u; d.tg[0] = 256;
            uint32_t commit = 1u;
            d.args = {mtl::Arg::B(v_q_[g_ord]), mtl::Arg::B(v_k_[g_ord]), mtl::Arg::B(v_v_[g_ord]),
                      mtl::Arg::B(dense_, w.ssm_conv1d.offset), mtl::Arg::B(gdp_conv_[g_ord]),
                      mtl::Arg::B(b_mixed_), mtl::Arg::V(C), mtl::Arg::V(n_accept),
                      mtl::Arg::V(dq), mtl::Arg::V(dk), mtl::Arg::V(dv), mtl::Arg::V(commit)};
            fold_ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.p = &p_gdp_step_; d.grid[0] = cfg_.ssm_n_group; d.tg[0] = 128;
            GdpStepArgs ga{cfg_.ssm_n_group, cfg_.ssm_d_state, 64u, cfg_.ssm_r, C, n_accept, 1u,
                           cfg_.ssm_decay_min, 1e-6f, 1.0f / std::sqrt((float)cfg_.ssm_d_state)};
            d.args = {mtl::Arg::B(b_mixed_), mtl::Arg::B(v_alpha_[g_ord]), mtl::Arg::B(v_beta_[g_ord]),
                      mtl::Arg::B(dense_, w.ssm_a.offset), mtl::Arg::B(dense_, w.ssm_dt_b.offset),
                      mtl::Arg::B(gdp_state_[g_ord]), mtl::Arg::B(b_gdp_y_), mtl::Arg::V(ga)};
            fold_ds.push_back(std::move(d));
        }
    }
    cx_.run_graph(fold_ds);
}

void Engine::run_forward_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0, bool compute_logits,
                               bool commit_gdp, bool all_logits) {
    ensure_scratch(T);
    std::memcpy(b_toks_.ptr, tokens, (size_t)T * 4);

    const uint32_t D = cfg_.n_embd;
    const uint32_t dq = cfg_.ssm_n_group * cfg_.ssm_d_state;
    const uint32_t dk = cfg_.ssm_r * dq;
    const uint32_t dv = cfg_.ssm_r * cfg_.ssm_d_inner;
    const uint32_t C = dq + dk + dv;
    const uint32_t n_kv = pos0 + T;
    const uint32_t n_splits = (T == 1u) ? 16u : (T >= 16u ? 4u : 8u);
    const bool split_moe_on = (T == 1u && use_split_moe_);
    const float w_idx_scale = 1.0f / std::sqrt((float)(cfg_.idx_n_head * cfg_.idx_head_dim));
    const float mqa_scale = 1.0f / std::sqrt((float)cfg_.head_dim_k);

    std::vector<mtl::Dispatch> ds;
    ds.reserve(960);
    std::vector<int> cuts;
    std::vector<int> waits;
    std::vector<int> ord_map;
    cuts.reserve(cfg_.n_moe_layers() * 2);
    waits.reserve(cfg_.n_moe_layers() * 2);
    ord_map.reserve(cfg_.n_moe_layers() * 2);

    const bool use_gemv = (T <= 8u);
    const bool use_gemm = (T >= 16u);
    const mtl::Buffer* prep_buf = nullptr;
    uint32_t prep_k = 0;
    auto prep_x = [&](const mtl::Buffer& X, uint32_t K, uint64_t x_off = 0) {
        if (use_gemv) {
            mtl::Dispatch d;
            d.p = &p_xprep_;
            d.grid[0] = (T * (K / 16u) + 63u) / 64u;
            d.tg[0] = 64;
            d.args = {mtl::Arg::B(X, x_off), mtl::Arg::B(b_xp_), mtl::Arg::V(K), mtl::Arg::V(T)};
            ds.push_back(std::move(d));
            prep_buf = &X; prep_k = K;
        } else if (use_gemm) {
            mtl::Dispatch d;
            const uint32_t n = T * K;
            d.p = &p_act_f16_;
            d.grid[0] = (n + 255u) / 256u;
            d.tg[0] = 256;
            d.args = {mtl::Arg::B(X, x_off), mtl::Arg::B(b_xh_), mtl::Arg::V(n)};
            ds.push_back(std::move(d));
            prep_buf = &X; prep_k = K;
        }
    };

    auto add_mv = [&](const WeightRef& w, const mtl::Buffer& X, uint64_t x_off, const mtl::Buffer& Y, uint64_t y_off,
                      uint32_t rows = 0, bool barrier = true) {
        const uint32_t M = rows ? rows : w.rows;
        const uint32_t K = w.cols;
        if (use_gemv) {
            if (prep_buf != &X || prep_k != K) { prep_x(X, K, x_off); barrier = true; }
            const uint64_t plane = (uint64_t)T * (uint64_t)K;
            const uint64_t s16_off = 4u * plane * 4u;
            const int k16 = f16_decode_ ? x16_kind(w.type) : -1;
            if (k16 >= 0) {
                int lpr = 8, nr = (T == 1u ? 2 : 1), sg = 4, ks = 1;
                if (K >= 6144u) { lpr = 32; nr = 1; sg = 8; ks = 2; }
                else if (M < 128u || w.type == ref::Q8_0 || w.type == ref::IQ1_M) { lpr = 32; nr = 1; sg = 4; ks = 1; }
                else { lpr = gemv16_wide_lpr_; nr = (T == 1u ? 2 : 1); sg = 4; ks = 1; }
                const uint32_t rpt = (uint32_t)((sg / ks) * (32 / lpr) * nr);
                const uint64_t xh_off = (4u * plane + plane / 16u) * 4u + (uint64_t)k16 * plane * 2u;
                mtl::Dispatch d;
                d.p = &gemv16_pipe(w.type, lpr, nr, sg, ks, (int)T);
                d.grid[0] = (M + rpt - 1u) / rpt;
                d.grid[1] = 1;
                d.tg[0] = (uint32_t)sg * 32u;
                d.barrier = barrier;
                GemvArgs ga{K, M, T, w.row_bytes, K, M};
                d.args = {mtl::Arg::B(dense_, w.offset),
                          mtl::Arg::B(b_xp_, xh_off),
                          mtl::Arg::B(b_xp_, s16_off),
                          mtl::Arg::B(Y, y_off),
                          mtl::Arg::V(ga)};
                ds.push_back(std::move(d));
                return;
            }
            const bool wide = (M >= 128u);
            const int pl = xprep_plane(w.type);
            mtl::Dispatch d;
            d.p = &gemv_pipe(w.type, wide, (int)T);
            d.grid[0] = wide ? ((M + 31u) / 32u) : ((M + 3u) / 4u);
            d.grid[1] = 1;
            d.tg[0] = 128;
            d.barrier = barrier;
            GemvArgs ga{K, M, T, w.row_bytes, K, M};
            d.args = {mtl::Arg::B(dense_, w.offset),
                      mtl::Arg::B(b_xp_, (uint64_t)pl * plane * 4u),
                      mtl::Arg::B(b_xp_, s16_off),
                      mtl::Arg::B(Y, y_off),
                      mtl::Arg::V(ga)};
            ds.push_back(std::move(d));
            return;
        }
        if (use_gemm && M >= 32u) {
            if (prep_buf != &X || prep_k != K) prep_x(X, K, x_off);
            {
                mtl::Dispatch d;
                d.p = &dq_f16_pipe(w.type);
                d.grid[0] = (K / (uint32_t)dq_unit(w.type) + 63u) / 64u;
                d.grid[1] = M;
                d.tg[0] = 64;
                DqArgs dqa{K, M, w.row_bytes, 0u};
                d.args = {mtl::Arg::B(dense_, w.offset), mtl::Arg::B(b_wh_), mtl::Arg::V(dqa)};
                ds.push_back(std::move(d));
            }
            {
                mtl::Dispatch d;
                d.p = &p_gemm_f16_;
                d.grid[0] = (M + 63u) / 64u;
                d.grid[1] = (T + 63u) / 64u;
                d.tg[0] = 128;
                GemmArgs ga{(int)T, (int)M, (int)K, 0};
                d.args = {mtl::Arg::B(b_xh_), mtl::Arg::B(b_wh_), mtl::Arg::B(Y, y_off), mtl::Arg::V(ga)};
                ds.push_back(std::move(d));
            }
            return;
        }
        mtl::Dispatch d;
        d.p = &mv_pipe(w.type);
        d.grid[0] = (M + 3u) / 4u;
        d.grid[1] = T;
        d.tg[0] = 128;
        d.args = {mtl::Arg::B(dense_, w.offset), mtl::Arg::B(X, x_off), mtl::Arg::B(Y, y_off),
                  mtl::Arg::V(M), mtl::Arg::V(K), mtl::Arg::V(w.row_bytes)};
        ds.push_back(std::move(d));
    };

    // 1. Embedding lookup -> 3-stream Wide Residual
    if (tok_embd_mmap_) {
        const uint8_t* base = static_cast<const uint8_t*>(gguf_.map) + tok_embd_file_off_;
        float* dst = b_streams_.as<float>();
        const uint32_t S = cfg_.hc_mult;
        const uint64_t rb = (uint64_t)w_tok_embd_.row_bytes;
        if (w_tok_embd_.type == ref::BF16) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t tok = std::min<uint32_t>((uint32_t)std::max(0, tokens[t]), w_tok_embd_.rows - 1u);
                const uint16_t* row = reinterpret_cast<const uint16_t*>(base + (uint64_t)tok * rb);
                float* s0 = dst + (size_t)t * S * D;
                float* s1 = s0 + D;
                float* s2 = s1 + D;
                for (uint32_t d = 0; d < D; ++d) {
                    const uint32_t bits = (uint32_t)row[d] << 16;
                    float val;
                    std::memcpy(&val, &bits, 4);
                    s0[d] = val;
                    s1[d] = val;
                    s2[d] = val;
                }
            }
        } else {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t tok = std::min<uint32_t>((uint32_t)std::max(0, tokens[t]), w_tok_embd_.rows - 1u);
                const float* row = reinterpret_cast<const float*>(base + (uint64_t)tok * rb);
                float* s0 = dst + (size_t)t * S * D;
                std::memcpy(s0, row, (size_t)D * 4);
                std::memcpy(s0 + D, row, (size_t)D * 4);
                std::memcpy(s0 + 2u * D, row, (size_t)D * 4);
            }
        }
    } else {
        mtl::Dispatch d;
        d.p = &emb_pipe(w_tok_embd_.type);
        d.grid[0] = (D + 255u) / 256u;
        d.grid[1] = T;
        d.tg[0] = 256;
        d.args = {mtl::Arg::B(dense_, w_tok_embd_.offset), mtl::Arg::B(b_toks_), mtl::Arg::B(b_streams_),
                  mtl::Arg::V(D), mtl::Arg::V(T)};
        ds.push_back(std::move(d));
    }

    // 2. All 40 layers
    for (const auto& l : cfg_.layers) {
        const auto& w = lw_[l.index];

        // Wide Residual read for mixer input (b_x_)
        {
            mtl::Dispatch d;
            d.p = &p_hc_rn_; d.grid[0] = T; d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_streams_), mtl::Arg::B(dense_, w.hc_attn_read.offset),
                      mtl::Arg::B(dense_, w.attn_norm.offset), mtl::Arg::B(b_x_),
                      mtl::Arg::V(D), mtl::Arg::V(cfg_.rms_eps)};
            ds.push_back(std::move(d));
            if (prep_buf == &b_x_) prep_buf = nullptr;
        }
        // Latent Shortcut MoE reads pre-mixer state directly -> route & SIGNAL host BEFORE the mixer!
        if (l.has_moe) {
            {
                mtl::Dispatch d;
                d.p = &p_hc_rn_; d.grid[0] = T; d.tg[0] = 256;
                d.barrier = !use_gemv;
                d.args = {mtl::Arg::B(b_streams_), mtl::Arg::B(dense_, w.hc_moe_read.offset),
                          mtl::Arg::B(dense_, w.ffn_pre_exp_norm.offset), mtl::Arg::B(b_routed_),
                          mtl::Arg::V(D), mtl::Arg::V(cfg_.rms_eps)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_routed_) prep_buf = nullptr;
            }
            add_mv(w.ffn_gate_inp, b_routed_, 0, b_router_logits_, 0);
            const bool do_pred = (T == 1u && stream_.ahead1() > 0 && l.moe_ord + 1 < cfg_.n_moe_layers());
            if (do_pred) {
                const auto& nw = lw_[moe_ord_to_layer_[l.moe_ord + 1]];
                add_mv(nw.ffn_gate_inp, b_routed_, 0, b_pred_logits_, 0, 0, false);
            }
            {
                mtl::Dispatch d;
                d.p = &p_router_; d.grid[0] = T; d.tg[0] = 256;
                uint32_t um = use_mask_ ? 1u : 0u;
                d.args = {mtl::Arg::B(b_router_logits_), mtl::Arg::B(dense_, w.ffn_exp_probs_b.offset),
                          mtl::Arg::B(mask_buf_), mtl::Arg::B(b_exp_ids_), mtl::Arg::B(b_exp_w_),
                          mtl::Arg::V(cfg_.n_expert), mtl::Arg::V(cfg_.n_expert_used),
                          mtl::Arg::V(um), mtl::Arg::V(cfg_.expert_w_scale)};
                ds.push_back(std::move(d));
            }
            if (do_pred) {
                const auto& nw = lw_[moe_ord_to_layer_[l.moe_ord + 1]];
                mtl::Dispatch d;
                d.p = &p_router_pred_;
                d.grid[0] = (cfg_.n_expert + 255u) / 256u;
                d.tg[0] = 256;
                d.barrier = false;
                uint32_t um = use_mask_ ? 1u : 0u;
                d.args = {mtl::Arg::B(b_pred_logits_), mtl::Arg::B(dense_, nw.ffn_exp_probs_b.offset),
                          mtl::Arg::B(mask_buf_), mtl::Arg::B(b_pred_scores_),
                          mtl::Arg::V(cfg_.n_expert), mtl::Arg::V(um)};
                ds.push_back(std::move(d));
            }
            // EARLY CUT: GPU signals host to stream layer l's experts RIGHT NOW, then overlaps
            // latent_down + moe_plan + entire GDP/DSA mixer + shared expert with the SSD I/O!
            cuts.push_back((int)ds.size());
            ord_map.push_back(l.moe_ord);

            add_mv(w.ffn_latent_down, b_routed_, 0, b_lat_, 0);
            if (T >= 2u) {
                const uint32_t max_ent = T * cfg_.n_expert_used;
                const uint32_t up_gx = ((uint32_t)l.n_ff_exp + 63u) / 64u;
                const uint32_t dn_gx = (cfg_.moe_latent + 63u) / 64u;
                mtl::Dispatch d;
                d.p = &p_moe_plan_; d.grid[0] = 1; d.tg[0] = 512;
                d.args = {mtl::Arg::B(b_exp_ids_), mtl::Arg::B(b_exp_w_), mtl::Arg::B(b_moe_plan_),
                          mtl::Arg::V(T), mtl::Arg::V(cfg_.n_expert_used), mtl::Arg::V(cfg_.n_expert),
                          mtl::Arg::V(max_ent), mtl::Arg::V(up_gx), mtl::Arg::V(dn_gx)};
                ds.push_back(std::move(d));
            }
        }

        if (l.is_recr) {
            const int g_ord = gdp_ord_[l.index];
            const bool save_v = (!commit_gdp && !v_q_.empty());
            const mtl::Buffer& q_dst = save_v ? v_q_[g_ord] : b_q_;
            const mtl::Buffer& k_dst = save_v ? v_k_[g_ord] : b_k_;
            const mtl::Buffer& v_dst = save_v ? v_v_[g_ord] : b_v_;
            const mtl::Buffer& a_dst = save_v ? v_alpha_[g_ord] : b_alpha_;
            const mtl::Buffer& b_dst = save_v ? v_beta_[g_ord] : b_beta_;
            add_mv(w.wq, b_x_, 0, q_dst, 0);
            add_mv(w.wk, b_x_, 0, k_dst, 0, 0, !use_gemv);
            add_mv(w.wv, b_x_, 0, v_dst, 0, 0, !use_gemv);
            add_mv(w.wg, b_x_, 0, b_gate_, 0, 0, !use_gemv);
            add_mv(w.ssm_alpha, b_x_, 0, a_dst, 0, 0, !use_gemv);
            add_mv(w.ssm_beta, b_x_, 0, b_dst, 0, 0, !use_gemv);

            {
                mtl::Dispatch d;
                d.p = &p_gdp_conv_; d.grid[0] = (C + 255u) / 256u; d.tg[0] = 256;
                uint32_t commit = commit_gdp ? 1u : 0u;
                d.args = {mtl::Arg::B(q_dst), mtl::Arg::B(k_dst), mtl::Arg::B(v_dst),
                          mtl::Arg::B(dense_, w.ssm_conv1d.offset), mtl::Arg::B(gdp_conv_[g_ord]),
                          mtl::Arg::B(b_mixed_), mtl::Arg::V(C), mtl::Arg::V(T),
                          mtl::Arg::V(dq), mtl::Arg::V(dk), mtl::Arg::V(dv), mtl::Arg::V(commit)};
                ds.push_back(std::move(d));
            }
            if (T >= 16u) {
                mtl::Dispatch d;
                d.p = &p_gdp_step_v4_; d.grid[0] = cfg_.ssm_n_group; d.grid[1] = 4; d.tg[0] = 128;
                GdpStepArgs ga{cfg_.ssm_n_group, cfg_.ssm_d_state, 64u, cfg_.ssm_r, C, T, commit_gdp ? 1u : 0u,
                               cfg_.ssm_decay_min, 1e-6f, 1.0f / std::sqrt((float)cfg_.ssm_d_state)};
                d.args = {mtl::Arg::B(b_mixed_), mtl::Arg::B(a_dst), mtl::Arg::B(b_dst),
                          mtl::Arg::B(dense_, w.ssm_a.offset), mtl::Arg::B(dense_, w.ssm_dt_b.offset),
                          mtl::Arg::B(gdp_state_[g_ord]), mtl::Arg::B(b_gdp_y_), mtl::Arg::V(ga)};
                ds.push_back(std::move(d));
            } else {
                mtl::Dispatch d;
                d.p = &p_gdp_step_; d.grid[0] = cfg_.ssm_n_group; d.tg[0] = 128;
                GdpStepArgs ga{cfg_.ssm_n_group, cfg_.ssm_d_state, 64u, cfg_.ssm_r, C, T, commit_gdp ? 1u : 0u,
                               cfg_.ssm_decay_min, 1e-6f, 1.0f / std::sqrt((float)cfg_.ssm_d_state)};
                d.args = {mtl::Arg::B(b_mixed_), mtl::Arg::B(a_dst), mtl::Arg::B(b_dst),
                          mtl::Arg::B(dense_, w.ssm_a.offset), mtl::Arg::B(dense_, w.ssm_dt_b.offset),
                          mtl::Arg::B(gdp_state_[g_ord]), mtl::Arg::B(b_gdp_y_), mtl::Arg::V(ga)};
                ds.push_back(std::move(d));
            }
            {
                mtl::Dispatch d;
                d.p = &p_gdp_gn_; d.grid[0] = T * cfg_.ssm_n_group; d.tg[0] = 64;
                uint32_t H = cfg_.ssm_n_group, V = 64u;
                d.args = {mtl::Arg::B(b_gdp_y_), mtl::Arg::B(b_gate_), mtl::Arg::B(dense_, w.ssm_norm.offset),
                          mtl::Arg::B(b_out_), mtl::Arg::V(H), mtl::Arg::V(V), mtl::Arg::V(cfg_.rms_eps)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_out_) prep_buf = nullptr;
            }
            add_mv(w.wo, b_out_, 0, b_x2_, 0);
        } else {
            const int d_ord = dsa_ord_[l.index];
            add_mv(w.wq, b_x_, 0, b_q_, 0);
            add_mv(w.wk, b_x_, 0, b_k_, 0, 0, !use_gemv);
            add_mv(w.wv, b_x_, 0, b_v_, 0, 0, !use_gemv);
            add_mv(w.idx_attn_k, b_x_, 0, b_kidx_, 0, 0, !use_gemv);
            const bool use_topk = (n_kv > cfg_.idx_top_k);
            if (use_topk) {
                // Run idx_proj as a sibling wave BEFORE overwriting b_xp_/b_xh_ with b_x2_
                add_mv(w.idx_proj, b_x_, 0, b_widx_, 0, 0, !use_gemv);
            }
            {
                mtl::Dispatch d;
                d.p = &p_dsa_kv_; d.grid[0] = T; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_k_), mtl::Arg::B(b_v_), mtl::Arg::B(b_kidx_),
                          mtl::Arg::B(dense_, w.idx_k_norm.offset), mtl::Arg::B(dense_, w.idx_k_norm_b.offset),
                          mtl::Arg::B(dsa_k_[d_ord]), mtl::Arg::B(dsa_v_[d_ord]), mtl::Arg::B(dsa_kidx_[d_ord]),
                          mtl::Arg::V(pos0), mtl::Arg::V(cfg_.ln_eps)};
                ds.push_back(std::move(d));
            }
            if (use_topk) {
                {
                    mtl::Dispatch d;
                    d.p = &p_layernorm_; d.grid[0] = T; d.tg[0] = 256;
                    d.barrier = !use_gemv;
                    d.args = {mtl::Arg::B(b_x_), mtl::Arg::B(dense_, w.idx_q_norm.offset),
                              mtl::Arg::B(dense_, w.idx_q_norm_b.offset), mtl::Arg::B(b_x2_),
                              mtl::Arg::V(D), mtl::Arg::V(cfg_.ln_eps)};
                    ds.push_back(std::move(d));
                    if (prep_buf == &b_x2_) prep_buf = nullptr;
                }
                add_mv(w.idx_attn_q_b, b_x2_, 0, b_qidx_, 0);
                if (T >= 8u) {
                    mtl::Dispatch d;
                    d.p = &p_dsa_score_tiled_;
                    d.grid[0] = (n_kv + 63u) / 64u;
                    d.grid[1] = (T + 7u) / 8u;
                    d.tg[0] = 64;
                    d.args = {mtl::Arg::B(b_qidx_), mtl::Arg::B(dsa_kidx_[d_ord]), mtl::Arg::B(b_widx_),
                              mtl::Arg::B(b_scores_), mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(T), mtl::Arg::V(w_idx_scale)};
                    ds.push_back(std::move(d));
                } else {
                    mtl::Dispatch d;
                    d.p = &p_dsa_score_; d.grid[0] = (n_kv + 255u) / 256u; d.grid[1] = T; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_qidx_), mtl::Arg::B(dsa_kidx_[d_ord]), mtl::Arg::B(b_widx_),
                              mtl::Arg::B(b_scores_), mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(w_idx_scale)};
                    ds.push_back(std::move(d));
                }
                if (T <= 8u) {
                    const uint32_t max_cand = 32768u;
                    {
                        mtl::Dispatch d;
                        d.p = &p_topk_zero_; d.grid[0] = 16; d.grid[1] = T; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_topk_hist_), mtl::Arg::B(b_topk_meta_)};
                        ds.push_back(std::move(d));
                    }
                    {
                        mtl::Dispatch d;
                        d.p = &p_topk_hist_; d.grid[0] = 32; d.grid[1] = T; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_scores_), mtl::Arg::B(b_topk_), mtl::Arg::B(b_topk_hist_),
                                  mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(cfg_.idx_top_k)};
                        ds.push_back(std::move(d));
                    }
                    {
                        mtl::Dispatch d;
                        d.p = &p_topk_find_; d.grid[0] = T; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_topk_hist_), mtl::Arg::B(b_topk_meta_),
                                  mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(cfg_.idx_top_k)};
                        ds.push_back(std::move(d));
                    }
                    {
                        mtl::Dispatch d;
                        d.p = &p_topk_collect_; d.grid[0] = 32; d.grid[1] = T; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_scores_), mtl::Arg::B(b_topk_), mtl::Arg::B(b_topk_meta_),
                                  mtl::Arg::B(b_topk_ckey_), mtl::Arg::B(b_topk_cidx_),
                                  mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(max_cand)};
                        ds.push_back(std::move(d));
                    }
                    {
                        mtl::Dispatch d;
                        d.p = &p_topk_finish_; d.grid[0] = T; d.tg[0] = 256;
                        d.args = {mtl::Arg::B(b_scores_), mtl::Arg::B(b_topk_), mtl::Arg::B(b_topk_meta_),
                                  mtl::Arg::B(b_topk_ckey_), mtl::Arg::B(b_topk_cidx_),
                                  mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(cfg_.idx_top_k), mtl::Arg::V(max_cand)};
                        ds.push_back(std::move(d));
                    }
                } else {
                    mtl::Dispatch d;
                    d.p = &p_dsa_topk_; d.grid[0] = T; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_scores_), mtl::Arg::B(b_topk_),
                              mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(cfg_.idx_top_k)};
                    ds.push_back(std::move(d));
                }
            }
            {
                mtl::Dispatch d;
                d.p = &p_dsa_attn_fused_; d.grid[0] = n_splits; d.grid[1] = T; d.tg[0] = 256;
                DsaAttnArgs da{n_kv, pos0, cfg_.idx_top_k, use_topk ? 1u : 0u, n_splits, mqa_scale};
                d.args = {mtl::Arg::B(b_q_), mtl::Arg::B(dsa_k_[d_ord]), mtl::Arg::B(dsa_v_[d_ord]),
                          mtl::Arg::B(b_topk_), mtl::Arg::B(b_part_o_), mtl::Arg::B(b_part_m_),
                          mtl::Arg::B(b_part_l_), mtl::Arg::V(da)};
                ds.push_back(std::move(d));
            }
            {
                mtl::Dispatch d;
                d.p = &p_dsa_merge_; d.grid[0] = T * cfg_.n_head; d.tg[0] = 32;
                d.args = {mtl::Arg::B(b_part_o_), mtl::Arg::B(b_part_m_), mtl::Arg::B(b_part_l_),
                          mtl::Arg::B(b_out_), mtl::Arg::V(n_splits)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_out_) prep_buf = nullptr;
            }
            add_mv(w.wo, b_out_, 0, b_x2_, 0);
        }

        // Wide Residual write back after mixer
        {
            mtl::Dispatch d;
            d.p = &p_hc_wm_; d.grid[0] = (D + 255u) / 256u; d.grid[1] = T; d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_streams_), mtl::Arg::B(dense_, w.hc_attn_mix.offset),
                      mtl::Arg::B(dense_, w.hc_attn_write.offset), mtl::Arg::B(b_x2_),
                      mtl::Arg::V(D), mtl::Arg::V(T)};
            ds.push_back(std::move(d));
        }

        // FFN / MoE sublayer
        if (l.has_dense_ffn) {
            {
                mtl::Dispatch d;
                d.p = &p_hc_rn_; d.grid[0] = T; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_streams_), mtl::Arg::B(dense_, w.hc_ffn_read.offset),
                          mtl::Arg::B(dense_, w.ffn_norm.offset), mtl::Arg::B(b_x_),
                          mtl::Arg::V(D), mtl::Arg::V(cfg_.rms_eps)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_x_) prep_buf = nullptr;
            }
            add_mv(w.ffn_up, b_x_, 0, b_ff_h_, 0);
            {
                mtl::Dispatch d;
                const uint32_t n = T * (uint32_t)l.n_ff;
                d.p = &p_relu2_; d.grid[0] = (n + 255u) / 256u; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_ff_h_), mtl::Arg::B(b_ff_h_), mtl::Arg::V(n), mtl::Arg::V(cfg_.relu_clamp)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_ff_h_) prep_buf = nullptr;
            }
            add_mv(w.ffn_down, b_ff_h_, 0, b_x2_, 0);
            {
                mtl::Dispatch d;
                d.p = &p_hc_wm_; d.grid[0] = (D + 255u) / 256u; d.grid[1] = T; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_streams_), mtl::Arg::B(dense_, w.hc_ffn_mix.offset),
                          mtl::Arg::B(dense_, w.hc_ffn_write.offset), mtl::Arg::B(b_x2_),
                          mtl::Arg::V(D), mtl::Arg::V(T)};
                ds.push_back(std::move(d));
            }
        } else if (l.has_moe) {
            {
                mtl::Dispatch d;
                d.p = &p_hc_rn_; d.grid[0] = T; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_streams_), mtl::Arg::B(dense_, w.hc_ffn_read.offset),
                          mtl::Arg::B(dense_, w.ffn_norm.offset), mtl::Arg::B(b_x_),
                          mtl::Arg::V(D), mtl::Arg::V(cfg_.rms_eps)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_x_) prep_buf = nullptr;
            }
            // Shared expert still overlaps with the SSD I/O started at the pre-mixer cut!
            add_mv(w.ffn_up_shexp, b_x_, 0, b_shexp_h_, 0);
            {
                mtl::Dispatch d;
                const uint32_t n = T * (uint32_t)l.n_ff_exp;
                d.p = &p_relu2_; d.grid[0] = (n + 255u) / 256u; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_shexp_h_), mtl::Arg::B(b_shexp_h_), mtl::Arg::V(n), mtl::Arg::V(cfg_.relu_clamp)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_shexp_h_) prep_buf = nullptr;
            }
            add_mv(w.ffn_down_shexp, b_shexp_h_, 0, b_shexp_y_, 0);

            // WAIT: stall here ONLY if ExpertStream hasn't finished streaming layer l's experts yet!
            waits.push_back((int)ds.size());

            const uint32_t FF = (uint32_t)l.n_ff_exp;
            const uint32_t up_off = (uint32_t)stream_.up_in_slot(l.moe_ord);
            const uint32_t dn_off = (uint32_t)stream_.down_in_slot(l.moe_ord);
            if (T == 1u && split_moe_on) {
                const uint64_t pend_off = (uint64_t)l.moe_ord * cfg_.n_expert_used * 4u;
                const uint32_t pm_hit = 0u, pm_miss = 1u;
                NcMoeArgs ma_u{cfg_.moe_latent, FF, w.up_exp_rb, up_off, cfg_.n_expert_used,
                               (uint32_t)l.moe_ord, cfg_.n_expert, 1u, 0ul, cfg_.relu_clamp};
                NcMoeArgs ma_d{FF, cfg_.moe_latent, w.dn_exp_rb, dn_off, cfg_.n_expert_used,
                               (uint32_t)l.moe_ord, cfg_.n_expert, 1u, 0ul, cfg_.relu_clamp};
                // Pass 1: resident hits ONLY (overlaps with in-flight SSD reads!)
                {
                    mtl::Dispatch d;
                    d.p = &moe_up_d1_pipe(w.up_exp_type);
                    d.grid[0] = (FF + 31u) / 32u; d.grid[1] = cfg_.n_expert_used; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_exp_ids_),
                              mtl::Arg::B(b_lat_), mtl::Arg::B(b_moe_h_), mtl::Arg::V(ma_u),
                              mtl::Arg::B(b_pend_, pend_off), mtl::Arg::V(pm_hit)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &moe_dn_part_pipe(w.dn_exp_type);
                    d.grid[0] = (cfg_.moe_latent + 15u) / 16u; d.grid[1] = cfg_.n_expert_used; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_exp_ids_),
                              mtl::Arg::B(b_exp_w_), mtl::Arg::B(b_moe_h_), mtl::Arg::B(b_moe_part_), mtl::Arg::V(ma_d),
                              mtl::Arg::B(b_pend_, pend_off), mtl::Arg::V(pm_hit)};
                    ds.push_back(std::move(d));
                }
                // Cut 2*ord+1 (finish): wait for pending SSD reads (skipped via seg_skip_next when 0 misses!)
                cuts.push_back((int)ds.size());
                waits.push_back((int)ds.size());
                ord_map.push_back(l.moe_ord);
                // Pass 2: missing experts ONLY
                {
                    mtl::Dispatch d;
                    d.p = &moe_up_d1_pipe(w.up_exp_type);
                    d.grid[0] = (FF + 31u) / 32u; d.grid[1] = cfg_.n_expert_used; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_exp_ids_),
                              mtl::Arg::B(b_lat_), mtl::Arg::B(b_moe_h_), mtl::Arg::V(ma_u),
                              mtl::Arg::B(b_pend_, pend_off), mtl::Arg::V(pm_miss)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &moe_dn_part_pipe(w.dn_exp_type);
                    d.grid[0] = (cfg_.moe_latent + 15u) / 16u; d.grid[1] = cfg_.n_expert_used; d.tg[0] = 128;
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_exp_ids_),
                              mtl::Arg::B(b_exp_w_), mtl::Arg::B(b_moe_h_), mtl::Arg::B(b_moe_part_), mtl::Arg::V(ma_d),
                              mtl::Arg::B(b_pend_, pend_off), mtl::Arg::V(pm_miss)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &p_moe_reduce_;
                    d.grid[0] = (cfg_.moe_latent + 255u) / 256u; d.grid[1] = 1; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_moe_part_), mtl::Arg::B(b_moe_y_),
                              mtl::Arg::V(cfg_.moe_latent), mtl::Arg::V(cfg_.n_expert_used)};
                    ds.push_back(std::move(d));
                }
            } else if (T == 1u) {
                const uint32_t pm_all = 2u;
                {
                    mtl::Dispatch d;
                    d.p = &moe_up_d1_pipe(w.up_exp_type);
                    d.grid[0] = (FF + 31u) / 32u; d.grid[1] = cfg_.n_expert_used; d.tg[0] = 128;
                    NcMoeArgs ma{cfg_.moe_latent, FF, w.up_exp_rb, up_off, cfg_.n_expert_used,
                                 (uint32_t)l.moe_ord, cfg_.n_expert, 1u, 0ul, cfg_.relu_clamp};
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_exp_ids_),
                              mtl::Arg::B(b_lat_), mtl::Arg::B(b_moe_h_), mtl::Arg::V(ma),
                              mtl::Arg::B(b_pend_), mtl::Arg::V(pm_all)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &moe_dn_part_pipe(w.dn_exp_type);
                    d.grid[0] = (cfg_.moe_latent + 15u) / 16u; d.grid[1] = cfg_.n_expert_used; d.tg[0] = 128;
                    NcMoeArgs ma{FF, cfg_.moe_latent, w.dn_exp_rb, dn_off, cfg_.n_expert_used,
                                 (uint32_t)l.moe_ord, cfg_.n_expert, 1u, 0ul, cfg_.relu_clamp};
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_exp_ids_),
                              mtl::Arg::B(b_exp_w_), mtl::Arg::B(b_moe_h_), mtl::Arg::B(b_moe_part_), mtl::Arg::V(ma),
                              mtl::Arg::B(b_pend_), mtl::Arg::V(pm_all)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &p_moe_reduce_;
                    d.grid[0] = (cfg_.moe_latent + 255u) / 256u; d.grid[1] = 1; d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_moe_part_), mtl::Arg::B(b_moe_y_),
                              mtl::Arg::V(cfg_.moe_latent), mtl::Arg::V(cfg_.n_expert_used)};
                    ds.push_back(std::move(d));
                }
            } else if (T >= 16u && use_moe_mm_) {
                const uint32_t max_ent = T * cfg_.n_expert_used;
                const size_t tile_base = (size_t)(1026u + 3u * max_ent);
                {
                    mtl::Dispatch d;
                    d.p = &moe_up_mm_pipe(w.up_exp_type);
                    d.indirect = &b_moe_plan_;
                    d.ind_off = tile_base * 4u;
                    d.tg[0] = 128;
                    NcMoeGrpArgs ga{cfg_.moe_latent, FF, w.up_exp_rb, up_off, cfg_.n_expert_used,
                                    (uint32_t)l.moe_ord, cfg_.n_expert, 1u, max_ent, 0u, 0ul, cfg_.relu_clamp};
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_moe_plan_),
                              mtl::Arg::B(b_lat_), mtl::Arg::B(b_moe_h_), mtl::Arg::V(ga)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &moe_dn_mm_pipe(w.dn_exp_type);
                    d.indirect = &b_moe_plan_;
                    d.ind_off = (tile_base + 3u) * 4u;
                    d.tg[0] = 128;
                    NcMoeGrpArgs ga{FF, cfg_.moe_latent, w.dn_exp_rb, dn_off, cfg_.n_expert_used,
                                    (uint32_t)l.moe_ord, cfg_.n_expert, 1u, max_ent, 0u, 0ul, cfg_.relu_clamp};
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_moe_plan_),
                              mtl::Arg::B(b_moe_h_), mtl::Arg::B(b_moe_part_), mtl::Arg::V(ga)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &p_moe_combine_;
                    d.grid[0] = (cfg_.moe_latent + 255u) / 256u;
                    d.grid[1] = T;
                    d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_moe_plan_), mtl::Arg::B(b_moe_part_), mtl::Arg::B(b_moe_y_),
                              mtl::Arg::V(cfg_.moe_latent), mtl::Arg::V(cfg_.n_expert_used), mtl::Arg::V(max_ent)};
                    ds.push_back(std::move(d));
                }
            } else {
                const uint32_t max_ent = T * cfg_.n_expert_used;
                {
                    mtl::Dispatch d;
                    d.p = &moe_up_grp_pipe(w.up_exp_type);
                    d.grid[0] = (FF + 15u) / 16u;
                    d.grid[1] = cfg_.n_expert;
                    d.tg[0] = 128;
                    NcMoeGrpArgs ga{cfg_.moe_latent, FF, w.up_exp_rb, up_off, cfg_.n_expert_used,
                                    (uint32_t)l.moe_ord, cfg_.n_expert, 1u, max_ent, 0u, 0ul, cfg_.relu_clamp};
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_moe_plan_),
                              mtl::Arg::B(b_lat_), mtl::Arg::B(b_moe_h_), mtl::Arg::V(ga)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &moe_dn_grp_pipe(w.dn_exp_type);
                    d.grid[0] = (cfg_.moe_latent + 15u) / 16u;
                    d.grid[1] = cfg_.n_expert;
                    d.tg[0] = 128;
                    NcMoeGrpArgs ga{FF, cfg_.moe_latent, w.dn_exp_rb, dn_off, cfg_.n_expert_used,
                                    (uint32_t)l.moe_ord, cfg_.n_expert, 1u, max_ent, 0u, 0ul, cfg_.relu_clamp};
                    d.args = {mtl::Arg::B(stream_.chunk(0)), mtl::Arg::B(stream_.chunk(1)),
                              mtl::Arg::B(stream_.chunk(2)), mtl::Arg::B(stream_.chunk(3)),
                              mtl::Arg::B(stream_.smap()), mtl::Arg::B(b_moe_plan_),
                              mtl::Arg::B(b_moe_h_), mtl::Arg::B(b_moe_part_), mtl::Arg::V(ga)};
                    ds.push_back(std::move(d));
                }
                {
                    mtl::Dispatch d;
                    d.p = &p_moe_combine_;
                    d.grid[0] = (cfg_.moe_latent + 255u) / 256u;
                    d.grid[1] = T;
                    d.tg[0] = 256;
                    d.args = {mtl::Arg::B(b_moe_plan_), mtl::Arg::B(b_moe_part_), mtl::Arg::B(b_moe_y_),
                              mtl::Arg::V(cfg_.moe_latent), mtl::Arg::V(cfg_.n_expert_used), mtl::Arg::V(max_ent)};
                    ds.push_back(std::move(d));
                }
            }
            {
                mtl::Dispatch d;
                d.p = &p_rmsnorm_; d.grid[0] = T; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_moe_y_), mtl::Arg::B(dense_, w.ffn_routed_norm.offset),
                          mtl::Arg::B(b_moe_y_), mtl::Arg::V(cfg_.moe_latent), mtl::Arg::V(cfg_.rms_eps)};
                ds.push_back(std::move(d));
                if (prep_buf == &b_moe_y_) prep_buf = nullptr;
            }
            add_mv(w.ffn_latent_up, b_moe_y_, 0, b_x2_, 0);
            {
                mtl::Dispatch d;
                const uint32_t n = T * D;
                d.p = &p_add_; d.grid[0] = (n + 255u) / 256u; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_x2_), mtl::Arg::B(b_shexp_y_), mtl::Arg::V(n)};
                ds.push_back(std::move(d));
            }
            {
                mtl::Dispatch d;
                d.p = &p_hc_wm_; d.grid[0] = (D + 255u) / 256u; d.grid[1] = T; d.tg[0] = 256;
                d.args = {mtl::Arg::B(b_streams_), mtl::Arg::B(dense_, w.hc_ffn_mix.offset),
                          mtl::Arg::B(dense_, w.hc_ffn_write.offset), mtl::Arg::B(b_x2_),
                          mtl::Arg::V(D), mtl::Arg::V(T)};
                ds.push_back(std::move(d));
            }
        }
    }

    // 3. Final head read + norm + LM head
    //    Normally computes only the last token row (all_logits=false); speculative verify sets all_logits=true (T=2..8).
    if (compute_logits) {
        const uint32_t n_lm = (all_logits && T <= 8u) ? T : 1u;
        const uint64_t stream_off = (n_lm == 1u)
            ? ((uint64_t)(T - 1u) * (uint64_t)cfg_.hc_mult * D * sizeof(float))
            : 0ul;
        {
            mtl::Dispatch d;
            d.p = &p_hc_rn_; d.grid[0] = n_lm; d.tg[0] = 256;
            d.args = {mtl::Arg::B(b_streams_, stream_off), mtl::Arg::B(dense_, w_hc_head_read_.offset),
                      mtl::Arg::B(dense_, w_output_norm_.offset), mtl::Arg::B(b_x_),
                      mtl::Arg::V(D), mtl::Arg::V(cfg_.rms_eps)};
            ds.push_back(std::move(d));
        }
        {
            mtl::Dispatch d;
            d.p = &p_xprep_;
            d.grid[0] = (n_lm * (D / 16u) + 63u) / 64u;
            d.tg[0] = 64;
            d.args = {mtl::Arg::B(b_x_), mtl::Arg::B(b_xp_), mtl::Arg::V(D), mtl::Arg::V(n_lm)};
            ds.push_back(std::move(d));
        }
        {
            const uint64_t plane = (uint64_t)n_lm * (uint64_t)w_output_.cols;
            const uint64_t s16_off = 4u * plane * 4u;
            const int k16 = f16_decode_ ? x16_kind(w_output_.type) : -1;
            mtl::Dispatch d;
            if (k16 >= 0) {
                const int lpr = gemv16_wide_lpr_, nr = (n_lm == 1u ? 2 : 1), sg = 4, ks = 1;
                const uint32_t rpt = (uint32_t)((sg / ks) * (32 / lpr) * nr);
                const uint64_t xh_off = (4u * plane + plane / 16u) * 4u + (uint64_t)k16 * plane * 2u;
                d.p = &gemv16_pipe(w_output_.type, lpr, nr, sg, ks, (int)n_lm);
                d.grid[0] = (w_output_.rows + rpt - 1u) / rpt;
                d.grid[1] = 1;
                d.tg[0] = (uint32_t)sg * 32u;
                GemvArgs ga{w_output_.cols, w_output_.rows, n_lm, w_output_.row_bytes, w_output_.cols, w_output_.rows};
                d.args = {mtl::Arg::B(dense_, w_output_.offset),
                          mtl::Arg::B(b_xp_, xh_off),
                          mtl::Arg::B(b_xp_, s16_off),
                          mtl::Arg::B(b_logits_),
                          mtl::Arg::V(ga)};
            } else {
                const int pl = xprep_plane(w_output_.type);
                d.p = &gemv_pipe(w_output_.type, true, (int)n_lm);
                d.grid[0] = (w_output_.rows + 31u) / 32u;
                d.grid[1] = 1;
                d.tg[0] = 128;
                GemvArgs ga{w_output_.cols, w_output_.rows, n_lm, w_output_.row_bytes, w_output_.cols, w_output_.rows};
                d.args = {mtl::Arg::B(dense_, w_output_.offset),
                          mtl::Arg::B(b_xp_, (uint64_t)pl * plane * 4u),
                          mtl::Arg::B(b_xp_, s16_off),
                          mtl::Arg::B(b_logits_),
                          mtl::Arg::V(ga)};
            }
            ds.push_back(std::move(d));
        }
    }

    CutCtx cc;
    cc.cx = &cx_;
    cc.stream = &stream_;
    cc.ids = b_exp_ids_.as<int32_t>();
    cc.pred_scores = (T == 1u) ? b_pred_scores_.as<float>() : nullptr;
    cc.pend_mask = b_pend_.as<uint32_t>();
    cc.ord_map = ord_map.data();
    cc.T = T;
    cc.top_k = cfg_.n_expert_used;
    cc.n_moe = cfg_.n_moe_layers();
    cc.split_moe = split_moe_on;
    const double wall0 = now_ms();
    cx_.run_graph_seg(ds, cuts, waits, at_moe_cut, &cc);
    const double wall_ms = now_ms() - wall0;
    prof_.moe_stream_ms += cc.cut_total_ms;
    if (T == 1) prof_.decode_steps++;
    else prof_.prefill_tokens += T;
    (void)wall_ms;
}

const float* Engine::forward(const int32_t* tokens, uint32_t n, uint32_t pos0, bool compute_logits, std::string& err) {
    if (pos0 + n > opts_.max_ctx) {
        err = "context window exceeded";
        return nullptr;
    }
    const uint32_t ch = std::max<uint32_t>(1, opts_.prompt_chunk);
    uint32_t done = 0;
    while (done < n) {
        const uint32_t cur = std::min(ch, n - done);
        const bool last = (done + cur == n);
        run_forward_chunk(tokens + done, cur, pos0 + done, compute_logits && last);
        done += cur;
    }
    if (compute_logits && opts_.nfcheck && has_nonfinite(b_logits_.as<float>(), cfg_.n_vocab)) {
        err = "non-finite logit detected (NFCHECK)";
        return nullptr;
    }
    return compute_logits ? b_logits_.as<float>() : nullptr;
}

int32_t Engine::sample(const float* logits, float temp, float top_p, float min_p, uint64_t& rng_state) const {
    return sample_logits(logits, (int)cfg_.n_vocab, temp, top_p, min_p, rng_state);
}

std::vector<int32_t> Engine::generate(const std::vector<int32_t>& prompt, int max_new_tokens,
                                      float temp, float top_p, float min_p, uint64_t seed,
                                      const std::function<bool(int32_t)>& on_token,
                                      GenStats& stats, std::string& err) {
    stats = GenStats{};
    stats.prompt_tokens = (int)prompt.size();
    if (prompt.empty()) { err = "empty prompt"; return {}; }

    // Prefix cache reuse: longest exact match across saved GDP snapshots
    uint32_t cached = 0;
    const GdpSnapshot* best_snap = nullptr;
    for (const auto& s : snaps_) {
        if (s.tokens.empty() || s.tokens.size() >= prompt.size()) continue;
        if (best_snap && s.tokens.size() <= best_snap->tokens.size()) continue;
        if (std::equal(s.tokens.begin(), s.tokens.end(), prompt.begin())) {
            best_snap = &s;
        }
    }
    if (best_snap) {
        restore_gdp_snapshot(*best_snap);
        cached = (uint32_t)best_snap->tokens.size();
        cached_tokens_ = best_snap->tokens;
    } else {
        reset_cache();
    }

    stats.cached_tokens = (int)cached;
    stats.new_prompt_tokens = (int)prompt.size() - (int)cached;

    const double tp0 = now_ms();
    const float* logits = forward(prompt.data() + cached, (uint32_t)stats.new_prompt_tokens, cached, true, err);
    stats.prompt_ms = now_ms() - tp0;
    if (!logits) return {};
    stats.prefill_tok_s = stats.prompt_ms > 0.0 ? (1000.0 * stats.new_prompt_tokens / stats.prompt_ms) : 0.0;

    cached_tokens_ = prompt;
    snaps_.clear();
    push_gdp_snapshot(prompt.data(), prompt.size());

    std::vector<int32_t> gen;
    gen.reserve((size_t)std::max(1, max_new_tokens));
    uint64_t rng = seed * 0x9E3779B97F4A7C15ull + 1;
    uint32_t pos = (uint32_t)prompt.size();

    const bool use_spec = (opts_.spec_k > 0 && temp <= 0.0f);
    const double td0 = now_ms();
    if (!use_spec) {
        for (int step = 0; step < max_new_tokens; ++step) {
            const int32_t tok = sample(logits, temp, top_p, min_p, rng);
            gen.push_back(tok);
            cached_tokens_.push_back(tok);
            if (on_token && !on_token(tok)) break;
            if (tok == tok_.eos_id) break;
            if (step + 1 >= max_new_tokens || pos >= opts_.max_ctx) break;
            logits = forward(&tok, 1, pos++, true, err);
            if (!logits) return gen;
        }
    } else {
        drafter_.sync(cached_tokens_);
        int32_t next_tok = sample(logits, 0.0f, top_p, 0.0f, rng);
        std::vector<int32_t> verify_toks;
        verify_toks.reserve(8);
        bool stopped = false;
        while (!stopped) {
            // Emit the already-verified next token
            gen.push_back(next_tok);
            cached_tokens_.push_back(next_tok);
            if (on_token && !on_token(next_tok)) break;
            if (next_tok == tok_.eos_id) break;
            if ((int)gen.size() >= max_new_tokens || pos >= opts_.max_ctx) break;

            const size_t rem_gen = (size_t)(max_new_tokens - (int)gen.size());
            const size_t rem_ctx = (pos + 1u < opts_.max_ctx) ? (size_t)(opts_.max_ctx - pos - 1u) : 0u;
            const size_t max_d = std::min({(size_t)opts_.spec_k, rem_gen, rem_ctx});
            const size_t K = (max_d > 0) ? drafter_.propose(cached_tokens_, max_d, tok_.eos_id, draft_buf_) : 0u;

            if (K == 0u) {
                logits = forward(&next_tok, 1, pos++, true, err);
                if (!logits) return gen;
                next_tok = sample(logits, 0.0f, top_p, 0.0f, rng);
            } else {
                const uint32_t T = (uint32_t)(1u + K);
                verify_toks.resize(T);
                verify_toks[0] = next_tok;
                for (size_t i = 0; i < K; ++i) verify_toks[i + 1] = draft_buf_[i];

                run_forward_chunk(verify_toks.data(), T, pos, true, /*commit_gdp=*/false, /*all_logits=*/true);
                const float* L = b_logits_.as<float>();
                if (opts_.nfcheck && has_nonfinite(L, (size_t)T * cfg_.n_vocab)) {
                    err = "non-finite logit detected (NFCHECK)";
                    return gen;
                }

                size_t accepted = 0;
                int32_t bonus = 0;
                for (size_t i = 0; i < (size_t)T; ++i) {
                    const int32_t pred = sample(L + i * cfg_.n_vocab, 0.0f, top_p, 0.0f, rng);
                    if (i < K) {
                        if (pred == draft_buf_[i]) ++accepted;
                        else { bonus = pred; break; }
                    } else {
                        bonus = pred;
                    }
                }
                const uint32_t n_commit = (uint32_t)(1u + accepted);
                fold_gdp(n_commit);
                pos += n_commit;
                prof_.spec_rounds++;
                prof_.spec_drafted += K;
                prof_.spec_accepted += accepted;
                prof_.decode_steps++;

                for (size_t i = 0; i < accepted; ++i) {
                    const int32_t dt = draft_buf_[i];
                    gen.push_back(dt);
                    cached_tokens_.push_back(dt);
                    if (on_token && !on_token(dt)) { stopped = true; break; }
                    if (dt == tok_.eos_id || (int)gen.size() >= max_new_tokens || pos >= opts_.max_ctx) {
                        stopped = true;
                        break;
                    }
                }
                next_tok = bonus;
            }
        }
    }
    stats.decode_ms = now_ms() - td0;
    stats.completion_tokens = (int)gen.size();
    stats.decode_tok_s = stats.decode_ms > 0.0 ? (1000.0 * stats.completion_tokens / stats.decode_ms) : 0.0;
    // Save optional post-decode snapshot at exact evaluated token count `pos`, keeping snaps_[0] (prompt-end) intact.
    if (pos > (uint32_t)prompt.size() && pos <= (uint32_t)cached_tokens_.size()) {
        push_gdp_snapshot(cached_tokens_.data(), pos);
    }
    return gen;
}

void Engine::print_profile() const {
    const auto& st = cx_.seg_timing();
    std::fprintf(stderr,
        "[profile] steps=%llu prefill_tok=%llu | seg: cb=%llu enc=%llu cut=%llu | "
        "encode=%.1fms commit=%.1fms spin=%.1fms cut=%.1fms wait=%.1fms gpu=%.1fms | "
        "stream: hit=%.1f%% arena_hit=%.1f%% miss=%llu pre_hit=%llu late=%llu wait=%.1fms host=%.1fms read=%.2fGB\n",
        (unsigned long long)prof_.decode_steps,
        (unsigned long long)prof_.prefill_tokens,
        (unsigned long long)st.n_cb, (unsigned long long)st.n_enc, (unsigned long long)st.n_cut,
        st.encode_ms, st.commit_ms, st.spin_ms, st.cut_ms, st.wait_ms, st.gpu_ms,
        stream_.byte_hit_rate() * 100.0, stream_.arena_byte_hit_rate() * 100.0,
        (unsigned long long)stream_.misses(), (unsigned long long)stream_.prefetch_hits(),
        (unsigned long long)stream_.prefetch_late(),
        stream_.wait_ms(), stream_.host_ms(), (double)stream_.bytes_read() / 1e9);
    if (prof_.spec_rounds > 0) {
        const double acc_rate = 100.0 * (double)prof_.spec_accepted / (double)std::max<uint64_t>(1, prof_.spec_drafted);
        const double mean_tok = (double)(prof_.spec_rounds + prof_.spec_accepted) / (double)prof_.spec_rounds;
        std::fprintf(stderr,
            "[profile] spec: rounds=%llu drafted=%llu accepted=%llu acc_rate=%.1f%% mean_tok/step=%.2f\n",
            (unsigned long long)prof_.spec_rounds,
            (unsigned long long)prof_.spec_drafted,
            (unsigned long long)prof_.spec_accepted,
            acc_rate, mean_tok);
    }
}

bool Engine::pack_experts_strx(const std::string& gguf_path, const std::string& out_path, std::string& err) {
    gguf::File f;
    if (!f.open(gguf_path, err)) return false;
    Config cfg;
    if (!load_config(f, cfg, err)) return false;
    const int nl = cfg.n_moe_layers();
    const uint32_t ne = cfg.n_expert;

    const int in_fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (in_fd < 0) { err = "cannot open input GGUF"; return false; }
    const std::string tmp = out_path + ".tmp";
    const int out_fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) { ::close(in_fd); err = "cannot create " + tmp; return false; }

    struct stat st{};
    ::fstat(in_fd, &st);
    const uint64_t hdr_bytes = 64 + (uint64_t)nl * 4 * 8;
    std::vector<uint8_t> hdr(hdr_bytes, 0);
    std::memcpy(hdr.data(), "STRX", 4);
    uint32_t ver = 1, unl = (uint32_t)nl;
    uint64_t src_sz = (uint64_t)st.st_size;
    std::memcpy(hdr.data() + 4, &ver, 4);
    std::memcpy(hdr.data() + 8, &unl, 4);
    std::memcpy(hdr.data() + 12, &ne, 4);
    std::memcpy(hdr.data() + 16, &src_sz, 8);

    uint64_t cur = (hdr_bytes + 4095ul) & ~4095ul;
    std::vector<uint64_t> tbl((size_t)nl * 4, 0);
    std::vector<uint8_t> buf;
    for (int l = 0; l < nl; ++l) {
        const auto* u = f.find(cfg.moe_prefixes[l] + "ffn_up_exps.weight");
        const auto* d = f.find(cfg.moe_prefixes[l] + "ffn_down_exps.weight");
        if (!u || !d) { ::close(in_fd); ::close(out_fd); err = "missing expert tensor"; return false; }
        const uint64_t gs = 0, us = u->bytes / ne, ds = d->bytes / ne;
        tbl[l * 4 + 0] = cur;
        tbl[l * 4 + 1] = gs;
        tbl[l * 4 + 2] = us;
        tbl[l * 4 + 3] = ds;
        buf.resize(us + ds);
        for (uint32_t e = 0; e < ne; ++e) {
            if (::pread(in_fd, buf.data(), us, (off_t)(u->offset + (uint64_t)e * us)) != (ssize_t)us ||
                ::pread(in_fd, buf.data() + us, ds, (off_t)(d->offset + (uint64_t)e * ds)) != (ssize_t)ds ||
                ::pwrite(out_fd, buf.data(), us + ds, (off_t)(cur + (uint64_t)e * (us + ds))) != (ssize_t)(us + ds)) {
                ::close(in_fd); ::close(out_fd); err = "STRX read/write failed"; return false;
            }
        }
        cur = (cur + (uint64_t)ne * (us + ds) + 4095ul) & ~4095ul;
    }
    std::memcpy(hdr.data() + 64, tbl.data(), tbl.size() * 8);
    if (::pwrite(out_fd, hdr.data(), hdr.size(), 0) != (ssize_t)hdr.size()) {
        ::close(in_fd); ::close(out_fd); err = "STRX header write failed"; return false;
    }
    ::close(in_fd);
    ::close(out_fd);
    if (std::rename(tmp.c_str(), out_path.c_str()) != 0) {
        err = "rename failed: " + out_path;
        return false;
    }
    return true;
}

}  // namespace nc
