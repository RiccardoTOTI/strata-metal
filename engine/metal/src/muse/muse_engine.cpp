// engine/metal/src/muse/muse_engine.cpp - Standalone Metal 4 Muse-Glimmer-1.5-30B + DFlash-2 engine.

#include "muse_engine.h"

#include "ref_quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace muse {

namespace {

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

struct MuseNormArgs     { uint32_t n, T; float eps; uint32_t xp_plane; };
struct MuseBoundaryArgs { uint32_t n, T; float eps_post, eps_next; uint32_t xp_plane, emit_f16; };
struct MuseCopyFeatArgs { uint32_t n_embd, n_tok, dst_stride, t_src_off, dst_slot; };
struct MuseSoftcapArgs  { uint32_t n; float scale, cap, inv_cap; };
struct MuseQkArgs       { uint32_t n_head, n_head_kv, head_dim, pos0, ring_cap, use_rope; float eps, log_theta; };
struct MuseAttnArgs     { uint32_t n_head, n_head_kv, head_dim, pos0, T, swa_win, ring_cap, n_splits; float scale; };
struct MuseDfConvArgs   { uint32_t n_embd, n_tokens, kernel_size, group_size, side; };
struct MuseDfAttnArgs   { uint32_t n_head, n_head_kv, head_dim, pos0, B, swa_win, ring_cap; float scale; };
struct MuseBf16Args     { uint32_t n_in, n_out, T, pad; };
struct MuseTopkArgs     { uint32_t V, K, n_chunks, n_rows; };
struct MuseDfSelArgs    { uint32_t n_draft, K, rank; int32_t anchor_id; float softcap, inv_cap; };
struct MuseRegArgs      { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct MmaArgs          { uint32_t n_in, n_out, row_bytes, x_stride, y_stride; };
struct GemvArgs         { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct DqArgs           { uint32_t n_in, n_out, row_bytes, perm; };
struct GemmArgs         { int32_t M, N, K, pad; };

inline uint32_t dq_unit(int t) {
    return (t == ref::Q2_0 || t == ref::NVFP4 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 ||
            t == ref::IQ3_XXS || t == ref::IQ2_XXS || t == ref::IQ2_XS || t == ref::IQ2_S ||
            t == ref::IQ1_M || t == ref::IQ1_S)
        ? 16u : 32u;
}

inline bool is_kquant_plane(int t) {
    return t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K || t == ref::Q3_K || t == ref::Q2_K;
}

inline bool uses_fp32_gemv_t1(int t) {
    return t == ref::IQ3_S || t == ref::IQ3_XXS || t == ref::IQ2_S || t == ref::IQ2_XS ||
           t == ref::IQ2_XXS || t == ref::IQ1_M || t == ref::IQ1_S || t == ref::Q2_0;
}

inline int fp32_gemv_type(int t) {
    // Q2_0 uses T_Q2_0R (142) with raw FP32 activations so no extra Q2 xprep plane is required.
    return (t == ref::Q2_0) ? 142 : t;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// Page-align pointer down for zero-copy Metal wrapping
inline size_t page_sz() { return 4096u; }

}  // namespace

Engine::WeightRef Engine::wref_t(const gguf::File& f, const std::string& name, bool required) const {
    const gguf::Tensor* t = f.find(name);
    if (!t) {
        if (required) {
            std::fprintf(stderr, "strata-muse: missing required tensor %s\n", name.c_str());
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

const mtl::Pipeline& Engine::embed_pipe(int t) {
    auto it = p_embed_.find(t);
    if (it != p_embed_.end()) return it->second;
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_embed_.emplace(t, cx_.pipeline(lib_muse_, "muse_embed_" + std::to_string(t), c));
    return ins->second;
}

const mtl::Pipeline& Engine::gemv_pipe(int t, int lpr, int nr, int sg, int ks, int ntok) {
    const std::string name = "gemv_" + std::to_string(t) + "_" + std::to_string(lpr) + "_" +
                             std::to_string(nr) + "_" + std::to_string(sg) + "_" + std::to_string(ks);
    const std::string key = name + "_t" + std::to_string(ntok);
    auto it = p_gemv_.find(key);
    if (it != p_gemv_.end()) return it->second;
    mtl::Constants c;
    c.i(0, ntok);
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
    mtl::Constants c;
    c.i(0, ntok);
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_gemv16_.emplace(key, cx_.pipeline(lib_dense_, name, c));
    return ins->second;
}

const mtl::Pipeline& Engine::mma16_pipe(int t, int variant, int sg, int ntok) {
    // variant encodes (nt * 10 + nsg) for zero-barrier register-direct muse_mma_reg_<F>_<NT>_<NSG> (half X)
    const int nt = variant / 10;
    const int nsg = (sg > 0) ? sg : (variant % 10);
    const std::string name = "muse_mma_reg_" + std::to_string(t) + "_" + std::to_string(nt) + "_" + std::to_string(nsg);
    auto it = p_mma16_.find(name);
    if (it != p_mma16_.end()) return it->second;
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_mma16_.emplace(name, cx_.pipeline(lib_muse_, name, c));
    (void)ntok;
    return ins->second;
}

const mtl::Pipeline& Engine::sb256_pipe(int t, int nt, int nsg) {
    const std::string name = "muse_mma_sb256_" + std::to_string(t) + "_" + std::to_string(nt) + "_" + std::to_string(nsg);
    auto it = p_sb256_.find(name);
    if (it != p_sb256_.end()) return it->second;
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_sb256_.emplace(name, cx_.pipeline(lib_muse_, name, c));
    return ins->second;
}

const mtl::Pipeline& Engine::dq_f16_pipe(int t) {
    auto it = p_dq_f16_.find(t);
    if (it != p_dq_f16_.end()) return it->second;
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_dq_f16_.emplace(t, cx_.pipeline(lib_dense_, "dq_f16_" + std::to_string(t), c));
    return ins->second;
}

const mtl::Pipeline& Engine::gemm_pipe(int tm, int tn, int sg) {
    const std::string name = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_" + std::to_string(sg);
    auto it = p_gemm_.find(name);
    if (it != p_gemm_.end()) return it->second;
    auto [ins, _] = p_gemm_.emplace(name, cx_.pipeline(lib_dense_, name));
    return ins->second;
}

void Engine::pick_gemv16_cfg(const WeightRef& w, int ntok, int& lpr, int& nr, int& sg, int& ks) const {
    if (w.rows <= 512u) { lpr = 32; nr = 1; sg = 4; ks = 1; return; }
    if (ntok == 1) {
        if (!uses_fp32_gemv_t1(w.type)) { lpr = 32; nr = 2; sg = 4; ks = 1; } // 250.4 GB/s (gemv16)
        else                            { lpr = 8;  nr = 2; sg = 4; ks = 1; } // 172-179 GB/s (gemv fp32)
        return;
    }
    lpr = (w.type == ref::IQ3_XXS || w.type == ref::IQ3_S) ? 8 : 16;
    nr = 2; sg = 4; ks = 1;
}

void Engine::encode_linear_mma(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Wbuf, const WeightRef& w,
                               const mtl::Buffer& x_f32, const mtl::Buffer& x_h, const mtl::Buffer& y, uint32_t T,
                               uint32_t x_off, uint32_t y_off, bool barrier) {
    if (w.type == ref::BF16) {
        MuseBf16Args ba{w.cols, w.rows, T, 0};
        ds.push_back({&p_bf16_mv_t8_,
                      {mtl::Arg::B(Wbuf, w.offset), mtl::Arg::B(x_f32, x_off * 4u),
                       mtl::Arg::B(y, y_off * 4u), mtl::Arg::V(ba)},
                      {ceil_div(w.rows, 4u), 1, 1}, {128, 1, 1}, 0, nullptr, 0, barrier});
        return;
    }
    // Measured M4 Pro hybrid winners:
    //   - BF16 (T=2..8): muse_matvec_bf16_t8 reads W ONCE across all T tokens
    //   - Large Q4_K/Q5_K/IQ4_XS (lm_head 202K, ffn_gate/up 19.9K x 6.6K): N-split muse_mma_sb256 (half4 X)
    //   - Everything else: K-split muse_mma_reg (float4 X), nt=4 on compact formats with K<16384
    if ((w.type == ref::Q4_K || w.type == ref::Q5_K || w.type == ref::IQ4_XS) && w.rows >= 16384u && w.cols < 16384u) {
        const int nt = (w.rows >= 100000u) ? 4 : 1;
        const int nsg = 2;
        const uint32_t rpt = (uint32_t)(8 * nt * nsg);
        MuseRegArgs ra{w.cols, w.rows, T, w.row_bytes, w.cols, w.rows};
        ds.push_back({&sb256_pipe(w.type, nt, nsg),
                      {mtl::Arg::B(Wbuf, w.offset), mtl::Arg::B(x_h, x_off * 2u),
                       mtl::Arg::B(y, y_off * 4u), mtl::Arg::V(ra)},
                      {ceil_div(w.rows, rpt), 1, 1}, {(uint32_t)(nsg * 32), 1, 1}, 0, nullptr, 0, barrier});
        return;
    }
    int nt = 2, nsg = 4;
    if (w.cols < 16384u && w.type != ref::Q8_0) {
        nt = 4; nsg = 4;
    }
    const uint32_t rpt = (uint32_t)(8 * nt);
    MuseRegArgs ra{w.cols, w.rows, T, w.row_bytes, w.cols, w.rows};
    ds.push_back({&mma16_pipe(w.type, nt * 10 + nsg, nsg, (int)T),
                  {mtl::Arg::B(Wbuf, w.offset), mtl::Arg::B(x_f32, x_off * 4u),
                   mtl::Arg::B(y, y_off * 4u), mtl::Arg::V(ra)},
                  {ceil_div(w.rows, rpt), 1, 1}, {(uint32_t)(nsg * 32), 1, 1}, 0, nullptr, 0, barrier});
}

void Engine::encode_linear(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Wbuf, const WeightRef& w,
                           const mtl::Buffer& x_f32, const mtl::Buffer& x_h, const mtl::Buffer& xh_planes,
                           const mtl::Buffer& s16, const mtl::Buffer& y, uint32_t T,
                           bool use_gemm, uint32_t x_off, uint32_t y_off, bool barrier) {
    if (w.type == ref::BF16 && !use_gemm) {
        MuseBf16Args ba{w.cols, w.rows, T, 0};
        ds.push_back({&p_bf16_mv_,
                      {mtl::Arg::B(Wbuf, w.offset), mtl::Arg::B(x_f32, x_off * 4u),
                       mtl::Arg::B(y, y_off * 4u), mtl::Arg::V(ba)},
                      {ceil_div(w.rows, 4u), T, 1}, {128, 1, 1}, 0, nullptr, 0, barrier});
        return;
    }

    if (use_gemm) {
        const uint32_t unit = dq_unit(w.type);
        DqArgs da{w.cols, w.rows, w.row_bytes, 0};
        ds.push_back({&dq_f16_pipe(w.type),
                      {mtl::Arg::B(Wbuf, w.offset), mtl::Arg::B(b_w16_), mtl::Arg::V(da)},
                      {ceil_div(w.cols / unit, 64u), w.rows, 1}, {64, 1, 1}, 0, nullptr, 0, barrier});
        GemmArgs ga{(int32_t)T, (int32_t)w.rows, (int32_t)w.cols, 0};
        const auto& gp = gemm_pipe(gemm_tm_, gemm_tn_, gemm_sg_);
        ds.push_back({&gp,
                      {mtl::Arg::B(x_h, x_off * 2u), mtl::Arg::B(b_w16_),
                       mtl::Arg::B(y, y_off * 4u), mtl::Arg::V(ga)},
                      {ceil_div(w.rows, (uint32_t)gemm_tn_), ceil_div(T, (uint32_t)gemm_tm_), 1},
                      {(uint32_t)(gemm_sg_ * 32), 1, 1}, 0, nullptr, 0, true});
        return;
    }

    // T == 2..8: hybrid sb256 / muse_mma_reg on pre-converted half4 X + BF16 t8!
    if (T >= 2u && T <= 8u) {
        encode_linear_mma(ds, Wbuf, w, x_f32, x_h, y, T, x_off, y_off, barrier);
        return;
    }

    // T == 1: measured winners (Q4_K/Q5_K -> gemv16 250 GB/s; IQ3_S/IQ3_XXS -> gemv fp32 172-179 GB/s)
    int lpr = 16, nr = 2, sg = 4, ks = 1;
    pick_gemv16_cfg(w, (int)T, lpr, nr, sg, ks);
    const uint32_t rs = (uint32_t)(sg / ks);
    const uint32_t rg = (uint32_t)(32 / lpr);
    const uint32_t rpt = rs * rg * (uint32_t)nr;
    GemvArgs ga{w.cols, w.rows, T, w.row_bytes, w.cols, w.rows};
    if (uses_fp32_gemv_t1(w.type)) {
        const auto& p = gemv_pipe(fp32_gemv_type(w.type), lpr, nr, sg, ks, (int)T);
        ds.push_back({&p,
                      {mtl::Arg::B(Wbuf, w.offset), mtl::Arg::B(x_f32, x_off * 4u),
                       mtl::Arg::B(s16), mtl::Arg::B(y, y_off * 4u), mtl::Arg::V(ga)},
                      {ceil_div(w.rows, rpt), 1, 1}, {(uint32_t)(sg * 32), 1, 1}, 0, nullptr, 0, barrier});
    } else {
        const auto& p = gemv16_pipe(w.type, lpr, nr, sg, ks, (int)T);
        const size_t plane_off = is_kquant_plane(w.type) ? (size_t)xp_plane_ * 2u : 0u;
        ds.push_back({&p,
                      {mtl::Arg::B(Wbuf, w.offset), mtl::Arg::B(xh_planes, plane_off),
                       mtl::Arg::B(s16), mtl::Arg::B(y, y_off * 4u), mtl::Arg::V(ga)},
                      {ceil_div(w.rows, rpt), 1, 1}, {(uint32_t)(sg * 32), 1, 1}, 0, nullptr, 0, barrier});
    }
}

bool Engine::init(const EngineOpts& opts, std::string& err) {
    opts_ = opts;
    if (const char* ec = std::getenv("STRATA_METAL_PROMPT_CHUNK"); ec && *ec) {
        opts_.prompt_chunk = (uint32_t)std::max(1, std::atoi(ec));
    }
    if (const char* et = std::getenv("STRATA_METAL_CTAB"); et && *et) {
        use_ctab_ = (std::atoi(et) != 0);
    }
    if (const char* eg = std::getenv("STRATA_MUSE_GEMM"); eg && *eg) {
        if (!std::strcmp(eg, "128x128x8"))      { gemm_tm_ = 128; gemm_tn_ = 128; gemm_sg_ = 8; }
        else if (!std::strcmp(eg, "128x64x4"))  { gemm_tm_ = 128; gemm_tn_ = 64;  gemm_sg_ = 4; }
        else if (!std::strcmp(eg, "64x128x4"))  { gemm_tm_ = 64;  gemm_tn_ = 128; gemm_sg_ = 4; }
        else if (!std::strcmp(eg, "64x64x8"))   { gemm_tm_ = 64;  gemm_tn_ = 64;  gemm_sg_ = 8; }
        else if (!std::strcmp(eg, "128x64x8"))  { gemm_tm_ = 128; gemm_tn_ = 64;  gemm_sg_ = 8; }
    }

    const double t0 = now_ms();
    if (!gguf_.open(opts_.model_path, err)) return false;
    if (!load_config(gguf_, cfg_, err)) return false;
    if (!tok_.load(gguf_, err)) return false;

    if (!opts_.draft_path.empty()) {
        if (!dgguf_.open(opts_.draft_path, err)) return false;
        if (!load_dflash_config(dgguf_, dcfg_, err)) return false;
        has_draft_ = true;
        opts_.spec_k = std::clamp(opts_.spec_k, 0, (int)std::min<uint32_t>(7u, dcfg_.block_size - 1u));
    } else {
        opts_.spec_k = 0;
    }

    std::fprintf(stderr,
        "strata-muse: device=%s | RAM=%.1f GiB | working_set=%.1f GiB\n",
        cx_.device_name().c_str(),
        (double)cx_.physical_memory_bytes() / (1024.0 * 1024.0 * 1024.0),
        (double)cx_.recommended_working_set() / (1024.0 * 1024.0 * 1024.0));

    // Zero-copy wrap target GGUF mmap (handles > maxBufferLength cleanly via overlapping chunks)
    uint64_t max_t_span = 0;
    for (const auto& kv : gguf_.tensors) {
        const auto& t = kv.second;
        if (t.shape.size() >= 2) {
            const uint64_t sz = (uint64_t)ref::row_bytes(t.type, (int)t.shape[0]) * t.shape[1];
            if (sz > max_t_span) max_t_span = sz;
        }
    }
    const size_t ps = page_sz();
    const size_t t_wrap_bytes = (gguf_.file_bytes + ps - 1) & ~(ps - 1);
    wt_ = cx_.wrap(gguf_.map, t_wrap_bytes, (size_t)std::min<uint64_t>(max_t_span + 65536u, t_wrap_bytes));

    w_tok_embd_ = wref_t(gguf_, "token_embd.weight");
    w_output_ = wref_t(gguf_, "output.weight");
    w_output_norm_ = wref_t(gguf_, "output_norm.weight");

    tlw_.resize(cfg_.n_layer);
    int swa_ord = 0, glob_ord = 0;
    for (uint32_t i = 0; i < cfg_.n_layer; ++i) {
        auto& l = tlw_[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        l.attn_norm = wref_t(gguf_, p + "attn_norm.weight");
        l.attn_post_norm = wref_t(gguf_, p + "post_attention_norm.weight");
        l.wq = wref_t(gguf_, p + "attn_q.weight");
        l.wk = wref_t(gguf_, p + "attn_k.weight");
        l.wv = wref_t(gguf_, p + "attn_v.weight");
        l.wg = wref_t(gguf_, p + "attn_gate.weight");
        l.wo = wref_t(gguf_, p + "attn_output.weight");
        l.q_norm = wref_t(gguf_, p + "attn_q_norm.weight");
        l.k_norm = wref_t(gguf_, p + "attn_k_norm.weight");
        l.ffn_norm = wref_t(gguf_, p + "ffn_norm.weight");
        l.ffn_post_norm = wref_t(gguf_, p + "post_ffw_norm.weight");
        l.ffn_gate = wref_t(gguf_, p + "ffn_gate.weight");
        l.ffn_up = wref_t(gguf_, p + "ffn_up.weight");
        l.ffn_down = wref_t(gguf_, p + "ffn_down.weight");
        l.is_swa = cfg_.is_swa[i];
        l.kv_ord = l.is_swa ? swa_ord++ : glob_ord++;
        l.feat_slot = -1;
        if (has_draft_) {
            for (size_t s = 0; s < dcfg_.target_layers.size(); ++s) {
                if (dcfg_.target_layers[s] == (int32_t)i) { l.feat_slot = (int)s; break; }
            }
        }
    }

    if (has_draft_) {
        const size_t d_wrap_bytes = (dgguf_.file_bytes + ps - 1) & ~(ps - 1);
        wd_ = cx_.wrap(dgguf_.map, d_wrap_bytes);
        dw_fc_ = wref_t(dgguf_, "fc.weight");
        dw_enc_norm_ = wref_t(dgguf_, "enc.output_norm.weight");
        dw_out_norm_ = wref_t(dgguf_, "output_norm.weight");
        dw_sel_hidden_ = wref_t(dgguf_, "selector_hidden.weight");
        dw_sel_prev_ = wref_t(dgguf_, "selector_predecessor.weight");
        dw_sel_next_ = wref_t(dgguf_, "selector_successor.weight");
        dlw_.resize(dcfg_.n_layer);
        for (uint32_t i = 0; i < dcfg_.n_layer; ++i) {
            auto& l = dlw_[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            l.attn_norm = wref_t(dgguf_, p + "attn_norm.weight");
            l.attn_conv_base = wref_t(dgguf_, p + "attn_conv_base");
            l.attn_conv_proj = wref_t(dgguf_, p + "attn_conv_proj.weight");
            l.wq = wref_t(dgguf_, p + "attn_q.weight");
            l.wk = wref_t(dgguf_, p + "attn_k.weight");
            l.wv = wref_t(dgguf_, p + "attn_v.weight");
            l.wo = wref_t(dgguf_, p + "attn_output.weight");
            l.q_norm = wref_t(dgguf_, p + "attn_q_norm.weight");
            l.k_norm = wref_t(dgguf_, p + "attn_k_norm.weight");
            l.ffn_norm = wref_t(dgguf_, p + "ffn_norm.weight");
            l.ffn_conv_base = wref_t(dgguf_, p + "ffn_conv_base");
            l.ffn_conv_proj = wref_t(dgguf_, p + "ffn_conv_proj.weight");
            l.ffn_gate = wref_t(dgguf_, p + "ffn_gate.weight");
            l.ffn_up = wref_t(dgguf_, p + "ffn_up.weight");
            l.ffn_down = wref_t(dgguf_, p + "ffn_down.weight");
        }
    }

    // Allocate hybrid KV caches:
    //   SWA layers: FP16 ring buffer (swa_ring = 2080) -> ~83 MiB total for 39 layers
    //   Global layers: Q4_1 (80 B/head -> ~545 MiB at 128K) or FP16 (~872 MiB at 128K)
    swa_k_.reserve((size_t)swa_ord);
    swa_v_.reserve((size_t)swa_ord);
    const size_t swa_bytes = (size_t)cfg_.swa_ring * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
    for (int i = 0; i < swa_ord; ++i) {
        swa_k_.push_back(cx_.alloc(swa_bytes));
        swa_v_.push_back(cx_.alloc(swa_bytes));
    }
    glob_k_.reserve((size_t)glob_ord);
    glob_v_.reserve((size_t)glob_ord);
    const size_t glob_row_bytes = (opts_.kv_type == KvType::Q4_1)
        ? (size_t)cfg_.n_head_kv * (cfg_.head_dim / 32u) * 20u
        : (size_t)cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
    const size_t glob_bytes = (size_t)opts_.max_ctx * glob_row_bytes;
    for (int i = 0; i < glob_ord; ++i) {
        glob_k_.push_back(cx_.alloc_lazy(glob_bytes));
        glob_v_.push_back(cx_.alloc_lazy(glob_bytes));
    }
    if (has_draft_) {
        const size_t df_kv_bytes = (size_t)dcfg_.swa_ring * dcfg_.n_head_kv * dcfg_.head_dim * sizeof(uint16_t);
        df_k_.reserve(dcfg_.n_layer);
        df_v_.reserve(dcfg_.n_layer);
        for (uint32_t i = 0; i < dcfg_.n_layer; ++i) {
            df_k_.push_back(cx_.alloc(df_kv_bytes));
            df_v_.push_back(cx_.alloc(df_kv_bytes));
        }
    }

    // Compile Metal libraries (reusing quant.metal, units.metal, mma.metal, dense_mm.metal, gemv.metal unchanged!)
    lib_dense_ = cx_.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "gemv.metal"},
                             "#define STRATA_METAL_F16 1\n");
    lib_muse_ = cx_.compile({"quant.metal", "units.metal", "mma.metal", "muse.metal"},
                            "#define STRATA_METAL_F16 1\n");

    p_rms_norm_     = cx_.pipeline(lib_muse_, "muse_rms_norm");
    p_rms_xprep_    = cx_.pipeline(lib_muse_, "muse_rms_norm_xprep");
    p_rms_f16_      = cx_.pipeline(lib_muse_, "muse_rms_norm_f16");
    p_xprep_f16_    = cx_.pipeline(lib_muse_, "muse_xprep_f16");
    p_act_f16_      = cx_.pipeline(lib_dense_, "act_f16");
    p_post_add_     = cx_.pipeline(lib_muse_, "muse_post_norm_res_add");
    p_boundary_     = cx_.pipeline(lib_muse_, "muse_post_norm_add_next_xprep");
    p_boundary_raw_ = cx_.pipeline(lib_muse_, "muse_post_norm_add_next_norm");
    p_add_          = cx_.pipeline(lib_muse_, "muse_add_inplace");
    p_copy_feat_    = cx_.pipeline(lib_muse_, "muse_copy_feat");
    p_sig_mul_      = cx_.pipeline(lib_muse_, "muse_sigmoid_mul");
    p_silu_mul_     = cx_.pipeline(lib_muse_, "muse_silu_mul");
    p_silu_f16_     = cx_.pipeline(lib_muse_, "muse_silu_mul_f16");
    p_silu_xprep_   = cx_.pipeline(lib_muse_, "muse_silu_mul_xprep");
    p_softcap_      = cx_.pipeline(lib_muse_, "muse_logit_scale_softcap");
    p_argmax_       = cx_.pipeline(lib_muse_, "muse_argmax_f32");
    p_qk_f16_       = cx_.pipeline(lib_muse_, "muse_qk_norm_rope_kv_f16");
    p_qk_q41_       = cx_.pipeline(lib_muse_, "muse_qk_norm_kv_q4_1");
    p_df_qk_        = cx_.pipeline(lib_muse_, "muse_dflash_qk_norm_neox");
    p_attn_f16_          = cx_.pipeline(lib_muse_, "muse_attn_f16");
    p_attn_f16_prefill_  = cx_.pipeline(lib_muse_, "muse_attn_f16_prefill");
    p_gattn_f16_sk_      = cx_.pipeline(lib_muse_, "muse_global_attn_f16_splitk");
    p_gattn_q41_         = cx_.pipeline(lib_muse_, "muse_global_attn_q4_1");
    p_gattn_q41_prefill_ = cx_.pipeline(lib_muse_, "muse_global_attn_q4_1_prefill");
    p_gattn_q41_sk_      = cx_.pipeline(lib_muse_, "muse_global_attn_q4_1_splitk");
    p_attn_reduce_  = cx_.pipeline(lib_muse_, "muse_attn_splitk_reduce");
    p_df_conv_      = cx_.pipeline(lib_muse_, "muse_dflash_conv");
    p_df_attn_f16_  = cx_.pipeline(lib_muse_, "muse_dflash_attn_f16");
    p_bf16_mv_           = cx_.pipeline(lib_muse_, "muse_matvec_bf16");
    p_bf16_mv_t8_        = cx_.pipeline(lib_muse_, "muse_matvec_bf16_t8");
    p_topk1_        = cx_.pipeline(lib_muse_, "muse_topk16_stage1");
    p_topk2_        = cx_.pipeline(lib_muse_, "muse_topk16_stage2");
    p_df_sel_       = cx_.pipeline(lib_muse_, "muse_dflash_selector_scores");

    // Pre-warm type-specialized pipelines for target & draft
    (void)embed_pipe(w_tok_embd_.type);
    (void)gemm_pipe(gemm_tm_, gemm_tn_, gemm_sg_);
    const std::vector<int> warm_ntoks = has_draft_ ? std::vector<int>{1, opts_.spec_k, opts_.spec_k + 1} : std::vector<int>{1};
    auto warm_w = [&](const WeightRef& w) {
        if (w.type == ref::BF16) return;
        (void)dq_f16_pipe(w.type);
        int lpr, nr, sg, ks;
        pick_gemv16_cfg(w, 1, lpr, nr, sg, ks);
        if (uses_fp32_gemv_t1(w.type)) (void)gemv_pipe(fp32_gemv_type(w.type), lpr, nr, sg, ks, 1);
        else (void)gemv16_pipe(w.type, lpr, nr, sg, ks, 1);
        for (int nt_tok : warm_ntoks) {
            if (nt_tok >= 2 && nt_tok <= 8) {
                if ((w.type == ref::Q4_K || w.type == ref::Q5_K || w.type == ref::IQ4_XS) && w.rows >= 16384u && w.cols < 16384u) {
                    const int nt = (w.rows >= 100000u) ? 4 : 1;
                    (void)sb256_pipe(w.type, nt, 2);
                } else {
                    int nt = (w.cols < 16384u && w.type != ref::Q8_0) ? 4 : 2;
                    int nsg = 4;
                    (void)mma16_pipe(w.type, nt * 10 + nsg, nsg, nt_tok);
                }
            }
        }
    };
    warm_w(w_output_);
    for (const auto& l : tlw_) {
        warm_w(l.wq); warm_w(l.wk); warm_w(l.wv); warm_w(l.wg); warm_w(l.wo);
        warm_w(l.ffn_gate); warm_w(l.ffn_up); warm_w(l.ffn_down);
    }
    if (has_draft_) {
        warm_w(dw_fc_);
        for (const auto& l : dlw_) {
            warm_w(l.wq); warm_w(l.wk); warm_w(l.wv); warm_w(l.wo);
            warm_w(l.ffn_gate); warm_w(l.ffn_up); warm_w(l.ffn_down);
        }
    }

    // Allocate reusable buffers
    dummy_ = cx_.alloc(64);
    const uint32_t max_verify = has_draft_ ? (uint32_t)(opts_.spec_k + 1) : 1u;
    xp_plane_ = 8u * cfg_.n_ff; // enough for T<=8 x n_ff
    b_xh_planes_ = cx_.alloc((size_t)2u * xp_plane_ * sizeof(uint16_t));
    b_s16_ = cx_.alloc((size_t)8u * (cfg_.n_ff / 16u) * sizeof(float));
    b_w16_ = cx_.alloc((size_t)std::max(cfg_.n_ff * cfg_.n_embd,
                                        has_draft_ ? (uint32_t)(dcfg_.target_layers.size() * cfg_.n_embd * cfg_.n_embd) : 0u) *
                       sizeof(uint16_t));
    b_logits_ = cx_.alloc((size_t)max_verify * cfg_.n_vocab * sizeof(float));
    b_argmax_ = cx_.alloc((size_t)std::max(8u, max_verify) * sizeof(int32_t));
    b_inv_freq_ = cx_.alloc((cfg_.head_dim / 2u) * sizeof(float));
    for (uint32_t p = 0; p < cfg_.head_dim / 2u; ++p) {
        b_inv_freq_.as<float>()[p] = (float)std::pow((double)cfg_.rope_theta, -(double)(2u * p) / (double)cfg_.head_dim);
    }
    b_part_o_ = cx_.alloc((size_t)8u * n_splits_max_ * cfg_.n_head * cfg_.head_dim * sizeof(float));
    b_part_ml_ = cx_.alloc((size_t)8u * n_splits_max_ * cfg_.n_head * 2u * sizeof(float));

    if (has_draft_) {
        const uint32_t n_tap = (uint32_t)dcfg_.target_layers.size();
        const uint32_t max_feat_tok = std::max<uint32_t>(opts_.prompt_chunk, max_verify);
        b_tfeats_ = cx_.alloc((size_t)max_feat_tok * n_tap * cfg_.n_embd * sizeof(float));
        const uint32_t dyn_dim = 2u * dcfg_.conv_kernel * (dcfg_.n_embd / dcfg_.conv_group);
        b_df_in_ = cx_.alloc((size_t)max_verify * dcfg_.n_embd * sizeof(float));
        b_df_dyn_ = cx_.alloc((size_t)max_verify * dyn_dim * sizeof(float));
        b_df_conv_ = cx_.alloc((size_t)max_verify * dcfg_.n_embd * sizeof(float));
        b_df_tmp_ = cx_.alloc((size_t)max_verify * dcfg_.n_embd * sizeof(float));
        b_df_q_ = cx_.alloc((size_t)max_verify * dcfg_.n_head * dcfg_.head_dim * sizeof(float));
        const uint32_t max_dkv = std::max<uint32_t>(opts_.prompt_chunk, max_verify);
        b_df_k_ = cx_.alloc((size_t)max_dkv * dcfg_.n_head_kv * dcfg_.head_dim * sizeof(float));
        b_df_v_ = cx_.alloc((size_t)max_dkv * dcfg_.n_head_kv * dcfg_.head_dim * sizeof(float));
        const uint32_t n_d = (uint32_t)std::max(1, opts_.spec_k);
        b_df_logits_ = cx_.alloc((size_t)n_d * cfg_.n_vocab * sizeof(float));
        const uint32_t n_chunks = 256u;
        b_tk_pv_ = cx_.alloc((size_t)n_d * n_chunks * dcfg_.selector_top_k * sizeof(float));
        b_tk_pi_ = cx_.alloc((size_t)n_d * n_chunks * dcfg_.selector_top_k * sizeof(int32_t));
        b_tk_v_ = cx_.alloc((size_t)n_d * dcfg_.selector_top_k * sizeof(float));
        b_tk_i_ = cx_.alloc((size_t)n_d * dcfg_.selector_top_k * sizeof(int32_t));
        b_sel_gate_ = cx_.alloc((size_t)n_d * dcfg_.selector_rank * sizeof(float));
        const uint32_t K = dcfg_.selector_top_k;
        b_sel_lat_ = cx_.alloc((size_t)n_d * (K + K * K) * sizeof(float));
    }

    ensure_scratch(std::max<uint32_t>(max_verify, opts_.prompt_chunk));
    reset_cache();

    std::fprintf(stderr,
        "strata-muse: ready | %u layers (%u SWA-%u + %u Global %s) | vocab=%u | max_ctx=%u | draft=%s (n_max=%d) | %.1f ms\n",
        cfg_.n_layer, cfg_.n_swa_layers(), cfg_.sliding_window, cfg_.n_global_layers(),
        opts_.kv_type == KvType::Q4_1 ? "Q4_1" : "FP16",
        cfg_.n_vocab, opts_.max_ctx,
        has_draft_ ? "DFlash-2" : "off", opts_.spec_k,
        now_ms() - t0);
    return true;
}

void Engine::ensure_scratch(uint32_t T) {
    if (T <= scratch_T_) return;
    scratch_T_ = T;
    auto realloc_b = [&](mtl::Buffer& b, size_t bytes) {
        if (b.handle) cx_.free(b);
        b = cx_.alloc(bytes);
    };
    const uint32_t qdim = cfg_.n_head * cfg_.head_dim;
    const uint32_t kvdim = cfg_.n_head_kv * cfg_.head_dim;
    realloc_b(b_toks_, (size_t)T * sizeof(int32_t));
    realloc_b(b_h_,    (size_t)T * cfg_.n_embd * sizeof(float));
    realloc_b(b_sa_,   (size_t)T * cfg_.n_embd * sizeof(float));
    realloc_b(b_x_,    (size_t)T * cfg_.n_embd * sizeof(float));
    realloc_b(b_xh_,   (size_t)T * cfg_.n_embd * sizeof(uint16_t));
    realloc_b(b_q_,    (size_t)T * qdim * sizeof(float));
    realloc_b(b_k_,    (size_t)T * kvdim * sizeof(float));
    realloc_b(b_v_,    (size_t)T * kvdim * sizeof(float));
    realloc_b(b_g_,    (size_t)T * qdim * sizeof(float));
    realloc_b(b_o_,    (size_t)T * qdim * sizeof(float));
    realloc_b(b_fg_,   (size_t)T * cfg_.n_ff * sizeof(float));
    realloc_b(b_fu_,   (size_t)T * cfg_.n_ff * sizeof(float));
    realloc_b(b_ffh_,  (size_t)T * cfg_.n_ff * sizeof(float));
    realloc_b(b_ffhh_, (size_t)T * cfg_.n_ff * sizeof(uint16_t));
}

void Engine::reset_cache() {
    cached_tokens_.clear();
    kv_len_ = 0;
    df_kv_len_ = 0;
    snap_tokens_.clear();
    snap_len_ = 0;
}

void Engine::run_target_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0,
                              bool compute_logits, bool all_logits, bool capture_feats,
                              uint32_t feat_src_off, uint32_t feat_count) {
    ensure_scratch(T);
    std::memcpy(b_toks_.ptr, tokens, (size_t)T * sizeof(int32_t));
    const bool use_gemm = (T > 8u);
    const bool use_mma  = (T >= 2u && T <= 8u);
    const float kq_scale = 1.0f / std::sqrt((float)cfg_.head_dim);
    const float log_theta = std::log(cfg_.rope_theta);
    const uint32_t qdim = cfg_.n_head * cfg_.head_dim;
    const uint32_t n_tap = has_draft_ ? (uint32_t)dcfg_.target_layers.size() : 0u;
    const uint32_t feat_stride = n_tap * cfg_.n_embd;

    std::vector<mtl::Dispatch> ds;
    ds.reserve(cfg_.n_layer * 20u + 16u);

    // 1. Token embedding + unweighted RMSNorm (eps=1e-5)
    {
        uint32_t a4[4] = {cfg_.n_embd, w_tok_embd_.row_bytes, 1u, T};
        ds.push_back({&embed_pipe(w_tok_embd_.type),
                      {mtl::Arg::B(wt_, w_tok_embd_.offset), mtl::Arg::B(b_toks_),
                       mtl::Arg::B(b_h_), mtl::Arg::V(a4), mtl::Arg::V(cfg_.rms_eps)},
                      {T, 1, 1}, {128, 1, 1}, 0, nullptr, 0, true});
    }

    // First layer pre-attention norm
    {
        const auto& l0 = tlw_[0];
        MuseNormArgs na{cfg_.n_embd, T, cfg_.rms_eps, xp_plane_};
        if (use_gemm) {
            ds.push_back({&p_rms_f16_,
                          {mtl::Arg::B(b_h_), mtl::Arg::B(wt_, l0.attn_norm.offset),
                           mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_), mtl::Arg::V(na)},
                          {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else if (use_mma) {
            ds.push_back({&p_rms_norm_,
                          {mtl::Arg::B(b_h_), mtl::Arg::B(wt_, l0.attn_norm.offset),
                           mtl::Arg::B(b_x_), mtl::Arg::V(na)},
                          {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else {
            ds.push_back({&p_rms_xprep_,
                          {mtl::Arg::B(b_h_), mtl::Arg::B(wt_, l0.attn_norm.offset),
                           mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(na)},
                          {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        }
    }

    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
        const auto& l = tlw_[il];

        // Optional DFlash-2 feature tap: input residual b_h_ BEFORE attn_norm
        if (capture_feats && l.feat_slot >= 0 && feat_count > 0) {
            MuseCopyFeatArgs ca{cfg_.n_embd, feat_count, feat_stride, feat_src_off, (uint32_t)l.feat_slot};
            ds.push_back({&p_copy_feat_,
                          {mtl::Arg::B(b_h_), mtl::Arg::B(b_tfeats_), mtl::Arg::V(ca)},
                          {ceil_div(feat_count * cfg_.n_embd, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, il == 0 ? false : true});
        }

        // Q, K, V, Gate projections (all share attn_inp = b_x_ / b_xh_ / b_xh_planes_)
        encode_linear(ds, wt_, l.wq, b_x_, b_xh_, b_xh_planes_, b_s16_, b_q_, T, use_gemm, 0, 0, true);
        encode_linear(ds, wt_, l.wk, b_x_, b_xh_, b_xh_planes_, b_s16_, b_k_, T, use_gemm, 0, 0, !use_gemm ? false : true);
        encode_linear(ds, wt_, l.wv, b_x_, b_xh_, b_xh_planes_, b_s16_, b_v_, T, use_gemm, 0, 0, !use_gemm ? false : true);
        encode_linear(ds, wt_, l.wg, b_x_, b_xh_, b_xh_planes_, b_s16_, b_g_, T, use_gemm, 0, 0, !use_gemm ? false : true);

        // QK RMSNorm + RoPE (SWA: NORM RoPE; Global: NoPE) + KV write
        if (l.is_swa) {
            MuseQkArgs qa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, cfg_.swa_ring, 1u, cfg_.rms_eps, log_theta};
            ds.push_back({&p_qk_f16_,
                          {mtl::Arg::B(b_q_), mtl::Arg::B(b_k_), mtl::Arg::B(b_v_),
                           mtl::Arg::B(wt_, l.q_norm.offset), mtl::Arg::B(wt_, l.k_norm.offset),
                           mtl::Arg::B(swa_k_[l.kv_ord]), mtl::Arg::B(swa_v_[l.kv_ord]),
                           mtl::Arg::B(b_inv_freq_), mtl::Arg::V(qa)},
                          {T, cfg_.n_head + 2u * cfg_.n_head_kv, 1}, {32, 1, 1}, 0, nullptr, 0, true});
            // SWA-2048 FP16 Flash Attention
            MuseAttnArgs aa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, T,
                            cfg_.sliding_window, cfg_.swa_ring, 1u, kq_scale};
            if (T > 8u && cfg_.head_dim == 128u && (cfg_.n_head / cfg_.n_head_kv) == 16u) {
                ds.push_back({&p_attn_f16_prefill_,
                              {mtl::Arg::B(b_q_), mtl::Arg::B(swa_k_[l.kv_ord]), mtl::Arg::B(swa_v_[l.kv_ord]),
                               mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                              {T, cfg_.n_head_kv, 1}, {128, 1, 1}, 0, nullptr, 0, true});
            } else {
                ds.push_back({&p_attn_f16_,
                              {mtl::Arg::B(b_q_), mtl::Arg::B(swa_k_[l.kv_ord]), mtl::Arg::B(swa_v_[l.kv_ord]),
                               mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                              {T, ceil_div(cfg_.n_head, 4u), 1}, {128, 1, 1}, 0, nullptr, 0, true});
            }
        } else {
            const uint32_t total_kv = pos0 + T;
            const uint32_t n_splits = (T <= 8u && total_kv >= 512u)
                ? std::min<uint32_t>(n_splits_max_, std::max<uint32_t>(2u, ceil_div(total_kv, 512u)))
                : 1u;
            const bool use_prefill_gqa16 = (T > 8u && n_splits == 1u && cfg_.head_dim == 128u &&
                                            (cfg_.n_head / cfg_.n_head_kv) == 16u);
            if (opts_.kv_type == KvType::Q4_1) {
                MuseQkArgs qa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, 0u, 0u, cfg_.rms_eps, log_theta};
                ds.push_back({&p_qk_q41_,
                              {mtl::Arg::B(b_q_), mtl::Arg::B(b_k_), mtl::Arg::B(b_v_),
                               mtl::Arg::B(wt_, l.q_norm.offset), mtl::Arg::B(wt_, l.k_norm.offset),
                               mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]), mtl::Arg::V(qa)},
                              {T, cfg_.n_head + 2u * cfg_.n_head_kv, 1}, {32, 1, 1}, 0, nullptr, 0, true});
                MuseAttnArgs aa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, T,
                                0u, 0u, n_splits, kq_scale};
                if (use_prefill_gqa16) {
                    ds.push_back({&p_gattn_q41_prefill_,
                                  {mtl::Arg::B(b_q_), mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]),
                                   mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                                  {T, cfg_.n_head_kv, 1}, {128, 1, 1}, 0, nullptr, 0, true});
                } else if (n_splits == 1u) {
                    ds.push_back({&p_gattn_q41_,
                                  {mtl::Arg::B(b_q_), mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]),
                                   mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                                  {T, ceil_div(cfg_.n_head, 4u), 1}, {128, 1, 1}, 0, nullptr, 0, true});
                } else {
                    ds.push_back({&p_gattn_q41_sk_,
                                  {mtl::Arg::B(b_q_), mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]),
                                   mtl::Arg::B(b_part_o_), mtl::Arg::B(b_part_ml_), mtl::Arg::V(aa)},
                                  {T, ceil_div(cfg_.n_head, 4u), n_splits}, {128, 1, 1}, 0, nullptr, 0, true});
                    ds.push_back({&p_attn_reduce_,
                                  {mtl::Arg::B(b_part_o_), mtl::Arg::B(b_part_ml_), mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                                  {T, cfg_.n_head, 1}, {32, 1, 1}, 0, nullptr, 0, true});
                }
            } else {
                MuseQkArgs qa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, 0u, 0u, cfg_.rms_eps, log_theta};
                ds.push_back({&p_qk_f16_,
                              {mtl::Arg::B(b_q_), mtl::Arg::B(b_k_), mtl::Arg::B(b_v_),
                               mtl::Arg::B(wt_, l.q_norm.offset), mtl::Arg::B(wt_, l.k_norm.offset),
                               mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]),
                               mtl::Arg::B(b_inv_freq_), mtl::Arg::V(qa)},
                              {T, cfg_.n_head + 2u * cfg_.n_head_kv, 1}, {32, 1, 1}, 0, nullptr, 0, true});
                MuseAttnArgs aa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, T,
                                0u, 0u, n_splits, kq_scale};
                if (use_prefill_gqa16) {
                    ds.push_back({&p_attn_f16_prefill_,
                                  {mtl::Arg::B(b_q_), mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]),
                                   mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                                  {T, cfg_.n_head_kv, 1}, {128, 1, 1}, 0, nullptr, 0, true});
                } else if (n_splits == 1u) {
                    ds.push_back({&p_attn_f16_,
                                  {mtl::Arg::B(b_q_), mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]),
                                   mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                                  {T, ceil_div(cfg_.n_head, 4u), 1}, {128, 1, 1}, 0, nullptr, 0, true});
                } else {
                    ds.push_back({&p_gattn_f16_sk_,
                                  {mtl::Arg::B(b_q_), mtl::Arg::B(glob_k_[l.kv_ord]), mtl::Arg::B(glob_v_[l.kv_ord]),
                                   mtl::Arg::B(b_part_o_), mtl::Arg::B(b_part_ml_), mtl::Arg::V(aa)},
                                  {T, ceil_div(cfg_.n_head, 4u), n_splits}, {128, 1, 1}, 0, nullptr, 0, true});
                    ds.push_back({&p_attn_reduce_,
                                  {mtl::Arg::B(b_part_o_), mtl::Arg::B(b_part_ml_), mtl::Arg::B(b_o_), mtl::Arg::V(aa)},
                                  {T, cfg_.n_head, 1}, {32, 1, 1}, 0, nullptr, 0, true});
                }
            }
        }

        // Gated attention output: cur = cur * sigmoid(gate)
        const uint32_t qn = T * qdim;
        ds.push_back({&p_sig_mul_,
                      {mtl::Arg::B(b_o_), mtl::Arg::B(b_g_), mtl::Arg::V(qn)},
                      {ceil_div(qn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        // Prepare b_o_ for wo projection
        if (use_gemm) {
            ds.push_back({&p_act_f16_,
                          {mtl::Arg::B(b_o_), mtl::Arg::B(b_xh_), mtl::Arg::V(qn)},
                          {ceil_div(qn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else if (!use_mma) {
            MuseNormArgs na{qdim, T, cfg_.rms_eps, xp_plane_};
            ds.push_back({&p_xprep_f16_,
                          {mtl::Arg::B(b_o_), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(na)},
                          {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        }
        encode_linear(ds, wt_, l.wo, b_o_, b_xh_, b_xh_planes_, b_s16_, b_sa_, T, use_gemm, 0, 0, true);

        // Fused attn_post_norm (eps=1e-8) + residual add into b_h_ + ffn_norm (eps=1e-5)
        {
            const bool ffn_sb256 = (use_mma &&
                (l.ffn_gate.type == ref::Q4_K || l.ffn_gate.type == ref::Q5_K ||
                 l.ffn_up.type == ref::Q4_K   || l.ffn_up.type == ref::Q5_K));
            MuseBoundaryArgs ba{cfg_.n_embd, T, cfg_.post_norm_eps, cfg_.rms_eps, xp_plane_,
                                (use_gemm || ffn_sb256) ? 1u : 0u};
            if (use_mma && !ffn_sb256) {
                ds.push_back({&p_boundary_raw_,
                              {mtl::Arg::B(b_sa_), mtl::Arg::B(wt_, l.attn_post_norm.offset), mtl::Arg::B(b_h_),
                               mtl::Arg::B(wt_, l.ffn_norm.offset), mtl::Arg::B(b_x_), mtl::Arg::V(ba)},
                              {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            } else {
                ds.push_back({&p_boundary_,
                              {mtl::Arg::B(b_sa_), mtl::Arg::B(wt_, l.attn_post_norm.offset), mtl::Arg::B(b_h_),
                               mtl::Arg::B(wt_, l.ffn_norm.offset), mtl::Arg::B(b_x_),
                               mtl::Arg::B((use_gemm || ffn_sb256) ? b_xh_ : b_xh_planes_),
                               mtl::Arg::B(b_s16_), mtl::Arg::V(ba)},
                              {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            }
        }

        // Dense SwiGLU FFN: gate, up -> silu(gate)*up -> down
        encode_linear(ds, wt_, l.ffn_gate, b_x_, b_xh_, b_xh_planes_, b_s16_, b_fg_, T, use_gemm, 0, 0, true);
        encode_linear(ds, wt_, l.ffn_up,   b_x_, b_xh_, b_xh_planes_, b_s16_, b_fu_, T, use_gemm, 0, 0, !use_gemm ? false : true);
        if (use_gemm) {
            const uint32_t fn = T * cfg_.n_ff;
            ds.push_back({&p_silu_f16_,
                          {mtl::Arg::B(b_fg_), mtl::Arg::B(b_fu_), mtl::Arg::B(b_ffh_), mtl::Arg::B(b_ffhh_), mtl::Arg::V(fn)},
                          {ceil_div(fn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else if (use_mma) {
            const uint32_t fn = T * cfg_.n_ff;
            ds.push_back({&p_silu_mul_,
                          {mtl::Arg::B(b_fg_), mtl::Arg::B(b_fu_), mtl::Arg::B(b_ffh_), mtl::Arg::V(fn)},
                          {ceil_div(fn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else {
            MuseNormArgs na{cfg_.n_ff, T, cfg_.rms_eps, xp_plane_};
            ds.push_back({&p_silu_xprep_,
                          {mtl::Arg::B(b_fg_), mtl::Arg::B(b_fu_), mtl::Arg::B(b_ffh_),
                           mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(na)},
                          {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        }
        encode_linear(ds, wt_, l.ffn_down, b_ffh_, b_ffhh_, b_xh_planes_, b_s16_, b_sa_, T, use_gemm, 0, 0, true);

        // Fused ffn_post_norm (eps=1e-8) + residual add + next layer attn_norm (or output_norm on last layer)
        if (il + 1u < cfg_.n_layer) {
            MuseBoundaryArgs ba{cfg_.n_embd, T, cfg_.post_norm_eps, cfg_.rms_eps, xp_plane_, use_gemm ? 1u : 0u};
            if (use_mma) {
                ds.push_back({&p_boundary_raw_,
                              {mtl::Arg::B(b_sa_), mtl::Arg::B(wt_, l.ffn_post_norm.offset), mtl::Arg::B(b_h_),
                               mtl::Arg::B(wt_, tlw_[il + 1u].attn_norm.offset), mtl::Arg::B(b_x_), mtl::Arg::V(ba)},
                              {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            } else {
                ds.push_back({&p_boundary_,
                              {mtl::Arg::B(b_sa_), mtl::Arg::B(wt_, l.ffn_post_norm.offset), mtl::Arg::B(b_h_),
                               mtl::Arg::B(wt_, tlw_[il + 1u].attn_norm.offset), mtl::Arg::B(b_x_),
                               mtl::Arg::B(use_gemm ? b_xh_ : b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(ba)},
                              {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            }
        } else if (compute_logits) {
            MuseNormArgs na{cfg_.n_embd, T, cfg_.post_norm_eps, xp_plane_};
            ds.push_back({&p_post_add_,
                          {mtl::Arg::B(b_sa_), mtl::Arg::B(wt_, l.ffn_post_norm.offset), mtl::Arg::B(b_h_), mtl::Arg::V(na)},
                          {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            const uint32_t T_out = all_logits ? T : 1u;
            const uint32_t src_off = all_logits ? 0u : (T - 1u) * cfg_.n_embd;
            MuseNormArgs lna{cfg_.n_embd, T_out, cfg_.rms_eps, xp_plane_};
            if (T_out >= 2u && T_out <= 8u) {
                ds.push_back({&p_rms_f16_,
                              {mtl::Arg::B(b_h_, src_off * 4u), mtl::Arg::B(wt_, w_output_norm_.offset),
                               mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_), mtl::Arg::V(lna)},
                              {T_out, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            } else {
                ds.push_back({&p_rms_xprep_,
                              {mtl::Arg::B(b_h_, src_off * 4u), mtl::Arg::B(wt_, w_output_norm_.offset),
                               mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(lna)},
                              {T_out, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            }
            encode_linear(ds, wt_, w_output_, b_x_, b_xh_, b_xh_planes_, b_s16_, b_logits_, T_out, false, 0, 0, true);
            MuseSoftcapArgs sa{T_out * cfg_.n_vocab, cfg_.logit_scale, cfg_.final_logit_softcap,
                               cfg_.final_logit_softcap > 0.0f ? (1.0f / cfg_.final_logit_softcap) : 0.0f};
            ds.push_back({&p_softcap_,
                          {mtl::Arg::B(b_logits_), mtl::Arg::V(sa)},
                          {ceil_div(sa.n, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            ds.push_back({&p_argmax_,
                          {mtl::Arg::B(b_logits_), mtl::Arg::B(b_argmax_), mtl::Arg::V(cfg_.n_vocab)},
                          {T_out, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else {
            MuseNormArgs na{cfg_.n_embd, T, cfg_.post_norm_eps, xp_plane_};
            ds.push_back({&p_post_add_,
                          {mtl::Arg::B(b_sa_), mtl::Arg::B(wt_, l.ffn_post_norm.offset), mtl::Arg::B(b_h_), mtl::Arg::V(na)},
                          {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        }
    }

    const double ms = cx_.run_graph(ds) * 1000.0;
    if (T > 8u) { prof_.target_prefill_ms += ms; prof_.prefill_tokens += T; }
    else if (T > 1u) { prof_.target_verify_ms += ms; prof_.verify_steps += 1; prof_.verify_tokens += T; }
    else { prof_.target_decode_ms += ms; prof_.decode_steps += 1; }
}

void Engine::inject_dflash(uint32_t n_tok, uint32_t pos0) {
    if (!has_draft_ || n_tok == 0) return;
    const bool use_gemm = (n_tok > 8u);
    const float log_theta = std::log(dcfg_.rope_theta);
    const uint32_t n_tap = (uint32_t)dcfg_.target_layers.size();
    const uint32_t enc_dim = n_tap * dcfg_.n_embd;

    // Clean chunked implementation (max 4 tokens when !use_gemm so enc_dim=33280 fits xp_plane_)
    const uint32_t step = use_gemm ? n_tok : 4u;
    for (uint32_t off = 0; off < n_tok; off += step) {
        const uint32_t c = std::min(step, n_tok - off);
        const bool cg = (c > 8u);
        std::vector<mtl::Dispatch> cds;
        cds.reserve(dcfg_.n_layer * 6u + 8u);
        const uint32_t feat_f32_off = off * enc_dim;
        if (cg) {
            const uint32_t tn = c * enc_dim;
            // b_fg_ holds T * 19968 floats = T * 39936 halves >= T * 33280 halves!
            cds.push_back({&p_act_f16_,
                           {mtl::Arg::B(b_tfeats_, feat_f32_off * 4u), mtl::Arg::B(b_fg_), mtl::Arg::V(tn)},
                           {ceil_div(tn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            encode_linear(cds, wd_, dw_fc_, b_tfeats_, b_fg_, b_xh_planes_, b_s16_, b_h_, c, true, 0, 0, true);
            MuseNormArgs na{dcfg_.n_embd, c, dcfg_.rms_eps, xp_plane_};
            cds.push_back({&p_rms_f16_,
                           {mtl::Arg::B(b_h_), mtl::Arg::B(wd_, dw_enc_norm_.offset),
                            mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_), mtl::Arg::V(na)},
                           {c, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else if (c >= 2u && c <= 8u) {
            encode_linear(cds, wd_, dw_fc_, b_tfeats_, b_xh_, b_xh_planes_, b_s16_, b_h_, c, false, feat_f32_off, 0, true);
            MuseNormArgs na{dcfg_.n_embd, c, dcfg_.rms_eps, xp_plane_};
            cds.push_back({&p_rms_norm_,
                           {mtl::Arg::B(b_h_), mtl::Arg::B(wd_, dw_enc_norm_.offset),
                            mtl::Arg::B(b_x_), mtl::Arg::V(na)},
                           {c, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else {
            MuseNormArgs xna{enc_dim, c, dcfg_.rms_eps, xp_plane_};
            cds.push_back({&p_xprep_f16_,
                           {mtl::Arg::B(b_tfeats_, feat_f32_off * 4u), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(xna)},
                           {c, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            encode_linear(cds, wd_, dw_fc_, b_tfeats_, b_xh_, b_xh_planes_, b_s16_, b_h_, c, false, 0, 0, true);
            MuseNormArgs na{dcfg_.n_embd, c, dcfg_.rms_eps, xp_plane_};
            cds.push_back({&p_rms_xprep_,
                           {mtl::Arg::B(b_h_), mtl::Arg::B(wd_, dw_enc_norm_.offset),
                            mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(na)},
                           {c, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        }

        for (uint32_t il = 0; il < dcfg_.n_layer; ++il) {
            const auto& l = dlw_[il];
            encode_linear(cds, wd_, l.wk, b_x_, b_xh_, b_xh_planes_, b_s16_, b_df_k_, c, cg, 0, 0, true);
            encode_linear(cds, wd_, l.wv, b_x_, b_xh_, b_xh_planes_, b_s16_, b_df_v_, c, cg, 0, 0, !cg ? false : true);
            MuseQkArgs qa{dcfg_.n_head, dcfg_.n_head_kv, dcfg_.head_dim, pos0 + off, dcfg_.swa_ring, 2u, dcfg_.rms_eps, log_theta};
            const uint32_t one = 1u;
            cds.push_back({&p_df_qk_,
                           {mtl::Arg::B(dummy_), mtl::Arg::B(b_df_k_), mtl::Arg::B(dummy_), mtl::Arg::B(wd_, l.k_norm.offset),
                            mtl::Arg::B(df_k_[il]), mtl::Arg::B(b_df_v_), mtl::Arg::B(df_v_[il]),
                            mtl::Arg::B(b_inv_freq_), mtl::Arg::V(qa), mtl::Arg::V(one)},
                           {c, 2u * dcfg_.n_head_kv, 1}, {32, 1, 1}, 0, nullptr, 0, true});
        }
        prof_.dflash_inject_ms += cx_.run_graph(cds) * 1000.0;
    }
    prof_.inject_tokens += n_tok;
}

std::vector<int32_t> Engine::draft_dflash(int32_t id_last, uint32_t pos0, int n_draft,
                                          bool sample, float temp, uint64_t& rng,
                                          std::vector<std::vector<std::pair<int32_t, float>>>* out_q,
                                          uint32_t inject_n_tok, uint32_t inject_pos0) {
    if (!has_draft_ || n_draft <= 0) return {};
    const uint32_t B = (uint32_t)(n_draft + 1); // [id_last, mask, ..., mask]
    const uint32_t nd = (uint32_t)n_draft;
    const float kq_scale = 1.0f / std::sqrt((float)dcfg_.head_dim);
    const float log_theta = std::log(dcfg_.rope_theta);
    const uint32_t qdim = dcfg_.n_head * dcfg_.head_dim;

    auto* tp = b_toks_.as<int32_t>();
    tp[0] = id_last;
    for (uint32_t i = 1; i < B; ++i) tp[i] = dcfg_.mask_token_id;

    std::vector<mtl::Dispatch> ds;
    ds.reserve(dcfg_.n_layer * 28u + 32u);

    // Optional fused inject of 1..8 accepted target tokens inside the SAME command buffer!
    if (inject_n_tok > 0 && inject_n_tok <= 8u) {
        const uint32_t n_tap = (uint32_t)dcfg_.target_layers.size();
        const uint32_t enc_dim = n_tap * dcfg_.n_embd;
        if (inject_n_tok >= 2u) {
            encode_linear_mma(ds, wd_, dw_fc_, b_tfeats_, b_fg_, b_h_, inject_n_tok, 0, 0, true);
            MuseNormArgs na{dcfg_.n_embd, inject_n_tok, dcfg_.rms_eps, xp_plane_};
            ds.push_back({&p_rms_norm_,
                          {mtl::Arg::B(b_h_), mtl::Arg::B(wd_, dw_enc_norm_.offset),
                           mtl::Arg::B(b_x_), mtl::Arg::V(na)},
                          {inject_n_tok, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        } else {
            MuseNormArgs xna{enc_dim, 1u, dcfg_.rms_eps, xp_plane_};
            ds.push_back({&p_xprep_f16_,
                          {mtl::Arg::B(b_tfeats_), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(xna)},
                          {1u, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
            encode_linear(ds, wd_, dw_fc_, b_tfeats_, b_xh_, b_xh_planes_, b_s16_, b_h_, 1u, false, 0, 0, true);
            MuseNormArgs na{dcfg_.n_embd, 1u, dcfg_.rms_eps, xp_plane_};
            ds.push_back({&p_rms_xprep_,
                          {mtl::Arg::B(b_h_), mtl::Arg::B(wd_, dw_enc_norm_.offset),
                           mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(na)},
                          {1u, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        }
        for (uint32_t il = 0; il < dcfg_.n_layer; ++il) {
            const auto& l = dlw_[il];
            encode_linear(ds, wd_, l.wk, b_x_, b_xh_, b_xh_planes_, b_s16_, b_df_k_, inject_n_tok, false, 0, 0, true);
            encode_linear(ds, wd_, l.wv, b_x_, b_xh_, b_xh_planes_, b_s16_, b_df_v_, inject_n_tok, false, 0, 0, false);
            MuseQkArgs qa{dcfg_.n_head, dcfg_.n_head_kv, dcfg_.head_dim, inject_pos0, dcfg_.swa_ring, 2u, dcfg_.rms_eps, log_theta};
            const uint32_t one = 1u;
            ds.push_back({&p_df_qk_,
                          {mtl::Arg::B(dummy_), mtl::Arg::B(b_df_k_), mtl::Arg::B(dummy_), mtl::Arg::B(wd_, l.k_norm.offset),
                           mtl::Arg::B(df_k_[il]), mtl::Arg::B(b_df_v_), mtl::Arg::B(df_v_[il]),
                           mtl::Arg::B(b_inv_freq_), mtl::Arg::V(qa), mtl::Arg::V(one)},
                          {inject_n_tok, 2u * dcfg_.n_head_kv, 1}, {32, 1, 1}, 0, nullptr, 0, true});
        }
        prof_.inject_tokens += inject_n_tok;
    }

    // 1. Raw embedding lookup (NO embd_norm in DFlash-2!)
    {
        uint32_t a4[4] = {dcfg_.n_embd, w_tok_embd_.row_bytes, 0u, B};
        ds.push_back({&embed_pipe(w_tok_embd_.type),
                      {mtl::Arg::B(wt_, w_tok_embd_.offset), mtl::Arg::B(b_toks_),
                       mtl::Arg::B(b_df_in_), mtl::Arg::V(a4), mtl::Arg::V(dcfg_.rms_eps)},
                      {B, 1, 1}, {128, 1, 1}, 0, nullptr, 0, true});
    }

    for (uint32_t il = 0; il < dcfg_.n_layer; ++il) {
        const auto& l = dlw_[il];
        // Pre-attention RMSNorm
        MuseNormArgs na{dcfg_.n_embd, B, dcfg_.rms_eps, xp_plane_};
        ds.push_back({&p_rms_norm_,
                      {mtl::Arg::B(b_df_in_), mtl::Arg::B(wd_, l.attn_norm.offset), mtl::Arg::B(b_x_), mtl::Arg::V(na)},
                      {B, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        // attn_dyn = attn_conv_proj (BF16) @ noise_norm
        encode_linear(ds, wd_, l.attn_conv_proj, b_x_, b_xh_, b_xh_planes_, b_s16_, b_df_dyn_, B, false, 0, 0, true);
        // side=0 conv1d -> Q, K, V directly via muse_mma_reg (float4 X)
        MuseDfConvArgs ca0{dcfg_.n_embd, B, dcfg_.conv_kernel, dcfg_.conv_group, 0u};
        const uint32_t bn = B * dcfg_.n_embd;
        ds.push_back({&p_df_conv_,
                      {mtl::Arg::B(b_x_), mtl::Arg::B(b_df_dyn_), mtl::Arg::B(wd_, l.attn_conv_base.offset),
                       mtl::Arg::B(b_df_conv_), mtl::Arg::V(ca0)},
                      {ceil_div(bn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        encode_linear(ds, wd_, l.wq, b_df_conv_, b_xh_, b_xh_planes_, b_s16_, b_df_q_, B, false, 0, 0, true);
        encode_linear(ds, wd_, l.wk, b_df_conv_, b_xh_, b_xh_planes_, b_s16_, b_df_k_, B, false, 0, 0, false);
        encode_linear(ds, wd_, l.wv, b_df_conv_, b_xh_, b_xh_planes_, b_s16_, b_df_v_, B, false, 0, 0, false);
        // Q/K RMSNorm + NEOX RoPE (in place, no KV write)
        MuseQkArgs qa{dcfg_.n_head, dcfg_.n_head_kv, dcfg_.head_dim, pos0, dcfg_.swa_ring, 2u, dcfg_.rms_eps, log_theta};
        const uint32_t zero = 0u;
        ds.push_back({&p_df_qk_,
                      {mtl::Arg::B(b_df_q_), mtl::Arg::B(b_df_k_),
                       mtl::Arg::B(wd_, l.q_norm.offset), mtl::Arg::B(wd_, l.k_norm.offset),
                       mtl::Arg::B(dummy_), mtl::Arg::B(dummy_), mtl::Arg::B(dummy_),
                       mtl::Arg::B(b_inv_freq_), mtl::Arg::V(qa), mtl::Arg::V(zero)},
                      {B, dcfg_.n_head + dcfg_.n_head_kv, 1}, {32, 1, 1}, 0, nullptr, 0, true});
        // Non-causal SWA-2048 attention over [committed ctx KV] U [noise block KV]
        MuseDfAttnArgs da{dcfg_.n_head, dcfg_.n_head_kv, dcfg_.head_dim, pos0, B,
                          dcfg_.sliding_window, dcfg_.swa_ring, kq_scale};
        ds.push_back({&p_df_attn_f16_,
                      {mtl::Arg::B(b_df_q_), mtl::Arg::B(df_k_[il]), mtl::Arg::B(df_v_[il]),
                       mtl::Arg::B(b_df_k_), mtl::Arg::B(b_df_v_), mtl::Arg::B(b_o_), mtl::Arg::V(da)},
                      {B, ceil_div(dcfg_.n_head, 4u), 1}, {128, 1, 1}, 0, nullptr, 0, true});
        encode_linear(ds, wd_, l.wo, b_o_, b_xh_, b_xh_planes_, b_s16_, b_df_tmp_, B, false, 0, 0, true);
        // side=1 conv1d + residual add into b_df_in_
        MuseDfConvArgs ca1{dcfg_.n_embd, B, dcfg_.conv_kernel, dcfg_.conv_group, 1u};
        ds.push_back({&p_df_conv_,
                      {mtl::Arg::B(b_df_tmp_), mtl::Arg::B(b_df_dyn_), mtl::Arg::B(wd_, l.attn_conv_base.offset),
                       mtl::Arg::B(b_df_conv_), mtl::Arg::V(ca1)},
                      {ceil_div(bn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        ds.push_back({&p_add_,
                      {mtl::Arg::B(b_df_in_), mtl::Arg::B(b_df_conv_), mtl::Arg::V(bn)},
                      {ceil_div(bn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});

        // FFN pre-norm + conv side=0 (+ half conversion ONLY if gate/up use Q4_K/Q5_K sb256)
        ds.push_back({&p_rms_norm_,
                      {mtl::Arg::B(b_df_in_), mtl::Arg::B(wd_, l.ffn_norm.offset), mtl::Arg::B(b_x_), mtl::Arg::V(na)},
                      {B, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        encode_linear(ds, wd_, l.ffn_conv_proj, b_x_, b_xh_, b_xh_planes_, b_s16_, b_df_dyn_, B, false, 0, 0, true);
        ds.push_back({&p_df_conv_,
                      {mtl::Arg::B(b_x_), mtl::Arg::B(b_df_dyn_), mtl::Arg::B(wd_, l.ffn_conv_base.offset),
                       mtl::Arg::B(b_df_conv_), mtl::Arg::V(ca0)},
                      {ceil_div(bn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        const bool df_ffn_sb256 = (B >= 2u &&
            (l.ffn_gate.type == ref::Q4_K || l.ffn_gate.type == ref::Q5_K ||
             l.ffn_up.type == ref::Q4_K   || l.ffn_up.type == ref::Q5_K));
        if (df_ffn_sb256) {
            ds.push_back({&p_act_f16_,
                          {mtl::Arg::B(b_df_conv_), mtl::Arg::B(b_xh_), mtl::Arg::V(bn)},
                          {ceil_div(bn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        }
        encode_linear(ds, wd_, l.ffn_gate, b_df_conv_, b_xh_, b_xh_planes_, b_s16_, b_fg_, B, false, 0, 0, true);
        encode_linear(ds, wd_, l.ffn_up,   b_df_conv_, b_xh_, b_xh_planes_, b_s16_, b_fu_, B, false, 0, 0, false);
        const uint32_t fn = B * dcfg_.n_ff;
        ds.push_back({&p_silu_mul_,
                      {mtl::Arg::B(b_fg_), mtl::Arg::B(b_fu_), mtl::Arg::B(b_ffh_), mtl::Arg::V(fn)},
                      {ceil_div(fn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        encode_linear(ds, wd_, l.ffn_down, b_ffh_, b_ffhh_, b_xh_planes_, b_s16_, b_df_tmp_, B, false, 0, 0, true);
        // side=1 conv1d + residual add into b_df_in_
        ds.push_back({&p_df_conv_,
                      {mtl::Arg::B(b_df_tmp_), mtl::Arg::B(b_df_dyn_), mtl::Arg::B(wd_, l.ffn_conv_base.offset),
                       mtl::Arg::B(b_df_conv_), mtl::Arg::V(ca1)},
                      {ceil_div(bn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
        ds.push_back({&p_add_,
                      {mtl::Arg::B(b_df_in_), mtl::Arg::B(b_df_conv_), mtl::Arg::V(bn)},
                      {ceil_div(bn, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
    }

    // Final norm & shared LM head ONLY on noise positions 1..B-1 (saves 1/B of LM head!)
    MuseNormArgs lna{dcfg_.n_embd, nd, dcfg_.rms_eps, xp_plane_};
    if (nd >= 2u) {
        ds.push_back({&p_rms_f16_,
                      {mtl::Arg::B(b_df_in_, dcfg_.n_embd * 4u), mtl::Arg::B(wd_, dw_out_norm_.offset),
                       mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_), mtl::Arg::V(lna)},
                      {nd, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
    } else {
        ds.push_back({&p_rms_xprep_,
                      {mtl::Arg::B(b_df_in_, dcfg_.n_embd * 4u), mtl::Arg::B(wd_, dw_out_norm_.offset),
                       mtl::Arg::B(b_x_), mtl::Arg::B(b_xh_planes_), mtl::Arg::B(b_s16_), mtl::Arg::V(lna)},
                      {nd, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
    }
    encode_linear(ds, wt_, w_output_, b_x_, b_xh_, b_xh_planes_, b_s16_, b_df_logits_, nd, false, 0, 0, true);
    if (dcfg_.logit_scale != 0.0f) {
        MuseSoftcapArgs sa{nd * cfg_.n_vocab, dcfg_.logit_scale, dcfg_.softcap_post ? 0.0f : dcfg_.final_logit_softcap,
                           dcfg_.final_logit_softcap > 0.0f ? (1.0f / dcfg_.final_logit_softcap) : 0.0f};
        ds.push_back({&p_softcap_, {mtl::Arg::B(b_df_logits_), mtl::Arg::V(sa)},
                      {ceil_div(sa.n, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true});
    }

    // DFlash-2 Selector: top-16 + gate (selector_hidden @ b_x_) + pairwise lattice
    const uint32_t K = dcfg_.selector_top_k;
    const uint32_t n_chunks = 256u;
    MuseTopkArgs ta{cfg_.n_vocab, K, n_chunks, nd};
    ds.push_back({&p_topk1_,
                  {mtl::Arg::B(b_df_logits_), mtl::Arg::B(b_tk_pv_), mtl::Arg::B(b_tk_pi_), mtl::Arg::V(ta)},
                  {n_chunks, nd, 1}, {32, 1, 1}, 0, nullptr, 0, true});
    encode_linear(ds, wd_, dw_sel_hidden_, b_x_, b_xh_, b_xh_planes_, b_s16_, b_sel_gate_, nd, false, 0, 0, false);
    ds.push_back({&p_topk2_,
                  {mtl::Arg::B(b_tk_pv_), mtl::Arg::B(b_tk_pi_), mtl::Arg::B(b_tk_v_), mtl::Arg::B(b_tk_i_), mtl::Arg::V(ta)},
                  {nd, 1, 1}, {32, 1, 1}, 0, nullptr, 0, true});
    MuseDfSelArgs sa{nd, K, dcfg_.selector_rank, id_last,
                     dcfg_.softcap_post ? dcfg_.final_logit_softcap : 0.0f,
                     dcfg_.final_logit_softcap > 0.0f ? (1.0f / dcfg_.final_logit_softcap) : 0.0f};
    ds.push_back({&p_df_sel_,
                  {mtl::Arg::B(b_tk_i_), mtl::Arg::B(b_tk_v_), mtl::Arg::B(b_sel_gate_),
                   mtl::Arg::B(wd_, dw_sel_prev_.offset), mtl::Arg::B(wd_, dw_sel_next_.offset),
                   mtl::Arg::B(b_sel_lat_), mtl::Arg::V(sa)},
                  {nd, K, 1}, {32, 1, 1}, 0, nullptr, 0, true});

    prof_.dflash_draft_ms += cx_.run_graph(ds) * 1000.0;
    prof_.draft_calls += 1;

    // CPU lattice walk (exact match to common/speculative.cpp:1788-1838)
    const float* lattice = b_sel_lat_.as<float>();
    const size_t row_stride = (size_t)(K + K * K);
    std::vector<int32_t> draft;
    draft.reserve(nd);
    if (out_q) { out_q->clear(); out_q->reserve(nd); }
    const float eff_temp = sample ? std::max(temp, 1e-5f) : 1.0f;

    uint32_t pred = 0;
    std::vector<float> probs(K);
    for (uint32_t i = 0; i < nd; ++i) {
        const float* row = lattice + (size_t)i * row_stride;
        const float* scores = row + K + (size_t)pred * K;
        uint32_t best_k = 0;
        for (uint32_t k = 1; k < K; ++k) if (scores[k] > scores[best_k]) best_k = k;

        if (sample) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                probs[k] = std::exp((scores[k] - scores[best_k]) / eff_temp);
                sum += probs[k];
            }
            for (uint32_t k = 0; k < K; ++k) probs[k] /= sum;
            double u = rng_uniform(rng);
            uint32_t chosen = best_k;
            for (uint32_t k = 0; k < K; ++k) {
                u -= probs[k];
                if (u < 0.0) { chosen = k; break; }
            }
            pred = chosen;
            if (out_q) {
                auto& q = out_q->emplace_back();
                q.reserve(K);
                for (uint32_t k = 0; k < K; ++k) q.push_back({(int32_t)row[k], probs[k]});
            }
        } else {
            pred = best_k;
        }
        draft.push_back((int32_t)row[pred]);
    }
    return draft;
}

const float* Engine::forward(const int32_t* tokens, uint32_t n, uint32_t pos0,
                             bool compute_logits, bool all_logits, bool capture_feats, std::string& err) {
    if (pos0 + n > opts_.max_ctx) { err = "muse: context overflow"; return nullptr; }
    if (capture_feats && has_draft_) {
        run_target_chunk(tokens, n, pos0, compute_logits, all_logits, true, 0u, n);
    } else {
        run_target_chunk(tokens, n, pos0, compute_logits, all_logits, false, 0u, 0u);
    }
    kv_len_ = pos0 + n;
    return compute_logits ? b_logits_.as<float>() : nullptr;
}

std::vector<int32_t> Engine::generate(const std::vector<int32_t>& prompt, int max_new_tokens,
                                      float temp, float top_p, int top_k, float min_p, uint64_t seed,
                                      const std::function<bool(int32_t)>& on_token,
                                      GenStats& stats, std::string& err,
                                      const std::function<bool(uint32_t, uint32_t)>& on_prefill_progress) {
    stats = GenStats{};
    stats.prompt_tokens = (int)prompt.size();
    if (prompt.empty()) { err = "muse: empty prompt"; return {}; }
    if ((uint32_t)(prompt.size() + std::max(0, max_new_tokens) + 16) > opts_.max_ctx) {
        err = "muse: prompt + max_tokens exceeds context limit " + std::to_string(opts_.max_ctx);
        return {};
    }

    uint64_t rng = seed ? seed : ((uint64_t)std::random_device{}() | 1ull);
    const double t_pref0 = now_ms();

    // Prefix cache reuse (live SWA ring or end-of-prefill SWA + DFlash-2 KV snapshot)
    const size_t slack = cfg_.swa_ring - cfg_.sliding_window; // 32
    size_t lcp_live = 0;
    if (!opts_.no_prefix_cache && !cached_tokens_.empty() && kv_len_ == cached_tokens_.size()) {
        while (lcp_live < cached_tokens_.size() && lcp_live + 1 < prompt.size() &&
               cached_tokens_[lcp_live] == prompt[lcp_live]) ++lcp_live;
        if (kv_len_ - lcp_live > slack || (has_draft_ && df_kv_len_ < lcp_live)) lcp_live = 0;
    }
    size_t lcp_snap = 0;
    if (!opts_.no_prefix_cache && snap_len_ > 0 && cached_tokens_.size() >= snap_len_ &&
        std::equal(snap_tokens_.begin(), snap_tokens_.end(), cached_tokens_.begin())) {
        while (lcp_snap < snap_len_ && lcp_snap + 1 < prompt.size() &&
               snap_tokens_[lcp_snap] == prompt[lcp_snap]) ++lcp_snap;
        if (snap_len_ - lcp_snap > slack) lcp_snap = 0;
    }
    size_t lcp = lcp_live;
    if (lcp_snap > lcp_live) {
        const size_t swa_bytes = (size_t)cfg_.swa_ring * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
        for (size_t i = 0; i < swa_k_.size(); ++i) {
            std::memcpy(swa_k_[i].ptr, snap_swa_k_[i].data(), swa_bytes);
            std::memcpy(swa_v_[i].ptr, snap_swa_v_[i].data(), swa_bytes);
        }
        if (has_draft_) {
            const size_t df_kv_bytes = (size_t)dcfg_.swa_ring * dcfg_.n_head_kv * dcfg_.head_dim * sizeof(uint16_t);
            for (size_t i = 0; i < df_k_.size(); ++i) {
                std::memcpy(df_k_[i].ptr, snap_df_k_[i].data(), df_kv_bytes);
                std::memcpy(df_v_[i].ptr, snap_df_v_[i].data(), df_kv_bytes);
            }
        }
        lcp = lcp_snap;
        kv_len_ = (uint32_t)lcp;
        df_kv_len_ = (uint32_t)lcp;
        cached_tokens_.resize(lcp);
    }

    stats.cached_tokens = (int)lcp;
    stats.new_prompt_tokens = (int)(prompt.size() - lcp);
    const uint32_t N = (uint32_t)prompt.size();
    const uint32_t df_win_start = (has_draft_ && N > dcfg_.sliding_window) ? (N - dcfg_.sliding_window) : 0u;

    // Prefill uncached prompt tokens in chunks
    const uint32_t chunk = std::max<uint32_t>(1u, opts_.prompt_chunk);
    for (uint32_t off = (uint32_t)lcp; off < N; off += chunk) {
        const uint32_t c = std::min(chunk, N - off);
        const bool is_last = (off + c == N);
        // Only capture & inject DFlash-2 features within trailing SWA-2048 window of prompt
        uint32_t f_off = 0, f_cnt = 0;
        if (has_draft_ && off + c > df_win_start) {
            const uint32_t cap_beg = std::max(off, df_win_start);
            f_off = cap_beg - off;
            f_cnt = (off + c) - cap_beg;
        }
        run_target_chunk(prompt.data() + off, c, off, is_last, false, f_cnt > 0, f_off, f_cnt);
        if (f_cnt > 0) {
            inject_dflash(f_cnt, off + f_off);
            df_kv_len_ = off + c;
        }
        if (on_prefill_progress && !on_prefill_progress(off + c, N)) {
            reset_cache();
            stats.prompt_ms = now_ms() - t_pref0;
            return {};
        }
    }
    kv_len_ = N;
    cached_tokens_ = prompt;
    if (has_draft_) df_kv_len_ = N;

    // Snapshot SWA ring + DFlash-2 KV cache at end of prompt prefill for multi-turn prefix reuse
    if (!opts_.no_prefix_cache && N >= 256u) {
        const size_t swa_bytes = (size_t)cfg_.swa_ring * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
        if (snap_swa_k_.size() != swa_k_.size()) {
            snap_swa_k_.resize(swa_k_.size());
            snap_swa_v_.resize(swa_v_.size());
            for (size_t i = 0; i < swa_k_.size(); ++i) {
                snap_swa_k_[i].resize(swa_bytes);
                snap_swa_v_[i].resize(swa_bytes);
            }
        }
        for (size_t i = 0; i < swa_k_.size(); ++i) {
            std::memcpy(snap_swa_k_[i].data(), swa_k_[i].ptr, swa_bytes);
            std::memcpy(snap_swa_v_[i].data(), swa_v_[i].ptr, swa_bytes);
        }
        if (has_draft_) {
            const size_t df_kv_bytes = (size_t)dcfg_.swa_ring * dcfg_.n_head_kv * dcfg_.head_dim * sizeof(uint16_t);
            if (snap_df_k_.size() != df_k_.size()) {
                snap_df_k_.resize(df_k_.size());
                snap_df_v_.resize(df_v_.size());
                for (size_t i = 0; i < df_k_.size(); ++i) {
                    snap_df_k_[i].resize(df_kv_bytes);
                    snap_df_v_[i].resize(df_kv_bytes);
                }
            }
            for (size_t i = 0; i < df_k_.size(); ++i) {
                std::memcpy(snap_df_k_[i].data(), df_k_[i].ptr, df_kv_bytes);
                std::memcpy(snap_df_v_[i].data(), df_v_[i].ptr, df_kv_bytes);
            }
        }
        snap_tokens_ = prompt;
        snap_len_ = N;
    }

    stats.prompt_ms = now_ms() - t_pref0;
    stats.prefill_tok_s = stats.prompt_ms > 0.0 ? (1000.0 * stats.new_prompt_tokens / stats.prompt_ms) : 0.0;

    if (max_new_tokens <= 0) return {};

    const double t_dec0 = now_ms();
    std::vector<int32_t> generated;
    generated.reserve((size_t)max_new_tokens);

    int32_t next_tok = (temp <= 0.0f)
        ? b_argmax_.as<int32_t>()[0]
        : sample_logits(b_logits_.as<float>(), (int)cfg_.n_vocab, temp, top_p, top_k, min_p, rng);

    auto emit = [&](int32_t tok) -> bool {
        generated.push_back(tok);
        if (tok_.is_stop_token(tok)) return false;
        if (on_token && !on_token(tok)) return false;
        return (int)generated.size() < max_new_tokens;
    };

    if (!emit(next_tok)) {
        stats.completion_tokens = (int)generated.size();
        stats.decode_ms = now_ms() - t_dec0;
        stats.decode_tok_s = stats.decode_ms > 0.0 ? (1000.0 * stats.completion_tokens / stats.decode_ms) : 0.0;
        return generated;
    }

    uint32_t pos = N;
    if (!has_draft_ || opts_.spec_k <= 0) {
        // Target-only decode loop
        while ((int)generated.size() < max_new_tokens && pos < opts_.max_ctx) {
            run_target_chunk(&next_tok, 1u, pos, true, false, false, 0u, 0u);
            cached_tokens_.push_back(next_tok);
            pos += 1u;
            kv_len_ = pos;
            next_tok = (temp <= 0.0f)
                ? b_argmax_.as<int32_t>()[0]
                : sample_logits(b_logits_.as<float>(), (int)cfg_.n_vocab, temp, top_p, top_k, min_p, rng);
            if (!emit(next_tok)) break;
        }
    } else {
        // DFlash-2 lossless speculative decode loop
        const bool stochastic = (temp > 0.0f);
        std::vector<int32_t> verify_ids;
        std::vector<std::vector<std::pair<int32_t, float>>> q_dists;
        std::vector<std::pair<int32_t, float>> p_dist;
        verify_ids.reserve((size_t)opts_.spec_k + 1u);

        uint32_t pending_inj_n = 0, pending_inj_pos0 = 0;
        while ((int)generated.size() < max_new_tokens && pos + (uint32_t)opts_.spec_k + 1u < opts_.max_ctx) {
            const int n_draft = std::min(opts_.spec_k, max_new_tokens - (int)generated.size());
            if (n_draft <= 0) break;

            const auto drafted = draft_dflash(next_tok, pos, n_draft, stochastic, temp, rng,
                                              stochastic ? &q_dists : nullptr, pending_inj_n, pending_inj_pos0);
            pending_inj_n = 0;
            const uint32_t nd = (uint32_t)drafted.size();
            verify_ids.clear();
            verify_ids.push_back(next_tok);
            for (int32_t d : drafted) verify_ids.push_back(d);

            run_target_chunk(verify_ids.data(), nd + 1u, pos, true, true, true, 0u, nd + 1u);

            uint32_t n_acc = 0;
            int32_t bonus_tok = 0;
            const int32_t* argmax_arr = b_argmax_.as<int32_t>();
            const float* logits_all = b_logits_.as<float>();

            if (!stochastic) {
                for (uint32_t i = 0; i < nd; ++i) {
                    const int32_t tgt = argmax_arr[i];
                    if (tgt == drafted[i]) {
                        ++n_acc;
                    } else {
                        bonus_tok = tgt;
                        break;
                    }
                }
                if (n_acc == nd) bonus_tok = argmax_arr[nd];
            } else {
                // Exact rejection sampling: accept d_i with min(1, p_i(d_i) / q_i(d_i)); residual max(0, p_i - q_i)
                bool rejected = false;
                for (uint32_t i = 0; i < nd; ++i) {
                    compute_filtered_probs(logits_all + (size_t)i * cfg_.n_vocab, (int)cfg_.n_vocab,
                                           temp, top_p, top_k, min_p, p_dist);
                    const int32_t d_tok = drafted[i];
                    float p_d = 0.0f, q_d = 0.0f;
                    for (const auto& kv : p_dist) if (kv.first == d_tok) { p_d = kv.second; break; }
                    for (const auto& kv : q_dists[i]) if (kv.first == d_tok) { q_d = kv.second; break; }
                    const double r = (q_d > 0.0f) ? std::min(1.0, (double)p_d / (double)q_d) : 0.0;
                    if (rng_uniform(rng) < r) {
                        ++n_acc;
                    } else {
                        // Sample from normalized max(0, p - q)
                        double res_sum = 0.0;
                        std::vector<std::pair<int32_t, float>> res;
                        res.reserve(p_dist.size());
                        for (const auto& kv : p_dist) {
                            float qv = 0.0f;
                            for (const auto& qkv : q_dists[i]) if (qkv.first == kv.first) { qv = qkv.second; break; }
                            const float diff = std::max(0.0f, kv.second - qv);
                            if (diff > 0.0f) { res.push_back({kv.first, diff}); res_sum += diff; }
                        }
                        if (res_sum > 0.0) {
                            double u = rng_uniform(rng) * res_sum;
                            bonus_tok = res[0].first;
                            for (const auto& kv : res) {
                                u -= kv.second;
                                if (u <= 0.0) { bonus_tok = kv.first; break; }
                            }
                        } else {
                            bonus_tok = p_dist.empty() ? argmax_arr[i] : p_dist[0].first;
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus_tok = sample_logits(logits_all + (size_t)nd * cfg_.n_vocab, (int)cfg_.n_vocab,
                                              temp, top_p, top_k, min_p, rng);
                }
            }

            // Commit strictly the evaluated tokens verify_ids[0..n_acc] into cached_tokens_ & KV lengths!
            const uint32_t n_commit = n_acc + 1u;
            for (uint32_t i = 0; i < n_commit; ++i) cached_tokens_.push_back(verify_ids[i]);
            pending_inj_n = n_commit;
            pending_inj_pos0 = pos;
            pos += n_commit;
            kv_len_ = pos;
            df_kv_len_ = pos;

            stats.spec_rounds += 1;
            stats.spec_drafted += nd;
            stats.spec_accepted += n_acc;
            prof_.spec_rounds += 1;
            prof_.spec_drafted += nd;
            prof_.spec_accepted += n_acc;

            bool keep_going = true;
            for (uint32_t i = 0; i < n_acc; ++i) {
                if (!emit(drafted[i])) { keep_going = false; break; }
            }
            if (keep_going) {
                if (!emit(bonus_tok)) keep_going = false;
            }
            next_tok = bonus_tok;
            if (!keep_going) break;
        }
        if (pending_inj_n > 0) {
            inject_dflash(pending_inj_n, pending_inj_pos0);
            pending_inj_n = 0;
        }
    }

    stats.completion_tokens = (int)generated.size();
    stats.decode_ms = now_ms() - t_dec0;
    stats.decode_tok_s = stats.decode_ms > 0.0 ? (1000.0 * stats.completion_tokens / stats.decode_ms) : 0.0;
    if (stats.spec_rounds > 0) {
        stats.mean_accept_len = (double)(stats.spec_accepted + stats.spec_rounds) / (double)stats.spec_rounds;
    }
    return generated;
}

void Engine::print_profile() const {
    std::fprintf(stderr,
        "--- strata-muse profile ---\n"
        "  prefill: %.1f ms (%llu tok, %.1f tok/s)\n"
        "  decode : %.1f ms (%llu steps)\n"
        "  verify : %.1f ms (%llu steps, %llu tok, %.2f ms/step)\n"
        "  df_inj : %.1f ms (%llu tok)\n"
        "  df_dft : %.1f ms (%llu calls, %.2f ms/call)\n"
        "  spec   : %llu rounds | drafted=%llu accepted=%llu (%.1f%%, mean len=%.2f)\n",
        prof_.target_prefill_ms, (unsigned long long)prof_.prefill_tokens,
        prof_.target_prefill_ms > 0.0 ? (1000.0 * prof_.prefill_tokens / prof_.target_prefill_ms) : 0.0,
        prof_.target_decode_ms, (unsigned long long)prof_.decode_steps,
        prof_.target_verify_ms, (unsigned long long)prof_.verify_steps, (unsigned long long)prof_.verify_tokens,
        prof_.verify_steps > 0 ? (prof_.target_verify_ms / prof_.verify_steps) : 0.0,
        prof_.dflash_inject_ms, (unsigned long long)prof_.inject_tokens,
        prof_.dflash_draft_ms, (unsigned long long)prof_.draft_calls,
        prof_.draft_calls > 0 ? (prof_.dflash_draft_ms / prof_.draft_calls) : 0.0,
        (unsigned long long)prof_.spec_rounds, (unsigned long long)prof_.spec_drafted,
        (unsigned long long)prof_.spec_accepted,
        prof_.spec_drafted > 0 ? (100.0 * prof_.spec_accepted / prof_.spec_drafted) : 0.0,
        prof_.spec_rounds > 0 ? ((double)(prof_.spec_accepted + prof_.spec_rounds) / prof_.spec_rounds) : 0.0);
}

}  // namespace muse
