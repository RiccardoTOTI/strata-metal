// engine/metal/src/dory/dory_engine.cpp - Standalone Metal 4 NVIDIA-Nemotron-Labs-Dory2.0-4B engine.

#include "dory_engine.h"

#include "ref_quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace dory {

namespace {

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
inline size_t page_sz() { return 4096u; }

inline uint32_t dq_unit(int t) {
    return (t == ref::Q2_0 || t == ref::NVFP4 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 ||
            t == ref::IQ3_XXS || t == ref::IQ2_XXS || t == ref::IQ2_XS || t == ref::IQ2_S ||
            t == ref::IQ1_M || t == ref::IQ1_S)
        ? 16u : 32u;
}

inline float softplus_f64(double x) {
    return (float)(x > 20.0 ? x : std::log1p(std::exp(x)));
}

inline float silu_f64(double x) {
    return (float)(x / (1.0 + std::exp(-x)));
}

struct DoryNormArgs     { uint32_t n, T; float eps; uint32_t has_cond, emit_f16; };
struct DoryBoundaryArgs { uint32_t n, T; float eps; uint32_t has_gate, has_cond, emit_f16; };
struct DoryEntryArgs    { uint32_t n, T; float eps; uint32_t input_mixing, emit_f16; };
struct DoryGateAddArgs  { uint32_t n, dim, has_gate, emit_f16; };
struct DoryConvArgs     { uint32_t C, T, dv, dk, dq, commit; };
struct DoryGdpArgs      { uint32_t H, HK, SK, SV, M, C, T, commit; float l2_eps, out_scale; };
struct DoryGdpNormArgs  { uint32_t vd, hk, gdim; float eps; uint32_t emit_f16; };
struct DoryKvArgs       { uint32_t n_head_kv, head_dim, pos0, T; };
struct DoryAttnArgs     { uint32_t n_head, n_head_kv, head_dim, pos0, T, n_splits; float scale; };
struct GemvArgs         { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct DqArgs           { uint32_t n_in, n_out, row_bytes, perm; };
struct GemmArgs         { int32_t M, N, K, pad; };

inline void push_fd(std::vector<mtl::FlatDispatch>& ds, const mtl::Pipeline* p,
                    std::initializer_list<mtl::FlatArg> args,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    uint32_t tx, uint32_t ty, uint32_t tz,
                    bool barrier = true) {
    mtl::FlatDispatch d;
    d.p = p;
    for (const auto& a : args) d.push_arg(a);
    d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
    d.tg[0] = tx; d.tg[1] = ty; d.tg[2] = tz;
    d.barrier = barrier;
    ds.push_back(d);
}

}  // namespace

Engine::WeightRef Engine::wref(const std::string& name, bool required) const {
    const gguf::Tensor* t = gguf_.find(name);
    if (!t) {
        if (required) {
            std::fprintf(stderr, "strata-dory: missing required tensor %s\n", name.c_str());
            std::exit(2);
        }
        return {};
    }
    WeightRef w;
    w.offset = t->offset;
    w.type = t->type;
    w.cols = t->shape.size() >= 1 ? (uint32_t)t->shape[0] : 1u;
    w.rows = t->shape.size() >= 2 ? (uint32_t)t->shape[1] : 1u;
    w.row_bytes = (uint32_t)ref::row_bytes(t->type, (int)w.cols);
    return w;
}

const mtl::Pipeline& Engine::embed_pipe(int t) {
    auto it = p_embed_.find(t);
    if (it != p_embed_.end()) return it->second;
    mtl::Constants c;
    if (use_ctab_) c.b(23, true);
    auto [ins, _] = p_embed_.emplace(t, cx_.pipeline(lib_dory_, "dory_embed_" + std::to_string(t), c));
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

void Engine::pick_q8_gemv16_cfg(const WeightRef& w, int& lpr, int& nr, int& sg, int& ks) const {
    if (w.rows >= 8192u) {
        lpr = q8_wide_lpr_; nr = q8_wide_nr_; sg = q8_wide_sg_; ks = q8_wide_ks_;
    } else if (w.rows <= 512u) {
        lpr = 32; nr = 1; sg = 4; ks = 1;
    } else {
        lpr = q8_lpr_; nr = q8_nr_; sg = q8_sg_; ks = q8_ks_;
    }
}

void Engine::encode_linear(std::vector<mtl::FlatDispatch>& ds, const WeightRef& w,
                           const mtl::Buffer& x_f32, const mtl::Buffer& x_h, const mtl::Buffer& y,
                           uint32_t T, bool use_gemm, uint32_t x_off, uint32_t y_off, bool barrier) {
    if (use_gemm) {
        const uint32_t unit = dq_unit(w.type);
        DqArgs da{w.cols, w.rows, w.row_bytes, 0};
        push_fd(ds, &dq_f16_pipe(w.type),
                {mtl::FlatArg::B(wt_, w.offset), mtl::FlatArg::B(b_w16_), mtl::FlatArg::V(da)},
                ceil_div(w.cols / unit, 64u), w.rows, 1u, 64u, 1u, 1u, true);
        GemmArgs ga{(int32_t)T, (int32_t)w.rows, (int32_t)w.cols, 0};
        const auto& gp = gemm_pipe(gemm_tm_, gemm_tn_, gemm_sg_);
        push_fd(ds, &gp,
                {mtl::FlatArg::B(x_h, (size_t)x_off * 2u), mtl::FlatArg::B(b_w16_),
                 mtl::FlatArg::B(y, (size_t)y_off * 4u), mtl::FlatArg::V(ga)},
                ceil_div(w.rows, (uint32_t)gemm_tn_), ceil_div(T, (uint32_t)gemm_tm_), 1u,
                (uint32_t)(gemm_sg_ * 32), 1u, 1u, true);
        return;
    }

    int lpr = 32, nr = 1, sg = 4, ks = 1;
    pick_q8_gemv16_cfg(w, lpr, nr, sg, ks);
    const uint32_t rs = (uint32_t)(sg / ks);
    const uint32_t rg = (uint32_t)(32 / lpr);
    const uint32_t rpt = rs * rg * (uint32_t)nr;
    GemvArgs ga{w.cols, w.rows, T, w.row_bytes, w.cols, w.rows};
    if (use_fp32_gemv_) {
        const auto& p = gemv_pipe(w.type, lpr, nr, sg, ks, (int)T);
        push_fd(ds, &p,
                {mtl::FlatArg::B(wt_, w.offset), mtl::FlatArg::B(x_f32, (size_t)x_off * 4u),
                 mtl::FlatArg::B(b_s16_dummy_), mtl::FlatArg::B(y, (size_t)y_off * 4u), mtl::FlatArg::V(ga)},
                ceil_div(w.rows, rpt), 1u, 1u, (uint32_t)(sg * 32), 1u, 1u, barrier);
    } else {
        const auto& p = gemv16_pipe(w.type, lpr, nr, sg, ks, (int)T);
        push_fd(ds, &p,
                {mtl::FlatArg::B(wt_, w.offset), mtl::FlatArg::B(x_h, (size_t)x_off * 2u),
                 mtl::FlatArg::B(b_s16_dummy_), mtl::FlatArg::B(y, (size_t)y_off * 4u), mtl::FlatArg::V(ga)},
                ceil_div(w.rows, rpt), 1u, 1u, (uint32_t)(sg * 32), 1u, 1u, barrier);
    }
}

bool Engine::init(const EngineOpts& opts, std::string& err) {
    opts_ = opts;
    if (const char* ec = std::getenv("STRATA_METAL_PROMPT_CHUNK"); ec && *ec) {
        opts_.prompt_chunk = (uint32_t)std::max(1, std::atoi(ec));
    }
    if (const char* ef = std::getenv("STRATA_DORY_FP32_GEMV"); ef && *ef) {
        use_fp32_gemv_ = (std::atoi(ef) != 0);
    }
    if (const char* eg = std::getenv("STRATA_DORY_GEMM"); eg && *eg) {
        if (!std::strcmp(eg, "128x128x8"))      { gemm_tm_ = 128; gemm_tn_ = 128; gemm_sg_ = 8; }
        else if (!std::strcmp(eg, "128x64x4"))  { gemm_tm_ = 128; gemm_tn_ = 64;  gemm_sg_ = 4; }
        else if (!std::strcmp(eg, "64x128x4"))  { gemm_tm_ = 64;  gemm_tn_ = 128; gemm_sg_ = 4; }
        else if (!std::strcmp(eg, "64x64x8"))   { gemm_tm_ = 64;  gemm_tn_ = 64;  gemm_sg_ = 8; }
        else if (!std::strcmp(eg, "128x64x8"))  { gemm_tm_ = 128; gemm_tn_ = 64;  gemm_sg_ = 8; }
        else if (!std::strcmp(eg, "64x64x4"))   { gemm_tm_ = 64;  gemm_tn_ = 64;  gemm_sg_ = 4; }
    }
    if (const char* eq = std::getenv("STRATA_DORY_Q8_CFG"); eq && *eq) {
        int a, b, c, d;
        if (std::sscanf(eq, "%d,%d,%d,%d", &a, &b, &c, &d) == 4) {
            q8_lpr_ = a; q8_nr_ = b; q8_sg_ = c; q8_ks_ = d;
        }
    }
    if (const char* ew = std::getenv("STRATA_DORY_Q8_WIDE_CFG"); ew && *ew) {
        int a, b, c, d;
        if (std::sscanf(ew, "%d,%d,%d,%d", &a, &b, &c, &d) == 4) {
            q8_wide_lpr_ = a; q8_wide_nr_ = b; q8_wide_sg_ = c; q8_wide_ks_ = d;
        }
    }
    if (const char* es = std::getenv("STRATA_DORY_CACHE_SNAPSHOTS"); es && *es) {
        max_snaps_ = (size_t)std::clamp(std::atoi(es), 1, 32);
    }

    const double t0 = now_ms();
    if (!gguf_.open(opts_.model_path, err)) return false;
    if (!load_config(gguf_, cfg_, err)) return false;
    if (!tok_.load(gguf_, err)) return false;

    if (opts_.kv_cache_mode == 0) kv_mode_ = KvCacheMode::PerLoop;
    else if (opts_.kv_cache_mode == 1) kv_mode_ = KvCacheMode::LastLoop;
    else kv_mode_ = cfg_.kv_cache_mode;

    const uint32_t init_loops = opts_.n_loops > 0
        ? std::clamp(opts_.n_loops, 1u, cfg_.max_loops)
        : std::clamp(cfg_.n_loops_default, 1u, cfg_.max_loops);
    max_loops_alloc_ = std::max(init_loops, cfg_.max_loops);

    std::fprintf(stderr,
        "strata-dory: device=%s | RAM=%.1f GiB | working_set=%.1f GiB\n",
        cx_.device_name().c_str(),
        (double)cx_.physical_memory_bytes() / (1024.0 * 1024.0 * 1024.0),
        (double)cx_.recommended_working_set() / (1024.0 * 1024.0 * 1024.0));

    // Zero-copy wrap GGUF mmap
    uint64_t max_t_span = 0;
    for (const auto& kv : gguf_.tensors) {
        const auto& t = kv.second;
        if (t.shape.size() >= 2) {
            const uint64_t sz = (uint64_t)ref::row_bytes(t.type, (int)t.shape[0]) * t.shape[1];
            if (sz > max_t_span) max_t_span = sz;
        }
    }
    const size_t ps = page_sz();
    const size_t wrap_bytes = (gguf_.file_bytes + ps - 1) & ~(ps - 1);
    wt_ = cx_.wrap(gguf_.map, wrap_bytes, (size_t)std::min<uint64_t>(max_t_span + 65536u, wrap_bytes));

    // Load global weight refs
    w_tok_embd_    = wref("token_embd.weight");
    w_output_norm_ = wref("output_norm.weight");
    w_output_      = wref("output.weight", false);
    if (!w_output_.valid()) w_output_ = w_tok_embd_;

    w_cond_up_w_     = wref("loop_cond_up.weight");
    w_cond_up_b_     = wref("loop_cond_up.bias");
    w_cond_down_w_   = wref("loop_cond_down.weight");
    w_cond_down_b_   = wref("loop_cond_down.bias");
    w_entry_norm_    = wref("loop_entry_norm.weight");
    w_entry_gamma_w_ = wref("loop_entry_gamma.weight");
    w_entry_gamma_b_ = wref("loop_entry_gamma.bias");
    w_entry_beta_w_  = wref("loop_entry_beta.weight");
    w_entry_beta_b_  = wref("loop_entry_beta.bias");
    w_exit_gate_w_   = wref("loop_exit_gate.weight");
    w_exit_gate_b_   = wref("loop_exit_gate.bias");
    if (cfg_.input_mixing) {
        w_input_mix_w_ = wref("loop_input_mix.weight");
        w_input_mix_b_ = wref("loop_input_mix.bias");
    }
    w_state_update_w_ = wref("state_update.weight");
    w_state_update_b_ = wref("state_update.bias");
    w_state_alpha_    = wref("state_alpha.weight");

    // Precompute softplus(state_alpha) on CPU once
    b_state_alpha_sp_ = cx_.alloc((size_t)cfg_.n_embd * sizeof(float));
    {
        std::vector<float> raw(cfg_.n_embd);
        ref::dequant(w_state_alpha_.type, (const uint8_t*)gguf_.map + w_state_alpha_.offset, raw.data(), cfg_.n_embd);
        float* dst = b_state_alpha_sp_.as<float>();
        for (uint32_t i = 0; i < cfg_.n_embd; ++i) dst[i] = softplus_f64((double)raw[i]);
    }

    // Load physical layer refs
    plw_.resize(cfg_.n_layer_physical);
    for (uint32_t p = 0; p < cfg_.n_layer_physical; ++p) {
        auto& l = plw_[p];
        const std::string pre = "blk." + std::to_string(p) + ".";
        l.kind = cfg_.pattern[p];
        l.attn_norm = wref(pre + "attn_norm.weight");
        if (l.kind == '-') {
            l.ffn_up   = wref(pre + "ffn_up.weight");
            l.ffn_down = wref(pre + "ffn_down.weight");
        } else if (l.kind == '*') {
            l.wq = wref(pre + "attn_q.weight");
            l.wk = wref(pre + "attn_k.weight");
            l.wv = wref(pre + "attn_v.weight");
            l.wo = wref(pre + "attn_output.weight");
        } else {
            l.gdp_q      = wref(pre + "attn_q.weight");
            l.gdp_k      = wref(pre + "attn_k.weight");
            l.gdp_v      = wref(pre + "attn_v.weight");
            l.gdp_z      = wref(pre + "attn_gate.weight");
            l.ssm_alpha  = wref(pre + "ssm_alpha.weight");
            l.ssm_beta   = wref(pre + "ssm_beta.weight");
            l.ssm_a      = wref(pre + "ssm_a");
            l.ssm_dt     = wref(pre + "ssm_dt.bias");
            l.ssm_conv1d = wref(pre + "ssm_conv1d.weight");
            l.ssm_norm   = wref(pre + "ssm_norm.weight");
            l.ssm_out    = wref(pre + "ssm_out.weight");
        }
        if (p >= cfg_.n_input) {
            l.cond.gamma_w = wref(pre + "loop_gamma.weight");
            l.cond.gamma_b = wref(pre + "loop_gamma.bias");
            l.cond.beta_w  = wref(pre + "loop_beta.weight");
            l.cond.beta_b  = wref(pre + "loop_beta.bias");
            l.cond.gate_w  = wref(pre + "loop_gate.weight");
            l.cond.gate_b  = wref(pre + "loop_gate.bias");
            if (cfg_.adapter_rank > 0) {
                l.cond.adapter_gate_w = wref(pre + "loop_adapter_gate.weight");
                l.cond.adapter_gate_b = wref(pre + "loop_adapter_gate.bias");
                l.cond.adapter_up     = wref(pre + "loop_adapter_up.weight");
                l.cond.adapter_down   = wref(pre + "loop_adapter_down.weight");
            }
        }
    }

    // Compile Metal libraries (reusing quant/units/mma/dense_mm/gemv unchanged!)
    lib_dense_ = cx_.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "gemv.metal"},
                             "#define STRATA_METAL_F16 1\n");
    lib_dory_ = cx_.compile({"quant.metal", "units.metal", "mma.metal", "dory.metal"},
                            "#define STRATA_METAL_F16 1\n");

    p_rms_cond_     = cx_.pipeline(lib_dory_, "dory_rms_cond");
    p_entry_cond_   = cx_.pipeline(lib_dory_, "dory_entry_cond");
    p_add_          = cx_.pipeline(lib_dory_, "dory_add");
    p_add_f16_      = cx_.pipeline(lib_dory_, "dory_add_f16");
    p_gate_add_     = cx_.pipeline(lib_dory_, "dory_gate_add");
    p_gate_add_rms_ = cx_.pipeline(lib_dory_, "dory_gate_add_rms_cond");
    p_copy_         = cx_.pipeline(lib_dory_, "dory_copy_f32");
    p_mul_vec_      = cx_.pipeline(lib_dory_, "dory_mul_vec");
    p_mul_vec_f16_  = cx_.pipeline(lib_dory_, "dory_mul_vec_f16");
    p_state_update_ = cx_.pipeline(lib_dory_, "dory_state_update");
    p_relu2_        = cx_.pipeline(lib_dory_, "dory_relu2");
    p_f32_to_f16_   = cx_.pipeline(lib_dory_, "dory_f32_to_f16");
    p_add_bias_     = cx_.pipeline(lib_dory_, "dory_add_bias_vec");
    p_conv_silu_    = cx_.pipeline(lib_dory_, "dory_gdp_conv_silu");
    p_gdp_step_     = cx_.pipeline(lib_dory_, "dory_gdp_step");
    p_gdp_gate_norm_= cx_.pipeline(lib_dory_, "dory_gdp_gate_norm");
    p_kv_store_     = cx_.pipeline(lib_dory_, "dory_kv_store_f16");
    p_attn_dec_     = cx_.pipeline(lib_dory_, "dory_attn_decode_f16");
    p_attn_red_     = cx_.pipeline(lib_dory_, "dory_attn_reduce");
    p_attn_pre_     = cx_.pipeline(lib_dory_, "dory_attn_prefill_f16");
    p_argmax_       = cx_.pipeline(lib_dory_, "dory_argmax_f32");

    // Pre-warm pipelines
    (void)embed_pipe(w_tok_embd_.type);
    (void)dq_f16_pipe(w_output_.type);
    (void)gemm_pipe(gemm_tm_, gemm_tn_, gemm_sg_);
    (void)gemv16_pipe(ref::Q8_0, q8_lpr_, q8_nr_, q8_sg_, q8_ks_, 1);
    (void)gemv16_pipe(ref::Q8_0, q8_wide_lpr_, q8_wide_nr_, q8_wide_sg_, q8_wide_ks_, 1);
    (void)gemv16_pipe(ref::Q8_0, 32, 1, 4, 1, 1);

    // Allocate reusable buffers
    dummy_ = cx_.alloc(64);
    b_s16_dummy_ = cx_.alloc((size_t)std::max(cfg_.n_ff, cfg_.n_embd) * sizeof(float));
    b_w16_ = cx_.alloc((size_t)cfg_.n_ff * cfg_.n_embd * sizeof(uint16_t));
    b_logits_ = cx_.alloc((size_t)cfg_.n_vocab * sizeof(float));
    b_argmax_ = cx_.alloc(8u * sizeof(int32_t));
    b_part_o_ = cx_.alloc((size_t)8u * n_splits_max_ * cfg_.n_head * cfg_.head_dim * sizeof(float));
    b_part_ml_ = cx_.alloc((size_t)8u * n_splits_max_ * cfg_.n_head * 2u * sizeof(float));

    // Pre-allocate KV & GDP/conv slots for max_loops_alloc_ so switching k=1..4 needs zero realloc
    allocate_state_slots(max_loops_alloc_);
    ensure_scratch(std::max<uint32_t>(1u, opts_.prompt_chunk));

    if (!set_loops(init_loops, err)) return false;

    std::fprintf(stderr,
        "strata-dory: ready | %u phys (%u+%u+%u) loops=%u (eff=%u) | kv=%s max_ctx=%u | vocab=%u | %.1f ms\n",
        cfg_.n_layer_physical, cfg_.n_input, cfg_.n_recurrent, cfg_.n_output,
        n_loops_, cfg_.n_virtual_layers(n_loops_),
        kv_mode_ == KvCacheMode::LastLoop ? "last_loop" : "per_loop",
        opts_.max_ctx, cfg_.n_vocab, now_ms() - t0);
    return true;
}

void Engine::allocate_state_slots(uint32_t max_loops) {
    uint32_t n_kv = 0, n_gdp = 0;
    for (uint32_t p = 0; p < cfg_.n_input; ++p) {
        if (cfg_.pattern[p] == '*') ++n_kv;
        else if (cfg_.pattern[p] == 'M') ++n_gdp;
    }
    uint32_t rec_kv = 0, rec_gdp = 0;
    for (uint32_t p = cfg_.n_input; p < cfg_.n_input + cfg_.n_recurrent; ++p) {
        if (cfg_.pattern[p] == '*') ++rec_kv;
        else if (cfg_.pattern[p] == 'M') ++rec_gdp;
    }
    n_kv += (kv_mode_ == KvCacheMode::LastLoop) ? rec_kv : rec_kv * max_loops;
    n_gdp += rec_gdp * max_loops; // GDP & conv states are ALWAYS per-loop
    for (uint32_t p = cfg_.n_input + cfg_.n_recurrent; p < cfg_.n_layer_physical; ++p) {
        if (cfg_.pattern[p] == '*') ++n_kv;
        else if (cfg_.pattern[p] == 'M') ++n_gdp;
    }

    const size_t kv_bytes = (size_t)opts_.max_ctx * cfg_.kvdim() * sizeof(uint16_t);
    kv_k_.reserve(n_kv);
    kv_v_.reserve(n_kv);
    for (uint32_t i = 0; i < n_kv; ++i) {
        kv_k_.push_back(cx_.alloc_lazy(kv_bytes));
        kv_v_.push_back(cx_.alloc_lazy(kv_bytes));
    }

    const size_t gdp_bytes = (size_t)cfg_.ssm_dt_rank * cfg_.sv() * cfg_.ssm_d_state * sizeof(float);
    const size_t conv_bytes = (size_t)(cfg_.ssm_d_conv - 1u) * cfg_.cd() * sizeof(float);
    gdp_s_.reserve(n_gdp);
    gdp_conv_.reserve(n_gdp);
    for (uint32_t i = 0; i < n_gdp; ++i) {
        gdp_s_.push_back(cx_.alloc(gdp_bytes));
        gdp_conv_.push_back(cx_.alloc(conv_bytes));
    }
}

void Engine::ensure_scratch(uint32_t T) {
    if (T <= scratch_T_) return;
    scratch_T_ = T;
    auto realloc_b = [&](mtl::Buffer& b, size_t bytes) {
        if (b.handle) cx_.free(b);
        b = cx_.alloc(bytes);
    };
    const uint32_t E = cfg_.n_embd;
    const uint32_t qdim = cfg_.qdim();
    const uint32_t kvdim = cfg_.kvdim();
    const uint32_t m = cfg_.ssm_householder;
    const uint32_t vd = cfg_.vd();
    const uint32_t kd = cfg_.kd();
    const uint32_t cd = cfg_.cd();
    const uint32_t hv = cfg_.ssm_dt_rank;
    const uint32_t ar = std::max(1u, cfg_.adapter_rank);

    realloc_b(b_toks_,      (size_t)T * sizeof(int32_t));
    realloc_b(b_h_,         (size_t)T * E * sizeof(float));
    realloc_b(b_input_h_,   (size_t)T * E * sizeof(float));
    realloc_b(b_state_,     (size_t)T * E * sizeof(float));
    realloc_b(b_loop_in_,   (size_t)T * E * sizeof(float));
    realloc_b(b_x_,         (size_t)T * E * sizeof(float));
    realloc_b(b_xh_,        (size_t)T * E * sizeof(uint16_t));
    realloc_b(b_tmp_,       (size_t)T * E * sizeof(float));
    realloc_b(b_su_,        (size_t)T * E * sizeof(float));
    realloc_b(b_ad_h_,      (size_t)T * ar * sizeof(float));
    realloc_b(b_ad_hh_,     (size_t)T * ar * sizeof(uint16_t));
    realloc_b(b_q_,         (size_t)T * std::max(qdim, kd) * sizeof(float));
    realloc_b(b_k_,         (size_t)T * std::max(kvdim, m * kd) * sizeof(float));
    realloc_b(b_v_,         (size_t)T * std::max(kvdim, m * vd) * sizeof(float));
    realloc_b(b_z_,         (size_t)T * vd * sizeof(float));
    realloc_b(b_o_,         (size_t)T * qdim * sizeof(float));
    realloc_b(b_oh_,        (size_t)T * qdim * sizeof(uint16_t));
    realloc_b(b_gdp_mixed_, (size_t)T * cd * sizeof(float));
    realloc_b(b_gdp_alpha_, (size_t)T * hv * sizeof(float));
    realloc_b(b_gdp_beta_,  (size_t)T * m * hv * sizeof(float));
    realloc_b(b_gdp_out_,   (size_t)T * vd * sizeof(float));
    realloc_b(b_gdp_norm_,  (size_t)T * vd * sizeof(float));
    realloc_b(b_gdp_norm_h_,(size_t)T * vd * sizeof(uint16_t));
    realloc_b(b_ffh_,       (size_t)T * cfg_.n_ff * sizeof(float));
    realloc_b(b_ffhh_,      (size_t)T * cfg_.n_ff * sizeof(uint16_t));
}

bool Engine::set_loops(uint32_t n_loops, std::string& err) {
    n_loops = std::clamp(n_loops, 1u, max_loops_alloc_);
    if (n_loops == n_loops_ && cond_loops_built_ == n_loops) return true;

    n_loops_ = n_loops;
    cond_loops_built_ = n_loops;

    // CPU FP64 linear helper (works for any GGUF weight type: Q8_0, F32, BF16, F16)
    auto cpu_linear = [&](const WeightRef& w, const WeightRef& b, const std::vector<double>& x,
                          std::vector<double>& y, double bias_add = 0.0) {
        y.assign(w.rows, bias_add);
        std::vector<float> row_f(w.cols);
        const uint8_t* wbase = (const uint8_t*)gguf_.map + w.offset;
        for (uint32_t r = 0; r < w.rows; ++r) {
            ref::dequant(w.type, wbase + (size_t)r * w.row_bytes, row_f.data(), w.cols);
            double acc = bias_add;
            for (uint32_t c = 0; c < w.cols; ++c) acc += (double)row_f[c] * x[c];
            y[r] = acc;
        }
        if (b.valid()) {
            std::vector<float> bf(w.rows);
            ref::dequant(b.type, (const uint8_t*)gguf_.map + b.offset, bf.data(), w.rows);
            for (uint32_t r = 0; r < w.rows; ++r) y[r] += (double)bf[r];
        }
    };
    auto upload_vec = [&](mtl::Buffer& buf, const std::vector<double>& v) {
        if (!buf.handle) buf = cx_.alloc(v.size() * sizeof(float));
        float* dst = buf.as<float>();
        for (size_t i = 0; i < v.size(); ++i) dst[i] = (float)v[i];
    };

    // Build sinusoidal loop embeddings & conditioning vectors c[k] for k=0..n_loops-1
    const uint32_t half = cfg_.n_cond / 2u;
    std::vector<double> freq(half);
    for (uint32_t j = 0; j < half; ++j) {
        freq[j] = std::exp(-std::log(100.0) * (double)j / (double)half);
    }
    const double budget = (double)std::min(n_loops_, cfg_.max_loops) / (double)cfg_.max_loops;
    auto embed_val = [&](double v, std::vector<double>& out, size_t off) {
        for (uint32_t j = 0; j < half; ++j) {
            const double ang = 100.0 * v * freq[j];
            out[off + j] = std::cos(ang);
            out[off + half + j] = std::sin(ang);
        }
    };

    entry_bufs_.resize(n_loops_);
    rec_cond_.resize(n_loops_);
    std::vector<double> c_last;
    std::vector<double> tmp;

    for (uint32_t k = 0; k < n_loops_; ++k) {
        const double progress = (double)(k + 1u) / (double)n_loops_;
        std::vector<double> raw(2u * cfg_.n_cond, 0.0);
        embed_val(progress, raw, 0);
        embed_val(budget, raw, cfg_.n_cond);

        std::vector<double> h_cond;
        cpu_linear(w_cond_up_w_, w_cond_up_b_, raw, h_cond);
        for (double& v : h_cond) v = (double)silu_f64(v);
        std::vector<double> ck;
        cpu_linear(w_cond_down_w_, w_cond_down_b_, h_cond, ck);
        if (k + 1u == n_loops_) c_last = ck;

        // Entry & exit vectors for loop k
        cpu_linear(w_entry_gamma_w_, w_entry_gamma_b_, ck, tmp, 1.0);
        upload_vec(entry_bufs_[k].scale, tmp);
        cpu_linear(w_entry_beta_w_, w_entry_beta_b_, ck, tmp, 0.0);
        upload_vec(entry_bufs_[k].shift, tmp);
        if (cfg_.input_mixing) {
            cpu_linear(w_input_mix_w_, w_input_mix_b_, ck, tmp, 0.0);
            upload_vec(entry_bufs_[k].input_mix, tmp);
        } else if (!entry_bufs_[k].input_mix.handle) {
            entry_bufs_[k].input_mix = cx_.alloc((size_t)cfg_.n_embd * sizeof(float));
        }
        // exit_gate bias offset: +1.0 for k == 0, +0.0 for k > 0
        cpu_linear(w_exit_gate_w_, w_exit_gate_b_, ck, tmp, (k == 0u) ? 1.0 : 0.0);
        upload_vec(entry_bufs_[k].exit_gate, tmp);

        // Recurrent block conditioning
        rec_cond_[k].resize(cfg_.n_recurrent);
        for (uint32_t i = 0; i < cfg_.n_recurrent; ++i) {
            const auto& cw = plw_[cfg_.n_input + i].cond;
            auto& cb = rec_cond_[k][i];
            cpu_linear(cw.gamma_w, cw.gamma_b, ck, tmp, 1.0);
            upload_vec(cb.scale, tmp);
            cpu_linear(cw.beta_w, cw.beta_b, ck, tmp, 0.0);
            upload_vec(cb.shift, tmp);
            cpu_linear(cw.gate_w, cw.gate_b, ck, tmp, 1.0);
            upload_vec(cb.gate, tmp);
            if (cfg_.adapter_rank > 0) {
                cpu_linear(cw.adapter_gate_w, cw.adapter_gate_b, ck, tmp, 0.0);
                upload_vec(cb.adapter_gate, tmp);
            }
        }
    }

    // Output block conditioning uses conditions.back() (c[n_loops - 1])
    out_cond_.resize(cfg_.n_output);
    for (uint32_t i = 0; i < cfg_.n_output; ++i) {
        const auto& cw = plw_[cfg_.n_input + cfg_.n_recurrent + i].cond;
        auto& cb = out_cond_[i];
        cpu_linear(cw.gamma_w, cw.gamma_b, c_last, tmp, 1.0);
        upload_vec(cb.scale, tmp);
        cpu_linear(cw.beta_w, cw.beta_b, c_last, tmp, 0.0);
        upload_vec(cb.shift, tmp);
        cpu_linear(cw.gate_w, cw.gate_b, c_last, tmp, 1.0);
        upload_vec(cb.gate, tmp);
        if (cfg_.adapter_rank > 0) {
            cpu_linear(cw.adapter_gate_w, cw.adapter_gate_b, c_last, tmp, 0.0);
            upload_vec(cb.adapter_gate, tmp);
        }
    }

    // Rebuild virtual layer -> KV / GDP slot maps
    const uint32_t n_virt = cfg_.n_virtual_layers(n_loops_);
    v_to_kv_slot_.assign(n_virt, -1);
    v_to_gdp_slot_.assign(n_virt, -1);
    int next_kv = 0, next_gdp = 0;
    std::vector<int> shared_rec_kv(cfg_.n_recurrent, -1);
    uint32_t vl = 0;
    for (uint32_t p = 0; p < cfg_.n_input; ++p, ++vl) {
        if (cfg_.pattern[p] == '*') v_to_kv_slot_[vl] = next_kv++;
        else if (cfg_.pattern[p] == 'M') v_to_gdp_slot_[vl] = next_gdp++;
    }
    for (uint32_t k = 0; k < n_loops_; ++k) {
        for (uint32_t i = 0; i < cfg_.n_recurrent; ++i, ++vl) {
            const uint32_t p = cfg_.n_input + i;
            if (cfg_.pattern[p] == '*') {
                if (kv_mode_ == KvCacheMode::LastLoop) {
                    if (shared_rec_kv[i] < 0) shared_rec_kv[i] = next_kv++;
                    v_to_kv_slot_[vl] = shared_rec_kv[i];
                } else {
                    v_to_kv_slot_[vl] = next_kv++;
                }
            } else if (cfg_.pattern[p] == 'M') {
                v_to_gdp_slot_[vl] = next_gdp++;
            }
        }
    }
    for (uint32_t i = 0; i < cfg_.n_output; ++i, ++vl) {
        const uint32_t p = cfg_.n_input + cfg_.n_recurrent + i;
        if (cfg_.pattern[p] == '*') v_to_kv_slot_[vl] = next_kv++;
        else if (cfg_.pattern[p] == 'M') v_to_gdp_slot_[vl] = next_gdp++;
    }

    reset_cache();
    (void)err;
    return true;
}

void Engine::reset_cache() {
    cached_tokens_.clear();
    kv_len_ = 0;
    kv_valid_tokens_.clear();
    snaps_.clear();
    for (auto& b : gdp_s_) std::memset(b.ptr, 0, b.bytes);
    for (auto& b : gdp_conv_) std::memset(b.ptr, 0, b.bytes);
}

void Engine::record_kv_tokens(const int32_t* toks, uint32_t n, uint32_t pos0) {
    if (n == 0) return;
    if (pos0 > kv_valid_tokens_.size()) {
        kv_valid_tokens_.resize((size_t)pos0 + n, -1);
    } else {
        kv_valid_tokens_.resize((size_t)pos0 + n);
    }
    std::memcpy(kv_valid_tokens_.data() + pos0, toks, (size_t)n * sizeof(int32_t));
    // Invalidate any snapshot that is no longer a prefix of the KV buffers currently on GPU.
    snaps_.erase(
        std::remove_if(snaps_.begin(), snaps_.end(), [&](const PrefixSnapshot& s) {
            const size_t len = s.tokens.size();
            return len > kv_valid_tokens_.size() ||
                   std::memcmp(s.tokens.data(), kv_valid_tokens_.data(), len * sizeof(int32_t)) != 0;
        }),
        snaps_.end());
}

void Engine::save_prefix_snapshot(const std::vector<int32_t>& toks, uint32_t len, bool pinned) {
    if (opts_.no_prefix_cache || len == 0 || len > toks.size()) return;
    // Deduplicate identical (len, n_loops_, tokens): update pinned flag and promote to MRU.
    for (size_t i = 0; i < snaps_.size(); ++i) {
        auto& s = snaps_[i];
        if (s.n_loops == n_loops_ && s.tokens.size() == len &&
            std::memcmp(s.tokens.data(), toks.data(), (size_t)len * sizeof(int32_t)) == 0) {
            s.pinned = s.pinned || pinned;
            if (i + 1 < snaps_.size()) {
                PrefixSnapshot moved = std::move(s);
                snaps_.erase(snaps_.begin() + (ptrdiff_t)i);
                snaps_.push_back(std::move(moved));
            }
            return;
        }
    }
    // Enforce snapshot cap: evict oldest non-pinned first, or oldest overall if all pinned.
    while (snaps_.size() >= max_snaps_) {
        size_t evict_idx = 0;
        bool found_unpinned = false;
        for (size_t i = 0; i < snaps_.size(); ++i) {
            if (!snaps_[i].pinned) { evict_idx = i; found_unpinned = true; break; }
        }
        (void)found_unpinned;
        snaps_.erase(snaps_.begin() + (ptrdiff_t)evict_idx);
    }
    PrefixSnapshot s;
    s.tokens.assign(toks.begin(), toks.begin() + (ptrdiff_t)len);
    s.n_loops = n_loops_;
    s.pinned = pinned;
    s.gdp_s.resize(gdp_s_.size());
    s.gdp_conv.resize(gdp_conv_.size());
    for (size_t i = 0; i < gdp_s_.size(); ++i) {
        const size_t n = gdp_s_[i].bytes / sizeof(float);
        s.gdp_s[i].resize(n);
        std::memcpy(s.gdp_s[i].data(), gdp_s_[i].ptr, gdp_s_[i].bytes);
    }
    for (size_t i = 0; i < gdp_conv_.size(); ++i) {
        const size_t n = gdp_conv_[i].bytes / sizeof(float);
        s.gdp_conv[i].resize(n);
        std::memcpy(s.gdp_conv[i].data(), gdp_conv_[i].ptr, gdp_conv_[i].bytes);
    }
    snaps_.push_back(std::move(s));
}

bool Engine::restore_prefix_snapshot(const std::vector<int32_t>& prompt, size_t& matched) {
    if (opts_.no_prefix_cache) return false;
    auto kv_ok = [&](size_t len, const int32_t* toks) -> bool {
        return len > 0 && len <= kv_valid_tokens_.size() &&
               std::memcmp(toks, kv_valid_tokens_.data(), len * sizeof(int32_t)) == 0;
    };
    // Fast path: exact continuation from current live state (no copy!)
    if (!cached_tokens_.empty() && cached_tokens_.size() < prompt.size()) {
        const size_t len = cached_tokens_.size();
        if (std::memcmp(cached_tokens_.data(), prompt.data(), len * sizeof(int32_t)) == 0 &&
            kv_ok(len, cached_tokens_.data())) {
            matched = len;
            return true;
        }
    }
    // Snapshot path: pick the longest matching snapshot still valid in GPU KV buffers.
    int best = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < snaps_.size(); ++i) {
        const auto& s = snaps_[i];
        const size_t len = s.tokens.size();
        if (s.n_loops != n_loops_ || len == 0 || len >= prompt.size() || len <= best_len) continue;
        if (std::memcmp(s.tokens.data(), prompt.data(), len * sizeof(int32_t)) == 0 &&
            kv_ok(len, s.tokens.data())) {
            best = (int)i;
            best_len = len;
        }
    }
    if (best >= 0) {
        PrefixSnapshot& s = snaps_[(size_t)best];
        for (size_t i = 0; i < gdp_s_.size(); ++i) {
            std::memcpy(gdp_s_[i].ptr, s.gdp_s[i].data(), gdp_s_[i].bytes);
        }
        for (size_t i = 0; i < gdp_conv_.size(); ++i) {
            std::memcpy(gdp_conv_[i].ptr, s.gdp_conv[i].data(), gdp_conv_[i].bytes);
        }
        cached_tokens_ = s.tokens;
        kv_len_ = (uint32_t)s.tokens.size();
        matched = s.tokens.size();
        // Promote matched snapshot to MRU.
        if ((size_t)best + 1 < snaps_.size()) {
            PrefixSnapshot moved = std::move(snaps_[(size_t)best]);
            snaps_.erase(snaps_.begin() + best);
            snaps_.push_back(std::move(moved));
        }
        return true;
    }
    return false;
}

void Engine::run_layer(std::vector<mtl::FlatDispatch>& ds, uint32_t p, uint32_t v_idx,
                       const CondBufs* cb, const mtl::Buffer& h_buf, uint32_t T, uint32_t pos0,
                       bool use_gemm, bool pre_normed,
                       const WeightRef* next_norm_w, const CondBufs* next_cb) {
    const auto& l = plw_[p];
    const uint32_t E = cfg_.n_embd;
    const uint32_t emit_h = (use_gemm || !use_fp32_gemv_) ? 1u : 0u;
    const bool has_cond = (cb != nullptr);

    // 1. Pre-norm (+ optional scale/shift conditioning), skipped when fused into previous layer's boundary
    if (!pre_normed) {
        DoryNormArgs na{E, T, cfg_.rms_eps, has_cond ? 1u : 0u, emit_h};
        push_fd(ds, &p_rms_cond_,
                {mtl::FlatArg::B(h_buf), mtl::FlatArg::B(wt_, l.attn_norm.offset),
                 mtl::FlatArg::B(has_cond ? cb->scale : dummy_),
                 mtl::FlatArg::B(has_cond ? cb->shift : dummy_),
                 mtl::FlatArg::B(b_x_), mtl::FlatArg::B(b_xh_), mtl::FlatArg::V(na)},
                T, 1u, 1u, 256u, 1u, 1u, true);
    }

    // 2. Optional loop adapter: cur += adapter_up @ (adapter_gate * (adapter_down @ cur))
    if (has_cond && cfg_.adapter_rank > 0) {
        encode_linear(ds, l.cond.adapter_down, b_x_, b_xh_, b_ad_h_, T, use_gemm);
        const uint32_t ad_n = T * cfg_.adapter_rank;
        uint32_t mv_a[3] = {ad_n, cfg_.adapter_rank, emit_h};
        push_fd(ds, &p_mul_vec_f16_,
                {mtl::FlatArg::B(b_ad_h_), mtl::FlatArg::B(b_ad_hh_),
                 mtl::FlatArg::B(cb->adapter_gate), mtl::FlatArg::V(mv_a)},
                ceil_div(ad_n, 256u), 1u, 1u, 256u, 1u, 1u, true);
        encode_linear(ds, l.cond.adapter_up, b_ad_h_, b_ad_hh_, b_tmp_, T, use_gemm);
        const uint32_t total = T * E;
        uint32_t add_cfg[2] = {total, emit_h};
        push_fd(ds, &p_add_f16_,
                {mtl::FlatArg::B(b_x_), mtl::FlatArg::B(b_tmp_), mtl::FlatArg::B(b_x_),
                 mtl::FlatArg::B(b_xh_), mtl::FlatArg::V(add_cfg)},
                ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, true);
    }

    // 3. Sublayer by pattern[p]
    if (l.kind == '-') {
        encode_linear(ds, l.ffn_up, b_x_, b_xh_, b_ffh_, T, use_gemm);
        uint32_t r2a[2] = {T * cfg_.n_ff, emit_h};
        push_fd(ds, &p_relu2_,
                {mtl::FlatArg::B(b_ffh_), mtl::FlatArg::B(b_ffhh_), mtl::FlatArg::V(r2a)},
                ceil_div(T * cfg_.n_ff, 256u), 1u, 1u, 256u, 1u, 1u, true);
        encode_linear(ds, l.ffn_down, b_ffh_, b_ffhh_, b_tmp_, T, use_gemm);
    } else if (l.kind == '*') {
        const int kv_slot = v_to_kv_slot_[v_idx];
        encode_linear(ds, l.wq, b_x_, b_xh_, b_q_, T, use_gemm, 0, 0, true);
        encode_linear(ds, l.wk, b_x_, b_xh_, b_k_, T, use_gemm, 0, 0, false);
        encode_linear(ds, l.wv, b_x_, b_xh_, b_v_, T, use_gemm, 0, 0, false);

        DoryKvArgs kva{cfg_.n_head_kv, cfg_.head_dim, pos0, T};
        push_fd(ds, &p_kv_store_,
                {mtl::FlatArg::B(b_k_), mtl::FlatArg::B(b_v_),
                 mtl::FlatArg::B(kv_k_[kv_slot]), mtl::FlatArg::B(kv_v_[kv_slot]), mtl::FlatArg::V(kva)},
                T, cfg_.n_head_kv, 1u, 32u, 1u, 1u, true);

        const float scale = 1.0f / std::sqrt((float)cfg_.head_dim);
        if (T >= 8u) {
            DoryAttnArgs aa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, T, 1u, scale};
            push_fd(ds, &p_attn_pre_,
                    {mtl::FlatArg::B(b_q_), mtl::FlatArg::B(kv_k_[kv_slot]), mtl::FlatArg::B(kv_v_[kv_slot]),
                     mtl::FlatArg::B(b_o_), mtl::FlatArg::B(b_oh_), mtl::FlatArg::V(aa), mtl::FlatArg::V(emit_h)},
                    ceil_div(T, 16u), cfg_.n_head, 1u, 128u, 1u, 1u, true);
        } else {
            const uint32_t total_kv = pos0 + T;
            uint32_t n_sp = 1u;
            if (total_kv > 2048u) n_sp = 4u;
            if (total_kv > 8192u) n_sp = 8u;
            if (total_kv > 32768u) n_sp = 16u;
            n_sp = std::min(n_sp, n_splits_max_);
            DoryAttnArgs aa{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, pos0, T, n_sp, scale};
            push_fd(ds, &p_attn_dec_,
                    {mtl::FlatArg::B(b_q_), mtl::FlatArg::B(kv_k_[kv_slot]), mtl::FlatArg::B(kv_v_[kv_slot]),
                     mtl::FlatArg::B(b_part_o_), mtl::FlatArg::B(b_part_ml_), mtl::FlatArg::V(aa)},
                    T, ceil_div(cfg_.n_head, 4u), n_sp, 128u, 1u, 1u, true);
            push_fd(ds, &p_attn_red_,
                    {mtl::FlatArg::B(b_part_o_), mtl::FlatArg::B(b_part_ml_),
                     mtl::FlatArg::B(b_o_), mtl::FlatArg::B(b_oh_), mtl::FlatArg::V(aa), mtl::FlatArg::V(emit_h)},
                    T, cfg_.n_head, 1u, 32u, 1u, 1u, true);
        }
        encode_linear(ds, l.wo, b_o_, b_oh_, b_tmp_, T, use_gemm);
    } else {
        // 'M': Rectangular Gated DeltaProduct (hv=96, hk=8, sk=64, sv=32, m=3)
        const int gs = v_to_gdp_slot_[v_idx];
        const uint32_t m = cfg_.ssm_householder;
        const uint32_t vd = cfg_.vd();
        const uint32_t kd = cfg_.kd();
        const uint32_t cd = cfg_.cd();
        const uint32_t hv = cfg_.ssm_dt_rank;

        encode_linear(ds, l.gdp_v,     b_x_, b_xh_, b_v_,         T, use_gemm, 0, 0, true);
        encode_linear(ds, l.gdp_k,     b_x_, b_xh_, b_k_,         T, use_gemm, 0, 0, false);
        encode_linear(ds, l.gdp_q,     b_x_, b_xh_, b_q_,         T, use_gemm, 0, 0, false);
        encode_linear(ds, l.gdp_z,     b_x_, b_xh_, b_z_,         T, use_gemm, 0, 0, false);
        encode_linear(ds, l.ssm_alpha, b_x_, b_xh_, b_gdp_alpha_, T, use_gemm, 0, 0, false);
        encode_linear(ds, l.ssm_beta,  b_x_, b_xh_, b_gdp_beta_,  T, use_gemm, 0, 0, false);

        DoryConvArgs ca{cd, T, m * vd, m * kd, kd, 1u};
        push_fd(ds, &p_conv_silu_,
                {mtl::FlatArg::B(b_v_), mtl::FlatArg::B(b_k_), mtl::FlatArg::B(b_q_),
                 mtl::FlatArg::B(wt_, l.ssm_conv1d.offset), mtl::FlatArg::B(gdp_conv_[gs]),
                 mtl::FlatArg::B(b_gdp_mixed_), mtl::FlatArg::V(ca)},
                ceil_div(cd, 256u), 1u, 1u, 256u, 1u, 1u, true);

        const float out_scale = 1.0f / std::sqrt((float)cfg_.ssm_d_state);
        DoryGdpArgs ga{hv, cfg_.ssm_n_group, cfg_.ssm_d_state, cfg_.sv(), m, cd, T, 1u, 1e-6f, out_scale};
        push_fd(ds, &p_gdp_step_,
                {mtl::FlatArg::B(b_gdp_mixed_), mtl::FlatArg::B(b_gdp_alpha_), mtl::FlatArg::B(b_gdp_beta_),
                 mtl::FlatArg::B(wt_, l.ssm_a.offset), mtl::FlatArg::B(wt_, l.ssm_dt.offset),
                 mtl::FlatArg::B(gdp_s_[gs]), mtl::FlatArg::B(b_gdp_out_), mtl::FlatArg::V(ga)},
                hv, 1u, 1u, (uint32_t)gdp_tg_, 1u, 1u, true);

        DoryGdpNormArgs gna{vd, cfg_.ssm_n_group, vd / cfg_.ssm_n_group, cfg_.rms_eps, emit_h};
        push_fd(ds, &p_gdp_gate_norm_,
                {mtl::FlatArg::B(b_gdp_out_), mtl::FlatArg::B(b_z_), mtl::FlatArg::B(wt_, l.ssm_norm.offset),
                 mtl::FlatArg::B(b_gdp_norm_), mtl::FlatArg::B(b_gdp_norm_h_), mtl::FlatArg::V(gna)},
                T, cfg_.ssm_n_group, 1u, 128u, 1u, 1u, true);

        encode_linear(ds, l.ssm_out, b_gdp_norm_, b_gdp_norm_h_, b_tmp_, T, use_gemm);
    }

    // 4. Residual add (+ optional fused next-layer RMSNorm & conditioning)
    if (next_norm_w != nullptr) {
        const bool next_cond = (next_cb != nullptr);
        DoryBoundaryArgs ba{E, T, cfg_.rms_eps, has_cond ? 1u : 0u, next_cond ? 1u : 0u, emit_h};
        push_fd(ds, &p_gate_add_rms_,
                {mtl::FlatArg::B(h_buf), mtl::FlatArg::B(b_tmp_),
                 mtl::FlatArg::B(has_cond ? cb->gate : dummy_),
                 mtl::FlatArg::B(wt_, next_norm_w->offset),
                 mtl::FlatArg::B(next_cond ? next_cb->scale : dummy_),
                 mtl::FlatArg::B(next_cond ? next_cb->shift : dummy_),
                 mtl::FlatArg::B(b_x_), mtl::FlatArg::B(b_xh_), mtl::FlatArg::V(ba)},
                T, 1u, 1u, 256u, 1u, 1u, true);
    } else {
        DoryGateAddArgs gaa{T * E, E, has_cond ? 1u : 0u, 0u};
        push_fd(ds, &p_gate_add_,
                {mtl::FlatArg::B(h_buf), mtl::FlatArg::B(b_tmp_),
                 mtl::FlatArg::B(has_cond ? cb->gate : dummy_), mtl::FlatArg::V(gaa)},
                ceil_div(T * E, 256u), 1u, 1u, 256u, 1u, 1u, true);
    }
}

void Engine::run_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0,
                       bool compute_logits, bool all_logits, bool commit_state) {
    (void)commit_state;
    ensure_scratch(T);
    std::memcpy(b_toks_.ptr, tokens, (size_t)T * sizeof(int32_t));
    const bool use_gemm = (T > 8u);
    const uint32_t E = cfg_.n_embd;
    const uint32_t total = T * E;

    auto& ds = flat_tape_;
    ds.clear();
    if (ds.capacity() < cfg_.n_virtual_layers(n_loops_) * 16u + 32u) {
        ds.reserve(cfg_.n_virtual_layers(n_loops_) * 16u + 32u);
    }

    // 1. Token embedding -> b_h_
    {
        uint32_t ea[4] = {E, w_tok_embd_.row_bytes, T, 0};
        push_fd(ds, &embed_pipe(w_tok_embd_.type),
                {mtl::FlatArg::B(wt_, w_tok_embd_.offset), mtl::FlatArg::B(b_toks_),
                 mtl::FlatArg::B(b_h_), mtl::FlatArg::V(ea)},
                T, 1u, 1u, 128u, 1u, 1u, true);
    }

    // 2. Input block (p = 0..n_input-1, no conditioning; fuse boundary norms!)
    uint32_t vl = 0;
    for (uint32_t p = 0; p < cfg_.n_input; ++p, ++vl) {
        const bool has_next = (p + 1u < cfg_.n_input);
        run_layer(ds, p, vl, nullptr, b_h_, T, pos0, use_gemm, p > 0u,
                  has_next ? &plw_[p + 1u].attn_norm : nullptr, nullptr);
    }

    // Save input_h = b_h_, state = b_h_
    push_fd(ds, &p_copy_,
            {mtl::FlatArg::B(b_h_), mtl::FlatArg::B(b_input_h_), mtl::FlatArg::V(total)},
            ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, true);
    push_fd(ds, &p_copy_,
            {mtl::FlatArg::B(b_h_), mtl::FlatArg::B(b_state_), mtl::FlatArg::V(total)},
            ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, false);

    // 3. Recurrent loops (k = 0..n_loops-1)
    for (uint32_t k = 0; k < n_loops_; ++k) {
        push_fd(ds, &p_add_,
                {mtl::FlatArg::B(b_state_), mtl::FlatArg::B(b_input_h_), mtl::FlatArg::B(b_loop_in_), mtl::FlatArg::V(total)},
                ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, true);

        if (k == 0u) {
            push_fd(ds, &p_copy_,
                    {mtl::FlatArg::B(b_loop_in_), mtl::FlatArg::B(b_h_), mtl::FlatArg::V(total)},
                    ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, true);
        } else {
            DoryEntryArgs ea{E, T, cfg_.rms_eps, cfg_.input_mixing ? 1u : 0u, 0u};
            push_fd(ds, &p_entry_cond_,
                    {mtl::FlatArg::B(b_loop_in_), mtl::FlatArg::B(b_input_h_),
                     mtl::FlatArg::B(wt_, w_entry_norm_.offset),
                     mtl::FlatArg::B(entry_bufs_[k].scale),
                     mtl::FlatArg::B(entry_bufs_[k].shift),
                     mtl::FlatArg::B(entry_bufs_[k].input_mix),
                     mtl::FlatArg::B(b_h_), mtl::FlatArg::B(b_xh_), mtl::FlatArg::V(ea)},
                    T, 1u, 1u, 256u, 1u, 1u, true);
        }

        // Run shared 24-layer recurrent block with fused boundary norms
        for (uint32_t i = 0; i < cfg_.n_recurrent; ++i, ++vl) {
            const bool has_next = (i + 1u < cfg_.n_recurrent);
            run_layer(ds, cfg_.n_input + i, vl, &rec_cond_[k][i], b_h_, T, pos0, use_gemm, i > 0u,
                      has_next ? &plw_[cfg_.n_input + i + 1u].attn_norm : nullptr,
                      has_next ? &rec_cond_[k][i + 1u] : nullptr);
        }

        // Adaptive-delta state update (input to state_update is loop_input, NOT cur!)
        if (use_gemm || !use_fp32_gemv_) {
            push_fd(ds, &p_f32_to_f16_,
                    {mtl::FlatArg::B(b_loop_in_), mtl::FlatArg::B(b_xh_), mtl::FlatArg::V(total)},
                    ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, true);
        }
        encode_linear(ds, w_state_update_w_, b_loop_in_, b_xh_, b_su_, T, use_gemm);
        uint32_t sua[2] = {total, E};
        push_fd(ds, &p_state_update_,
                {mtl::FlatArg::B(b_state_), mtl::FlatArg::B(b_h_), mtl::FlatArg::B(b_su_),
                 mtl::FlatArg::B(wt_, w_state_update_b_.offset),
                 mtl::FlatArg::B(b_state_alpha_sp_),
                 mtl::FlatArg::B(entry_bufs_[k].exit_gate),
                 mtl::FlatArg::V(sua)},
                ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, true);
    }

    // 4. Output block (conditioned on conditions.back(), fused boundary norms)
    push_fd(ds, &p_copy_,
            {mtl::FlatArg::B(b_state_), mtl::FlatArg::B(b_h_), mtl::FlatArg::V(total)},
            ceil_div(total, 256u), 1u, 1u, 256u, 1u, 1u, true);
    for (uint32_t i = 0; i < cfg_.n_output; ++i, ++vl) {
        const bool has_next = (i + 1u < cfg_.n_output);
        run_layer(ds, cfg_.n_input + cfg_.n_recurrent + i, vl, &out_cond_[i], b_h_, T, pos0, use_gemm, i > 0u,
                  has_next ? &plw_[cfg_.n_input + cfg_.n_recurrent + i + 1u].attn_norm : nullptr,
                  has_next ? &out_cond_[i + 1u] : nullptr);
    }

    // 5. Final RMSNorm & logits
    if (compute_logits) {
        const uint32_t n_log = all_logits ? T : 1u;
        const size_t h_off_elems = all_logits ? 0u : (size_t)(T - 1u) * E;
        if (all_logits && b_logits_.bytes < (size_t)T * cfg_.n_vocab * sizeof(float)) {
            cx_.free(b_logits_);
            b_logits_ = cx_.alloc((size_t)T * cfg_.n_vocab * sizeof(float));
        }
        const uint32_t emit_h = !use_fp32_gemv_ ? 1u : 0u;
        DoryNormArgs na{E, n_log, cfg_.rms_eps, 0u, emit_h};
        push_fd(ds, &p_rms_cond_,
                {mtl::FlatArg::B(b_h_, h_off_elems * 4u), mtl::FlatArg::B(wt_, w_output_norm_.offset),
                 mtl::FlatArg::B(dummy_), mtl::FlatArg::B(dummy_),
                 mtl::FlatArg::B(b_x_), mtl::FlatArg::B(b_xh_), mtl::FlatArg::V(na)},
                n_log, 1u, 1u, 256u, 1u, 1u, true);
        if (all_logits) {
            for (uint32_t t = 0; t < T; ++t) {
                encode_linear(ds, w_output_, b_x_, b_xh_, b_logits_, 1u, false, t * E, t * cfg_.n_vocab, t == 0u);
            }
        } else {
            encode_linear(ds, w_output_, b_x_, b_xh_, b_logits_, 1u, false);
        }
        if (n_log == 1u) {
            push_fd(ds, &p_argmax_,
                    {mtl::FlatArg::B(b_logits_), mtl::FlatArg::B(b_argmax_), mtl::FlatArg::V(cfg_.n_vocab)},
                    1u, 1u, 1u, 256u, 1u, 1u, true);
        }
    }

    const double cmd_ms = cx_.run_graph_flat(ds.data(), ds.size());
    if (T > 1u) prof_.prefill_cmd_ms += cmd_ms;
    else prof_.decode_cmd_ms += cmd_ms;
}

const float* Engine::forward(const int32_t* tokens, uint32_t n, uint32_t pos0,
                             bool compute_logits, bool all_logits, std::string& err) {
    if (pos0 + n > opts_.max_ctx) {
        err = "dory: context overflow";
        return nullptr;
    }
    uint32_t off = 0;
    while (off < n) {
        const uint32_t chunk = std::min<uint32_t>(n - off, opts_.prompt_chunk);
        const bool is_last = (off + chunk == n);
        run_chunk(tokens + off, chunk, pos0 + off, compute_logits && (all_logits || is_last), all_logits, true);
        record_kv_tokens(tokens + off, chunk, pos0 + off);
        off += chunk;
    }
    kv_len_ = pos0 + n;
    return b_logits_.as<float>();
}

std::vector<int32_t> Engine::generate(const std::vector<int32_t>& prompt, int max_new_tokens,
                                      float temp, float top_p, int top_k, float min_p, uint64_t seed,
                                      const std::function<bool(int32_t)>& on_token,
                                      GenStats& stats, std::string& err,
                                      uint32_t loop_override,
                                      const std::function<bool(uint32_t done, uint32_t total)>& on_prefill_progress,
                                      int reasoning_budget,
                                      const std::string& reasoning_budget_message) {
    stats = GenStats{};
    if (loop_override > 0 && loop_override != n_loops_) {
        if (!set_loops(loop_override, err)) return {};
    }
    stats.n_loops = (int)n_loops_;
    if (prompt.empty()) { err = "dory: empty prompt"; return {}; }
    if (prompt.size() >= opts_.max_ctx) { err = "dory: prompt exceeds max_ctx"; return {}; }

    size_t matched = 0;
    if (!restore_prefix_snapshot(prompt, matched)) {
        reset_cache();
        matched = 0;
    }
    stats.prompt_tokens = (int)prompt.size();
    stats.cached_tokens = (int)matched;
    stats.new_prompt_tokens = (int)(prompt.size() - matched);

    // Compute sorted, unique snapshot save points in (matched, prompt.size()]:
    //  1. 2nd occurrence of <|im_start|> (pinned): shared system+tools boundary across new chats.
    //  2. Last occurrence of <|im_start|>: covers <think>\n -> <think></think> & thinking toggles.
    //  3. prompt.size(): exact prompt-end continuation.
    struct SavePoint { uint32_t pos; bool pinned; };
    std::vector<SavePoint> save_points;
    if (!opts_.no_prefix_cache) {
        uint32_t im_count = 0;
        uint32_t sys_end = 0;
        uint32_t last_im = 0;
        for (uint32_t i = 0; i < (uint32_t)prompt.size(); ++i) {
            if (prompt[i] == tok_.im_start_id) {
                ++im_count;
                if (im_count == 2u) sys_end = i;
                last_im = i;
            }
        }
        auto add_sp = [&](uint32_t pos, bool pinned) {
            if (pos <= (uint32_t)matched || pos > (uint32_t)prompt.size()) return;
            for (auto& sp : save_points) {
                if (sp.pos == pos) { sp.pinned = sp.pinned || pinned; return; }
            }
            save_points.push_back(SavePoint{pos, pinned});
        };
        if (sys_end > 0) add_sp(sys_end, true);
        if (last_im > 0) add_sp(last_im, false);
        add_sp((uint32_t)prompt.size(), false);
        std::sort(save_points.begin(), save_points.end(),
                  [](const SavePoint& a, const SavePoint& b) { return a.pos < b.pos; });
    }

    const double tp0 = now_ms();
    uint32_t off = (uint32_t)matched;
    size_t sp_idx = 0;
    while (off < prompt.size()) {
        uint32_t limit = (uint32_t)prompt.size();
        if (sp_idx < save_points.size()) limit = save_points[sp_idx].pos;
        const uint32_t chunk = std::min<uint32_t>(limit - off, opts_.prompt_chunk);
        const bool is_last = (off + chunk == prompt.size());
        run_chunk(prompt.data() + off, chunk, off, is_last, false, true);
        record_kv_tokens(prompt.data() + off, chunk, off);
        off += chunk;
        kv_len_ = off;
        while (sp_idx < save_points.size() && off == save_points[sp_idx].pos) {
            save_prefix_snapshot(prompt, off, save_points[sp_idx].pinned);
            ++sp_idx;
        }
        if (on_prefill_progress && !on_prefill_progress(off - (uint32_t)matched, (uint32_t)(prompt.size() - matched))) {
            cached_tokens_.assign(prompt.begin(), prompt.begin() + (ptrdiff_t)off);
            err = "cancelled";
            return {};
        }
    }
    stats.prompt_ms = now_ms() - tp0;
    stats.prefill_tok_s = stats.prompt_ms > 0.0 ? (1000.0 * stats.new_prompt_tokens / stats.prompt_ms) : 0.0;
    prof_.prefill_ms += stats.prompt_ms;
    prof_.prefill_tokens += (uint64_t)stats.new_prompt_tokens;

    cached_tokens_ = prompt;

    if (opts_.nfcheck) {
        const float* lg = b_logits_.as<float>();
        for (uint32_t i = 0; i < cfg_.n_vocab; ++i) {
            if (!std::isfinite(lg[i])) {
                err = "dory: non-finite logit at prefill end (idx=" + std::to_string(i) + ")";
                return {};
            }
        }
    }

    // Determine whether the prompt ends inside an open <think> block.
    bool in_think = false;
    for (ptrdiff_t i = (ptrdiff_t)prompt.size() - 1; i >= 0; --i) {
        const int32_t tid = prompt[(size_t)i];
        if (tid == tok_.im_start_id) break;
        if (tid == tok_.think_close_id) { in_think = false; break; }
        if (tid == tok_.think_open_id)  { in_think = true;  break; }
    }
    int think_tokens = 0;
    bool budget_triggered = false;
    int decode_steps = 0;

    std::vector<int32_t> generated;
    generated.reserve((size_t)std::max(0, max_new_tokens));
    uint64_t rng = seed ? seed : 42ull;
    const double td0 = now_ms();

    while ((int)generated.size() < max_new_tokens) {
        int32_t next_id = (temp <= 0.0f)
            ? b_argmax_.as<int32_t>()[0]
            : sample_logits(b_logits_.as<float>(), cfg_.n_vocab, temp, top_p, top_k, min_p, rng);
        generated.push_back(next_id);
        stats.completion_tokens = (int)generated.size();
        if (on_token && !on_token(next_id)) break;
        if (tok_.is_stop_token(next_id)) break;

        if (next_id == tok_.think_close_id) {
            in_think = false;
        } else if (next_id == tok_.think_open_id && !budget_triggered) {
            in_think = true;
            think_tokens = 0;
        } else if (in_think) {
            ++think_tokens;
            stats.reasoning_tokens = think_tokens;
        }

        if (kv_len_ + 1u >= opts_.max_ctx) break;
        if ((int)generated.size() >= max_new_tokens) break;

        if (reasoning_budget > 0 && in_think && !budget_triggered && think_tokens >= reasoning_budget) {
            budget_triggered = true;
            in_think = false;
            stats.reasoning_budget_hit = true;

            std::vector<int32_t> close_ids;
            if (!reasoning_budget_message.empty()) {
                auto msg_ids = tok_.encode(reasoning_budget_message, false);
                close_ids.insert(close_ids.end(), msg_ids.begin(), msg_ids.end());
            }
            close_ids.push_back(tok_.think_close_id);
            auto nl_ids = tok_.encode("\n", false);
            close_ids.insert(close_ids.end(), nl_ids.begin(), nl_ids.end());

            std::vector<int32_t> feed_ids;
            feed_ids.reserve(1u + close_ids.size());
            feed_ids.push_back(next_id);
            bool aborted = false;
            for (int32_t cid : close_ids) {
                if ((int)generated.size() >= max_new_tokens) break;
                if (kv_len_ + (uint32_t)feed_ids.size() + 1u >= opts_.max_ctx) break;
                generated.push_back(cid);
                stats.completion_tokens = (int)generated.size();
                feed_ids.push_back(cid);
                if (on_token && !on_token(cid)) { aborted = true; break; }
            }
            if (aborted) break;
            if ((int)generated.size() >= max_new_tokens) break;

            uint32_t foff = 0;
            while (foff < (uint32_t)feed_ids.size()) {
                const uint32_t fchunk = std::min<uint32_t>((uint32_t)feed_ids.size() - foff, opts_.prompt_chunk);
                const bool f_last = (foff + fchunk == (uint32_t)feed_ids.size());
                run_chunk(feed_ids.data() + foff, fchunk, kv_len_, f_last, false, true);
                record_kv_tokens(feed_ids.data() + foff, fchunk, kv_len_);
                kv_len_ += fchunk;
                foff += fchunk;
            }
            cached_tokens_.insert(cached_tokens_.end(), feed_ids.begin(), feed_ids.end());
            decode_steps += (int)feed_ids.size();

            if (opts_.nfcheck) {
                const float* lg = b_logits_.as<float>();
                for (uint32_t i = 0; i < cfg_.n_vocab; ++i) {
                    if (!std::isfinite(lg[i])) {
                        err = "dory: non-finite logit after reasoning budget close";
                        return generated;
                    }
                }
            }
            continue;
        }

        run_chunk(&next_id, 1u, kv_len_, true, false, true);
        record_kv_tokens(&next_id, 1u, kv_len_);
        kv_len_ += 1u;
        cached_tokens_.push_back(next_id);
        ++decode_steps;

        if (opts_.nfcheck) {
            const float* lg = b_logits_.as<float>();
            for (uint32_t i = 0; i < cfg_.n_vocab; ++i) {
                if (!std::isfinite(lg[i])) {
                    err = "dory: non-finite logit at decode step " + std::to_string(decode_steps);
                    return generated;
                }
            }
        }
    }
    stats.decode_ms = now_ms() - td0;
    stats.decode_tok_s = (decode_steps > 0 && stats.decode_ms > 0.0) ? (1000.0 * decode_steps / stats.decode_ms) : 0.0;
    prof_.decode_ms += stats.decode_ms;
    prof_.decode_steps += (uint64_t)decode_steps;
    return generated;
}

void Engine::print_profile() const {
    const double pf_tps = prof_.prefill_ms > 0 ? 1000.0 * prof_.prefill_tokens / prof_.prefill_ms : 0.0;
    const double dc_tps = prof_.decode_ms > 0 ? 1000.0 * prof_.decode_steps / prof_.decode_ms : 0.0;
    std::fprintf(stderr,
        "[dory-profile] loops=%u kv=%s | prefill: %llu tok in %.1f ms (%.1f tok/s, gpu=%.1f ms) | "
        "decode: %llu tok in %.1f ms (%.1f tok/s, gpu=%.1f ms, %.2f ms/tok)\n",
        n_loops_, kv_mode_ == KvCacheMode::LastLoop ? "last_loop" : "per_loop",
        (unsigned long long)prof_.prefill_tokens, prof_.prefill_ms, pf_tps, prof_.prefill_cmd_ms,
        (unsigned long long)prof_.decode_steps, prof_.decode_ms, dc_tps, prof_.decode_cmd_ms,
        prof_.decode_steps ? prof_.decode_ms / (double)prof_.decode_steps : 0.0);
}

}  // namespace dory
