// engine/metal/tests/muse_parity.cpp - Unit parity tests for every custom Muse-Glimmer & DFlash-2 Metal kernel.
#include "mtl_rt.h"
#include "muse/muse_config.h"
#include "muse/muse_bpe.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

struct MuseNormArgs     { uint32_t n, T; float eps; uint32_t xp_plane; };
struct MuseBoundaryArgs { uint32_t n, T; float eps_post, eps_next; uint32_t xp_plane, emit_f16; };
struct MuseSoftcapArgs  { uint32_t n; float scale, cap, inv_cap; };
struct MuseQkArgs       { uint32_t n_head, n_head_kv, head_dim, pos0, ring_cap, use_rope; float eps, log_theta; };
struct MuseAttnArgs     { uint32_t n_head, n_head_kv, head_dim, pos0, T, swa_win, ring_cap, n_splits; float scale; };
struct MuseDfConvArgs   { uint32_t n_embd, n_tokens, kernel_size, group_size, side; };
struct MuseDfAttnArgs   { uint32_t n_head, n_head_kv, head_dim, pos0, B, swa_win, ring_cap; float scale; };
struct MuseBf16Args     { uint32_t n_in, n_out, T, pad; };
struct MuseTopkArgs     { uint32_t V, K, n_chunks, n_rows; };
struct MuseDfSelArgs    { uint32_t n_draft, K, rank; int32_t anchor_id; float softcap, inv_cap; };

int g_pass = 0, g_fail = 0;

void check(const char* name, float max_err, float tol) {
    const bool ok = std::isfinite(max_err) && max_err <= tol;
    if (ok) { ++g_pass; std::printf("  [PASS] %-40s max_err=%.3e (tol=%.1e)\n", name, max_err, tol); }
    else    { ++g_fail; std::printf("  [FAIL] %-40s max_err=%.3e (tol=%.1e)\n", name, max_err, tol); }
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) return INFINITY;
        if (d > mx) mx = d;
    }
    return mx;
}

float f16_to_f32(uint16_t h) { return ref::f16_to_f32(h); }
uint16_t f32_to_f16(float f) { return ref::f32_to_f16(f); }
float bf16_to_f32(uint16_t h) { return ref::bf16_to_f32(h); }
uint16_t f32_to_bf16(float f) { return ref::f32_to_bf16(f); }

}  // namespace

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "mma.metal", "muse.metal"}, "#define STRATA_METAL_F16 1\n");
    std::printf("muse_parity: running on %s\n", cx.device_name().c_str());

    ref::Rng rng(12345);

    // 1. muse_rms_norm_xprep (fp32 + xh_raw + xh_kq + s16)
    {
        const uint32_t T = 3, N = 512, xp = 8 * N;
        const float eps = 1e-5f;
        auto bx = cx.alloc(T * N * 4), bw = cx.alloc(N * 4), by = cx.alloc(T * N * 4);
        auto bxh = cx.alloc(2 * xp * 2), bs16 = cx.alloc(T * (N / 16) * 4);
        for (uint32_t i = 0; i < T * N; ++i) bx.as<float>()[i] = rng.sym() * 2.0f;
        for (uint32_t i = 0; i < N; ++i) bw.as<float>()[i] = 0.5f + rng.uni();
        auto p = cx.pipeline(lib, "muse_rms_norm_xprep");
        MuseNormArgs a{N, T, eps, xp};
        cx.run({{&p, {mtl::Arg::B(bx), mtl::Arg::B(bw), mtl::Arg::B(by), mtl::Arg::B(bxh), mtl::Arg::B(bs16), mtl::Arg::V(a)}, {T, 1, 1}, {256, 1, 1}}});
        std::vector<float> ref_y(T * N), ref_s16(T * (N / 16), 0.0f);
        float max_h_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            double s2 = 0.0;
            for (uint32_t i = 0; i < N; ++i) { double v = bx.as<float>()[t * N + i]; s2 += v * v; }
            double sc = 1.0 / std::sqrt(s2 / N + eps);
            for (uint32_t i = 0; i < N; ++i) {
                float v = (float)(bx.as<float>()[t * N + i] * sc * bw.as<float>()[i]);
                ref_y[t * N + i] = v;
                ref_s16[t * (N / 16) + i / 16] += v;
                float hr = f16_to_f32(bxh.as<uint16_t>()[t * N + i]);
                float hk = f16_to_f32(bxh.as<uint16_t>()[xp + t * N + i]);
                float exp_k = (i & 1) ? v * 0.00390625f : v;
                max_h_err = std::max(max_h_err, std::fabs(hr - v));
                max_h_err = std::max(max_h_err, std::fabs(hk - exp_k));
            }
        }
        check("rms_norm_xprep (y_f32)", max_abs_diff(by.as<float>(), ref_y.data(), T * N), 1e-5f);
        check("rms_norm_xprep (s16)",   max_abs_diff(bs16.as<float>(), ref_s16.data(), T * (N / 16)), 1e-4f);
        check("rms_norm_xprep (xh16)",  max_h_err, 5e-3f);
    }

    // 2. muse_post_norm_add_next_xprep (eps_post=1e-8, eps_next=1e-5)
    {
        const uint32_t T = 2, N = 512, xp = 8 * N;
        auto bc = cx.alloc(T * N * 4), bwp = cx.alloc(N * 4), bres = cx.alloc(T * N * 4);
        auto bwn = cx.alloc(N * 4), by = cx.alloc(T * N * 4), bxh = cx.alloc(2 * xp * 2), bs16 = cx.alloc(T * (N / 16) * 4);
        std::vector<float> orig_res(T * N);
        for (uint32_t i = 0; i < T * N; ++i) { bc.as<float>()[i] = rng.sym(); orig_res[i] = bres.as<float>()[i] = rng.sym(); }
        for (uint32_t i = 0; i < N; ++i) { bwp.as<float>()[i] = 0.5f + rng.uni(); bwn.as<float>()[i] = 0.5f + rng.uni(); }
        auto p = cx.pipeline(lib, "muse_post_norm_add_next_xprep");
        MuseBoundaryArgs ba{N, T, 1e-8f, 1e-5f, xp, 0};
        cx.run({{&p, {mtl::Arg::B(bc), mtl::Arg::B(bwp), mtl::Arg::B(bres), mtl::Arg::B(bwn),
                      mtl::Arg::B(by), mtl::Arg::B(bxh), mtl::Arg::B(bs16), mtl::Arg::V(ba)}, {T, 1, 1}, {256, 1, 1}}});
        std::vector<float> ref_res(T * N), ref_y(T * N);
        for (uint32_t t = 0; t < T; ++t) {
            double s2 = 0.0;
            for (uint32_t i = 0; i < N; ++i) { double v = bc.as<float>()[t * N + i]; s2 += v * v; }
            double sp = 1.0 / std::sqrt(s2 / N + 1e-8);
            double s2n = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double r = orig_res[t * N + i] + bc.as<float>()[t * N + i] * sp * bwp.as<float>()[i];
                ref_res[t * N + i] = (float)r; s2n += r * r;
            }
            double sn = 1.0 / std::sqrt(s2n / N + 1e-5);
            for (uint32_t i = 0; i < N; ++i) ref_y[t * N + i] = (float)(ref_res[t * N + i] * sn * bwn.as<float>()[i]);
        }
        check("boundary_post_add (res)", max_abs_diff(bres.as<float>(), ref_res.data(), T * N), 1e-5f);
        check("boundary_next_norm (y)",  max_abs_diff(by.as<float>(), ref_y.data(), T * N), 1e-5f);
    }

    // 3. muse_qk_norm_rope_kv_f16 (NORM RoPE) + muse_attn_f16 (SWA ring wrap-around!)
    {
        const uint32_t H = 32, HKV = 2, D = 128, pos0 = 2075, T = 10, swa = 16, ring = 24;
        const float theta = 500000.0f, eps = 1e-5f, scale = 1.0f / std::sqrt((float)D);
        auto bq = cx.alloc(T * H * D * 4), bk = cx.alloc(T * HKV * D * 4), bv = cx.alloc(T * HKV * D * 4);
        auto bqn = cx.alloc(D * 4), bkn = cx.alloc(D * 4);
        auto bkc = cx.alloc(ring * HKV * D * 2), bvc = cx.alloc(ring * HKV * D * 2);
        auto bo = cx.alloc(T * H * D * 4);
        std::vector<float> q0(T * H * D), k0(T * HKV * D);
        for (size_t i = 0; i < q0.size(); ++i) q0[i] = bq.as<float>()[i] = rng.sym();
        for (size_t i = 0; i < k0.size(); ++i) k0[i] = bk.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < T * HKV * D; ++i) bv.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < D; ++i) { bqn.as<float>()[i] = 0.8f + 0.4f * rng.uni(); bkn.as<float>()[i] = 0.8f + 0.4f * rng.uni(); }

        auto binv = cx.alloc((D / 2) * 4);
        for (uint32_t p = 0; p < D / 2; ++p) binv.as<float>()[p] = (float)std::pow((double)theta, -(double)(2 * p) / D);
        auto pqk = cx.pipeline(lib, "muse_qk_norm_rope_kv_f16");
        MuseQkArgs qa{H, HKV, D, pos0, ring, 1u, eps, std::log(theta)};
        cx.run({{&pqk, {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bv), mtl::Arg::B(bqn), mtl::Arg::B(bkn),
                        mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(binv), mtl::Arg::V(qa)}, {T, H + 2 * HKV, 1}, {32, 1, 1}}});

        // CPU ref NORM RoPE
        std::vector<float> rq(T * H * D), rk(T * HKV * D);
        auto apply_norm_rope = [&](const float* in, const float* w, float* out, uint32_t pos) {
            double s2 = 0.0;
            for (uint32_t j = 0; j < D; ++j) s2 += (double)in[j] * in[j];
            double sc = 1.0 / std::sqrt(s2 / D + eps);
            for (uint32_t p = 0; p < D / 2; ++p) {
                double x0 = in[2 * p] * sc * w[2 * p];
                double x1 = in[2 * p + 1] * sc * w[2 * p + 1];
                double freq = std::pow((double)theta, -(double)(2 * p) / D);
                double ang = (double)pos * freq;
                out[2 * p]     = (float)(x0 * std::cos(ang) - x1 * std::sin(ang));
                out[2 * p + 1] = (float)(x0 * std::sin(ang) + x1 * std::cos(ang));
            }
        };
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H; ++h) apply_norm_rope(&q0[(t * H + h) * D], bqn.as<float>(), &rq[(t * H + h) * D], pos0 + t);
            for (uint32_t h = 0; h < HKV; ++h) apply_norm_rope(&k0[(t * HKV + h) * D], bkn.as<float>(), &rk[(t * HKV + h) * D], pos0 + t);
        }
        // Note: at pos0=2075, fp32 angle = float(pos) * float(inv_freq[p]) has ~1.5e-4 rad quantization vs fp64.
        check("qk_norm_rope_NORM (Q)", max_abs_diff(bq.as<float>(), rq.data(), rq.size()), 2.5e-4f);
        check("qk_norm_rope_NORM (K)", max_abs_diff(bk.as<float>(), rk.data(), rk.size()), 2.5e-4f);

        // Attention over positions pos0..pos0+T-1 with ring wrap (fill ring slots before pos0 too!)
        // Test exact attention starting at p_beg = pos0 (reset swa=T for self-contained check)
        auto pa = cx.pipeline(lib, "muse_attn_f16");
        MuseAttnArgs aa{H, HKV, D, pos0, T, swa, ring, 1u, scale};
        cx.run({{&pa, {mtl::Arg::B(bq), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bo), mtl::Arg::V(aa)},
                 {T, H / 4, 1}, {128, 1, 1}}});
        std::vector<float> ref_o(T * H * D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t pq = pos0 + t;
            uint32_t pb = (pq + 1 > swa) ? (pq + 1 - swa) : 0;
            for (uint32_t h = 0; h < H; ++h) {
                uint32_t kh = h / (H / HKV);
                std::vector<double> sc(pq + 1 - pb);
                double mx = -1e30;
                for (uint32_t p = pb; p <= pq; ++p) {
                    uint32_t sl = p % ring;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += rq[(t * H + h) * D + d] * f16_to_f32(bkc.as<uint16_t>()[(sl * HKV + kh) * D + d]);
                    dot *= scale; sc[p - pb] = dot; mx = std::max(mx, dot);
                }
                double sm = 0.0;
                for (double& x : sc) { x = std::exp(x - mx); sm += x; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = pb; p <= pq; ++p) {
                        uint32_t sl = p % ring;
                        acc += (sc[p - pb] / sm) * f16_to_f32(bvc.as<uint16_t>()[(sl * HKV + kh) * D + d]);
                    }
                    ref_o[(t * H + h) * D + d] = (float)acc;
                }
            }
        }
        check("attn_f16 (SWA ring wrap)", max_abs_diff(bo.as<float>(), ref_o.data(), ref_o.size()), 1e-4f);
    }

    // 4. Q4_1 Global KV quant + Split-K Flash Attention + Reduce
    {
        const uint32_t H = 32, HKV = 2, D = 128, N = 700, T = 1, n_splits = 4;
        const float scale = 1.0f / std::sqrt((float)D);
        auto bq = cx.alloc(N * H * D * 4), bk = cx.alloc(N * HKV * D * 4), bv = cx.alloc(N * HKV * D * 4);
        auto bqn = cx.alloc(D * 4), bkn = cx.alloc(D * 4);
        auto bkc = cx.alloc(N * HKV * 80), bvc = cx.alloc(N * HKV * 80);
        auto bpo = cx.alloc(T * n_splits * H * D * 4), bpml = cx.alloc(T * n_splits * H * 8);
        auto bo = cx.alloc(T * H * D * 4);
        for (uint32_t i = 0; i < N * H * D; ++i) bq.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < N * HKV * D; ++i) { bk.as<float>()[i] = rng.sym(); bv.as<float>()[i] = rng.sym(); }
        for (uint32_t i = 0; i < D; ++i) { bqn.as<float>()[i] = 1.0f; bkn.as<float>()[i] = 1.0f; }

        auto pqk = cx.pipeline(lib, "muse_qk_norm_kv_q4_1");
        MuseQkArgs qa{H, HKV, D, 0u, 0u, 0u, 1e-5f, 0.0f};
        cx.run({{&pqk, {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bv), mtl::Arg::B(bqn), mtl::Arg::B(bkn),
                        mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::V(qa)}, {N, H + 2 * HKV, 1}, {32, 1, 1}}});

        auto psk = cx.pipeline(lib, "muse_global_attn_q4_1_splitk");
        auto prd = cx.pipeline(lib, "muse_attn_splitk_reduce");
        const uint32_t last_q_off = (N - 1) * H * D * 4;
        MuseAttnArgs aa{H, HKV, D, N - 1, T, 0u, 0u, n_splits, scale};
        cx.run_graph({
            {&psk, {mtl::Arg::B(bq, last_q_off), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bpo), mtl::Arg::B(bpml), mtl::Arg::V(aa)},
             {T, H / 4, n_splits}, {128, 1, 1}, 0, nullptr, 0, true},
            {&prd, {mtl::Arg::B(bpo), mtl::Arg::B(bpml), mtl::Arg::B(bo), mtl::Arg::V(aa)},
             {T, H, 1}, {32, 1, 1}, 0, nullptr, 0, true}
        });

        // CPU ref dequantizing Q4_1 exactly as stored
        auto dq_row = [&](const uint8_t* p, float* out) {
            for (int b = 0; b < 4; ++b) {
                uint16_t hd, hm; std::memcpy(&hd, p + b * 20, 2); std::memcpy(&hm, p + b * 20 + 2, 2);
                float d = f16_to_f32(hd), m = f16_to_f32(hm);
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = p[b * 20 + 4 + j];
                    out[b * 32 + j] = (byte & 0xF) * d + m;
                    out[b * 32 + j + 16] = (byte >> 4) * d + m;
                }
            }
        };
        std::vector<float> ref_o(H * D, 0.0f), kd(D), vd(D);
        for (uint32_t h = 0; h < H; ++h) {
            uint32_t kh = h / (H / HKV);
            std::vector<double> sc(N); double mx = -1e30;
            const float* qp = bq.as<float>() + ((N - 1) * H + h) * D;
            for (uint32_t p = 0; p < N; ++p) {
                dq_row(bkc.as<uint8_t>() + (p * HKV + kh) * 80, kd.data());
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += qp[d] * kd[d];
                dot *= scale; sc[p] = dot; mx = std::max(mx, dot);
            }
            double sm = 0.0; for (double& x : sc) { x = std::exp(x - mx); sm += x; }
            for (uint32_t p = 0; p < N; ++p) {
                dq_row(bvc.as<uint8_t>() + (p * HKV + kh) * 80, vd.data());
                double w = sc[p] / sm;
                for (uint32_t d = 0; d < D; ++d) ref_o[h * D + d] += (float)(w * vd[d]);
            }
        }
        check("global_attn_q4_1_splitk (exact vs Q4_1)", max_abs_diff(bo.as<float>(), ref_o.data(), ref_o.size()), 1e-4f);
        auto pns = cx.pipeline(lib, "muse_global_attn_q4_1");
        MuseAttnArgs aans{H, HKV, D, N - 1, T, 0u, 0u, 1u, scale};
        cx.run({{&pns, {mtl::Arg::B(bq, last_q_off), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bo), mtl::Arg::V(aans)},
                 {T, H / 4, 1}, {128, 1, 1}}});
        check("global_attn_q4_1 (direct, prefill)", max_abs_diff(bo.as<float>(), ref_o.data(), ref_o.size()), 1e-4f);
    }

    // 5. muse_logit_scale_softcap
    {
        const uint32_t n = 4096;
        auto bl = cx.alloc(n * 4);
        std::vector<float> ref_l(n);
        const float sc = 0.1961161345243454f, cap = 20.0f;
        for (uint32_t i = 0; i < n; ++i) {
            float v = rng.sym() * 200.0f;
            bl.as<float>()[i] = v;
            ref_l[i] = cap * std::tanh((v * sc) / cap);
        }
        auto p = cx.pipeline(lib, "muse_logit_scale_softcap");
        MuseSoftcapArgs a{n, sc, cap, 1.0f / cap};
        cx.run({{&p, {mtl::Arg::B(bl), mtl::Arg::V(a)}, {(n + 255) / 256, 1, 1}, {256, 1, 1}}});
        check("logit_scale_softcap", max_abs_diff(bl.as<float>(), ref_l.data(), n), 1e-5f);
    }

    // 6. DFlash-2 conv1d (side=0 and side=1)
    {
        const uint32_t E = 256, B = 7, K = 2, G = 16, NG = E / G, DYN = 2 * K * NG;
        auto bh = cx.alloc(B * E * 4), bd = cx.alloc(B * DYN * 4), bb = cx.alloc(E * K * 2 * 4), bo = cx.alloc(B * E * 4);
        for (uint32_t i = 0; i < B * E; ++i) bh.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < B * DYN; ++i) bd.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < E * K * 2; ++i) bb.as<float>()[i] = rng.sym();
        auto p = cx.pipeline(lib, "muse_dflash_conv");
        for (uint32_t side = 0; side < 2; ++side) {
            MuseDfConvArgs a{E, B, K, G, side};
            cx.run({{&p, {mtl::Arg::B(bh), mtl::Arg::B(bd), mtl::Arg::B(bb), mtl::Arg::B(bo), mtl::Arg::V(a)},
                     {(B * E + 255) / 256, 1, 1}, {256, 1, 1}}});
            std::vector<float> ref_o(B * E, 0.0f);
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t d = 0; d < E; ++d) {
                    uint32_t g = d / G;
                    double acc = 0.0;
                    for (uint32_t tap = 0; tap < K; ++tap) {
                        if (t < tap) continue;
                        double c = bd.as<float>()[t * DYN + (side * K + tap) * NG + g];
                        double bv = bb.as<float>()[(side * K + tap) * E + d];
                        double hv = bh.as<float>()[(t - tap) * E + d];
                        acc += (c + bv) * hv;
                    }
                    ref_o[t * E + d] = (float)acc;
                }
            }
            check(side == 0 ? "dflash2_conv (side=0)" : "dflash2_conv (side=1)",
                  max_abs_diff(bo.as<float>(), ref_o.data(), ref_o.size()), 1e-5f);
        }
    }

    // 7. DFlash-2 NEOX RoPE + non-causal SWA attention
    {
        const uint32_t H = 32, HKV = 8, D = 128, pos0 = 12, B = 7, swa = 2048, ring = 64;
        const float theta = 500000.0f, eps = 1e-5f, scale = 1.0f / std::sqrt((float)D);
        auto bq = cx.alloc(B * H * D * 4), bk = cx.alloc(B * HKV * D * 4), bv = cx.alloc(B * HKV * D * 4);
        auto bqn = cx.alloc(D * 4), bkn = cx.alloc(D * 4);
        auto bkc = cx.alloc(ring * HKV * D * 2), bvc = cx.alloc(ring * HKV * D * 2);
        auto bo = cx.alloc(B * H * D * 4);
        auto bdum = cx.alloc(64);
        std::vector<float> q0(B * H * D), k0(B * HKV * D);
        for (size_t i = 0; i < q0.size(); ++i) q0[i] = bq.as<float>()[i] = rng.sym();
        for (size_t i = 0; i < k0.size(); ++i) k0[i] = bk.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < B * HKV * D; ++i) bv.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < pos0 * HKV * D; ++i) {
            bkc.as<uint16_t>()[i] = f32_to_f16(rng.sym());
            bvc.as<uint16_t>()[i] = f32_to_f16(rng.sym());
        }
        for (uint32_t i = 0; i < D; ++i) { bqn.as<float>()[i] = 1.0f; bkn.as<float>()[i] = 1.0f; }

        auto binv = cx.alloc((D / 2) * 4);
        for (uint32_t p = 0; p < D / 2; ++p) binv.as<float>()[p] = (float)std::pow((double)theta, -(double)(2 * p) / D);
        auto pqk = cx.pipeline(lib, "muse_dflash_qk_norm_neox");
        MuseQkArgs qa{H, HKV, D, pos0, ring, 2u, eps, std::log(theta)};
        uint32_t zero = 0;
        cx.run({{&pqk, {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bqn), mtl::Arg::B(bkn),
                        mtl::Arg::B(bdum), mtl::Arg::B(bdum), mtl::Arg::B(bdum), mtl::Arg::B(binv),
                        mtl::Arg::V(qa), mtl::Arg::V(zero)}, {B, H + HKV, 1}, {32, 1, 1}}});

        std::vector<float> rq(B * H * D), rk(B * HKV * D);
        auto apply_neox = [&](const float* in, float* out, uint32_t pos) {
            double s2 = 0.0;
            for (uint32_t j = 0; j < D; ++j) s2 += (double)in[j] * in[j];
            double sc = 1.0 / std::sqrt(s2 / D + eps);
            for (uint32_t p = 0; p < D / 2; ++p) {
                double a0 = in[p] * sc, a1 = in[p + D / 2] * sc;
                double ang = (double)pos * std::pow((double)theta, -(double)(2 * p) / D);
                out[p]         = (float)(a0 * std::cos(ang) - a1 * std::sin(ang));
                out[p + D / 2] = (float)(a0 * std::sin(ang) + a1 * std::cos(ang));
            }
        };
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t h = 0; h < H; ++h) apply_neox(&q0[(t * H + h) * D], &rq[(t * H + h) * D], pos0 + t);
            for (uint32_t h = 0; h < HKV; ++h) apply_neox(&k0[(t * HKV + h) * D], &rk[(t * HKV + h) * D], pos0 + t);
        }
        check("dflash_qk_norm_neox (Q)", max_abs_diff(bq.as<float>(), rq.data(), rq.size()), 1e-4f);
        check("dflash_qk_norm_neox (K)", max_abs_diff(bk.as<float>(), rk.data(), rk.size()), 1e-4f);

        auto pa = cx.pipeline(lib, "muse_dflash_attn_f16");
        MuseDfAttnArgs da{H, HKV, D, pos0, B, swa, ring, scale};
        cx.run({{&pa, {mtl::Arg::B(bq), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bk), mtl::Arg::B(bv),
                       mtl::Arg::B(bo), mtl::Arg::V(da)}, {B, H / 4, 1}, {128, 1, 1}}});
        std::vector<float> ref_o(B * H * D, 0.0f);
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                uint32_t kh = h / (H / HKV);
                std::vector<double> sc(pos0 + B); double mx = -1e30;
                for (uint32_t p = 0; p < pos0; ++p) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += rq[(t * H + h) * D + d] * f16_to_f32(bkc.as<uint16_t>()[(p * HKV + kh) * D + d]);
                    dot *= scale; sc[p] = dot; mx = std::max(mx, dot);
                }
                for (uint32_t b = 0; b < B; ++b) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += rq[(t * H + h) * D + d] * rk[(b * HKV + kh) * D + d];
                    dot *= scale; sc[pos0 + b] = dot; mx = std::max(mx, dot);
                }
                double sm = 0.0; for (double& x : sc) { x = std::exp(x - mx); sm += x; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < pos0; ++p) acc += (sc[p] / sm) * f16_to_f32(bvc.as<uint16_t>()[(p * HKV + kh) * D + d]);
                    for (uint32_t b = 0; b < B; ++b) acc += (sc[pos0 + b] / sm) * bv.as<float>()[(b * HKV + kh) * D + d];
                    ref_o[(t * H + h) * D + d] = (float)acc;
                }
            }
        }
        check("dflash_noncausal_attn_f16", max_abs_diff(bo.as<float>(), ref_o.data(), ref_o.size()), 1e-4f);
    }

    // 8. DFlash-2 top-16 + pairwise selector lattice
    {
        const uint32_t V = 4096, K = 16, nd = 3, R = 256, n_chunks = 64;
        const int32_t anchor = 7;
        auto blog = cx.alloc(nd * V * 4);
        auto bpv = cx.alloc(nd * n_chunks * K * 4), bpi = cx.alloc(nd * n_chunks * K * 4);
        auto bv = cx.alloc(nd * K * 4), bi = cx.alloc(nd * K * 4);
        auto bgate = cx.alloc(nd * R * 4);
        auto bpred = cx.alloc(V * R * 2), bsucc = cx.alloc(V * R * 2);
        auto blat = cx.alloc(nd * (K + K * K) * 4);

        for (uint32_t i = 0; i < nd * V; ++i) blog.as<float>()[i] = rng.sym() * 5.0f;
        for (uint32_t i = 0; i < nd * R; ++i) bgate.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < V * R; ++i) {
            bpred.as<uint16_t>()[i] = f32_to_bf16(rng.sym() * 0.2f);
            bsucc.as<uint16_t>()[i] = f32_to_bf16(rng.sym() * 0.2f);
        }

        auto pt1 = cx.pipeline(lib, "muse_topk16_stage1");
        auto pt2 = cx.pipeline(lib, "muse_topk16_stage2");
        auto psel = cx.pipeline(lib, "muse_dflash_selector_scores");
        MuseTopkArgs ta{V, K, n_chunks, nd};
        MuseDfSelArgs sa{nd, K, R, anchor, 0.0f, 0.0f};
        cx.run_graph({
            {&pt1, {mtl::Arg::B(blog), mtl::Arg::B(bpv), mtl::Arg::B(bpi), mtl::Arg::V(ta)}, {n_chunks, nd, 1}, {32, 1, 1}, 0, nullptr, 0, true},
            {&pt2, {mtl::Arg::B(bpv), mtl::Arg::B(bpi), mtl::Arg::B(bv), mtl::Arg::B(bi), mtl::Arg::V(ta)}, {nd, 1, 1}, {32, 1, 1}, 0, nullptr, 0, true},
            {&psel, {mtl::Arg::B(bi), mtl::Arg::B(bv), mtl::Arg::B(bgate), mtl::Arg::B(bpred), mtl::Arg::B(bsucc), mtl::Arg::B(blat), mtl::Arg::V(sa)},
             {nd, K, 1}, {32, 1, 1}, 0, nullptr, 0, true}
        });

        float max_tk_err = 0.0f, max_lat_err = 0.0f;
        int id_mismatch = 0;
        for (uint32_t r = 0; r < nd; ++r) {
            std::vector<int> idx(V);
            std::iota(idx.begin(), idx.end(), 0);
            const float* lr = blog.as<float>() + r * V;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                              [&](int a, int b) { return lr[a] > lr[b] || (lr[a] == lr[b] && a < b); });
            for (uint32_t k = 0; k < K; ++k) {
                if (bi.as<int32_t>()[r * K + k] != idx[k]) ++id_mismatch;
                max_tk_err = std::max(max_tk_err, std::fabs(bv.as<float>()[r * K + k] - lr[idx[k]]));
            }
            const float* lrow = blat.as<float>() + r * (K + K * K);
            for (uint32_t p = 0; p < K; ++p) {
                int pid = (r == 0) ? anchor : bi.as<int32_t>()[(r - 1) * K + p];
                for (uint32_t k = 0; k < K; ++k) {
                    int sid = bi.as<int32_t>()[r * K + k];
                    double dot = 0.0;
                    for (uint32_t d = 0; d < R; ++d) {
                        double pv = bf16_to_f32(bpred.as<uint16_t>()[pid * R + d]);
                        double sv = bf16_to_f32(bsucc.as<uint16_t>()[sid * R + d]);
                        dot += sv * (pv * bgate.as<float>()[r * R + d]);
                    }
                    float exp_sc = (float)(dot + bv.as<float>()[r * K + k]);
                    max_lat_err = std::max(max_lat_err, std::fabs(lrow[K + p * K + k] - exp_sc));
                }
            }
        }
        check("dflash2_topk16 (values + ids)", id_mismatch == 0 ? max_tk_err : 999.0f, 1e-6f);
        check("dflash2_selector_scores (lattice)", max_lat_err, 1e-4f);
    }

    // 9. muse_matvec_bf16
    {
        const uint32_t K = 512, N = 128, T = 4;
        auto bw = cx.alloc(N * K * 2), bx = cx.alloc(T * K * 4), by = cx.alloc(T * N * 4);
        for (uint32_t i = 0; i < N * K; ++i) bw.as<uint16_t>()[i] = f32_to_bf16(rng.sym());
        for (uint32_t i = 0; i < T * K; ++i) bx.as<float>()[i] = rng.sym();
        auto p = cx.pipeline(lib, "muse_matvec_bf16");
        MuseBf16Args ba{K, N, T, 0};
        cx.run({{&p, {mtl::Arg::B(bw), mtl::Arg::B(bx), mtl::Arg::B(by), mtl::Arg::V(ba)}, {(N + 3) / 4, T, 1}, {128, 1, 1}}});
        std::vector<float> ref_y(T * N);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t i = 0; i < K; ++i) acc += bf16_to_f32(bw.as<uint16_t>()[r * K + i]) * bx.as<float>()[t * K + i];
                ref_y[t * N + r] = (float)acc;
            }
        }
        check("matvec_bf16", max_abs_diff(by.as<float>(), ref_y.data(), ref_y.size()), 1e-4f);
    }

    // 10. Tiled GQA-16 prefill attention: muse_attn_f16_prefill (SWA ring wrap)
    {
        const uint32_t H = 32, HKV = 2, D = 128, swa = 2048, ring = 2080, pos0 = 2075, T = 16;
        const float scale = 1.0f / std::sqrt((float)D);
        auto bq = cx.alloc(T * H * D * 4);
        auto bkc = cx.alloc(ring * HKV * D * 2), bvc = cx.alloc(ring * HKV * D * 2);
        auto bo = cx.alloc(T * H * D * 4);
        for (uint32_t i = 0; i < T * H * D; ++i) bq.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < ring * HKV * D; ++i) {
            bkc.as<uint16_t>()[i] = f32_to_f16(rng.sym());
            bvc.as<uint16_t>()[i] = f32_to_f16(rng.sym());
        }
        auto pa = cx.pipeline(lib, "muse_attn_f16_prefill");
        MuseAttnArgs aa{H, HKV, D, pos0, T, swa, ring, 1u, scale};
        cx.run({{&pa, {mtl::Arg::B(bq), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bo), mtl::Arg::V(aa)},
                 {T, HKV, 1}, {128, 1, 1}}});

        std::vector<float> ref_o(T * H * D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t pq = pos0 + t;
            uint32_t pb = (pq + 1 > swa) ? (pq + 1 - swa) : 0;
            for (uint32_t h = 0; h < H; ++h) {
                uint32_t kh = h / (H / HKV);
                std::vector<double> sc(pq - pb + 1); double mx = -1e30;
                const float* qp = bq.as<float>() + (t * H + h) * D;
                for (uint32_t p = pb; p <= pq; ++p) {
                    uint32_t sl = p % ring;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += qp[d] * f16_to_f32(bkc.as<uint16_t>()[(sl * HKV + kh) * D + d]);
                    dot *= scale; sc[p - pb] = dot; mx = std::max(mx, dot);
                }
                double sm = 0.0; for (double& x : sc) { x = std::exp(x - mx); sm += x; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = pb; p <= pq; ++p) {
                        uint32_t sl = p % ring;
                        acc += (sc[p - pb] / sm) * f16_to_f32(bvc.as<uint16_t>()[(sl * HKV + kh) * D + d]);
                    }
                    ref_o[(t * H + h) * D + d] = (float)acc;
                }
            }
        }
        check("attn_f16_prefill (SWA ring wrap)", max_abs_diff(bo.as<float>(), ref_o.data(), ref_o.size()), 2e-3f);
    }

    // 11. Tiled GQA-16 prefill attention: muse_global_attn_q4_1_prefill
    {
        const uint32_t H = 32, HKV = 2, D = 128, pos0 = 100, T = 32, N = pos0 + T;
        const float scale = 1.0f / std::sqrt((float)D);
        auto bq = cx.alloc(N * H * D * 4), bk = cx.alloc(N * HKV * D * 4), bv = cx.alloc(N * HKV * D * 4);
        auto bqn = cx.alloc(D * 4), bkn = cx.alloc(D * 4);
        auto bkc = cx.alloc(N * HKV * 80), bvc = cx.alloc(N * HKV * 80);
        auto bo = cx.alloc(T * H * D * 4);
        for (uint32_t i = 0; i < N * H * D; ++i) bq.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < N * HKV * D; ++i) { bk.as<float>()[i] = rng.sym(); bv.as<float>()[i] = rng.sym(); }
        for (uint32_t i = 0; i < D; ++i) { bqn.as<float>()[i] = 1.0f; bkn.as<float>()[i] = 1.0f; }

        auto pqk = cx.pipeline(lib, "muse_qk_norm_kv_q4_1");
        MuseQkArgs qa{H, HKV, D, 0u, 0u, 0u, 1e-5f, 0.0f};
        cx.run({{&pqk, {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bv), mtl::Arg::B(bqn), mtl::Arg::B(bkn),
                        mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::V(qa)}, {N, H + 2 * HKV, 1}, {32, 1, 1}}});

        auto pa = cx.pipeline(lib, "muse_global_attn_q4_1_prefill");
        MuseAttnArgs aa{H, HKV, D, pos0, T, 0u, 0u, 1u, scale};
        const uint32_t q_off = pos0 * H * D * 4;
        cx.run({{&pa, {mtl::Arg::B(bq, q_off), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bo), mtl::Arg::V(aa)},
                 {T, HKV, 1}, {128, 1, 1}}});

        auto dq_row = [&](const uint8_t* p, float* out) {
            for (int b = 0; b < 4; ++b) {
                uint16_t hd, hm; std::memcpy(&hd, p + b * 20, 2); std::memcpy(&hm, p + b * 20 + 2, 2);
                float d = f16_to_f32(hd), m = f16_to_f32(hm);
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = p[b * 20 + 4 + j];
                    out[b * 32 + j] = (byte & 0xF) * d + m;
                    out[b * 32 + j + 16] = (byte >> 4) * d + m;
                }
            }
        };
        std::vector<float> ref_o(T * H * D, 0.0f), kd(D), vd(D);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t total_kv = pos0 + t + 1;
            for (uint32_t h = 0; h < H; ++h) {
                uint32_t kh = h / (H / HKV);
                std::vector<double> sc(total_kv); double mx = -1e30;
                const float* qp = bq.as<float>() + ((pos0 + t) * H + h) * D;
                for (uint32_t p = 0; p < total_kv; ++p) {
                    dq_row(bkc.as<uint8_t>() + (p * HKV + kh) * 80, kd.data());
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += qp[d] * kd[d];
                    dot *= scale; sc[p] = dot; mx = std::max(mx, dot);
                }
                double sm = 0.0; for (double& x : sc) { x = std::exp(x - mx); sm += x; }
                for (uint32_t p = 0; p < total_kv; ++p) {
                    dq_row(bvc.as<uint8_t>() + (p * HKV + kh) * 80, vd.data());
                    double w = sc[p] / sm;
                    for (uint32_t d = 0; d < D; ++d) ref_o[(t * H + h) * D + d] += (float)(w * vd[d]);
                }
            }
        }
        check("global_attn_q4_1_prefill", max_abs_diff(bo.as<float>(), ref_o.data(), ref_o.size()), 2e-3f);
    }

    // 12. Multi-token BF16 GEMV (muse_matvec_bf16_t8)
    {
        const uint32_t K = 256, N = 64, T = 7;
        auto bW = cx.alloc(N * K * 2), bx = cx.alloc(T * K * 4), by = cx.alloc(T * N * 4);
        for (uint32_t i = 0; i < N * K; ++i) {
            float v = rng.sym();
            uint32_t u; std::memcpy(&u, &v, 4);
            bW.as<uint16_t>()[i] = (uint16_t)(u >> 16);
        }
        for (uint32_t i = 0; i < T * K; ++i) bx.as<float>()[i] = rng.sym();
        auto p = cx.pipeline(lib, "muse_matvec_bf16_t8");
        struct { uint32_t n_in, n_out, T, pad; } a{K, N, T, 0};
        cx.run({{&p, {mtl::Arg::B(bW), mtl::Arg::B(bx), mtl::Arg::B(by), mtl::Arg::V(a)},
                 {(N + 3) / 4, 1, 1}, {128, 1, 1}}});
        std::vector<float> ref_y(T * N, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    uint32_t u = (uint32_t)bW.as<uint16_t>()[r * K + k] << 16;
                    float w; std::memcpy(&w, &u, 4);
                    acc += (double)w * bx.as<float>()[t * K + k];
                }
                ref_y[t * N + r] = (float)acc;
            }
        }
        check("matvec_bf16_t8", max_abs_diff(by.as<float>(), ref_y.data(), ref_y.size()), 1e-4f);
    }

    // 13. N-split Superblock-256 register-direct GEMM (muse_mma_sb256)
    {
        struct RegArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
        const struct { int type; const char* name; float tol; } fmts[] = {
            {ref::Q4_K,    "mma_sb256_q4k",    2e-3f},
            {ref::Q5_K,    "mma_sb256_q5k",    5e-3f},
            {ref::IQ4_XS,  "mma_sb256_iq4xs",  5e-3f},
            {ref::IQ3_S,   "mma_sb256_iq3s",   5e-3f},
            {ref::IQ3_XXS, "mma_sb256_iq3xxs", 3e-2f},
        };
        for (const auto& f : fmts) {
            const uint32_t K = 512, N = 96, T = 7;
            const uint32_t rb = (uint32_t)ref::row_bytes(f.type, (int)K);
            auto bW = cx.alloc(N * rb);
            auto bX = cx.alloc(8 * K * 4);
            auto bXh = cx.alloc(8 * K * 2);
            auto bY = cx.alloc(8 * N * 4);
            ref::random_blocks(f.type, bW.as<uint8_t>(), (int)N, (int)K, 142 + f.type, 0.05f);
            for (uint32_t i = 0; i < T * K; ++i) {
                float v = rng.sym();
                bX.as<float>()[i] = v;
                bXh.as<uint16_t>()[i] = f32_to_f16(v);
            }
            std::vector<float> wf(N * K);
            for (uint32_t r = 0; r < N; ++r) ref::dequant(f.type, bW.as<uint8_t>() + r * rb, wf.data() + r * K, K);
            mtl::Constants c; c.b(23, true);
            auto p = cx.pipeline(lib, "muse_mma_sb256_" + std::to_string(f.type) + "_2_4", c);
            RegArgs ra{K, N, T, rb, K, N};
            cx.run({{&p, {mtl::Arg::B(bW), mtl::Arg::B(bXh), mtl::Arg::B(bY), mtl::Arg::V(ra)},
                     {(N + 63) / 64, 1, 1}, {128, 1, 1}}});
            std::vector<float> ref_y(T * N, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)wf[r * K + k] * bX.as<float>()[t * K + k];
                    ref_y[t * N + r] = (float)acc;
                }
            }
            float mx_ref = 0.0f;
            for (float v : ref_y) mx_ref = std::max(mx_ref, std::fabs(v));
            const float diff = max_abs_diff(bY.as<float>(), ref_y.data(), ref_y.size());
            const float rel = mx_ref > 0.0f ? diff / mx_ref : diff;
            if (rel <= 2e-3f) {
                std::printf("  [PASS] %-40s max_err=%.3e rel=%.3e (max|y|=%.2f)\n", f.name, diff, rel, mx_ref);
                ++g_pass;
            } else {
                std::printf("  [FAIL] %-40s max_err=%.3e rel=%.3e (max|y|=%.2f)\n", f.name, diff, rel, mx_ref);
                ++g_fail;
            }
        }
    }

    // 14. Schema-typed ATEM tool call parsing (pi compatibility)
    {
        muse::MuseBpe::ToolSchemaMap schemas;
        schemas["read"]["path"] = "string";
        schemas["read"]["offset"] = "integer";
        schemas["read"]["limit"] = "integer";
        schemas["read"]["flag"] = "boolean";
        const std::string raw =
            " to=self<|message|>Let me read the file.<|eom|>"
            "<|start|>assistant to=read<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"read\">\n"
            "<atem:parameter name=\"path\">42</atem:parameter>\n"
            "<atem:parameter name=\"offset\">1</atem:parameter>\n"
            "<atem:parameter name=\"limit\">20</atem:parameter>\n"
            "<atem:parameter name=\"flag\">true</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        auto p = muse::MuseBpe::parse_assistant_output(raw, &schemas);
        const bool ok = (p.reasoning_content == "Let me read the file." &&
                         p.content.empty() &&
                         p.tool_calls.size() == 1 &&
                         p.tool_calls[0].name == "read" &&
                         p.tool_calls[0].arguments == "{\"path\": \"42\", \"offset\": 1, \"limit\": 20, \"flag\": true}");
        if (ok) { std::printf("  [PASS] %-40s ok\n", "atem_schema_typed_tool_call"); ++g_pass; }
        else { std::printf("  [FAIL] %-40s args=%s rc=%s\n", "atem_schema_typed_tool_call",
                           p.tool_calls.empty() ? "<none>" : p.tool_calls[0].arguments.c_str(),
                           p.reasoning_content.c_str()); ++g_fail; }
    }

    // 15. ATEM tool call embedded inside to=user channel
    {
        muse::MuseBpe::ToolSchemaMap schemas;
        schemas["bash"]["command"] = "string";
        const std::string raw =
            " to=user<|message|>Checking files.\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"bash\">\n"
            "<atem:parameter name=\"command\">ls -la</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        auto p = muse::MuseBpe::parse_assistant_output(raw, &schemas);
        const bool ok = (p.tool_calls.size() == 1 &&
                         p.tool_calls[0].name == "bash" &&
                         p.tool_calls[0].arguments == "{\"command\": \"ls -la\"}" &&
                         p.content.find("<atem:function_calls>") == std::string::npos);
        if (ok) { std::printf("  [PASS] %-40s ok\n", "atem_tool_call_in_user_channel"); ++g_pass; }
        else { std::printf("  [FAIL] %-40s content=%s\n", "atem_tool_call_in_user_channel", p.content.c_str()); ++g_fail; }
    }

    // 16. Repeated tool_call_id resolves to nearest preceding assistant call (preserves prefix cache)
    {
        muse::MuseBpe bpe;
        std::vector<muse::ChatMsg> msgs1 = {
            {"user", "find files", "", "", "", {}},
            {"assistant", "", "", "", "", {{"call_1", "glob", "{\"pattern\":\"*.cpp\"}"}}},
            {"tool", "a.cpp", "", "call_1", "", {}},
        };
        std::vector<muse::ChatMsg> msgs2 = msgs1;
        msgs2.push_back({"assistant", "", "", "", "", {{"call_1", "read", "{\"path\":\"a.cpp\"}"}}});
        msgs2.push_back({"tool", "int main(){}", "", "call_1", "", {}});

        const std::string t1 = bpe.format_chat_text(msgs1, {}, "high", false);
        const std::string t2 = bpe.format_chat_text(msgs2, {}, "high", false);
        const bool has_glob = (t2.find("<|start|>tool glob<|message|><tool_output name=\"glob\">\na.cpp\n</tool_output>") != std::string::npos);
        const bool has_read = (t2.find("<|start|>tool read<|message|><tool_output name=\"read\">\nint main(){}\n</tool_output>") != std::string::npos);
        const bool prefix_ok = (t2.size() > t1.size() && t2.compare(0, t1.size(), t1) == 0);
        if (has_glob && has_read && prefix_ok) {
            std::printf("  [PASS] %-40s ok\n", "atem_tool_name_lookup_nearest_preceding"); ++g_pass;
        } else {
            std::printf("  [FAIL] %-40s glob=%d read=%d prefix=%d\n",
                        "atem_tool_name_lookup_nearest_preceding", has_glob, has_read, prefix_ok);
            ++g_fail;
        }
    }

    // 17. Register-direct GEMM (muse_mma_reg) parity across all GSQ-RCO quant formats
    {
        struct RegArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
        const struct { int type; const char* name; float tol; } fmts[] = {
            {ref::Q8_0,    "mma_reg_q8_0",    2e-3f},
            {ref::Q6_K,    "mma_reg_q6_k",    3e-3f},
            {ref::Q3_K,    "mma_reg_q3_k",    5e-3f},
            {ref::Q2_K,    "mma_reg_q2_k",    5e-3f},
            {ref::Q2_0,    "mma_reg_q2_0",    5e-3f},
            {ref::IQ4_XS,  "mma_reg_iq4_xs",  5e-3f},
            {ref::IQ2_S,   "mma_reg_iq2_s",   5e-3f},
            {ref::IQ2_XS,  "mma_reg_iq2_xs",  5e-3f},
            {ref::IQ2_XXS, "mma_reg_iq2_xxs", 5e-3f},
            {ref::IQ1_M,   "mma_reg_iq1_m",   5e-3f},
            {ref::IQ1_S,   "mma_reg_iq1_s",   5e-3f},
        };
        for (const auto& f : fmts) {
            const uint32_t K = 512, N = 64, T = 7;
            const uint32_t rb = (uint32_t)ref::row_bytes(f.type, (int)K);
            auto bW = cx.alloc(N * rb);
            auto bX = cx.alloc(8 * K * 4);
            auto bY = cx.alloc(8 * N * 4);
            ref::random_blocks(f.type, bW.as<uint8_t>(), (int)N, (int)K, 200 + f.type, 0.05f);
            for (uint32_t i = 0; i < T * K; ++i) bX.as<float>()[i] = rng.sym();
            std::vector<float> wf(N * K);
            for (uint32_t r = 0; r < N; ++r) ref::dequant(f.type, bW.as<uint8_t>() + r * rb, wf.data() + r * K, K);
            mtl::Constants c; c.b(23, true);
            auto p = cx.pipeline(lib, "muse_mma_reg_" + std::to_string(f.type) + "_2_4", c);
            RegArgs ra{K, N, T, rb, K, N};
            cx.run({{&p, {mtl::Arg::B(bW), mtl::Arg::B(bX), mtl::Arg::B(bY), mtl::Arg::V(ra)},
                     {(N + 15) / 16, 1, 1}, {128, 1, 1}}});
            std::vector<float> ref_y(T * N, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += (double)wf[r * K + k] * bX.as<float>()[t * K + k];
                    ref_y[t * N + r] = (float)acc;
                }
            }
            float mx_ref = 0.0f;
            for (float v : ref_y) mx_ref = std::max(mx_ref, std::fabs(v));
            const float diff = max_abs_diff(bY.as<float>(), ref_y.data(), ref_y.size());
            const float rel = mx_ref > 0.0f ? diff / mx_ref : diff;
            if (rel <= 2e-3f) {
                std::printf("  [PASS] %-40s max_err=%.3e rel=%.3e (max|y|=%.2f)\n", f.name, diff, rel, mx_ref);
                ++g_pass;
            } else {
                std::printf("  [FAIL] %-40s max_err=%.3e rel=%.3e (max|y|=%.2f)\n", f.name, diff, rel, mx_ref);
                ++g_fail;
            }
        }
    }

    std::printf("\nmuse_parity: %d PASSED, %d FAILED\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
