// engine/metal/tests/nc_parity.cpp - Double-precision CPU reference parity tests for nemochonk.metal + MXFP4.
// Tests: T_MXFP4, nc_hc_read_norm, nc_hc_write_mix, nc_rmsnorm, nc_layernorm, nc_relu2_clamp,
//        nc_gdp_conv_silu, nc_gdp_step (P=3, multi-token), nc_gdp_gate_norm,
//        nc_dsa_kv_append, nc_dsa_indexer_score, nc_dsa_topk (n_kv=3072),
//        nc_dsa_mqa_attn + merge (sparse 2048), nc_router_sigmoid_topk (with REAP mask),
//        nc_moe_up_relu2 + nc_moe_down_sum (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, MXFP4).

#include "mtl_rt.h"
#include "nemochonk/nc_draft.h"
#include "nemochonk/nc_http.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

double rel_l2(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - want[i];
        num += d * d;
        den += want[i] * want[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

bool check_rel(const char* name, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    const double r = rel_l2(got, want);
    double mx = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        mx = std::max(mx, std::abs((double)got[i] - want[i]));
        if (!std::isfinite(got[i])) {
            std::printf("[FAIL] %-34s non-finite at %zu\n", name, i);
            return false;
        }
    }
    const bool ok = r <= tol;
    std::printf("[%s] %-34s rel_l2=%.3e max_abs=%.3e (tol=%.1e)\n", ok ? "PASS" : "FAIL", name, r, mx, tol);
    return ok;
}

double relu2_clamp_d(double x, double limit = 16.0) {
    if (x <= 0.0) return 0.0;
    const double t = limit > 0.0 ? limit * std::tanh(x / limit) : x;
    return t * t;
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

std::string moe_suffix(int t) {
    switch (t) {
        case ref::IQ1_S:   return "iq1s";
        case ref::IQ1_M:   return "iq1m";
        case ref::IQ2_XXS: return "iq2xxs";
        case ref::IQ2_XS:  return "iq2xs";
        case ref::IQ2_S:   return "iq2s";
        case ref::IQ3_XXS: return "iq3xxs";
        case ref::IQ3_S:   return "iq3s";
        case ref::MXFP4:   return "mxfp4";
        default: return "";
    }
}

}  // namespace

int main() {
    mtl::Context cx;
    std::printf("nc_parity: device=%s\n", cx.device_name().c_str());

    const int lib = cx.compile({"quant.metal", "nemochonk.metal"});

    bool all_ok = true;
    ref::Rng rng(20261219ull);

    // 1. Wide Residual read_norm + write_mix
    {
        const uint32_t T = 4, D = 3072;
        const float eps = 1e-5f;
        auto b_s = cx.alloc(T * 3 * D * 4);
        auto b_wr = cx.alloc(3 * 4);
        auto b_nw = cx.alloc(D * 4);
        auto b_out = cx.alloc(T * D * 4);
        auto b_mix = cx.alloc(9 * 4);
        auto b_ww = cx.alloc(3 * 4);

        std::vector<double> s_d(T * 3 * D), wr_d(3), nw_d(D), mix_d(9), ww_d(3);
        for (size_t i = 0; i < s_d.size(); ++i) { float v = rng.sym(); b_s.as<float>()[i] = v; s_d[i] = v; }
        for (int i = 0; i < 3; ++i) { float v = rng.sym(); b_wr.as<float>()[i] = v; wr_d[i] = v; }
        for (uint32_t i = 0; i < D; ++i) { float v = 0.5f + rng.uni(); b_nw.as<float>()[i] = v; nw_d[i] = v; }
        for (int i = 0; i < 9; ++i) { float v = rng.sym() * 0.5f; b_mix.as<float>()[i] = v; mix_d[i] = v; }
        for (int i = 0; i < 3; ++i) { float v = rng.sym(); b_ww.as<float>()[i] = v; ww_d[i] = v; }

        auto p_rn = cx.pipeline(lib, "nc_hc_read_norm");
        mtl::Dispatch d1; d1.p = &p_rn; d1.grid[0] = T; d1.tg[0] = 256;
        d1.args = {mtl::Arg::B(b_s), mtl::Arg::B(b_wr), mtl::Arg::B(b_nw), mtl::Arg::B(b_out), mtl::Arg::V(D), mtl::Arg::V(eps)};
        cx.run({d1});

        std::vector<double> want_rn(T * D);
        for (uint32_t t = 0; t < T; ++t) {
            double s2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const size_t base = (size_t)t * 3 * D + d;
                const double v = wr_d[0] * s_d[base] + wr_d[1] * s_d[base + D] + wr_d[2] * s_d[base + 2 * D];
                want_rn[t * D + d] = v;
                s2 += v * v;
            }
            const double inv = 1.0 / std::sqrt(s2 / D + eps);
            for (uint32_t d = 0; d < D; ++d) want_rn[t * D + d] *= inv * nw_d[d];
        }
        std::vector<float> got_rn(b_out.as<float>(), b_out.as<float>() + T * D);
        all_ok &= check_rel("nc_hc_read_norm", got_rn, want_rn, 1e-5);

        auto p_wm = cx.pipeline(lib, "nc_hc_write_mix");
        mtl::Dispatch d2; d2.p = &p_wm; d2.grid[0] = (D + 255) / 256; d2.grid[1] = T; d2.tg[0] = 256;
        d2.args = {mtl::Arg::B(b_s), mtl::Arg::B(b_mix), mtl::Arg::B(b_ww), mtl::Arg::B(b_out), mtl::Arg::V(D), mtl::Arg::V(T)};
        cx.run({d2});

        std::vector<double> want_wm(T * 3 * D);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                const size_t base = (size_t)t * 3 * D + d;
                const double x0 = s_d[base], x1 = s_d[base + D], x2 = s_d[base + 2 * D];
                const double u = got_rn[t * D + d];
                want_wm[base]         = mix_d[0] * x0 + mix_d[1] * x1 + mix_d[2] * x2 + ww_d[0] * u;
                want_wm[base + D]     = mix_d[3] * x0 + mix_d[4] * x1 + mix_d[5] * x2 + ww_d[1] * u;
                want_wm[base + 2 * D] = mix_d[6] * x0 + mix_d[7] * x1 + mix_d[8] * x2 + ww_d[2] * u;
            }
        }
        std::vector<float> got_wm(b_s.as<float>(), b_s.as<float>() + T * 3 * D);
        all_ok &= check_rel("nc_hc_write_mix", got_wm, want_wm, 1e-6);
    }

    // 2. Clamped ReLU^2
    {
        const uint32_t N = 4096;
        auto bx = cx.alloc(N * 4), by = cx.alloc(N * 4);
        std::vector<double> want(N);
        for (uint32_t i = 0; i < N; ++i) {
            float v = rng.sym() * 30.0f;
            bx.as<float>()[i] = v;
            want[i] = relu2_clamp_d(v, 16.0);
        }
        auto p = cx.pipeline(lib, "nc_relu2_clamp");
        mtl::Dispatch d; d.p = &p; d.grid[0] = (N + 255) / 256; d.tg[0] = 256;
        const float lim = 16.0f;
        d.args = {mtl::Arg::B(bx), mtl::Arg::B(by), mtl::Arg::V(N), mtl::Arg::V(lim)};
        cx.run({d});
        std::vector<float> got(by.as<float>(), by.as<float>() + N);
        all_ok &= check_rel("nc_relu2_clamp", got, want, 1e-5);
    }

    // 3. GDP conv_silu + step (P=3, T=3) + gate_norm
    {
        const uint32_t H = 24, D = 128, V = 64, R = 3, T = 3;
        const uint32_t dq = H * D, dk = R * H * D, dv = R * H * V, C = dq + dk + dv;
        auto bq = cx.alloc(T * dq * 4), bk = cx.alloc(T * dk * 4), bv = cx.alloc(T * dv * 4);
        auto bcw = cx.alloc(C * 4 * 4), bcs = cx.alloc(3 * C * 4), bmix = cx.alloc(T * C * 4);
        for (uint32_t i = 0; i < T * dq; ++i) bq.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t i = 0; i < T * dk; ++i) bk.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t i = 0; i < T * dv; ++i) bv.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t i = 0; i < C * 4; ++i) bcw.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t i = 0; i < 3 * C; ++i) bcs.as<float>()[i] = rng.sym() * 0.5f;

        std::vector<double> cs_ref(3 * C), mix_ref(T * C);
        for (uint32_t i = 0; i < 3 * C; ++i) cs_ref[i] = bcs.as<float>()[i];
        for (uint32_t c = 0; c < C; ++c) {
            double s0 = cs_ref[c], s1 = cs_ref[C + c], s2 = cs_ref[2 * C + c];
            for (uint32_t t = 0; t < T; ++t) {
                double x = c < dq ? bq.as<float>()[t * dq + c]
                         : c < dq + dk ? bk.as<float>()[t * dk + (c - dq)]
                         : bv.as<float>()[t * dv + (c - dq - dk)];
                double y = bcw.as<float>()[c * 4 + 0] * s0 + bcw.as<float>()[c * 4 + 1] * s1 +
                           bcw.as<float>()[c * 4 + 2] * s2 + bcw.as<float>()[c * 4 + 3] * x;
                mix_ref[t * C + c] = y / (1.0 + std::exp(-y));
                s0 = s1; s1 = s2; s2 = x;
            }
            cs_ref[c] = s0; cs_ref[C + c] = s1; cs_ref[2 * C + c] = s2;
        }
        auto pc = cx.pipeline(lib, "nc_gdp_conv_silu");
        mtl::Dispatch dc; dc.p = &pc; dc.grid[0] = (C + 255) / 256; dc.tg[0] = 256;
        uint32_t commit = 1;
        dc.args = {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bv), mtl::Arg::B(bcw), mtl::Arg::B(bcs),
                   mtl::Arg::B(bmix), mtl::Arg::V(C), mtl::Arg::V(T), mtl::Arg::V(dq), mtl::Arg::V(dk),
                   mtl::Arg::V(dv), mtl::Arg::V(commit)};
        cx.run({dc});
        all_ok &= check_rel("nc_gdp_conv_silu", {bmix.as<float>(), bmix.as<float>() + T * C}, mix_ref, 1e-5);
        all_ok &= check_rel("nc_gdp_conv_state", {bcs.as<float>(), bcs.as<float>() + 3 * C}, cs_ref, 1e-5);

        // GDP step
        auto ba = cx.alloc(T * H * 4), bb = cx.alloc(T * R * H * 4);
        auto bsa = cx.alloc(H * 4), bdt = cx.alloc(H * 4);
        auto bst = cx.alloc(H * V * D * 4), bout = cx.alloc(T * H * V * 4);
        for (uint32_t i = 0; i < T * H; ++i) ba.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < T * R * H; ++i) bb.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < H; ++i) { bsa.as<float>()[i] = -0.1f - rng.uni() * 0.5f; bdt.as<float>()[i] = rng.sym() * 0.5f; }
        for (uint32_t i = 0; i < H * V * D; ++i) bst.as<float>()[i] = rng.sym() * 0.1f;

        std::vector<double> st_ref(bst.as<float>(), bst.as<float>() + H * V * D);
        std::vector<double> out_ref(T * H * V, 0.0);
        const double out_scale = 1.0 / std::sqrt((double)D);
        for (uint32_t h = 0; h < H; ++h) {
            double* Sh = st_ref.data() + (size_t)h * V * D;
            for (uint32_t t = 0; t < T; ++t) {
                const float* mt = bmix.as<float>() + (size_t)t * C;
                std::vector<double> qh(D), kh[3], vh[3];
                double qn2 = 0.0;
                for (uint32_t i = 0; i < D; ++i) { qh[i] = mt[h * D + i]; qn2 += qh[i] * qh[i]; }
                double qinv = 1.0 / std::sqrt(std::max(qn2, 1e-12));
                for (uint32_t i = 0; i < D; ++i) qh[i] *= qinv;
                for (uint32_t s = 0; s < R; ++s) {
                    kh[s].resize(D); vh[s].resize(V);
                    double kn2 = 0.0;
                    for (uint32_t i = 0; i < D; ++i) { kh[s][i] = mt[dq + s * H * D + h * D + i]; kn2 += kh[s][i] * kh[s][i]; }
                    double kinv = 1.0 / std::sqrt(std::max(kn2, 1e-12));
                    for (uint32_t i = 0; i < D; ++i) kh[s][i] *= kinv;
                    for (uint32_t j = 0; j < V; ++j) vh[s][j] = mt[dq + dk + s * H * V + h * V + j];
                }
                double ar = ba.as<float>()[t * H + h] + bdt.as<float>()[h];
                double sp = ar > 20.0 ? ar : std::log(1.0 + std::exp(ar));
                double dec = std::exp(sp * bsa.as<float>()[h]);
                for (size_t idx = 0; idx < V * D; ++idx) Sh[idx] *= dec;
                for (uint32_t s = 0; s < R; ++s) {
                    double br = bb.as<float>()[t * R * H + s * H + h];
                    double bs = 1.0 / (1.0 + std::exp(-br));
                    for (uint32_t j = 0; j < V; ++j) {
                        double vhat = 0.0;
                        for (uint32_t i = 0; i < D; ++i) vhat += Sh[j * D + i] * kh[s][i];
                        double delta = (vh[s][j] - vhat) * bs;
                        for (uint32_t i = 0; i < D; ++i) Sh[j * D + i] += kh[s][i] * delta;
                    }
                }
                for (uint32_t j = 0; j < V; ++j) {
                    double y = 0.0;
                    for (uint32_t i = 0; i < D; ++i) y += Sh[j * D + i] * qh[i];
                    out_ref[(t * H + h) * V + j] = y * out_scale;
                }
            }
        }
        GdpStepArgs ga{H, D, V, R, C, T, 1, 0.0f, 1e-6f, (float)out_scale};
        auto ps = cx.pipeline(lib, "nc_gdp_step");
        mtl::Dispatch ds; ds.p = &ps; ds.grid[0] = H; ds.tg[0] = 128;
        ds.args = {mtl::Arg::B(bmix), mtl::Arg::B(ba), mtl::Arg::B(bb), mtl::Arg::B(bsa),
                   mtl::Arg::B(bdt), mtl::Arg::B(bst), mtl::Arg::B(bout), mtl::Arg::V(ga)};
        cx.run({ds});
        all_ok &= check_rel("nc_gdp_step_out", {bout.as<float>(), bout.as<float>() + T * H * V}, out_ref, 1e-5);
        all_ok &= check_rel("nc_gdp_step_state", {bst.as<float>(), bst.as<float>() + H * V * D}, st_ref, 1e-5);

        // GDP gate_norm
        auto bg = cx.alloc(T * H * V * 4), bnw = cx.alloc(H * V * 4), bgn = cx.alloc(T * H * V * 4);
        for (uint32_t i = 0; i < T * H * V; ++i) bg.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < H * V; ++i) bnw.as<float>()[i] = 0.5f + rng.uni();
        std::vector<double> gn_ref(T * H * V);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t h = 0; h < H; ++h) {
                double s2 = 0.0;
                for (uint32_t j = 0; j < V; ++j) {
                    double gv = bg.as<float>()[(t * H + h) * V + j];
                    double val = bout.as<float>()[(t * H + h) * V + j] * (gv / (1.0 + std::exp(-gv)));
                    gn_ref[(t * H + h) * V + j] = val;
                    s2 += val * val;
                }
                double inv = 1.0 / std::sqrt(s2 / V + 1e-5);
                for (uint32_t j = 0; j < V; ++j) gn_ref[(t * H + h) * V + j] *= inv * bnw.as<float>()[h * V + j];
            }
        auto pg = cx.pipeline(lib, "nc_gdp_gate_norm");
        mtl::Dispatch dg; dg.p = &pg; dg.grid[0] = T * H; dg.tg[0] = 64;
        float eps5 = 1e-5f;
        dg.args = {mtl::Arg::B(bout), mtl::Arg::B(bg), mtl::Arg::B(bnw), mtl::Arg::B(bgn),
                   mtl::Arg::V(H), mtl::Arg::V(V), mtl::Arg::V(eps5)};
        cx.run({dg});
        all_ok &= check_rel("nc_gdp_gate_norm", {bgn.as<float>(), bgn.as<float>() + T * H * V}, gn_ref, 1e-5);
    }

    // 4. DSA indexer + topk (n_kv=3072, top_k=2048) + MQA attention (sparse 2048)
    {
        const uint32_t n_kv = 3072, pos0 = 3071, T = 1, top_k = 2048, n_splits = 8;
        auto bq = cx.alloc(16 * 256 * 4);
        auto bkc = cx.alloc(n_kv * 256 * 2), bvc = cx.alloc(n_kv * 256 * 2);
        auto bqi = cx.alloc(4 * 128 * 4), bkic = cx.alloc(n_kv * 128 * 2), bwi = cx.alloc(4 * 4);
        auto bsc = cx.alloc(n_kv * 4), bidx = cx.alloc(top_k * 4);
        auto bpo = cx.alloc(16 * n_splits * 256 * 4), bpm = cx.alloc(16 * n_splits * 4), bpl = cx.alloc(16 * n_splits * 4);
        auto bout = cx.alloc(16 * 256 * 4);

        for (uint32_t i = 0; i < 16 * 256; ++i) bq.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t i = 0; i < n_kv * 256; ++i) {
            bkc.as<uint16_t>()[i] = ref::f32_to_f16(rng.sym() * 0.5f);
            bvc.as<uint16_t>()[i] = ref::f32_to_f16(rng.sym() * 0.5f);
        }
        for (uint32_t i = 0; i < 4 * 128; ++i) bqi.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t i = 0; i < n_kv * 128; ++i) bkic.as<uint16_t>()[i] = ref::f32_to_f16(rng.sym() * 0.5f);
        for (uint32_t i = 0; i < 4; ++i) bwi.as<float>()[i] = rng.sym();

        const float w_scale = 1.0f / std::sqrt(4.0f * 128.0f);
        auto p_sc = cx.pipeline(lib, "nc_dsa_indexer_score");
        auto p_tk = cx.pipeline(lib, "nc_dsa_topk");
        auto p_at = cx.pipeline(lib, "nc_dsa_mqa_attn");
        auto p_mg = cx.pipeline(lib, "nc_dsa_mqa_merge");

        mtl::Dispatch dsc; dsc.p = &p_sc; dsc.grid[0] = (n_kv + 255) / 256; dsc.grid[1] = T; dsc.tg[0] = 256;
        dsc.args = {mtl::Arg::B(bqi), mtl::Arg::B(bkic), mtl::Arg::B(bwi), mtl::Arg::B(bsc),
                    mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(w_scale)};
        cx.run({dsc});

        std::vector<double> sc_ref(n_kv);
        for (uint32_t ik = 0; ik < n_kv; ++ik) {
            double s = 0.0;
            for (uint32_t h = 0; h < 4; ++h) {
                double d = 0.0;
                for (uint32_t j = 0; j < 128; ++j)
                    d += (double)bqi.as<float>()[h * 128 + j] * ref::f16_to_f32(bkic.as<uint16_t>()[ik * 128 + j]);
                s += std::max(d, 0.0) * (double)bwi.as<float>()[h];
            }
            sc_ref[ik] = s * w_scale;
        }
        all_ok &= check_rel("nc_dsa_indexer_score", {bsc.as<float>(), bsc.as<float>() + n_kv}, sc_ref, 1e-5);

        mtl::Dispatch dtk; dtk.p = &p_tk; dtk.grid[0] = T; dtk.tg[0] = 256;
        dtk.args = {mtl::Arg::B(bsc), mtl::Arg::B(bidx), mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(top_k)};
        cx.run({dtk});

        std::vector<int> ord(n_kv); std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return bsc.as<float>()[a] != bsc.as<float>()[b] ? bsc.as<float>()[a] > bsc.as<float>()[b] : a < b;
        });
        std::vector<int> got_idx(bidx.as<int>(), bidx.as<int>() + top_k);
        std::vector<int> want_idx(ord.begin(), ord.begin() + top_k);
        std::sort(got_idx.begin(), got_idx.end());
        std::sort(want_idx.begin(), want_idx.end());
        int exact_matches = 0;
        for (size_t i = 0; i < top_k; ++i) exact_matches += (got_idx[i] == want_idx[i]);
        const bool tk_ok = (exact_matches == (int)top_k);
        std::printf("[%s] %-34s %d/%u exact indices\n", tk_ok ? "PASS" : "FAIL", "nc_dsa_topk_3072", exact_matches, top_k);
        all_ok &= tk_ok;

        DsaAttnArgs da{n_kv, pos0, top_k, 1, n_splits, 1.0f / 16.0f};
        mtl::Dispatch dat; dat.p = &p_at; dat.grid[0] = n_splits; dat.grid[1] = 16; dat.tg[0] = 32;
        dat.args = {mtl::Arg::B(bq), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bidx),
                    mtl::Arg::B(bpo), mtl::Arg::B(bpm), mtl::Arg::B(bpl), mtl::Arg::V(da)};
        mtl::Dispatch dmg; dmg.p = &p_mg; dmg.grid[0] = 16; dmg.tg[0] = 32;
        dmg.args = {mtl::Arg::B(bpo), mtl::Arg::B(bpm), mtl::Arg::B(bpl), mtl::Arg::B(bout), mtl::Arg::V(n_splits)};
        cx.run({dat, dmg}, 1, false, true);

        std::vector<double> mqa_ref(16 * 256, 0.0);
        for (uint32_t h = 0; h < 16; ++h) {
            std::vector<double> s(top_k);
            double m = -1e300;
            for (uint32_t i = 0; i < top_k; ++i) {
                int cell = bidx.as<int>()[i];
                double d = 0.0;
                for (uint32_t j = 0; j < 256; ++j)
                    d += (double)bq.as<float>()[h * 256 + j] * ref::f16_to_f32(bkc.as<uint16_t>()[cell * 256 + j]);
                s[i] = d / 16.0;
                m = std::max(m, s[i]);
            }
            double l = 0.0;
            for (uint32_t i = 0; i < top_k; ++i) {
                double p = std::exp(s[i] - m);
                l += p;
                int cell = bidx.as<int>()[i];
                for (uint32_t j = 0; j < 256; ++j)
                    mqa_ref[h * 256 + j] += p * ref::f16_to_f32(bvc.as<uint16_t>()[cell * 256 + j]);
            }
            for (uint32_t j = 0; j < 256; ++j) mqa_ref[h * 256 + j] /= l;
        }
        all_ok &= check_rel("nc_dsa_mqa_sparse_2048", {bout.as<float>(), bout.as<float>() + 16 * 256}, mqa_ref, 1e-5);
    }

    // 5. Router sigmoid + bias + REAP mask
    {
        const uint32_t NE = 512, K = 10, T = 2;
        auto bl = cx.alloc(T * NE * 4), bb = cx.alloc(NE * 4), bm = cx.alloc(NE);
        auto bids = cx.alloc(T * K * 4), bw = cx.alloc(T * K * 4);
        for (uint32_t i = 0; i < T * NE; ++i) bl.as<float>()[i] = rng.sym() * 2.0f;
        for (uint32_t i = 0; i < NE; ++i) { bb.as<float>()[i] = rng.sym() * 0.2f; bm.as<uint8_t>()[i] = (i % 4 == 0) ? 0 : 1; }
        auto pr = cx.pipeline(lib, "nc_router_sigmoid_topk");
        uint32_t use_mask = 1; float ws = 3.16f;
        mtl::Dispatch dr; dr.p = &pr; dr.grid[0] = T; dr.tg[0] = 256;
        dr.args = {mtl::Arg::B(bl), mtl::Arg::B(bb), mtl::Arg::B(bm), mtl::Arg::B(bids), mtl::Arg::B(bw),
                   mtl::Arg::V(NE), mtl::Arg::V(K), mtl::Arg::V(use_mask), mtl::Arg::V(ws)};
        cx.run({dr});
        bool rok = true;
        std::vector<double> wref(T * K);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<int> o(NE); std::iota(o.begin(), o.end(), 0);
            auto prob = [&](int e) { return 1.0 / (1.0 + std::exp(-(double)bl.as<float>()[t * NE + e])); };
            auto sel = [&](int e) { return bm.as<uint8_t>()[e] ? (prob(e) + bb.as<float>()[e]) : -1e300; };
            std::sort(o.begin(), o.end(), [&](int a, int b) { return sel(a) != sel(b) ? sel(a) > sel(b) : a < b; });
            double wsum = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                rok &= (bids.as<int>()[t * K + k] == o[k]) && (bm.as<uint8_t>()[o[k]] == 1);
                wref[t * K + k] = prob(o[k]); wsum += wref[t * K + k];
            }
            for (uint32_t k = 0; k < K; ++k) wref[t * K + k] *= 3.16 / wsum;
        }
        std::printf("[%s] %-34s ids exact\n", rok ? "PASS" : "FAIL", "nc_router_sigmoid_ids");
        all_ok &= rok;
        all_ok &= check_rel("nc_router_sigmoid_weights", {bw.as<float>(), bw.as<float>() + T * K}, wref, 1e-5);
    }

    // 6. Latent Shortcut MoE (up_relu2 + down_sum) across IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, MXFP4
    const int moe_types[] = {ref::IQ1_S, ref::IQ2_XXS, ref::IQ2_XS, ref::IQ2_S, ref::IQ3_XXS, ref::MXFP4};
    for (int mt : moe_types) {
        const uint32_t D_LAT = 768, FF = 512, NE = 4, K = 2, T = 2;
        const uint32_t up_rb = (uint32_t)ref::row_bytes(mt, D_LAT);
        const uint32_t dn_rb = (uint32_t)ref::row_bytes(mt, FF);
        const uint64_t up_stride = (uint64_t)FF * up_rb;
        const uint64_t dn_stride = (uint64_t)D_LAT * dn_rb;

        auto bup = cx.alloc(NE * up_stride), bdn = cx.alloc(NE * dn_stride);
        auto bdummy = cx.alloc(16);
        auto bids = cx.alloc(T * K * 4), bw = cx.alloc(T * K * 4);
        auto bx = cx.alloc(T * D_LAT * 4), bh = cx.alloc(T * K * FF * 4), by = cx.alloc(T * D_LAT * 4);

        for (uint32_t e = 0; e < NE; ++e) {
            ref::random_blocks(mt, bup.as<uint8_t>() + e * up_stride, FF, D_LAT, 100 + mt * 17 + e, 0.05f);
            ref::random_blocks(mt, bdn.as<uint8_t>() + e * dn_stride, D_LAT, FF, 200 + mt * 17 + e, 0.05f);
        }
        bids.as<int>()[0] = 0; bids.as<int>()[1] = 2; bids.as<int>()[2] = 1; bids.as<int>()[3] = 3;
        bw.as<float>()[0] = 1.2f; bw.as<float>()[1] = 1.96f; bw.as<float>()[2] = 2.0f; bw.as<float>()[3] = 1.16f;
        for (uint32_t i = 0; i < T * D_LAT; ++i) bx.as<float>()[i] = rng.sym();

        const std::string sfx = moe_suffix(mt);
        auto pup = cx.pipeline(lib, "nc_moe_up_relu2_" + sfx);
        auto pdn = cx.pipeline(lib, "nc_moe_down_sum_" + sfx);

        NcMoeArgs au{D_LAT, FF, up_rb, 0, K, 0, NE, 0, up_stride, 16.0f};
        mtl::Dispatch dup; dup.p = &pup; dup.grid[0] = (FF + 3) / 4; dup.grid[1] = T * K; dup.tg[0] = 128;
        dup.args = {mtl::Arg::B(bup), mtl::Arg::B(bdummy), mtl::Arg::B(bdummy), mtl::Arg::B(bdummy),
                    mtl::Arg::B(bdummy), mtl::Arg::B(bids), mtl::Arg::B(bx), mtl::Arg::B(bh), mtl::Arg::V(au)};
        NcMoeArgs ad{FF, D_LAT, dn_rb, 0, K, 0, NE, 0, dn_stride, 16.0f};
        mtl::Dispatch ddn; ddn.p = &pdn; ddn.grid[0] = (D_LAT + 3) / 4; ddn.grid[1] = T; ddn.tg[0] = 128;
        ddn.args = {mtl::Arg::B(bdn), mtl::Arg::B(bdummy), mtl::Arg::B(bdummy), mtl::Arg::B(bdummy),
                    mtl::Arg::B(bdummy), mtl::Arg::B(bids), mtl::Arg::B(bw), mtl::Arg::B(bh), mtl::Arg::B(by), mtl::Arg::V(ad)};
        cx.run({dup, ddn}, 1, false, true);

        std::vector<double> h_ref(T * K * FF, 0.0), y_ref(T * D_LAT, 0.0);
        std::vector<float> wf_up(D_LAT), wf_dn(FF);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t tk = t * K + k;
                const int e = bids.as<int>()[tk];
                for (uint32_t r = 0; r < FF; ++r) {
                    ref::dequant(mt, bup.as<uint8_t>() + e * up_stride + r * up_rb, wf_up.data(), D_LAT);
                    double s = 0.0;
                    for (uint32_t j = 0; j < D_LAT; ++j) s += (double)wf_up[j] * bx.as<float>()[t * D_LAT + j];
                    h_ref[tk * FF + r] = relu2_clamp_d(s, 16.0);
                }
                for (uint32_t r = 0; r < D_LAT; ++r) {
                    ref::dequant(mt, bdn.as<uint8_t>() + e * dn_stride + r * dn_rb, wf_dn.data(), FF);
                    double s = 0.0;
                    for (uint32_t j = 0; j < FF; ++j) s += (double)wf_dn[j] * h_ref[tk * FF + j];
                    y_ref[t * D_LAT + r] += (double)bw.as<float>()[tk] * s;
                }
            }
        }
        std::string lu = "nc_moe_up_relu2_" + sfx, ld = "nc_moe_down_sum_" + sfx;
        all_ok &= check_rel(lu.c_str(), {bh.as<float>(), bh.as<float>() + T * K * FF}, h_ref, 1e-5);
        all_ok &= check_rel(ld.c_str(), {by.as<float>(), by.as<float>() + T * D_LAT}, y_ref, 1e-5);
    }

    // 7. Dense matvec_f32 & embed_init across ALL dense GGUF types (F32, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS)
    {
        const struct { int t; const char* sfx; } mv_types[] = {
            {ref::F32, "f32"}, {ref::BF16, "bf16"}, {ref::Q8_0, "q80"},
            {ref::Q4_K, "q4k"}, {ref::Q5_K, "q5k"}, {ref::Q6_K, "q6k"}, {ref::IQ4_XS, "iq4xs"},
            {ref::IQ1_S, "iq1s"}, {ref::IQ1_M, "iq1m"},
            {ref::IQ2_XXS, "iq2xxs"}, {ref::IQ2_XS, "iq2xs"}, {ref::IQ2_S, "iq2s"},
            {ref::IQ3_XXS, "iq3xxs"}, {ref::IQ3_S, "iq3s"},
        };
        const uint32_t M = 16, K = 512, T = 2;
        auto bx = cx.alloc(T * K * 4), by = cx.alloc(T * M * 4);
        for (uint32_t i = 0; i < T * K; ++i) bx.as<float>()[i] = rng.sym();
        for (auto mt : mv_types) {
            const uint32_t rb = (uint32_t)ref::row_bytes(mt.t, K);
            auto bw = cx.alloc(M * rb);
            ref::random_blocks(mt.t, bw.as<uint8_t>(), M, K, 777 + mt.t * 31, 0.05f);
            auto pmv = cx.pipeline(lib, std::string("nc_matvec_f32_") + mt.sfx);
            mtl::Dispatch d; d.p = &pmv; d.grid[0] = (M + 3) / 4; d.grid[1] = T; d.tg[0] = 128;
            d.args = {mtl::Arg::B(bw), mtl::Arg::B(bx), mtl::Arg::B(by), mtl::Arg::V(M), mtl::Arg::V(K), mtl::Arg::V(rb)};
            cx.run({d});
            std::vector<double> yref(T * M, 0.0);
            std::vector<float> wf(K);
            for (uint32_t r = 0; r < M; ++r) {
                ref::dequant(mt.t, bw.as<uint8_t>() + r * rb, wf.data(), K);
                for (uint32_t t = 0; t < T; ++t) {
                    double s = 0.0;
                    for (uint32_t j = 0; j < K; ++j) s += (double)wf[j] * bx.as<float>()[t * K + j];
                    yref[t * M + r] = s;
                }
            }
            std::string nm = std::string("nc_matvec_f32_") + mt.sfx;
            all_ok &= check_rel(nm.c_str(), {by.as<float>(), by.as<float>() + T * M}, yref, 1e-5);
        }
        // Check nc_embed_init_q4k
        const uint32_t V = 8, D = 512;
        const uint32_t rb = (uint32_t)ref::row_bytes(ref::Q4_K, D);
        auto be = cx.alloc(V * rb), bt = cx.alloc(T * 4), bs = cx.alloc(T * 3 * D * 4);
        ref::random_blocks(ref::Q4_K, be.as<uint8_t>(), V, D, 999, 0.1f);
        bt.as<int>()[0] = 3; bt.as<int>()[1] = 6;
        auto pe = cx.pipeline(lib, "nc_embed_init_q4k");
        mtl::Dispatch de; de.p = &pe; de.grid[0] = (D + 255) / 256; de.grid[1] = T; de.tg[0] = 256;
        de.args = {mtl::Arg::B(be), mtl::Arg::B(bt), mtl::Arg::B(bs), mtl::Arg::V(D), mtl::Arg::V(T)};
        cx.run({de});
        std::vector<double> eref(T * 3 * D);
        std::vector<float> wf(D);
        for (uint32_t t = 0; t < T; ++t) {
            ref::dequant(ref::Q4_K, be.as<uint8_t>() + bt.as<int>()[t] * rb, wf.data(), D);
            for (uint32_t d = 0; d < D; ++d) {
                eref[(t * 3 + 0) * D + d] = wf[d];
                eref[(t * 3 + 1) * D + d] = wf[d];
                eref[(t * 3 + 2) * D + d] = wf[d];
            }
        }
        all_ok &= check_rel("nc_embed_init_q4k", {bs.as<float>(), bs.as<float>() + T * 3 * D}, eref, 1e-6);
    }

    // 8. Phase 2 fast kernels parity: router_pred_scores, tiled DSA indexer, fast T=1 MoE, grouped T=16 MoE,
    //    and reused gemv.metal / dense_mm.metal (dq_f16 + gemm_f16_64_64_4)
    {
        // 8a. nc_router_pred_scores
        const uint32_t E = 512;
        auto bl = cx.alloc(E * 4), bb = cx.alloc(E * 4), bm = cx.alloc(E), bo = cx.alloc(E * 4);
        std::vector<double> ref_p(E);
        for (uint32_t e = 0; e < E; ++e) {
            float l = rng.sym() * 4.0f, b = rng.sym() * 0.5f;
            uint8_t mk = (e % 17 == 0) ? 0 : 1;
            bl.as<float>()[e] = l; bb.as<float>()[e] = b; bm.as<uint8_t>()[e] = mk;
            ref_p[e] = mk ? (1.0 / (1.0 + std::exp(-(double)l)) + (double)b) : -INFINITY;
        }
        auto pp = cx.pipeline(lib, "nc_router_pred_scores");
        uint32_t um = 1;
        mtl::Dispatch dp; dp.p = &pp; dp.grid[0] = (E + 255) / 256; dp.tg[0] = 256;
        dp.args = {mtl::Arg::B(bl), mtl::Arg::B(bb), mtl::Arg::B(bm), mtl::Arg::B(bo), mtl::Arg::V(E), mtl::Arg::V(um)};
        cx.run({dp});
        bool pok = true;
        double pmax = 0.0;
        for (uint32_t e = 0; e < E; ++e) {
            if (std::isinf(ref_p[e])) { if (!(std::isinf(bo.as<float>()[e]) && bo.as<float>()[e] < 0)) pok = false; }
            else pmax = std::max(pmax, std::abs((double)bo.as<float>()[e] - ref_p[e]));
        }
        if (pmax > 1e-6) pok = false;
        std::printf("[%s] %-34s max_abs=%.3e\n", pok ? "PASS" : "FAIL", "nc_router_pred_scores", pmax);
        all_ok &= pok;

        // 8b. nc_dsa_indexer_score_tiled (odd T=11, pos0=64, n_kv=192)
        const uint32_t T = 11, pos0 = 64, n_kv = 192;
        const float w_scale = 1.0f / std::sqrt(512.0f);
        auto bq = cx.alloc(T * 4 * 128 * 4), bk = cx.alloc(n_kv * 128 * 2), bw = cx.alloc(T * 4 * 4), bs = cx.alloc(T * n_kv * 4);
        for (uint32_t i = 0; i < T * 512; ++i) bq.as<float>()[i] = rng.sym();
        for (uint32_t i = 0; i < T * 4; ++i) bw.as<float>()[i] = rng.uni();
        for (uint32_t i = 0; i < n_kv * 128; ++i) {
            _Float16 h = (_Float16)(rng.sym() * 0.5f);
            std::memcpy(bk.as<uint16_t>() + i, &h, 2);
        }
        auto pt = cx.pipeline(lib, "nc_dsa_indexer_score_tiled");
        mtl::Dispatch dt; dt.p = &pt; dt.grid[0] = (n_kv + 63) / 64; dt.grid[1] = (T + 7) / 8; dt.tg[0] = 64;
        dt.args = {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bw), mtl::Arg::B(bs),
                   mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(T), mtl::Arg::V(w_scale)};
        cx.run({dt});
        bool tok = true;
        double tmax = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t ik = 0; ik < n_kv; ++ik) {
                const float got = bs.as<float>()[t * n_kv + ik];
                if (ik > pos0 + t) {
                    if (!(std::isinf(got) && got < 0)) tok = false;
                    continue;
                }
                double sc = 0.0;
                for (uint32_t h = 0; h < 4; ++h) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < 128; ++d) {
                        _Float16 hk; std::memcpy(&hk, bk.as<uint16_t>() + ik * 128 + d, 2);
                        dot += (double)bq.as<float>()[(t * 4 + h) * 128 + d] * (double)hk;
                    }
                    sc += std::max(dot, 0.0) * (double)bw.as<float>()[t * 4 + h];
                }
                sc *= (double)w_scale;
                tmax = std::max(tmax, std::abs((double)got - sc));
            }
        }
        if (tmax > 1e-4) tok = false;
        std::printf("[%s] %-34s max_abs=%.3e\n", tok ? "PASS" : "FAIL", "nc_dsa_indexer_score_tiled", tmax);
        all_ok &= tok;
    }

    // 8c. Fast T=1 MoE (d1 + down_part + reduce) & Grouped T=16 MoE (plan + up_grouped + down_grouped + combine)
    {
        const struct { int t; const char* sfx; } moe_types[] = {
            {ref::IQ1_S, "iq1s"}, {ref::IQ2_XXS, "iq2xxs"}, {ref::IQ2_XS, "iq2xs"},
            {ref::IQ2_S, "iq2s"}, {ref::IQ3_XXS, "iq3xxs"}, {ref::MXFP4, "mxfp4"},
        };
        const uint32_t D_LAT = 256, FF = 256, NE = 16, K = 4, T_GRP = 16;
        const uint32_t max_ent = T_GRP * K;
        const uint32_t up_gx = (FF + 63) / 64, dn_gx = (D_LAT + 63) / 64;
        auto b_plan = cx.alloc((1026 + 3 * max_ent + 7 + 3 * (max_ent / 16 + 512 + 16)) * 4);
        auto b_ids = cx.alloc(max_ent * 4), b_w = cx.alloc(max_ent * 4);
        auto b_x = cx.alloc(T_GRP * D_LAT * 4);
        auto b_h = cx.alloc(max_ent * FF * 4);
        auto b_yp = cx.alloc(max_ent * D_LAT * 4);
        auto b_y = cx.alloc(T_GRP * D_LAT * 4);
        auto b_dummy = cx.alloc(64);
        for (uint32_t i = 0; i < T_GRP * D_LAT; ++i) b_x.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t t = 0; t < T_GRP; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                b_ids.as<int>()[t * K + k] = (int)((t * 3 + k * 5) % NE); // deliberate duplicates across tokens!
                b_w.as<float>()[t * K + k] = 0.2f + 0.1f * (float)k;
            }
        }
        auto p_plan = cx.pipeline(lib, "nc_moe_plan");
        auto p_red  = cx.pipeline(lib, "nc_moe_reduce");
        auto p_comb = cx.pipeline(lib, "nc_moe_combine_grouped");
        uint32_t n_exp_plan = 512;
        mtl::Dispatch dpl; dpl.p = &p_plan; dpl.grid[0] = 1; dpl.tg[0] = 512;
        dpl.args = {mtl::Arg::B(b_ids), mtl::Arg::B(b_w), mtl::Arg::B(b_plan),
                    mtl::Arg::V(T_GRP), mtl::Arg::V(K), mtl::Arg::V(n_exp_plan), mtl::Arg::V(max_ent),
                    mtl::Arg::V(up_gx), mtl::Arg::V(dn_gx)};
        cx.run({dpl});

        struct NcMoeGrpArgs {
            uint32_t n_in, n_out, row_bytes, mat_off, top_k, layer_ord, n_exp, use_smap, max_ent, pad;
            uint64_t mat_stride;
            float relu_limit;
        };
        for (auto mt : moe_types) {
            const uint32_t rb_up = (uint32_t)ref::row_bytes(mt.t, D_LAT);
            const uint32_t rb_dn = (uint32_t)ref::row_bytes(mt.t, FF);
            const uint64_t up_sz = (uint64_t)FF * rb_up;
            const uint64_t dn_sz = (uint64_t)D_LAT * rb_dn;
            auto b_up = cx.alloc(NE * up_sz), b_dn = cx.alloc(NE * dn_sz);
            ref::random_blocks(mt.t, b_up.as<uint8_t>(), NE * FF, D_LAT, 301 + mt.t * 17, 0.05f);
            ref::random_blocks(mt.t, b_dn.as<uint8_t>(), NE * D_LAT, FF, 503 + mt.t * 23, 0.05f);

            // Fast T=1 (pass_mode=2) + Split-MoE 2-pass (hit=0 + miss=1)
            {
                auto pu = cx.pipeline(lib, std::string("nc_moe_up_relu2_d1_") + mt.sfx);
                auto pd = cx.pipeline(lib, std::string("nc_moe_down_part_") + mt.sfx);
                auto b_pend = cx.alloc(K * 4);
                for (uint32_t k = 0; k < K; ++k) b_pend.as<uint32_t>()[k] = (k & 1u);
                NcMoeArgs ma_u{D_LAT, FF, rb_up, 0, K, 0, NE, 0, up_sz, 16.0f};
                NcMoeArgs ma_d{FF, D_LAT, rb_dn, 0, K, 0, NE, 0, dn_sz, 16.0f};
                uint32_t pm_all = 2u, pm_hit = 0u, pm_miss = 1u;
                mtl::Dispatch du; du.p = &pu; du.grid[0] = (FF + 31) / 32; du.grid[1] = K; du.tg[0] = 128;
                du.args = {mtl::Arg::B(b_up), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy),
                           mtl::Arg::B(b_dummy), mtl::Arg::B(b_ids), mtl::Arg::B(b_x), mtl::Arg::B(b_h), mtl::Arg::V(ma_u),
                           mtl::Arg::B(b_pend), mtl::Arg::V(pm_all)};
                mtl::Dispatch dd; dd.p = &pd; dd.grid[0] = (D_LAT + 15) / 16; dd.grid[1] = K; dd.tg[0] = 128;
                dd.args = {mtl::Arg::B(b_dn), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy),
                           mtl::Arg::B(b_dummy), mtl::Arg::B(b_ids), mtl::Arg::B(b_w), mtl::Arg::B(b_h), mtl::Arg::B(b_yp), mtl::Arg::V(ma_d),
                           mtl::Arg::B(b_pend), mtl::Arg::V(pm_all)};
                mtl::Dispatch dr; dr.p = &p_red; dr.grid[0] = (D_LAT + 255) / 256; dr.grid[1] = 1; dr.tg[0] = 256;
                dr.args = {mtl::Arg::B(b_yp), mtl::Arg::B(b_y), mtl::Arg::V(D_LAT), mtl::Arg::V(K)};
                cx.run({du, dd, dr});

                std::vector<double> yref(D_LAT, 0.0);
                std::vector<float> wf_u(D_LAT), wf_d(FF);
                for (uint32_t k = 0; k < K; ++k) {
                    const int e = b_ids.as<int>()[k];
                    std::vector<double> h(FF);
                    for (uint32_t r = 0; r < FF; ++r) {
                        ref::dequant(mt.t, b_up.as<uint8_t>() + e * up_sz + r * rb_up, wf_u.data(), D_LAT);
                        double s = 0.0;
                        for (uint32_t j = 0; j < D_LAT; ++j) s += (double)wf_u[j] * b_x.as<float>()[j];
                        h[r] = relu2_clamp_d(s, 16.0);
                    }
                    for (uint32_t r = 0; r < D_LAT; ++r) {
                        ref::dequant(mt.t, b_dn.as<uint8_t>() + e * dn_sz + r * rb_dn, wf_d.data(), FF);
                        double s = 0.0;
                        for (uint32_t j = 0; j < FF; ++j) s += (double)wf_d[j] * h[j];
                        yref[r] += (double)b_w.as<float>()[k] * s;
                    }
                }
                std::string nm = std::string("nc_moe_d1_fast_") + mt.sfx;
                all_ok &= check_rel(nm.c_str(), {b_y.as<float>(), b_y.as<float>() + D_LAT}, yref, 1e-5);

                // Verify Split-MoE two-pass (hits + misses) gives exact same answer!
                std::memset(b_h.ptr, 0, max_ent * FF * 4);
                std::memset(b_yp.ptr, 0, max_ent * D_LAT * 4);
                std::memset(b_y.ptr, 0, D_LAT * 4);
                du.args.back() = mtl::Arg::V(pm_hit);
                dd.args.back() = mtl::Arg::V(pm_hit);
                mtl::Dispatch du2 = du; du2.args.back() = mtl::Arg::V(pm_miss);
                mtl::Dispatch dd2 = dd; dd2.args.back() = mtl::Arg::V(pm_miss);
                cx.run({du, dd, du2, dd2, dr});
                std::string nms = std::string("nc_moe_d1_split_") + mt.sfx;
                all_ok &= check_rel(nms.c_str(), {b_y.as<float>(), b_y.as<float>() + D_LAT}, yref, 1e-5);
            }

            // Grouped T=16
            {
                auto pu = cx.pipeline(lib, std::string("nc_moe_up_grouped_") + mt.sfx);
                auto pd = cx.pipeline(lib, std::string("nc_moe_down_grouped_") + mt.sfx);
                NcMoeGrpArgs ga_u{D_LAT, FF, rb_up, 0, K, 0, n_exp_plan, 0, max_ent, 0, up_sz, 16.0f};
                NcMoeGrpArgs ga_d{FF, D_LAT, rb_dn, 0, K, 0, n_exp_plan, 0, max_ent, 0, dn_sz, 16.0f};
                mtl::Dispatch du; du.p = &pu; du.grid[0] = (FF + 15) / 16; du.grid[1] = n_exp_plan; du.tg[0] = 128;
                du.args = {mtl::Arg::B(b_up), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy),
                           mtl::Arg::B(b_dummy), mtl::Arg::B(b_plan), mtl::Arg::B(b_x), mtl::Arg::B(b_h), mtl::Arg::V(ga_u)};
                mtl::Dispatch dd; dd.p = &pd; dd.grid[0] = (D_LAT + 15) / 16; dd.grid[1] = n_exp_plan; dd.tg[0] = 128;
                dd.args = {mtl::Arg::B(b_dn), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy),
                           mtl::Arg::B(b_dummy), mtl::Arg::B(b_plan), mtl::Arg::B(b_h), mtl::Arg::B(b_yp), mtl::Arg::V(ga_d)};
                mtl::Dispatch dc; dc.p = &p_comb; dc.grid[0] = (D_LAT + 255) / 256; dc.grid[1] = T_GRP; dc.tg[0] = 256;
                dc.args = {mtl::Arg::B(b_plan), mtl::Arg::B(b_yp), mtl::Arg::B(b_y), mtl::Arg::V(D_LAT), mtl::Arg::V(K), mtl::Arg::V(max_ent)};
                cx.run({du, dd, dc});

                std::vector<double> yref(T_GRP * D_LAT, 0.0);
                std::vector<float> wf_u(D_LAT), wf_d(FF);
                for (uint32_t t = 0; t < T_GRP; ++t) {
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t tk = t * K + k;
                        const int e = b_ids.as<int>()[tk];
                        std::vector<double> h(FF);
                        for (uint32_t r = 0; r < FF; ++r) {
                            ref::dequant(mt.t, b_up.as<uint8_t>() + e * up_sz + r * rb_up, wf_u.data(), D_LAT);
                            double s = 0.0;
                            for (uint32_t j = 0; j < D_LAT; ++j) s += (double)wf_u[j] * b_x.as<float>()[t * D_LAT + j];
                            h[r] = relu2_clamp_d(s, 16.0);
                        }
                        for (uint32_t r = 0; r < D_LAT; ++r) {
                            ref::dequant(mt.t, b_dn.as<uint8_t>() + e * dn_sz + r * rb_dn, wf_d.data(), FF);
                            double s = 0.0;
                            for (uint32_t j = 0; j < FF; ++j) s += (double)wf_d[j] * h[j];
                            yref[t * D_LAT + r] += (double)b_w.as<float>()[tk] * s;
                        }
                    }
                }
                std::string nm = std::string("nc_moe_grouped_t16_") + mt.sfx;
                all_ok &= check_rel(nm.c_str(), {b_y.as<float>(), b_y.as<float>() + T_GRP * D_LAT}, yref, 1e-5);
            }
        }
    }

    // 8d. Reused gemv.metal (xprep + gemv_T_8_2_4_1) & dense_mm.metal (act_f16 + dq_f16_T + gemm_f16_64_64_4)
    {
        const int lib_d = cx.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "gemv.metal"}, "");
        auto p_xp = cx.pipeline(lib_d, "xprep");
        auto p_af = cx.pipeline(lib_d, "act_f16");
        auto p_mm = cx.pipeline(lib_d, "gemm_f16_64_64_4");
        struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
        struct DqArgs   { uint32_t n_in, n_out, row_bytes, perm; };
        struct GemmArgs { int M, N, K, pad; };
        const struct { int t; int plane; int unit; const char* sfx; } dtypes[] = {
            {ref::F32, 0, 16, "f32"}, {ref::BF16, 0, 16, "bf16"}, {ref::Q8_0, 0, 32, "q80"},
            {ref::Q4_K, 2, 32, "q4k"}, {ref::Q5_K, 2, 32, "q5k"}, {ref::Q6_K, 3, 32, "q6k"}, {ref::IQ4_XS, 0, 32, "iq4xs"},
        };
        const uint32_t M = 64, K = 512, T = 64;
        auto bx = cx.alloc(T * K * 4), bxp = cx.alloc((4 * K + K / 16) * 4);
        auto bxh = cx.alloc(T * K * 2), bwh = cx.alloc(M * K * 2);
        auto by1 = cx.alloc(M * 4), bymm = cx.alloc(T * M * 4);
        for (uint32_t i = 0; i < T * K; ++i) bx.as<float>()[i] = rng.sym();

        uint32_t one = 1, tk_n = T * K;
        mtl::Dispatch dxp; dxp.p = &p_xp; dxp.grid[0] = (K / 16 + 63) / 64; dxp.tg[0] = 64;
        dxp.args = {mtl::Arg::B(bx), mtl::Arg::B(bxp), mtl::Arg::V(K), mtl::Arg::V(one)};
        mtl::Dispatch daf; daf.p = &p_af; daf.grid[0] = (tk_n + 255) / 256; daf.tg[0] = 256;
        daf.args = {mtl::Arg::B(bx), mtl::Arg::B(bxh), mtl::Arg::V(tk_n)};
        cx.run({dxp, daf});

        for (auto dt : dtypes) {
            const uint32_t rb = (uint32_t)ref::row_bytes(dt.t, K);
            auto bw = cx.alloc(M * rb);
            ref::random_blocks(dt.t, bw.as<uint8_t>(), M, K, 888 + dt.t * 19, 0.05f);

            auto pgv = cx.pipeline(lib_d, "gemv_" + std::to_string(dt.t) + "_8_2_4_1", mtl::Constants().i(0, 1));
            GemvArgs ga{K, M, 1, rb, K, M};
            mtl::Dispatch dg; dg.p = &pgv; dg.grid[0] = (M + 31) / 32; dg.tg[0] = 128;
            dg.args = {mtl::Arg::B(bw), mtl::Arg::B(bxp, (size_t)dt.plane * K * 4), mtl::Arg::B(bxp, (size_t)4 * K * 4),
                       mtl::Arg::B(by1), mtl::Arg::V(ga)};
            cx.run({dg});

            auto pdq = cx.pipeline(lib_d, "dq_f16_" + std::to_string(dt.t));
            DqArgs dqa{K, M, rb, 0};
            mtl::Dispatch ddq; ddq.p = &pdq; ddq.grid[0] = (K / (uint32_t)dt.unit + 63) / 64; ddq.grid[1] = M; ddq.tg[0] = 64;
            ddq.args = {mtl::Arg::B(bw), mtl::Arg::B(bwh), mtl::Arg::V(dqa)};
            GemmArgs ma{(int)T, (int)M, (int)K, 0};
            mtl::Dispatch dmm; dmm.p = &p_mm; dmm.grid[0] = (M + 63) / 64; dmm.grid[1] = (T + 63) / 64; dmm.tg[0] = 128;
            dmm.args = {mtl::Arg::B(bxh), mtl::Arg::B(bwh), mtl::Arg::B(bymm), mtl::Arg::V(ma)};
            cx.run({ddq, dmm});

            std::vector<double> r1(M, 0.0), rmm(T * M, 0.0);
            std::vector<float> wf(K);
            for (uint32_t r = 0; r < M; ++r) {
                ref::dequant(dt.t, bw.as<uint8_t>() + r * rb, wf.data(), K);
                for (uint32_t t = 0; t < T; ++t) {
                    double s = 0.0;
                    for (uint32_t j = 0; j < K; ++j) s += (double)wf[j] * bx.as<float>()[t * K + j];
                    rmm[t * M + r] = s;
                    if (t == 0) r1[r] = s;
                }
            }
            all_ok &= check_rel((std::string("reuse_gemv_") + dt.sfx).c_str(), {by1.as<float>(), by1.as<float>() + M}, r1, 1e-5);
            all_ok &= check_rel((std::string("reuse_gemm_f16_") + dt.sfx).c_str(), {bymm.as<float>(), bymm.as<float>() + T * M}, rmm, 1e-3);
        }
    }

    // 9. Round 2 parity: 2-stage Split Top-K (109K + degenerate ties), upgraded nc_dsa_topk (8K),
    //    nc_dsa_mqa_attn_fused (sparse + dense), nc_gdp_step_v4 (T=16), and gemv16 (XH16 + CTAB)
    {
        auto p_tz = cx.pipeline(lib, "nc_dsa_topk_zero");
        auto p_th = cx.pipeline(lib, "nc_dsa_topk_hist12");
        auto p_tf = cx.pipeline(lib, "nc_dsa_topk_find12");
        auto p_tc = cx.pipeline(lib, "nc_dsa_topk_collect12");
        auto p_te = cx.pipeline(lib, "nc_dsa_topk_finish12");
        auto p_tk = cx.pipeline(lib, "nc_dsa_topk");

        auto test_split_topk = [&](const char* label, uint32_t n_kv, bool all_ties) {
            const uint32_t top_k = 2048, pos0 = n_kv - 1, max_cand = 32768;
            auto bsc = cx.alloc(n_kv * 4), bidx = cx.alloc(top_k * 4);
            auto bgh = cx.alloc(4096 * 4), bgm = cx.alloc(6 * 4);
            auto bck = cx.alloc(max_cand * 4), bci = cx.alloc(max_cand * 4);
            std::vector<std::pair<float, int>> ref_v(n_kv);
            for (uint32_t i = 0; i < n_kv; ++i) {
                float v = all_ties ? 1.5f : (rng.sym() * 100.0f);
                bsc.as<float>()[i] = v;
                ref_v[i] = {v, (int)i};
            }
            std::sort(ref_v.begin(), ref_v.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            mtl::Dispatch d0; d0.p = &p_tz; d0.grid[0] = 16; d0.grid[1] = 1; d0.tg[0] = 256;
            d0.args = {mtl::Arg::B(bgh), mtl::Arg::B(bgm)};
            mtl::Dispatch d1; d1.p = &p_th; d1.grid[0] = 32; d1.grid[1] = 1; d1.tg[0] = 256;
            d1.args = {mtl::Arg::B(bsc), mtl::Arg::B(bidx), mtl::Arg::B(bgh),
                       mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(top_k)};
            mtl::Dispatch d2; d2.p = &p_tf; d2.grid[0] = 1; d2.tg[0] = 256;
            d2.args = {mtl::Arg::B(bgh), mtl::Arg::B(bgm), mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(top_k)};
            mtl::Dispatch d3; d3.p = &p_tc; d3.grid[0] = 32; d3.grid[1] = 1; d3.tg[0] = 256;
            d3.args = {mtl::Arg::B(bsc), mtl::Arg::B(bidx), mtl::Arg::B(bgm), mtl::Arg::B(bck), mtl::Arg::B(bci),
                       mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(max_cand)};
            mtl::Dispatch d4; d4.p = &p_te; d4.grid[0] = 1; d4.tg[0] = 256;
            d4.args = {mtl::Arg::B(bsc), mtl::Arg::B(bidx), mtl::Arg::B(bgm), mtl::Arg::B(bck), mtl::Arg::B(bci),
                       mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(top_k), mtl::Arg::V(max_cand)};
            cx.run({d0, d1, d2, d3, d4});
            std::vector<int> got(bidx.as<int>(), bidx.as<int>() + top_k);
            std::vector<int> want(top_k);
            for (uint32_t k = 0; k < top_k; ++k) want[k] = ref_v[k].second;
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            uint32_t match = 0;
            for (uint32_t k = 0; k < top_k; ++k) match += (got[k] == want[k]);
            const bool ok = (match == top_k);
            std::printf("[%s] %-34s %u/%u exact indices\n", ok ? "PASS" : "FAIL", label, match, top_k);
            all_ok &= ok;
        };
        test_split_topk("nc_dsa_topk_split_109k", 109000u, false);
        test_split_topk("nc_dsa_topk_split_all_ties", 40000u, true);

        // Upgraded parallel prefill nc_dsa_topk (T=4, n_kv=8192)
        {
            const uint32_t T = 4, n_kv = 8192, pos0 = 8188, top_k = 2048;
            auto bsc = cx.alloc(T * n_kv * 4), bidx = cx.alloc(T * top_k * 4);
            for (uint32_t i = 0; i < T * n_kv; ++i) bsc.as<float>()[i] = rng.sym() * 50.0f;
            mtl::Dispatch dt; dt.p = &p_tk; dt.grid[0] = T; dt.tg[0] = 256;
            dt.args = {mtl::Arg::B(bsc), mtl::Arg::B(bidx), mtl::Arg::V(n_kv), mtl::Arg::V(pos0), mtl::Arg::V(top_k)};
            cx.run({dt});
            uint32_t tot_ok = 0;
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t lim = std::min(n_kv, pos0 + t + 1);
                std::vector<std::pair<float, int>> rv(lim);
                for (uint32_t i = 0; i < lim; ++i) rv[i] = {bsc.as<float>()[t * n_kv + i], (int)i};
                std::sort(rv.begin(), rv.end(), [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                std::vector<int> got(bidx.as<int>() + t * top_k, bidx.as<int>() + (t + 1) * top_k);
                std::vector<int> want(top_k);
                for (uint32_t k = 0; k < top_k; ++k) want[k] = rv[k].second;
                std::sort(got.begin(), got.end()); std::sort(want.begin(), want.end());
                if (got == want) ++tot_ok;
            }
            const bool ok = (tot_ok == T);
            std::printf("[%s] %-34s %u/%u rows exact\n", ok ? "PASS" : "FAIL", "nc_dsa_topk_parallel_8k", tot_ok, T);
            all_ok &= ok;
        }

        // nc_dsa_mqa_attn_fused (both dense use_topk=0 and sparse use_topk=1, n_splits=16)
        {
            const uint32_t T = 2, n_kv = 256, pos0 = 254, top_k = 128, n_splits = 16;
            auto bq = cx.alloc(T * 16 * 256 * 4);
            auto bkc = cx.alloc(n_kv * 256 * 2), bvc = cx.alloc(n_kv * 256 * 2);
            auto bidx = cx.alloc(T * top_k * 4);
            auto bpo = cx.alloc(T * 16 * n_splits * 256 * 4);
            auto bpm = cx.alloc(T * 16 * n_splits * 4), bpl = cx.alloc(T * 16 * n_splits * 4);
            auto bout = cx.alloc(T * 16 * 256 * 4);
            for (uint32_t i = 0; i < T * 16 * 256; ++i) bq.as<float>()[i] = rng.sym() * 0.5f;
            for (uint32_t i = 0; i < n_kv * 256; ++i) {
                bkc.as<uint16_t>()[i] = ref::f32_to_f16(rng.sym() * 0.5f);
                bvc.as<uint16_t>()[i] = ref::f32_to_f16(rng.sym() * 0.5f);
            }
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t k = 0; k < top_k; ++k) bidx.as<int>()[t * top_k + k] = (int)((k * 2 + t) % (pos0 + t + 1));

            auto p_af = cx.pipeline(lib, "nc_dsa_mqa_attn_fused");
            auto p_mg = cx.pipeline(lib, "nc_dsa_mqa_merge");
            const float scale = 1.0f / 16.0f;
            for (uint32_t ut = 0; ut <= 1; ++ut) {
                DsaAttnArgs da{n_kv, pos0, top_k, ut, n_splits, scale};
                mtl::Dispatch d1; d1.p = &p_af; d1.grid[0] = n_splits; d1.grid[1] = T; d1.tg[0] = 256;
                d1.args = {mtl::Arg::B(bq), mtl::Arg::B(bkc), mtl::Arg::B(bvc), mtl::Arg::B(bidx),
                           mtl::Arg::B(bpo), mtl::Arg::B(bpm), mtl::Arg::B(bpl), mtl::Arg::V(da)};
                mtl::Dispatch d2; d2.p = &p_mg; d2.grid[0] = T * 16; d2.tg[0] = 32;
                d2.args = {mtl::Arg::B(bpo), mtl::Arg::B(bpm), mtl::Arg::B(bpl), mtl::Arg::B(bout), mtl::Arg::V(n_splits)};
                cx.run({d1, d2});
                std::vector<double> oref(T * 16 * 256, 0.0);
                for (uint32_t t = 0; t < T; ++t) {
                    const uint32_t len = ut ? std::min(top_k, pos0 + t + 1) : (pos0 + t + 1);
                    for (uint32_t h = 0; h < 16; ++h) {
                        std::vector<double> sc(len);
                        double mx = -1e30;
                        for (uint32_t i = 0; i < len; ++i) {
                            int c = ut ? bidx.as<int>()[t * top_k + i] : (int)i;
                            double s = 0.0;
                            for (uint32_t d = 0; d < 256; ++d)
                                s += (double)bq.as<float>()[(t * 16 + h) * 256 + d] * ref::f16_to_f32(bkc.as<uint16_t>()[c * 256 + d]);
                            sc[i] = s * scale; mx = std::max(mx, sc[i]);
                        }
                        double den = 0.0;
                        for (uint32_t i = 0; i < len; ++i) { sc[i] = std::exp(sc[i] - mx); den += sc[i]; }
                        for (uint32_t d = 0; d < 256; ++d) {
                            double acc = 0.0;
                            for (uint32_t i = 0; i < len; ++i) {
                                int c = ut ? bidx.as<int>()[t * top_k + i] : (int)i;
                                acc += sc[i] * ref::f16_to_f32(bvc.as<uint16_t>()[c * 256 + d]);
                            }
                            oref[(t * 16 + h) * 256 + d] = acc / den;
                        }
                    }
                }
                all_ok &= check_rel(ut ? "nc_dsa_mqa_fused_sparse" : "nc_dsa_mqa_fused_dense",
                                    {bout.as<float>(), bout.as<float>() + T * 16 * 256}, oref, 1e-5);
            }
        }

        // nc_gdp_step_v4 vs nc_gdp_step (T=16, exact match!)
        {
            const uint32_t H = 24, D = 128, V = 64, R = 3, C = H * (D + R * (D + V)), T = 16;
            auto bm = cx.alloc(T * C * 4), ba = cx.alloc(T * H * 4), bb = cx.alloc(T * R * H * 4);
            auto bsa = cx.alloc(H * 4), bsdt = cx.alloc(H * 4);
            auto bst1 = cx.alloc(H * V * D * 4), bst2 = cx.alloc(H * V * D * 4);
            auto bo1 = cx.alloc(T * H * V * 4), bo2 = cx.alloc(T * H * V * 4);
            for (uint32_t i = 0; i < T * C; ++i) bm.as<float>()[i] = rng.sym() * 0.5f;
            for (uint32_t i = 0; i < T * H; ++i) ba.as<float>()[i] = rng.sym();
            for (uint32_t i = 0; i < T * R * H; ++i) bb.as<float>()[i] = rng.sym();
            for (uint32_t i = 0; i < H; ++i) { bsa.as<float>()[i] = -0.5f - rng.uni(); bsdt.as<float>()[i] = rng.sym() * 0.2f; }
            for (uint32_t i = 0; i < H * V * D; ++i) { float v = rng.sym() * 0.1f; bst1.as<float>()[i] = v; bst2.as<float>()[i] = v; }
            GdpStepArgs ga{H, D, V, R, C, T, 1u, 0.0f, 1e-6f, 1.0f / std::sqrt((float)D)};
            auto ps1 = cx.pipeline(lib, "nc_gdp_step");
            auto ps4 = cx.pipeline(lib, "nc_gdp_step_v4");
            mtl::Dispatch d1; d1.p = &ps1; d1.grid[0] = H; d1.tg[0] = 128;
            d1.args = {mtl::Arg::B(bm), mtl::Arg::B(ba), mtl::Arg::B(bb), mtl::Arg::B(bsa), mtl::Arg::B(bsdt),
                       mtl::Arg::B(bst1), mtl::Arg::B(bo1), mtl::Arg::V(ga)};
            mtl::Dispatch d4; d4.p = &ps4; d4.grid[0] = H; d4.grid[1] = 4; d4.tg[0] = 128;
            d4.args = {mtl::Arg::B(bm), mtl::Arg::B(ba), mtl::Arg::B(bb), mtl::Arg::B(bsa), mtl::Arg::B(bsdt),
                       mtl::Arg::B(bst2), mtl::Arg::B(bo2), mtl::Arg::V(ga)};
            cx.run({d1, d4});
            std::vector<double> oref(bo1.as<float>(), bo1.as<float>() + T * H * V);
            std::vector<double> sref(bst1.as<float>(), bst1.as<float>() + H * V * D);
            all_ok &= check_rel("nc_gdp_step_v4_out", {bo2.as<float>(), bo2.as<float>() + T * H * V}, oref, 1e-6);
            all_ok &= check_rel("nc_gdp_step_v4_state", {bst2.as<float>(), bst2.as<float>() + H * V * D}, sref, 1e-6);
        }

        // gemv16 (STRATA_METAL_F16=1, XH16=true, QUANT_CTAB=true)
        {
            const int lib16 = cx.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "gemv.metal"}, "#define STRATA_METAL_F16 1\n");
            auto pxp = cx.pipeline(lib16, "xprep", mtl::Constants().b(25, true));
            struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
            const struct { int t; int k16; const char* sfx; } g16[] = {
                {ref::BF16, 0, "bf16"}, {ref::Q8_0, 0, "q80"}, {ref::IQ4_XS, 0, "iq4xs"},
                {ref::IQ3_XXS, 0, "iq3xxs"}, {ref::IQ3_S, 0, "iq3s"},
                {ref::IQ1_M, 0, "iq1m"},
                {ref::Q4_K, 2, "q4k"}, {ref::Q5_K, 2, "q5k"}, {ref::Q6_K, 2, "q6k"},
            };
            const uint32_t M = 64, K = 512;
            auto bx = cx.alloc(K * 4), bxp = cx.alloc((4 * K + K / 16 + (3 * K + 1) / 2) * 4), by = cx.alloc(M * 4);
            for (uint32_t i = 0; i < K; ++i) bx.as<float>()[i] = rng.sym();
            uint32_t one = 1u;
            mtl::Dispatch dxp; dxp.p = &pxp; dxp.grid[0] = (K / 16 + 63) / 64; dxp.tg[0] = 64;
            dxp.args = {mtl::Arg::B(bx), mtl::Arg::B(bxp), mtl::Arg::V(K), mtl::Arg::V(one)};
            cx.run({dxp});
            for (auto dt : g16) {
                const uint32_t rb = (uint32_t)ref::row_bytes(dt.t, K);
                auto bw = cx.alloc(M * rb);
                ref::random_blocks(dt.t, bw.as<uint8_t>(), M, K, 1234 + dt.t * 11, 0.05f);
                auto pg = cx.pipeline(lib16, "gemv16_" + std::to_string(dt.t) + "_8_2_4_1", mtl::Constants().i(0, 1).b(23, true));
                const uint64_t xh_off = (uint64_t)(4 * K + K / 16) * 4 + (uint64_t)dt.k16 * K * 2;
                GemvArgs ga{K, M, 1u, rb, K, M};
                mtl::Dispatch dg; dg.p = &pg; dg.grid[0] = (M + 31) / 32; dg.tg[0] = 128;
                dg.args = {mtl::Arg::B(bw), mtl::Arg::B(bxp, xh_off), mtl::Arg::B(bxp, (uint64_t)4 * K * 4),
                           mtl::Arg::B(by), mtl::Arg::V(ga)};
                cx.run({dg});
                std::vector<double> r1(M, 0.0);
                std::vector<float> wf(K);
                for (uint32_t r = 0; r < M; ++r) {
                    ref::dequant(dt.t, bw.as<uint8_t>() + r * rb, wf.data(), K);
                    double s = 0.0;
                    for (uint32_t j = 0; j < K; ++j) s += (double)wf[j] * bx.as<float>()[j];
                    r1[r] = s;
                }
                all_ok &= check_rel((std::string("reuse_gemv16_") + dt.sfx).c_str(), {by.as<float>(), by.as<float>() + M}, r1, 2e-3);
            }
            // Stress test: Q8_0 large-activation FP16 overflow check (|x| ~ 200, int8 weights up to +-127)
            {
                const uint32_t rb = (uint32_t)ref::row_bytes(ref::Q8_0, K);
                auto bx_big = cx.alloc(K * 4), bxp_big = cx.alloc((4 * K + K / 16 + (3 * K + 1) / 2) * 4);
                auto bw_big = cx.alloc(M * rb), by_big = cx.alloc(M * 4);
                for (uint32_t i = 0; i < K; ++i) bx_big.as<float>()[i] = 200.0f;
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t b = 0; b < K / 32; ++b) {
                        uint8_t* blk = bw_big.as<uint8_t>() + r * rb + b * 34;
                        const uint16_t d_h = 0x2E66u; // ~0.05 in fp16
                        std::memcpy(blk, &d_h, 2);
                        for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(int8_t)((j & 1) ? 127 : 120);
                    }
                }
                mtl::Dispatch dxp2; dxp2.p = &pxp; dxp2.grid[0] = (K / 16 + 63) / 64; dxp2.tg[0] = 64;
                dxp2.args = {mtl::Arg::B(bx_big), mtl::Arg::B(bxp_big), mtl::Arg::V(K), mtl::Arg::V(one)};
                cx.run({dxp2});
                auto pg = cx.pipeline(lib16, "gemv16_" + std::to_string(ref::Q8_0) + "_8_2_4_1", mtl::Constants().i(0, 1).b(23, true));
                const uint64_t xh_off = (uint64_t)(4 * K + K / 16) * 4;
                GemvArgs ga{K, M, 1u, rb, K, M};
                mtl::Dispatch dg2; dg2.p = &pg; dg2.grid[0] = (M + 31) / 32; dg2.tg[0] = 128;
                dg2.args = {mtl::Arg::B(bw_big), mtl::Arg::B(bxp_big, xh_off), mtl::Arg::B(bxp_big, (uint64_t)4 * K * 4),
                            mtl::Arg::B(by_big), mtl::Arg::V(ga)};
                cx.run({dg2});
                std::vector<double> rref(M, 0.0);
                std::vector<float> wf(K);
                for (uint32_t r = 0; r < M; ++r) {
                    ref::dequant(ref::Q8_0, bw_big.as<uint8_t>() + r * rb, wf.data(), K);
                    double s = 0.0;
                    for (uint32_t j = 0; j < K; ++j) s += (double)wf[j] * bx_big.as<float>()[j];
                    rref[r] = s;
                }
                all_ok &= check_rel("reuse_gemv16_q80_large_act", {by_big.as<float>(), by_big.as<float>() + M}, rref, 2e-3);
            }
        }
    }

    // 10. Round 3 parity: Matrix-Unit grouped MoE (up_mm + down_mm + indirect dispatch),
    //     multi-token gemv16 (NTOK=4, 7 with NR=1), GDP verify/prefix-fold, and SuffixDrafter.
    {
        struct NcMoeGrpArgs {
            uint32_t n_in, n_out, row_bytes, mat_off, top_k, layer_ord, n_exp, use_smap, max_ent, pad;
            uint64_t mat_stride;
            float relu_limit;
        };
        const struct { int t; const char* sfx; } moe_types[] = {
            {ref::IQ1_S, "iq1s"}, {ref::IQ2_XXS, "iq2xxs"}, {ref::IQ2_XS, "iq2xs"},
            {ref::IQ2_S, "iq2s"}, {ref::IQ3_XXS, "iq3xxs"}, {ref::MXFP4, "mxfp4"},
        };
        const uint32_t D_LAT = 256, FF = 256, NE = 8, K = 4, T_MM = 32;
        const uint32_t max_ent = T_MM * K;
        const uint32_t up_gx = (FF + 63) / 64, dn_gx = (D_LAT + 63) / 64;
        const size_t tile_base = 1026 + 3 * max_ent;
        auto b_plan = cx.alloc((tile_base + 7 + 3 * (max_ent / 16 + 512 + 16)) * 4);
        auto b_ids = cx.alloc(max_ent * 4), b_w = cx.alloc(max_ent * 4);
        auto b_x = cx.alloc(T_MM * D_LAT * 4);
        auto b_h = cx.alloc(max_ent * FF * 4);
        auto b_yp = cx.alloc(max_ent * D_LAT * 4);
        auto b_y = cx.alloc(T_MM * D_LAT * 4);
        auto b_dummy = cx.alloc(64);
        for (uint32_t i = 0; i < T_MM * D_LAT; ++i) b_x.as<float>()[i] = rng.sym() * 0.5f;
        for (uint32_t t = 0; t < T_MM; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                // Force > 16 entries on expert 0/1 and < 16 on others to test multi-tile + tail!
                b_ids.as<int>()[t * K + k] = (k == 0) ? 0 : (int)((t * 3 + k * 5) % NE);
                b_w.as<float>()[t * K + k] = 0.2f + 0.1f * (float)k;
            }
        }
        auto p_plan = cx.pipeline(lib, "nc_moe_plan");
        auto p_comb = cx.pipeline(lib, "nc_moe_combine_grouped");
        uint32_t n_exp_plan = 512;
        mtl::Dispatch dpl; dpl.p = &p_plan; dpl.grid[0] = 1; dpl.tg[0] = 512;
        dpl.args = {mtl::Arg::B(b_ids), mtl::Arg::B(b_w), mtl::Arg::B(b_plan),
                    mtl::Arg::V(T_MM), mtl::Arg::V(K), mtl::Arg::V(n_exp_plan), mtl::Arg::V(max_ent),
                    mtl::Arg::V(up_gx), mtl::Arg::V(dn_gx)};
        cx.run({dpl});

        for (auto mt : moe_types) {
            const uint32_t rb_up = (uint32_t)ref::row_bytes(mt.t, D_LAT);
            const uint32_t rb_dn = (uint32_t)ref::row_bytes(mt.t, FF);
            const uint64_t up_sz = (uint64_t)FF * rb_up;
            const uint64_t dn_sz = (uint64_t)D_LAT * rb_dn;
            auto b_up = cx.alloc(NE * up_sz), b_dn = cx.alloc(NE * dn_sz);
            ref::random_blocks(mt.t, b_up.as<uint8_t>(), NE * FF, D_LAT, 701 + mt.t * 17, 0.05f);
            ref::random_blocks(mt.t, b_dn.as<uint8_t>(), NE * D_LAT, FF, 907 + mt.t * 23, 0.05f);

            auto pu = cx.pipeline(lib, std::string("nc_moe_up_mm_") + mt.sfx);
            auto pd = cx.pipeline(lib, std::string("nc_moe_down_mm_") + mt.sfx);
            NcMoeGrpArgs gau{D_LAT, FF, rb_up, 0, K, 0, NE, 0, max_ent, 0, up_sz, 16.0f};
            NcMoeGrpArgs gad{FF, D_LAT, rb_dn, 0, K, 0, NE, 0, max_ent, 0, dn_sz, 16.0f};
            mtl::Dispatch du; du.p = &pu; du.indirect = &b_plan; du.ind_off = tile_base * 4; du.tg[0] = 128;
            du.args = {mtl::Arg::B(b_up), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy),
                       mtl::Arg::B(b_dummy), mtl::Arg::B(b_plan), mtl::Arg::B(b_x), mtl::Arg::B(b_h), mtl::Arg::V(gau)};
            mtl::Dispatch dd; dd.p = &pd; dd.indirect = &b_plan; dd.ind_off = (tile_base + 3) * 4; dd.tg[0] = 128;
            dd.args = {mtl::Arg::B(b_dn), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy), mtl::Arg::B(b_dummy),
                       mtl::Arg::B(b_dummy), mtl::Arg::B(b_plan), mtl::Arg::B(b_h), mtl::Arg::B(b_yp), mtl::Arg::V(gad)};
            mtl::Dispatch dc; dc.p = &p_comb; dc.grid[0] = (D_LAT + 255) / 256; dc.grid[1] = T_MM; dc.tg[0] = 256;
            dc.args = {mtl::Arg::B(b_plan), mtl::Arg::B(b_yp), mtl::Arg::B(b_y),
                       mtl::Arg::V(D_LAT), mtl::Arg::V(K), mtl::Arg::V(max_ent)};
            cx.run({du, dd, dc});

            std::vector<double> yref(T_MM * D_LAT, 0.0);
            std::vector<float> wf_u(D_LAT), wf_d(FF);
            for (uint32_t t = 0; t < T_MM; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    const int e = b_ids.as<int>()[t * K + k];
                    std::vector<double> h(FF);
                    for (uint32_t r = 0; r < FF; ++r) {
                        ref::dequant(mt.t, b_up.as<uint8_t>() + e * up_sz + r * rb_up, wf_u.data(), D_LAT);
                        double s = 0.0;
                        for (uint32_t j = 0; j < D_LAT; ++j) s += (double)wf_u[j] * b_x.as<float>()[t * D_LAT + j];
                        h[r] = relu2_clamp_d(s, 16.0);
                    }
                    for (uint32_t r = 0; r < D_LAT; ++r) {
                        ref::dequant(mt.t, b_dn.as<uint8_t>() + e * dn_sz + r * rb_dn, wf_d.data(), FF);
                        double s = 0.0;
                        for (uint32_t j = 0; j < FF; ++j) s += (double)wf_d[j] * h[j];
                        yref[t * D_LAT + r] += (double)b_w.as<float>()[t * K + k] * s;
                    }
                }
            }
            all_ok &= check_rel((std::string("nc_moe_mm_") + mt.sfx).c_str(),
                                {b_y.as<float>(), b_y.as<float>() + T_MM * D_LAT}, yref, 2e-3);
        }

        // Multi-token gemv16 (NTOK=4 and NTOK=7, NR=1)
        {
            const int lib16 = cx.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "gemv.metal"}, "#define STRATA_METAL_F16 1\n");
            auto pxp = cx.pipeline(lib16, "xprep", mtl::Constants().b(25, true));
            struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
            const struct { int t; int k16; const char* sfx; } g16[] = {
                {ref::BF16, 0, "bf16"}, {ref::Q8_0, 0, "q80"}, {ref::IQ4_XS, 0, "iq4xs"},
                {ref::IQ3_XXS, 0, "iq3xxs"}, {ref::IQ3_S, 0, "iq3s"},
                {ref::IQ1_M, 0, "iq1m"},
                {ref::Q4_K, 2, "q4k"}, {ref::Q5_K, 2, "q5k"}, {ref::Q6_K, 2, "q6k"},
            };
            const uint32_t M = 64, K = 512;
            const uint32_t ntoks[] = {4u, 7u};
            for (uint32_t NT : ntoks) {
                const uint64_t plane = (uint64_t)NT * K;
                auto bx = cx.alloc(plane * 4), bxp = cx.alloc((4 * plane + plane / 16 + (3 * plane + 1) / 2) * 4), by = cx.alloc(NT * M * 4);
                for (uint64_t i = 0; i < plane; ++i) bx.as<float>()[i] = rng.sym();
                mtl::Dispatch dxp; dxp.p = &pxp; dxp.grid[0] = (uint32_t)((NT * (K / 16) + 63) / 64); dxp.tg[0] = 64;
                dxp.args = {mtl::Arg::B(bx), mtl::Arg::B(bxp), mtl::Arg::V(K), mtl::Arg::V(NT)};
                cx.run({dxp});
                for (auto dt : g16) {
                    const uint32_t rb = (uint32_t)ref::row_bytes(dt.t, K);
                    auto bw = cx.alloc(M * rb);
                    ref::random_blocks(dt.t, bw.as<uint8_t>(), M, K, 2345 + dt.t * 13 + NT, 0.05f);
                    auto pg = cx.pipeline(lib16, "gemv16_" + std::to_string(dt.t) + "_8_1_4_1", mtl::Constants().i(0, (int)NT));
                    const uint64_t xh_off = (4 * plane + plane / 16) * 4 + (uint64_t)dt.k16 * plane * 2;
                    GemvArgs ga{K, M, NT, rb, K, M};
                    mtl::Dispatch dg; dg.p = &pg; dg.grid[0] = (M + 15) / 16; dg.tg[0] = 128;
                    dg.args = {mtl::Arg::B(bw), mtl::Arg::B(bxp, xh_off), mtl::Arg::B(bxp, 4 * plane * 4),
                               mtl::Arg::B(by), mtl::Arg::V(ga)};
                    cx.run({dg});
                    std::vector<double> rref(NT * M, 0.0);
                    std::vector<float> wf(K);
                    for (uint32_t r = 0; r < M; ++r) {
                        ref::dequant(dt.t, bw.as<uint8_t>() + r * rb, wf.data(), K);
                        for (uint32_t t = 0; t < NT; ++t) {
                            double s = 0.0;
                            for (uint32_t j = 0; j < K; ++j) s += (double)wf[j] * bx.as<float>()[t * K + j];
                            rref[t * M + r] = s;
                        }
                    }
                    std::string label = "gemv16_t" + std::to_string(NT) + "_" + dt.sfx;
                    all_ok &= check_rel(label.c_str(), {by.as<float>(), by.as<float>() + NT * M}, rref, 2e-3);
                }
            }
        }

        // GDP verify (commit=0) + prefix fold (m=3 of T=6) vs sequential T=1
        {
            const uint32_t H = 24, D = 128, V = 64, R = 3;
            const uint32_t dq = H * D, dk = R * dq, dv = R * H * V, C = dq + dk + dv;
            const uint32_t T_V = 6, M_ACC = 3;
            auto bq = cx.alloc(T_V * dq * 4), bk = cx.alloc(T_V * dk * 4), bv = cx.alloc(T_V * dv * 4);
            auto bcw = cx.alloc(C * 4 * 4), bm = cx.alloc(T_V * C * 4);
            auto ba = cx.alloc(T_V * H * 4), bb = cx.alloc(T_V * R * H * 4);
            auto bsa = cx.alloc(H * 4), bsdt = cx.alloc(H * 4);
            auto bc_seq = cx.alloc(3 * C * 4), bs_seq = cx.alloc(H * V * D * 4);
            auto bc_vrf = cx.alloc(3 * C * 4), bs_vrf = cx.alloc(H * V * D * 4);
            auto bo = cx.alloc(T_V * H * V * 4);
            for (uint32_t i = 0; i < T_V * dq; ++i) bq.as<float>()[i] = rng.sym() * 0.4f;
            for (uint32_t i = 0; i < T_V * dk; ++i) bk.as<float>()[i] = rng.sym() * 0.4f;
            for (uint32_t i = 0; i < T_V * dv; ++i) bv.as<float>()[i] = rng.sym() * 0.4f;
            for (uint32_t i = 0; i < C * 4; ++i) bcw.as<float>()[i] = rng.sym() * 0.3f;
            for (uint32_t i = 0; i < T_V * H; ++i) ba.as<float>()[i] = rng.sym();
            for (uint32_t i = 0; i < T_V * R * H; ++i) bb.as<float>()[i] = rng.sym();
            for (uint32_t i = 0; i < H; ++i) { bsa.as<float>()[i] = -0.5f - rng.uni(); bsdt.as<float>()[i] = rng.sym() * 0.2f; }
            for (uint32_t i = 0; i < 3 * C; ++i) { float v = rng.sym() * 0.2f; bc_seq.as<float>()[i] = v; bc_vrf.as<float>()[i] = v; }
            for (uint32_t i = 0; i < H * V * D; ++i) { float v = rng.sym() * 0.1f; bs_seq.as<float>()[i] = v; bs_vrf.as<float>()[i] = v; }

            auto p_conv = cx.pipeline(lib, "nc_gdp_conv_silu");
            auto p_step = cx.pipeline(lib, "nc_gdp_step");

            // 1) Sequential T=1 reference for first M_ACC tokens
            for (uint32_t t = 0; t < M_ACC; ++t) {
                uint32_t one = 1u;
                mtl::Dispatch dc; dc.p = &p_conv; dc.grid[0] = (C + 255) / 256; dc.tg[0] = 256;
                dc.args = {mtl::Arg::B(bq, t * dq * 4), mtl::Arg::B(bk, t * dk * 4), mtl::Arg::B(bv, t * dv * 4),
                           mtl::Arg::B(bcw), mtl::Arg::B(bc_seq), mtl::Arg::B(bm),
                           mtl::Arg::V(C), mtl::Arg::V(one), mtl::Arg::V(dq), mtl::Arg::V(dk), mtl::Arg::V(dv), mtl::Arg::V(one)};
                GdpStepArgs ga{H, D, V, R, C, one, 1u, 0.0f, 1e-6f, 1.0f / std::sqrt((float)D)};
                mtl::Dispatch ds; ds.p = &p_step; ds.grid[0] = H; ds.tg[0] = 128;
                ds.args = {mtl::Arg::B(bm), mtl::Arg::B(ba, t * H * 4), mtl::Arg::B(bb, t * R * H * 4),
                           mtl::Arg::B(bsa), mtl::Arg::B(bsdt), mtl::Arg::B(bs_seq), mtl::Arg::B(bo), mtl::Arg::V(ga)};
                cx.run({dc, ds});
            }
            // 2) Verify T=6 (commit=0) then fold prefix M_ACC=3 (commit=1)
            {
                uint32_t zero = 0u, tv = T_V;
                mtl::Dispatch dc; dc.p = &p_conv; dc.grid[0] = (C + 255) / 256; dc.tg[0] = 256;
                dc.args = {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bv),
                           mtl::Arg::B(bcw), mtl::Arg::B(bc_vrf), mtl::Arg::B(bm),
                           mtl::Arg::V(C), mtl::Arg::V(tv), mtl::Arg::V(dq), mtl::Arg::V(dk), mtl::Arg::V(dv), mtl::Arg::V(zero)};
                GdpStepArgs ga{H, D, V, R, C, tv, 0u, 0.0f, 1e-6f, 1.0f / std::sqrt((float)D)};
                mtl::Dispatch ds; ds.p = &p_step; ds.grid[0] = H; ds.tg[0] = 128;
                ds.args = {mtl::Arg::B(bm), mtl::Arg::B(ba), mtl::Arg::B(bb),
                           mtl::Arg::B(bsa), mtl::Arg::B(bsdt), mtl::Arg::B(bs_vrf), mtl::Arg::B(bo), mtl::Arg::V(ga)};
                cx.run({dc, ds});
            }
            {
                uint32_t one = 1u, ma = M_ACC;
                mtl::Dispatch dc; dc.p = &p_conv; dc.grid[0] = (C + 255) / 256; dc.tg[0] = 256;
                dc.args = {mtl::Arg::B(bq), mtl::Arg::B(bk), mtl::Arg::B(bv),
                           mtl::Arg::B(bcw), mtl::Arg::B(bc_vrf), mtl::Arg::B(bm),
                           mtl::Arg::V(C), mtl::Arg::V(ma), mtl::Arg::V(dq), mtl::Arg::V(dk), mtl::Arg::V(dv), mtl::Arg::V(one)};
                GdpStepArgs ga{H, D, V, R, C, ma, 1u, 0.0f, 1e-6f, 1.0f / std::sqrt((float)D)};
                mtl::Dispatch ds; ds.p = &p_step; ds.grid[0] = H; ds.tg[0] = 128;
                ds.args = {mtl::Arg::B(bm), mtl::Arg::B(ba), mtl::Arg::B(bb),
                           mtl::Arg::B(bsa), mtl::Arg::B(bsdt), mtl::Arg::B(bs_vrf), mtl::Arg::B(bo), mtl::Arg::V(ga)};
                cx.run({dc, ds});
            }
            std::vector<double> cref(bc_seq.as<float>(), bc_seq.as<float>() + 3 * C);
            std::vector<double> sref(bs_seq.as<float>(), bs_seq.as<float>() + H * V * D);
            all_ok &= check_rel("nc_gdp_fold_conv_state", {bc_vrf.as<float>(), bc_vrf.as<float>() + 3 * C}, cref, 1e-6);
            all_ok &= check_rel("nc_gdp_fold_ssm_state", {bs_vrf.as<float>(), bs_vrf.as<float>() + H * V * D}, sref, 1e-6);
        }

        // SuffixDrafter unit test
        {
            nc::SuffixDrafter dr;
            std::vector<int32_t> hist = {10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30};
            std::vector<int32_t> out;
            const size_t n1 = dr.propose(hist, 4, 2, out);
            const bool ok1 = (n1 == 4 && out[0] == 40 && out[1] == 50 && out[2] == 60 && out[3] == 70);
            std::printf("[%s] %-34s n=%zu\n", ok1 ? "PASS" : "FAIL", "nc_suffix_drafter_exact", n1);
            all_ok &= ok1;
            dr.reset();
            const size_t n2 = dr.propose({1, 2, 3, 4}, 4, 2, out);
            const bool ok2 = (n2 == 0);
            std::printf("[%s] %-34s n=%zu\n", ok2 ? "PASS" : "FAIL", "nc_suffix_drafter_miss", n2);
            all_ok &= ok2;
        }
    }

    // 11. OpenAI/pi HTTP JSON parser (content arrays, developer role, tools, tool_calls, tool results)
    {
        const std::string payload = R"({
            "model": "NemoChonk-Nano-95B-Metal",
            "stream": true,
            "max_completion_tokens": 2048,
            "reasoning_effort": "high",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Run a shell command",
                        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
                    }
                }
            ],
            "messages": [
                {"role": "developer", "content": [{"type": "text", "text": "You are concise."}]},
                {"role": "user", "content": [{"type": "text", "text": "inspect "}, {"type": "text", "text": "the project"}]},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me check files.",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "README.md"}]}
            ]
        })";
        nc::http_detail::ChatRequest creq;
        std::string perr;
        const bool ok_parse = nc::http_detail::parse_chat_request(payload, creq, perr);
        const bool ok_fields = ok_parse &&
            creq.stream == true &&
            creq.max_tokens == 2048 &&
            creq.reasoning_effort == "high" &&
            creq.tools_json.find("\"name\": \"bash\"") != std::string::npos &&
            creq.messages.size() == 4 &&
            creq.messages[0].role == "developer" &&
            creq.messages[0].content == "You are concise." &&
            creq.messages[1].role == "user" &&
            creq.messages[1].content == "inspect the project" &&
            creq.messages[2].role == "assistant" &&
            creq.messages[2].reasoning_content == "Let me check files." &&
            creq.messages[2].tool_calls.size() == 1 &&
            creq.messages[2].tool_calls[0].id == "call_1" &&
            creq.messages[2].tool_calls[0].name == "bash" &&
            creq.messages[2].tool_calls[0].arguments == "{\"command\":\"ls\"}" &&
            creq.messages[3].role == "tool" &&
            creq.messages[3].tool_call_id == "call_1" &&
            creq.messages[3].content == "README.md";
        std::printf("[%s] %-34s %s\n", ok_fields ? "PASS" : "FAIL", "nc_http_parse_pi_payload", ok_fields ? "ok" : perr.c_str());
        all_ok &= ok_fields;
        const bool ok_cl = (nc::http_detail::parse_content_length("Host: x\r\ncontent-length: 12345\r\n") == 12345u) &&
                           (nc::http_detail::parse_content_length("Host: x\r\nContent-Length: 42\r\n") == 42u);
        std::printf("[%s] %-34s %s\n", ok_cl ? "PASS" : "FAIL", "nc_http_content_length_ci", ok_cl ? "ok" : "mismatch");
        all_ok &= ok_cl;

        // Verify Tekken::format_chat special-token ordering (synthetic minimal token map)
        nc::Tekken tok;
        tok.bos_id = 1; tok.eos_id = 2;
        tok.inst_start = 3; tok.inst_end = 4;
        tok.avail_tools_start = 5; tok.avail_tools_end = 6;
        tok.tool_res_start = 7; tok.tool_res_end = 8;
        tok.tool_calls_id = 9;
        tok.sys_start = 17; tok.sys_end = 18;
        tok.args_id = 32;
        tok.think_start = 34; tok.think_end = 35;
        tok.model_settings_start = 36; tok.model_settings_end = 37;
        const auto ids = tok.format_chat(creq.messages, true, creq.tools_json, creq.reasoning_effort);
        const int32_t expected_seq[] = {1, 17, 18, 5, 6, 36, 37, 3, 4, 34, 35, 9, 32, 2, 7, 8};
        size_t pos = 0;
        for (int32_t id : ids) {
            if (pos < 16 && id == expected_seq[pos]) ++pos;
        }
        const bool ok_fmt = (pos == 16);
        std::printf("[%s] %-34s %zu/16 special tokens in order\n", ok_fmt ? "PASS" : "FAIL", "nc_tekken_v15_tool_format", pos);
        all_ok &= ok_fmt;

        // Verify Mistral sampling defaults & explicit JSON overrides
        {
            nc::http_detail::ChatRequest def_req, ov_req;
            std::string serr;
            const bool ok_def = nc::http_detail::parse_chat_request(
                R"({"messages":[{"role":"user","content":"hi"}]})", def_req, serr) &&
                std::fabs(def_req.temp - 1.0f) < 1e-6f &&
                std::fabs(def_req.top_p - 1.0f) < 1e-6f &&
                std::fabs(def_req.min_p - 0.005f) < 1e-6f &&
                !def_req.has_seed;
            const bool ok_ov = nc::http_detail::parse_chat_request(
                R"({"temperature":0,"top_p":0.9,"min_p":0.02,"seed":123,"messages":[{"role":"user","content":"hi"}]})",
                ov_req, serr) &&
                ov_req.temp == 0.0f &&
                std::fabs(ov_req.top_p - 0.9f) < 1e-6f &&
                std::fabs(ov_req.min_p - 0.02f) < 1e-6f &&
                ov_req.has_seed && ov_req.seed == 123u;
            const bool ok_sd = ok_def && ok_ov;
            std::printf("[%s] %-34s %s\n", ok_sd ? "PASS" : "FAIL", "nc_http_parse_sampling_defaults", ok_sd ? "ok" : "mismatch");
            all_ok &= ok_sd;
        }

        // Verify sample_logits min_p filtering & greedy/cutoff behavior
        {
            const float lg[4] = {10.0f, 9.0f, 2.0f, -5.0f};
            uint64_t rng_s = 123456789ull;
            int cnt[4] = {0, 0, 0, 0};
            for (int i = 0; i < 200; ++i) {
                const int32_t t = nc::sample_logits(lg, 4, 1.0f, 1.0f, 0.005f, rng_s);
                if (t >= 0 && t < 4) cnt[t]++;
            }
            const bool ok_greedy = (nc::sample_logits(lg, 4, 0.0f, 1.0f, 0.005f, rng_s) == 0);
            const bool ok_cut1 = (nc::sample_logits(lg, 4, 1.0f, 1.0f, 1.0f, rng_s) == 0);
            const bool ok_mp = (cnt[2] == 0 && cnt[3] == 0 && cnt[0] > 0 && cnt[1] > 0 && ok_greedy && ok_cut1);
            std::printf("[%s] %-34s cnt=[%d,%d,%d,%d]\n", ok_mp ? "PASS" : "FAIL",
                        "nc_sample_min_p_filter", cnt[0], cnt[1], cnt[2], cnt[3]);
            all_ok &= ok_mp;
        }
    }

    std::printf("\nnc_parity: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
