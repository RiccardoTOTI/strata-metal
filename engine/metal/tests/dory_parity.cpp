// engine/metal/tests/dory_parity.cpp - Double-precision (fp64) parity & unit tests for strata-dory.
#include "dory/dory_bpe.h"
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double max_abs(const std::vector<float>& got, const std::vector<double>& ref) {
    double mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, std::abs((double)got[i] - ref[i]));
    return mx;
}

void check(const char* name, bool ok, double err = 0.0, double tol = 0.0) {
    if (ok) {
        ++g_pass;
        if (tol > 0.0) std::printf("  [PASS] %-42s err=%.3e (tol=%.1e)\n", name, err, tol);
        else std::printf("  [PASS] %s\n", name);
    } else {
        ++g_fail;
        if (tol > 0.0) std::printf("  [FAIL] %-42s err=%.3e (tol=%.1e)\n", name, err, tol);
        else std::printf("  [FAIL] %s\n", name);
    }
}

struct DoryNormArgs     { uint32_t n, T; float eps; uint32_t has_cond, emit_f16; };
struct DoryBoundaryArgs { uint32_t n, T; float eps; uint32_t has_gate, has_cond, emit_f16; };
struct DoryEntryArgs   { uint32_t n, T; float eps; uint32_t input_mixing, emit_f16; };
struct DoryGateAddArgs { uint32_t n, dim, has_gate, emit_f16; };
struct DoryConvArgs    { uint32_t C, T, dv, dk, dq, commit; };
struct DoryGdpArgs     { uint32_t H, HK, SK, SV, M, C, T, commit; float l2_eps, out_scale; };
struct DoryGdpNormArgs { uint32_t vd, hk, gdim; float eps; uint32_t emit_f16; };
struct DoryKvArgs      { uint32_t n_head_kv, head_dim, pos0, T; };
struct DoryAttnArgs    { uint32_t n_head, n_head_kv, head_dim, pos0, T, n_splits; float scale; };
struct GemvArgs        { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct DqArgs          { uint32_t n_in, n_out, row_bytes, perm; };
struct GemmArgs        { int32_t M, N, K, pad; };

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

std::vector<float> rand_vec(size_t n, uint64_t seed, float scale = 1.0f) {
    ref::Rng rng(seed);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.sym() * scale;
    return v;
}

void test_rms_cond(mtl::Context& cx, int lib) {
    auto pipe = cx.pipeline(lib, "dory_rms_cond");
    const uint32_t n = 3072, T = 8;
    const float eps = 1e-5f;
    auto x = rand_vec((size_t)T * n, 11, 2.0f);
    auto w = rand_vec(n, 12, 1.5f);
    auto sc = rand_vec(n, 13, 1.2f);
    auto sh = rand_vec(n, 14, 0.5f);

    auto bx = cx.alloc(x.size() * 4), bw = cx.alloc(w.size() * 4);
    auto bs = cx.alloc(sc.size() * 4), bh = cx.alloc(sh.size() * 4);
    auto by = cx.alloc(x.size() * 4), byh = cx.alloc(x.size() * 2);
    std::memcpy(bx.ptr, x.data(), x.size() * 4);
    std::memcpy(bw.ptr, w.data(), w.size() * 4);
    std::memcpy(bs.ptr, sc.data(), sc.size() * 4);
    std::memcpy(bh.ptr, sh.data(), sh.size() * 4);

    DoryNormArgs a{n, T, eps, 1u, 1u};
    cx.run_graph({{&pipe, {mtl::Arg::B(bx), mtl::Arg::B(bw), mtl::Arg::B(bs), mtl::Arg::B(bh),
                           mtl::Arg::B(by), mtl::Arg::B(byh), mtl::Arg::V(a)},
                   {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});

    std::vector<double> ref_y(x.size());
    for (uint32_t t = 0; t < T; ++t) {
        double s2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) s2 += (double)x[t * n + i] * x[t * n + i];
        double inv = 1.0 / std::sqrt(s2 / n + eps);
        for (uint32_t i = 0; i < n; ++i) ref_y[t * n + i] = ((double)x[t * n + i] * inv * w[i]) * sc[i] + sh[i];
    }
    std::vector<float> got(by.as<float>(), by.as<float>() + x.size());
    double err = rel_l2(got, ref_y);
    check("dory_rms_cond (T=8, has_cond=1)", err < 1e-6, err, 1e-6);
}

void test_entry_and_state_update(mtl::Context& cx, int lib) {
    auto p_entry = cx.pipeline(lib, "dory_entry_cond");
    auto p_su = cx.pipeline(lib, "dory_state_update");
    const uint32_t n = 3072, T = 4;
    const float eps = 1e-5f;
    auto li = rand_vec((size_t)T * n, 21, 1.5f);
    auto ih = rand_vec((size_t)T * n, 22, 1.0f);
    auto en = rand_vec(n, 23, 1.0f);
    auto es = rand_vec(n, 24, 1.3f);
    auto eb = rand_vec(n, 25, 0.3f);
    auto im = rand_vec(n, 26, 0.4f);

    auto bli = cx.alloc(li.size() * 4), bih = cx.alloc(ih.size() * 4);
    auto ben = cx.alloc(n * 4), bes = cx.alloc(n * 4), beb = cx.alloc(n * 4), bim = cx.alloc(n * 4);
    auto bo = cx.alloc(li.size() * 4), boh = cx.alloc(li.size() * 2);
    std::memcpy(bli.ptr, li.data(), li.size() * 4);
    std::memcpy(bih.ptr, ih.data(), ih.size() * 4);
    std::memcpy(ben.ptr, en.data(), n * 4);
    std::memcpy(bes.ptr, es.data(), n * 4);
    std::memcpy(beb.ptr, eb.data(), n * 4);
    std::memcpy(bim.ptr, im.data(), n * 4);
    DoryEntryArgs ea{n, T, eps, 1u, 1u};
    cx.run_graph({{&p_entry, {mtl::Arg::B(bli), mtl::Arg::B(bih), mtl::Arg::B(ben), mtl::Arg::B(bes),
                              mtl::Arg::B(beb), mtl::Arg::B(bim), mtl::Arg::B(bo), mtl::Arg::B(boh),
                              mtl::Arg::V(ea)}, {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});
    std::vector<double> ref_e(li.size());
    for (uint32_t t = 0; t < T; ++t) {
        double s2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) s2 += (double)li[t * n + i] * li[t * n + i];
        double inv = 1.0 / std::sqrt(s2 / n + eps);
        for (uint32_t i = 0; i < n; ++i)
            ref_e[t * n + i] = ((double)li[t * n + i] * inv * en[i]) * es[i] + eb[i] + (double)ih[t * n + i] * im[i];
    }
    std::vector<float> got_e(bo.as<float>(), bo.as<float>() + li.size());
    double err_e = rel_l2(got_e, ref_e);
    check("dory_entry_cond (T=4, input_mixing=1)", err_e < 1e-6, err_e, 1e-6);

    auto st = rand_vec(li.size(), 31, 1.0f);
    auto cu = rand_vec(li.size(), 32, 1.2f);
    auto su = rand_vec(li.size(), 33, 2.0f);
    auto sb = rand_vec(n, 34, 0.5f);
    auto al = rand_vec(n, 35, 0.5f);
    for (float& v : al) v = std::abs(v) + 0.05f;
    auto eg = rand_vec(n, 36, 1.1f);

    auto bst = cx.alloc(st.size() * 4), bcu = cx.alloc(cu.size() * 4), bsu = cx.alloc(su.size() * 4);
    auto bsb = cx.alloc(n * 4), bal = cx.alloc(n * 4), beg = cx.alloc(n * 4);
    std::memcpy(bst.ptr, st.data(), st.size() * 4);
    std::memcpy(bcu.ptr, cu.data(), cu.size() * 4);
    std::memcpy(bsu.ptr, su.data(), su.size() * 4);
    std::memcpy(bsb.ptr, sb.data(), n * 4);
    std::memcpy(bal.ptr, al.data(), n * 4);
    std::memcpy(beg.ptr, eg.data(), n * 4);
    uint32_t sua[2] = {(uint32_t)st.size(), n};
    cx.run_graph({{&p_su, {mtl::Arg::B(bst), mtl::Arg::B(bcu), mtl::Arg::B(bsu), mtl::Arg::B(bsb),
                           mtl::Arg::B(bal), mtl::Arg::B(beg), mtl::Arg::V(sua)},
                   {ceil_div((uint32_t)st.size(), 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});
    std::vector<double> ref_s(st.size());
    for (size_t i = 0; i < st.size(); ++i) {
        size_t d = i % n;
        double beta = (1.0 / (1.0 + std::exp(-(double)(su[i] + sb[d])))) * (double)al[d];
        double ns = (double)st[i] + beta * ((double)cu[i] - (double)st[i]);
        ref_s[i] = (double)st[i] + (ns - (double)st[i]) * (double)eg[d];
    }
    std::vector<float> got_s(bst.as<float>(), bst.as<float>() + st.size());
    double err_s = rel_l2(got_s, ref_s);
    check("dory_state_update (adaptive-delta)", err_s < 1e-6, err_s, 1e-6);
}

void test_relu2(mtl::Context& cx, int lib) {
    auto p = cx.pipeline(lib, "dory_relu2");
    const uint32_t n = 12288;
    auto x = rand_vec(n, 41, 3.0f);
    auto bx = cx.alloc(n * 4), bxh = cx.alloc(n * 2);
    std::memcpy(bx.ptr, x.data(), n * 4);
    uint32_t a[2] = {n, 1u};
    cx.run_graph({{&p, {mtl::Arg::B(bx), mtl::Arg::B(bxh), mtl::Arg::V(a)},
                   {ceil_div(n, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});
    std::vector<double> ref_r(n);
    for (uint32_t i = 0; i < n; ++i) { double v = std::max(0.0, (double)x[i]); ref_r[i] = v * v; }
    std::vector<float> got(bx.as<float>(), bx.as<float>() + n);
    double err = rel_l2(got, ref_r);
    check("dory_relu2 (n=12288)", err < 1e-7, err, 1e-7);
}

void test_gdp_conv_silu(mtl::Context& cx, int lib) {
    auto p = cx.pipeline(lib, "dory_gdp_conv_silu");
    const uint32_t dv = 9216, dk = 1536, dq = 512, C = dv + dk + dq, T = 8;
    auto v = rand_vec((size_t)T * dv, 51, 0.8f);
    auto k = rand_vec((size_t)T * dk, 52, 0.8f);
    auto q = rand_vec((size_t)T * dq, 53, 0.8f);
    auto w = rand_vec((size_t)C * 4, 54, 0.3f);
    auto s0 = rand_vec((size_t)3 * C, 55, 0.5f);

    auto bv = cx.alloc(v.size() * 4), bk = cx.alloc(k.size() * 4), bq = cx.alloc(q.size() * 4);
    auto bw = cx.alloc(w.size() * 4), bs = cx.alloc(s0.size() * 4), bo = cx.alloc((size_t)T * C * 4);
    std::memcpy(bv.ptr, v.data(), v.size() * 4);
    std::memcpy(bk.ptr, k.data(), k.size() * 4);
    std::memcpy(bq.ptr, q.data(), q.size() * 4);
    std::memcpy(bw.ptr, w.data(), w.size() * 4);
    std::memcpy(bs.ptr, s0.data(), s0.size() * 4);
    DoryConvArgs ca{C, T, dv, dk, dq, 1u};
    cx.run_graph({{&p, {mtl::Arg::B(bv), mtl::Arg::B(bk), mtl::Arg::B(bq), mtl::Arg::B(bw),
                        mtl::Arg::B(bs), mtl::Arg::B(bo), mtl::Arg::V(ca)},
                   {ceil_div(C, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});

    std::vector<double> ref_o((size_t)T * C);
    std::vector<double> st(s0.begin(), s0.end());
    for (uint32_t c = 0; c < C; ++c) {
        double a0 = st[c], a1 = st[C + c], a2 = st[2 * C + c];
        for (uint32_t t = 0; t < T; ++t) {
            double x = c < dv ? v[t * dv + c] : (c < dv + dk ? k[t * dk + (c - dv)] : q[t * dq + (c - dv - dk)]);
            double y = w[c * 4] * a0 + w[c * 4 + 1] * a1 + w[c * 4 + 2] * a2 + w[c * 4 + 3] * x;
            ref_o[t * C + c] = y / (1.0 + std::exp(-y));
            a0 = a1; a1 = a2; a2 = x;
        }
        st[c] = a0; st[C + c] = a1; st[2 * C + c] = a2;
    }
    std::vector<float> got(bo.as<float>(), bo.as<float>() + ref_o.size());
    std::vector<float> got_s(bs.as<float>(), bs.as<float>() + st.size());
    double err = rel_l2(got, ref_o), err_s = rel_l2(got_s, st);
    check("dory_gdp_conv_silu [v,k,q] out (T=8)", err < 1e-6, err, 1e-6);
    check("dory_gdp_conv_silu state update", err_s == 0.0, err_s, 1e-7);

    // Continuity check: sequential T=1 x 8 vs single chunk T=8
    auto bs2 = cx.alloc(s0.size() * 4), bo2 = cx.alloc((size_t)T * C * 4);
    std::memcpy(bs2.ptr, s0.data(), s0.size() * 4);
    for (uint32_t t = 0; t < T; ++t) {
        DoryConvArgs ca1{C, 1u, dv, dk, dq, 1u};
        cx.run_graph({{&p, {mtl::Arg::B(bv, t * dv * 4), mtl::Arg::B(bk, t * dk * 4), mtl::Arg::B(bq, t * dq * 4),
                            mtl::Arg::B(bw), mtl::Arg::B(bs2), mtl::Arg::B(bo2, t * C * 4), mtl::Arg::V(ca1)},
                       {ceil_div(C, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});
    }
    double max_diff = 0.0;
    for (size_t i = 0; i < got.size(); ++i) max_diff = std::max(max_diff, (double)std::abs(got[i] - bo2.as<float>()[i]));
    check("dory_gdp_conv_silu chunk vs T=1x8", max_diff == 0.0, max_diff, 1e-7);
}

void test_gdp_step(mtl::Context& cx, int lib) {
    auto p = cx.pipeline(lib, "dory_gdp_step");
    const uint32_t H = 96, HK = 8, SK = 64, SV = 32, M = 3, T = 8;
    const uint32_t vd = H * SV, kd = HK * SK, C = M * vd + (M + 1) * kd;
    const float out_scale = 1.0f / std::sqrt((float)SK);

    auto mixed = rand_vec((size_t)T * C, 61, 0.7f);
    auto alpha = rand_vec((size_t)T * H, 62, 1.0f);
    auto beta = rand_vec((size_t)T * M * H, 63, 1.0f);
    auto ssm_a = rand_vec(H, 64, 1.0f);
    for (float& v : ssm_a) v = -std::abs(v) * 4.0f - 0.1f;
    auto dt_b = rand_vec(H, 65, 2.0f);
    auto st0 = rand_vec((size_t)H * SV * SK, 66, 0.2f);

    auto bm = cx.alloc(mixed.size() * 4), ba = cx.alloc(alpha.size() * 4), bb = cx.alloc(beta.size() * 4);
    auto bsa = cx.alloc(H * 4), bdt = cx.alloc(H * 4);
    auto bs = cx.alloc(st0.size() * 4), bo = cx.alloc((size_t)T * vd * 4);
    std::memcpy(bm.ptr, mixed.data(), mixed.size() * 4);
    std::memcpy(ba.ptr, alpha.data(), alpha.size() * 4);
    std::memcpy(bb.ptr, beta.data(), beta.size() * 4);
    std::memcpy(bsa.ptr, ssm_a.data(), H * 4);
    std::memcpy(bdt.ptr, dt_b.data(), H * 4);
    std::memcpy(bs.ptr, st0.data(), st0.size() * 4);

    DoryGdpArgs ga{H, HK, SK, SV, M, C, T, 1u, 1e-6f, out_scale};
    cx.run_graph({{&p, {mtl::Arg::B(bm), mtl::Arg::B(ba), mtl::Arg::B(bb), mtl::Arg::B(bsa),
                        mtl::Arg::B(bdt), mtl::Arg::B(bs), mtl::Arg::B(bo), mtl::Arg::V(ga)},
                   {H, 1, 1}, {128, 1, 1}, 0, nullptr, 0, true}});

    // FP64 reference matching llama.cpp PR #32766 build_gdp
    std::vector<double> ref_s(st0.begin(), st0.end());
    std::vector<double> ref_o((size_t)T * vd, 0.0);
    const uint32_t k_base = M * vd, q_base = M * (vd + kd);
    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t kh = h / (H / HK);
        for (uint32_t t = 0; t < T; ++t) {
            const float* mt = mixed.data() + (size_t)t * C;
            double ar = (double)alpha[t * H + h] + dt_b[h];
            double sp = ar > 20.0 ? ar : std::log1p(std::exp(ar));
            double dec = std::exp(sp * ssm_a[h]);
            double* Sh = ref_s.data() + (size_t)h * SV * SK;
            for (size_t i = 0; i < (size_t)SV * SK; ++i) Sh[i] *= dec;
            for (uint32_t s = 0; s < M; ++s) {
                double kn[64], n2 = 0.0;
                for (uint32_t j = 0; j < SK; ++j) { kn[j] = mt[k_base + s * kd + kh * SK + j]; n2 += kn[j] * kn[j]; }
                double inv = 1.0 / std::max(std::sqrt(n2), 1e-6);
                for (uint32_t j = 0; j < SK; ++j) kn[j] *= inv;
                double bval = 1.0 / (1.0 + std::exp(-(double)beta[(t * M + s) * H + h]));
                for (uint32_t r = 0; r < SV; ++r) {
                    double vhat = 0.0;
                    for (uint32_t j = 0; j < SK; ++j) vhat += Sh[r * SK + j] * kn[j];
                    double delta = ((double)mt[s * vd + h * SV + r] - vhat) * bval;
                    for (uint32_t j = 0; j < SK; ++j) Sh[r * SK + j] += delta * kn[j];
                }
            }
            double qn[64], q2 = 0.0;
            for (uint32_t j = 0; j < SK; ++j) { qn[j] = mt[q_base + kh * SK + j]; q2 += qn[j] * qn[j]; }
            double qinv = 1.0 / std::max(std::sqrt(q2), 1e-6);
            for (uint32_t j = 0; j < SK; ++j) qn[j] *= qinv;
            for (uint32_t r = 0; r < SV; ++r) {
                double y = 0.0;
                for (uint32_t j = 0; j < SK; ++j) y += Sh[r * SK + j] * qn[j];
                ref_o[(size_t)t * vd + h * SV + r] = y * out_scale;
            }
        }
    }
    std::vector<float> got_o(bo.as<float>(), bo.as<float>() + ref_o.size());
    std::vector<float> got_s(bs.as<float>(), bs.as<float>() + ref_s.size());
    double err_o = rel_l2(got_o, ref_o), err_s = rel_l2(got_s, ref_s);
    check("dory_gdp_step out (H=96,SK=64,SV=32,M=3)", err_o < 1e-5, err_o, 1e-5);
    check("dory_gdp_step state (T=8)", err_s < 1e-5, err_s, 1e-5);

    // Chunk T=8 vs sequential T=1 x 8
    auto bs2 = cx.alloc(st0.size() * 4), bo2 = cx.alloc((size_t)T * vd * 4);
    std::memcpy(bs2.ptr, st0.data(), st0.size() * 4);
    for (uint32_t t = 0; t < T; ++t) {
        DoryGdpArgs g1{H, HK, SK, SV, M, C, 1u, 1u, 1e-6f, out_scale};
        cx.run_graph({{&p, {mtl::Arg::B(bm, t * C * 4), mtl::Arg::B(ba, t * H * 4), mtl::Arg::B(bb, t * M * H * 4),
                            mtl::Arg::B(bsa), mtl::Arg::B(bdt), mtl::Arg::B(bs2), mtl::Arg::B(bo2, t * vd * 4),
                            mtl::Arg::V(g1)}, {H, 1, 1}, {128, 1, 1}, 0, nullptr, 0, true}});
    }
    double max_diff = 0.0;
    for (size_t i = 0; i < got_o.size(); ++i) max_diff = std::max(max_diff, (double)std::abs(got_o[i] - bo2.as<float>()[i]));
    check("dory_gdp_step chunk vs T=1x8", max_diff == 0.0, max_diff, 1e-7);
}

void test_gdp_gate_norm(mtl::Context& cx, int lib) {
    auto p = cx.pipeline(lib, "dory_gdp_gate_norm");
    const uint32_t vd = 3072, hk = 8, gdim = vd / hk, T = 4;
    const float eps = 1e-5f;
    auto y = rand_vec((size_t)T * vd, 71, 1.0f);
    auto z = rand_vec((size_t)T * vd, 72, 1.5f);
    auto nw = rand_vec(vd, 73, 1.2f);

    auto by = cx.alloc(y.size() * 4), bz = cx.alloc(z.size() * 4), bnw = cx.alloc(vd * 4);
    auto bo = cx.alloc(y.size() * 4), boh = cx.alloc(y.size() * 2);
    std::memcpy(by.ptr, y.data(), y.size() * 4);
    std::memcpy(bz.ptr, z.data(), z.size() * 4);
    std::memcpy(bnw.ptr, nw.data(), vd * 4);
    DoryGdpNormArgs a{vd, hk, gdim, eps, 1u};
    cx.run_graph({{&p, {mtl::Arg::B(by), mtl::Arg::B(bz), mtl::Arg::B(bnw), mtl::Arg::B(bo),
                        mtl::Arg::B(boh), mtl::Arg::V(a)}, {T, hk, 1}, {128, 1, 1}, 0, nullptr, 0, true}});

    std::vector<double> ref_o(y.size());
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t g = 0; g < hk; ++g) {
            std::vector<double> u(gdim);
            double s2 = 0.0;
            for (uint32_t j = 0; j < gdim; ++j) {
                size_t idx = (size_t)t * vd + g * gdim + j;
                double zv = z[idx];
                u[j] = (double)y[idx] * (zv / (1.0 + std::exp(-zv)));
                s2 += u[j] * u[j];
            }
            double inv = 1.0 / std::sqrt(s2 / gdim + eps);
            for (uint32_t j = 0; j < gdim; ++j) {
                size_t idx = (size_t)t * vd + g * gdim + j;
                ref_o[idx] = u[j] * inv * nw[g * gdim + j];
            }
        }
    }
    std::vector<float> got(bo.as<float>(), bo.as<float>() + ref_o.size());
    double err = rel_l2(got, ref_o);
    check("dory_gdp_gate_norm (8 groups x 384)", err < 1e-6, err, 1e-6);
}

void test_attention(mtl::Context& cx, int lib) {
    auto p_kv = cx.pipeline(lib, "dory_kv_store_f16");
    auto p_dec = cx.pipeline(lib, "dory_attn_decode_f16");
    auto p_red = cx.pipeline(lib, "dory_attn_reduce");
    auto p_pre = cx.pipeline(lib, "dory_attn_prefill_f16");

    const uint32_t NH = 24, NKV = 8, D = 128, T = 40;
    const float scale = 1.0f / std::sqrt((float)D);
    auto Q = rand_vec((size_t)T * NH * D, 81, 0.8f);
    auto K = rand_vec((size_t)T * NKV * D, 82, 0.8f);
    auto V = rand_vec((size_t)T * NKV * D, 83, 0.8f);

    auto bQ = cx.alloc(Q.size() * 4), bK = cx.alloc(K.size() * 4), bV = cx.alloc(V.size() * 4);
    auto bKc = cx.alloc((size_t)T * NKV * D * 2), bVc = cx.alloc((size_t)T * NKV * D * 2);
    auto bO_pre = cx.alloc(Q.size() * 4), bOh = cx.alloc(Q.size() * 2);
    auto bO_dec = cx.alloc((size_t)NH * D * 4), bOh_dec = cx.alloc((size_t)NH * D * 2);
    auto bPo = cx.alloc((size_t)4 * NH * D * 4), bPm = cx.alloc((size_t)4 * NH * 2 * 4);
    std::memcpy(bQ.ptr, Q.data(), Q.size() * 4);
    std::memcpy(bK.ptr, K.data(), K.size() * 4);
    std::memcpy(bV.ptr, V.data(), V.size() * 4);

    DoryKvArgs kva{NKV, D, 0u, T};
    DoryAttnArgs aa{NH, NKV, D, 0u, T, 1u, scale};
    uint32_t emit1 = 1u;
    cx.run_graph({
        {&p_kv, {mtl::Arg::B(bK), mtl::Arg::B(bV), mtl::Arg::B(bKc), mtl::Arg::B(bVc), mtl::Arg::V(kva)},
         {T, NKV, 1}, {32, 1, 1}, 0, nullptr, 0, true},
        {&p_pre, {mtl::Arg::B(bQ), mtl::Arg::B(bKc), mtl::Arg::B(bVc), mtl::Arg::B(bO_pre),
                  mtl::Arg::B(bOh), mtl::Arg::V(aa), mtl::Arg::V(emit1)},
         {ceil_div(T, 16u), NH, 1}, {128, 1, 1}, 0, nullptr, 0, true}
    });

    // FP64 causal reference (using FP16-rounded K/V from cache)
    std::vector<double> ref_O(Q.size(), 0.0);
    const uint16_t* Kh = bKc.as<uint16_t>();
    const uint16_t* Vh = bVc.as<uint16_t>();
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t qh = 0; qh < NH; ++qh) {
            const uint32_t kvh = qh / (NH / NKV);
            std::vector<double> sc(t + 1);
            double mx = -1e30;
            for (uint32_t p = 0; p <= t; ++p) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d)
                    dot += (double)Q[(t * NH + qh) * D + d] * (double)ref::f16_to_f32(Kh[(p * NKV + kvh) * D + d]);
                sc[p] = dot * scale;
                mx = std::max(mx, sc[p]);
            }
            double sum = 0.0;
            for (uint32_t p = 0; p <= t; ++p) { sc[p] = std::exp(sc[p] - mx); sum += sc[p]; }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t p = 0; p <= t; ++p)
                    acc += sc[p] * (double)ref::f16_to_f32(Vh[(p * NKV + kvh) * D + d]);
                ref_O[(t * NH + qh) * D + d] = acc / sum;
            }
        }
    }
    std::vector<float> got_pre(bO_pre.as<float>(), bO_pre.as<float>() + ref_O.size());
    double err_pre = rel_l2(got_pre, ref_O);
    check("dory_attn_prefill_f16 (T=40, GQA-3)", err_pre < 2e-3, err_pre, 2e-3);

    // Split-K decode at pos0 = T - 1 with n_splits = 4
    DoryAttnArgs da{NH, NKV, D, T - 1u, 1u, 4u, scale};
    cx.run_graph({
        {&p_dec, {mtl::Arg::B(bQ, (size_t)(T - 1) * NH * D * 4), mtl::Arg::B(bKc), mtl::Arg::B(bVc),
                  mtl::Arg::B(bPo), mtl::Arg::B(bPm), mtl::Arg::V(da)},
         {1u, ceil_div(NH, 4u), 4u}, {128, 1, 1}, 0, nullptr, 0, true},
        {&p_red, {mtl::Arg::B(bPo), mtl::Arg::B(bPm), mtl::Arg::B(bO_dec), mtl::Arg::B(bOh_dec),
                  mtl::Arg::V(da), mtl::Arg::V(emit1)},
         {1u, NH, 1}, {32, 1, 1}, 0, nullptr, 0, true}
    });
    std::vector<float> got_dec(bO_dec.as<float>(), bO_dec.as<float>() + NH * D);
    std::vector<double> ref_last(ref_O.end() - (ptrdiff_t)(NH * D), ref_O.end());
    double err_dec = rel_l2(got_dec, ref_last);
    check("dory_attn_decode_f16 (split-K=4)", err_dec < 1e-6, err_dec, 1e-6);
}

void test_q8_gemv16_and_gemm(mtl::Context& cx, int lib_dense) {
    const uint32_t K = 3072, N = 1024;
    const size_t rb = ref::row_bytes(ref::Q8_0, (int)K);
    std::vector<uint8_t> W((size_t)N * rb);
    ref::random_blocks(ref::Q8_0, W.data(), (int)N, (int)K, 91, 0.04f);
    std::vector<float> Wf((size_t)N * K);
    for (uint32_t r = 0; r < N; ++r) ref::dequant(ref::Q8_0, W.data() + r * rb, Wf.data() + r * K, K);

    // Large activation stress test (verifies 2^-7 prescaling in Dec16<T_Q8_0> prevents FP16 overflow!)
    auto x = rand_vec(K, 92, 64.0f);
    std::vector<uint16_t> xh(K);
    for (uint32_t i = 0; i < K; ++i) xh[i] = ref::f32_to_f16(x[i]);

    auto bW = cx.alloc(W.size()), bxh = cx.alloc(K * 2), bs16 = cx.alloc(K * 4), by = cx.alloc(N * 4);
    std::memcpy(bW.ptr, W.data(), W.size());
    std::memcpy(bxh.ptr, xh.data(), K * 2);

    mtl::Constants c; c.i(0, 1); c.b(23, true);
    auto p_gv = cx.pipeline(lib_dense, "gemv16_8_32_1_4_1", c);
    GemvArgs ga{K, N, 1u, (uint32_t)rb, K, N};
    cx.run_graph({{&p_gv, {mtl::Arg::B(bW), mtl::Arg::B(bxh), mtl::Arg::B(bs16), mtl::Arg::B(by), mtl::Arg::V(ga)},
                   {ceil_div(N, 4u), 1, 1}, {128, 1, 1}, 0, nullptr, 0, true}});

    std::vector<double> ref_y(N, 0.0);
    for (uint32_t r = 0; r < N; ++r)
        for (uint32_t k = 0; k < K; ++k)
            ref_y[r] += (double)Wf[r * K + k] * (double)ref::f16_to_f32(xh[k]);
    std::vector<float> got_y(by.as<float>(), by.as<float>() + N);
    double err_gv = rel_l2(got_y, ref_y);
    check("Q8_0 gemv16 (large x=64 overflow stress)", err_gv < 2e-3, err_gv, 2e-3);

    // GEMM prefill parity (T=32)
    const uint32_t T = 32;
    auto Xm = rand_vec((size_t)T * K, 93, 1.5f);
    std::vector<uint16_t> Xmh(Xm.size());
    for (size_t i = 0; i < Xm.size(); ++i) Xmh[i] = ref::f32_to_f16(Xm[i]);
    auto bXmh = cx.alloc(Xmh.size() * 2), bW16 = cx.alloc((size_t)N * K * 2), bYm = cx.alloc((size_t)T * N * 4);
    std::memcpy(bXmh.ptr, Xmh.data(), Xmh.size() * 2);

    mtl::Constants cd; cd.b(23, true);
    auto p_dq = cx.pipeline(lib_dense, "dq_f16_8", cd);
    auto p_mm = cx.pipeline(lib_dense, "gemm_f16_64_64_4");
    DqArgs da{K, N, (uint32_t)rb, 0u};
    GemmArgs ma{(int32_t)T, (int32_t)N, (int32_t)K, 0};
    cx.run_graph({
        {&p_dq, {mtl::Arg::B(bW), mtl::Arg::B(bW16), mtl::Arg::V(da)},
         {ceil_div(K / 32u, 64u), N, 1}, {64, 1, 1}, 0, nullptr, 0, true},
        {&p_mm, {mtl::Arg::B(bXmh), mtl::Arg::B(bW16), mtl::Arg::B(bYm), mtl::Arg::V(ma)},
         {ceil_div(N, 64u), ceil_div(T, 64u), 1}, {128, 1, 1}, 0, nullptr, 0, true}
    });
    std::vector<double> ref_m((size_t)T * N, 0.0);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t k = 0; k < K; ++k)
                ref_m[t * N + r] += (double)Wf[r * K + k] * (double)ref::f16_to_f32(Xmh[t * K + k]);
    std::vector<float> got_m(bYm.as<float>(), bYm.as<float>() + ref_m.size());
    double err_mm = rel_l2(got_m, ref_m);
    check("Q8_0 dq_f16 + gemm_f16_64_64_4 (T=32)", err_mm < 2e-3, err_mm, 2e-3);
}

void test_fused_ops(mtl::Context& cx, int lib) {
    auto p_mv = cx.pipeline(lib, "dory_mul_vec_f16");
    auto p_af = cx.pipeline(lib, "dory_add_f16");
    auto p_bd = cx.pipeline(lib, "dory_gate_add_rms_cond");

    const uint32_t ar = 256, T = 4, n = 3072;
    const float eps = 1e-5f;

    // 1. dory_mul_vec_f16
    auto xv = rand_vec((size_t)T * ar, 101, 2.0f);
    auto gv = rand_vec(ar, 102, 1.5f);
    auto bx = cx.alloc(xv.size() * 4), bxh = cx.alloc(xv.size() * 2), bg = cx.alloc(ar * 4);
    std::memcpy(bx.ptr, xv.data(), xv.size() * 4);
    std::memcpy(bg.ptr, gv.data(), ar * 4);
    uint32_t mva[3] = {T * ar, ar, 1u};
    cx.run_graph({{&p_mv, {mtl::Arg::B(bx), mtl::Arg::B(bxh), mtl::Arg::B(bg), mtl::Arg::V(mva)},
                   {ceil_div(T * ar, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});
    std::vector<double> ref_mv(xv.size());
    for (size_t i = 0; i < xv.size(); ++i) ref_mv[i] = (double)xv[i] * gv[i % ar];
    std::vector<float> got_mv(bx.as<float>(), bx.as<float>() + xv.size());
    std::vector<float> got_mvh(xv.size());
    for (size_t i = 0; i < xv.size(); ++i) got_mvh[i] = ref::f16_to_f32(bxh.as<uint16_t>()[i]);
    double err_mv = rel_l2(got_mv, ref_mv), err_mvh = rel_l2(got_mvh, ref_mv);
    check("dory_mul_vec_f16 f32 (T=4)", err_mv < 1e-7, err_mv, 1e-7);
    check("dory_mul_vec_f16 f16 (T=4)", err_mvh < 1e-3, err_mvh, 1e-3);

    // 2. dory_add_f16
    auto a1 = rand_vec((size_t)T * n, 103, 1.5f);
    auto b1 = rand_vec((size_t)T * n, 104, 1.5f);
    auto ba = cx.alloc(a1.size() * 4), bb = cx.alloc(b1.size() * 4);
    auto bo = cx.alloc(a1.size() * 4), boh = cx.alloc(a1.size() * 2);
    std::memcpy(ba.ptr, a1.data(), a1.size() * 4);
    std::memcpy(bb.ptr, b1.data(), b1.size() * 4);
    uint32_t afa[2] = {T * n, 1u};
    cx.run_graph({{&p_af, {mtl::Arg::B(ba), mtl::Arg::B(bb), mtl::Arg::B(bo), mtl::Arg::B(boh), mtl::Arg::V(afa)},
                   {ceil_div(T * n, 256u), 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});
    std::vector<double> ref_af(a1.size());
    for (size_t i = 0; i < a1.size(); ++i) ref_af[i] = (double)a1[i] + b1[i];
    std::vector<float> got_af(bo.as<float>(), bo.as<float>() + a1.size());
    std::vector<float> got_afh(a1.size());
    for (size_t i = 0; i < a1.size(); ++i) got_afh[i] = ref::f16_to_f32(boh.as<uint16_t>()[i]);
    double err_af = rel_l2(got_af, ref_af), err_afh = rel_l2(got_afh, ref_af);
    check("dory_add_f16 f32 (T=4)", err_af < 1e-7, err_af, 1e-7);
    check("dory_add_f16 f16 (T=4)", err_afh < 1e-3, err_afh, 1e-3);

    // 3. dory_gate_add_rms_cond
    auto res = rand_vec((size_t)T * n, 105, 1.2f);
    auto cur = rand_vec((size_t)T * n, 106, 0.9f);
    auto gate = rand_vec(n, 107, 1.3f);
    auto nw = rand_vec(n, 108, 1.1f);
    auto sc = rand_vec(n, 109, 1.2f);
    auto sh = rand_vec(n, 110, 0.4f);
    auto bres = cx.alloc(res.size() * 4), bcur = cx.alloc(cur.size() * 4);
    auto bgate = cx.alloc(n * 4), bnw = cx.alloc(n * 4), bsc = cx.alloc(n * 4), bsh = cx.alloc(n * 4);
    auto by = cx.alloc(res.size() * 4), byh = cx.alloc(res.size() * 2);
    std::memcpy(bres.ptr, res.data(), res.size() * 4);
    std::memcpy(bcur.ptr, cur.data(), cur.size() * 4);
    std::memcpy(bgate.ptr, gate.data(), n * 4);
    std::memcpy(bnw.ptr, nw.data(), n * 4);
    std::memcpy(bsc.ptr, sc.data(), n * 4);
    std::memcpy(bsh.ptr, sh.data(), n * 4);
    DoryBoundaryArgs bda{n, T, eps, 1u, 1u, 1u};
    cx.run_graph({{&p_bd, {mtl::Arg::B(bres), mtl::Arg::B(bcur), mtl::Arg::B(bgate), mtl::Arg::B(bnw),
                           mtl::Arg::B(bsc), mtl::Arg::B(bsh), mtl::Arg::B(by), mtl::Arg::B(byh), mtl::Arg::V(bda)},
                   {T, 1, 1}, {256, 1, 1}, 0, nullptr, 0, true}});
    std::vector<double> ref_h(res.size()), ref_y(res.size());
    for (uint32_t t = 0; t < T; ++t) {
        double s2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            double h = (double)res[t * n + i] + (double)cur[t * n + i] * gate[i];
            ref_h[t * n + i] = h;
            s2 += h * h;
        }
        double inv = 1.0 / std::sqrt(s2 / n + eps);
        for (uint32_t i = 0; i < n; ++i) ref_y[t * n + i] = (ref_h[t * n + i] * inv * nw[i]) * sc[i] + sh[i];
    }
    std::vector<float> got_h(bres.as<float>(), bres.as<float>() + res.size());
    std::vector<float> got_y(by.as<float>(), by.as<float>() + res.size());
    std::vector<float> got_yh(res.size());
    for (size_t i = 0; i < res.size(); ++i) got_yh[i] = ref::f16_to_f32(byh.as<uint16_t>()[i]);
    double err_bh = rel_l2(got_h, ref_h), err_by = rel_l2(got_y, ref_y), err_byh = rel_l2(got_yh, ref_y);
    check("dory_gate_add_rms_cond residual (T=4)", err_bh < 1e-7, err_bh, 1e-7);
    check("dory_gate_add_rms_cond y f32 (T=4)", err_by < 1e-6, err_by, 1e-6);
    check("dory_gate_add_rms_cond y f16 (T=4)", err_byh < 1e-3, err_byh, 1e-3);
}

void test_stream_router_and_tools() {
    dory::DoryStreamRouter r(true);
    std::string rc, ct;
    auto emit_rc = [&](const std::string& s) { rc += s; };
    auto emit_ct = [&](const std::string& s) { ct += s; };
    // Feed split across arbitrary chunk boundaries
    const std::string chunks[] = {
        "Plan step ", "1.</th", "ink>\n\nHello!",
        " <tool_", "call>\n<function=read>\n<parameter=path>\nsrc/main.py\n</parameter>\n",
        "<parameter=limit>\n42\n</parameter>\n</function>\n</tool_call>"
    };
    for (const auto& c : chunks) r.feed(c, emit_rc, emit_ct);
    r.flush(emit_rc, emit_ct);

    check("DoryStreamRouter think split", rc == "Plan step 1.");
    check("DoryStreamRouter visible text", dory::DoryBpe::trim_ws(ct) == "Hello!");

    std::vector<dory::ToolDef> tools = {{
        "read", "Read a file",
        R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]})"
    }};
    std::string clean;
    std::vector<dory::ToolCall> calls;
    dory::DoryBpe::parse_tool_calls(r.raw_content, tools, clean, calls, 7);
    bool ok = (calls.size() == 1 && calls[0].name == "read" &&
               calls[0].arguments == R"({"path": "src/main.py", "limit": 42})");
    check("DoryBpe XML tool_call + schema coerce", ok);
    if (!ok && !calls.empty()) {
        std::printf("    got name=%s args=%s\n", calls[0].name.c_str(), calls[0].arguments.c_str());
    }

    // Turn 1 -> Turn 2 tool-call prefix invariance when content has trailing newline
    dory::DoryBpe bpe;
    std::vector<dory::ChatMsg> t1_msgs;
    dory::ChatMsg sys_m; sys_m.role = "system"; sys_m.content = "You are a coding assistant.";
    dory::ChatMsg u1_m;  u1_m.role = "user"; u1_m.content = "Inspect repo.";
    dory::ChatMsg a1_m;  a1_m.role = "assistant"; a1_m.content = "I'll inspect the repo.\n";
    a1_m.tool_calls.push_back({"call_1", "read", R"({"path": "src/main.py"})"});
    dory::ChatMsg tr_m;  tr_m.role = "tool"; tr_m.tool_call_id = "call_1"; tr_m.content = "print('ok')";
    t1_msgs = {sys_m, u1_m, a1_m, tr_m};

    std::vector<dory::ChatMsg> t2_msgs = t1_msgs;
    dory::ChatMsg a2_m; a2_m.role = "assistant"; a2_m.content = "Done.";
    dory::ChatMsg u2_m; u2_m.role = "user"; u2_m.content = "Next task.";
    t2_msgs.push_back(a2_m);
    t2_msgs.push_back(u2_m);

    const std::string t1_text = bpe.format_chat_text(t1_msgs, tools, true, false);
    const std::string t2_text = bpe.format_chat_text(t2_msgs, tools, true, false);
    const size_t cut = t1_text.rfind("<|im_start|>assistant\n");
    const std::string t1_prefix = (cut != std::string::npos) ? t1_text.substr(0, cut) : t1_text;
    const bool inv_ok = !t1_prefix.empty() && t2_text.compare(0, t1_prefix.size(), t1_prefix) == 0;
    check("DoryBpe turn1->turn2 tool-call trim invariance", inv_ok);
    if (!inv_ok) {
        size_t d = 0;
        while (d < t1_prefix.size() && d < t2_text.size() && t1_prefix[d] == t2_text[d]) ++d;
        std::printf("    first diff at byte %zu: t1=\"%s\" t2=\"%s\"\n", d,
                    t1_prefix.substr(d, 24).c_str(), t2_text.substr(d, 24).c_str());
    }

    // Turn 1 -> Turn 2 medium_effort prefix invariance
    const std::string m1_text = bpe.format_chat_text(t1_msgs, tools, true, true, true);
    const std::string m2_text = bpe.format_chat_text(t2_msgs, tools, true, true, true);
    const size_t mcut = m1_text.rfind("<|im_start|>assistant\n");
    const std::string m1_prefix = (mcut != std::string::npos) ? m1_text.substr(0, mcut) : m1_text;
    const bool med_ok = !m1_prefix.empty() &&
                        m1_prefix.find("{reasoning effort: efficient}") != std::string::npos &&
                        m2_text.compare(0, m1_prefix.size(), m1_prefix) == 0;
    check("DoryBpe turn1->turn2 medium_effort prefix invariance", med_ok);
    if (!med_ok) {
        size_t d = 0;
        while (d < m1_prefix.size() && d < m2_text.size() && m1_prefix[d] == m2_text[d]) ++d;
        std::printf("    first diff at byte %zu: m1=\"%s\" m2=\"%s\"\n", d,
                    m1_prefix.substr(d, 24).c_str(), m2_text.substr(d, 24).c_str());
    }
}

}  // namespace

int main() {
    std::printf("=== strata-dory fp64 parity & unit tests ===\n");
    mtl::Context cx;
    int lib_dory = cx.compile({"quant.metal", "units.metal", "mma.metal", "dory.metal"},
                              "#define STRATA_METAL_F16 1\n");
    int lib_dense = cx.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "gemv.metal"},
                               "#define STRATA_METAL_F16 1\n");

    test_rms_cond(cx, lib_dory);
    test_entry_and_state_update(cx, lib_dory);
    test_relu2(cx, lib_dory);
    test_gdp_conv_silu(cx, lib_dory);
    test_gdp_step(cx, lib_dory);
    test_gdp_gate_norm(cx, lib_dory);
    test_attention(cx, lib_dory);
    test_q8_gemv16_and_gemm(cx, lib_dense);
    test_fused_ops(cx, lib_dory);
    test_stream_router_and_tools();

    std::printf("=== RESULT: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
