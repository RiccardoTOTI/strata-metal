// metal/tests/cvec_parity.cpp - Metal control vector kernel (src/engine/msl/cvec.metal) against double-precision
// host reference and gr.metal's gr_norm folded residual write (bitwise equality when switched off).
// No model required. Exit 0 = every check passed.
#include "mtl_rt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct CvecArgs {
    uint32_t mode;
    uint32_t layer;
    uint32_t n;
    uint32_t hc;
    uint32_t r_ld;
    uint32_t bo_ld;
    uint32_t inj_ld;
    uint32_t write;
};

struct GrArgs {
    uint32_t n_embd;
    uint32_t hc;
    uint32_t hc_lr;
    uint32_t n_tok;
    uint32_t apply;
    float eps;
};

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_fail += !ok;
}

void run_shape(mtl::Context& cx, int lib_cvec, int lib_gr, uint32_t N) {
    constexpr uint32_t L = 40, HC = 4, T = 5, kLayer = 7, kOff = 3;
    const uint32_t D = HC * N;
    std::printf("=== cvec_parity N=%u ===\n", N);

    std::mt19937 rng(1234 + N);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> dir((size_t) L * N, 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v(N);
        for (float& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (uint32_t j = 0; j < N; ++j) dir[(size_t) kLayer * N + j] = (float) (v[j] / nrm);
        s[kLayer] = 2.0f;
    }

    std::vector<float> R((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC), wn(D, 1.0f);
    for (float& x : R) x = nd(rng) * 3.0f;
    for (float& x : bo) x = nd(rng);
    for (float& x : inj) x = nd(rng);

    auto alloc_up = [&](const std::vector<float>& h) {
        mtl::Buffer b = cx.alloc(h.size() * sizeof(float));
        std::memcpy(b.ptr, h.data(), h.size() * sizeof(float));
        return b;
    };
    mtl::Buffer bR = alloc_up(R), bdir = alloc_up(dir), bs = alloc_up(s);
    mtl::Buffer bbo = alloc_up(bo), binj = alloc_up(inj), bwn = alloc_up(wn);
    mtl::Buffer bxn = cx.alloc(R.size() * sizeof(float));
    mtl::Buffer bon = cx.alloc(256);
    *bon.as<int>() = 1;

    mtl::Pipeline pc = cx.pipeline(lib_cvec, "cvec_apply");
    mtl::Pipeline pg = cx.pipeline(lib_gr, "gr_norm");

    auto run_cvec = [&](uint32_t mode, uint32_t layer, bool write) {
        CvecArgs a{mode, layer, N, HC, D, N, HC, write ? 1u : 0u};
        mtl::Dispatch d;
        d.p = &pc;
        d.args = {mtl::Arg::B(bR), mtl::Arg::B(bdir), mtl::Arg::B(bs), mtl::Arg::B(bon),
                  mtl::Arg::B(write ? bbo : bR), mtl::Arg::B(write ? binj : bR), mtl::Arg::V(a)};
        d.grid[0] = HC;
        d.grid[1] = T;
        d.tg[0] = 256;
        cx.run({d});
    };

    // 1. project (s = 2): reflection h - 2 (h . v) v
    std::memcpy(bR.ptr, R.data(), R.size() * sizeof(float));
    run_cvec(0, kLayer, false);
    {
        const float* got = bR.as<float>();
        double worst = 0.0, worst_dot = 0.0;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < HC; ++c) {
                const float* h = R.data() + (size_t) t * D + (size_t) c * N;
                const float* v = dir.data() + (size_t) kLayer * N;
                double dot = 0.0;
                for (uint32_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (uint32_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) t * D + (size_t) c * N + j];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        check(worst < 1e-4 && worst_dot < 1e-3, "project s=2 reflection matches fp64 ref");
    }

    // 2. project (s = 1): removes refusal component completely (h'.v == 0)
    bs.as<float>()[kLayer] = 1.0f;
    std::memcpy(bR.ptr, R.data(), R.size() * sizeof(float));
    run_cvec(0, kLayer, false);
    {
        const float* got = bR.as<float>();
        double worst = 0.0;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (uint32_t j = 0; j < N; ++j)
                    after += (double) got[(size_t) t * D + (size_t) c * N + j] * dir[(size_t) kLayer * N + j];
                worst = std::fmax(worst, std::fabs(after));
            }
        check(worst < 1e-3, "project s=1 removes refusal component (|h'.v| < 1e-3)");
    }

    // 3. unsteered layer untouched
    std::memcpy(bR.ptr, R.data(), R.size() * sizeof(float));
    run_cvec(0, kOff, false);
    check(std::memcmp(bR.ptr, R.data(), R.size() * sizeof(float)) == 0, "unsteered layer untouched");

    // 4. switched off (*on == 0), no write -> R bitwise unchanged
    *bon.as<int>() = 0;
    std::memcpy(bR.ptr, R.data(), R.size() * sizeof(float));
    run_cvec(0, kLayer, false);
    check(std::memcmp(bR.ptr, R.data(), R.size() * sizeof(float)) == 0, "off, no write: R bitwise unchanged");

    // 5. switched off (*on == 0), WITH write -> bitwise identical to gr_norm folded residual write
    mtl::Buffer bR_gr = alloc_up(R);
    {
        GrArgs ga{N, HC, 256, T, 1u, 1e-6f};
        mtl::Dispatch d;
        d.p = &pg;
        d.args = {mtl::Arg::B(bR_gr), mtl::Arg::B(bbo), mtl::Arg::B(binj), mtl::Arg::B(bwn),
                  mtl::Arg::B(bxn), mtl::Arg::V(ga)};
        d.grid[0] = HC;
        d.grid[1] = T;
        d.tg[0] = 256;
        cx.run({d});
    }
    std::memcpy(bR.ptr, R.data(), R.size() * sizeof(float));
    run_cvec(0, kLayer, true);
    check(std::memcmp(bR.ptr, bR_gr.ptr, R.size() * sizeof(float)) == 0,
          "off, pending write: bitwise identical to gr_norm");

    // 6. switched on (*on == 1), WITH write -> folded write then projection
    *bon.as<int>() = 1;
    std::memcpy(bR.ptr, R.data(), R.size() * sizeof(float));
    run_cvec(0, kLayer, true);
    {
        const float* base = bR_gr.as<float>();
        const float* got = bR.as<float>();
        double worst = 0.0;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < HC; ++c) {
                const float* h = base + (size_t) t * D + (size_t) c * N;
                const float* v = dir.data() + (size_t) kLayer * N;
                double dot = 0.0;
                for (uint32_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (uint32_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(got[(size_t) t * D + (size_t) c * N + j] - (h[j] - dot * v[j])));
            }
        check(worst < 1e-4, "on, pending write: write followed by projection");
    }

    // 7. add mode (mode == 1): h + d
    std::memcpy(bR.ptr, R.data(), R.size() * sizeof(float));
    run_cvec(1, kLayer, false);
    {
        const float* got = bR.as<float>();
        double worst = 0.0;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < HC; ++c)
                for (uint32_t j = 0; j < N; ++j) {
                    const double want = (double) R[(size_t) t * D + (size_t) c * N + j] + dir[(size_t) kLayer * N + j];
                    worst = std::fmax(worst, std::fabs(got[(size_t) t * D + (size_t) c * N + j] - want));
                }
        check(worst < 1e-5, "add mode matches h + d");
    }

    cx.free(bR); cx.free(bdir); cx.free(bs); cx.free(bbo); cx.free(binj); cx.free(bwn); cx.free(bxn); cx.free(bon); cx.free(bR_gr);
}

}  // namespace

int main() {
    mtl::Context cx;
    const std::string here = __FILE__;
    const std::string msl = here.substr(0, here.rfind('/')) + "/../src/engine/msl/cvec.metal";
    const int lib_cvec = cx.compile({msl}, "#define NO_GGML_COMMON 1\n");
    const int lib_gr = cx.compile({"quant.metal", "units.metal", "gr.metal"});
    if (lib_cvec < 0 || lib_gr < 0) {
        std::printf("FAIL shaders did not compile (cvec=%d gr=%d)\n", lib_cvec, lib_gr);
        return 1;
    }
    run_shape(cx, lib_cvec, lib_gr, 2048);  // q4_lite
    run_shape(cx, lib_cvec, lib_gr, 2560);  // flash_next
    std::printf("%s\n", g_fail == 0 ? "ALL PASS" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
