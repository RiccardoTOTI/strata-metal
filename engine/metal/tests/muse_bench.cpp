// engine/metal/tests/muse_bench.cpp - Benchmark & parity check muse_mma_sb256 vs muse_mma_reg on M4 Pro.
#include "mtl_rt.h"
#include "ref_quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct MuseRegArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };

static inline uint16_t f32_to_f16(float x) {
    _Float16 h = (_Float16)x;
    uint16_t u; std::memcpy(&u, &h, 2); return u;
}

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "mma.metal", "muse.metal"},
                               "#define STRATA_METAL_F16 1\n");
    std::printf("muse_bench (muse_mma_sb256 vs muse_mma_reg) on %s\n", cx.device_name().c_str());

    // 1. Parity check all 4 types for T=7 (sb256 with half X)
    ref::Rng rng(777);
    for (int type : {ref::Q4_K, ref::Q5_K, ref::IQ3_S, ref::IQ3_XXS}) {
        const uint32_t K = 512, N = 96, T = 7;
        const uint32_t rb = (uint32_t)ref::row_bytes(type, (int)K);
        auto bW = cx.alloc(N * rb);
        auto bX = cx.alloc(8 * K * 4);
        auto bXh = cx.alloc(8 * K * 2);
        auto bY = cx.alloc(8 * N * 4);
        ref::random_blocks(type, bW.as<uint8_t>(), (int)N, (int)K, 42 + type, 0.05f);
        for (uint32_t i = 0; i < T * K; ++i) {
            float v = rng.sym();
            bX.as<float>()[i] = v;
            bXh.as<uint16_t>()[i] = f32_to_f16(v);
        }
        std::vector<float> wf(N * K);
        for (uint32_t r = 0; r < N; ++r) ref::dequant(type, bW.as<uint8_t>() + r * rb, wf.data() + r * K, K);

        mtl::Constants c; c.b(23, true);
        auto p = cx.pipeline(lib, "muse_mma_sb256_" + std::to_string(type) + "_2_4", c);
        MuseRegArgs a{K, N, T, rb, K, N};
        cx.run({{&p, {mtl::Arg::B(bW), mtl::Arg::B(bXh), mtl::Arg::B(bY), mtl::Arg::V(a)},
                 {(N + 63) / 64, 1, 1}, {128, 1, 1}}});
        float mx = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += (double)wf[r * K + k] * bX.as<float>()[t * K + k];
                mx = std::max(mx, std::fabs(bY.as<float>()[t * N + r] - (float)acc));
            }
        }
        std::printf("  [PARITY] muse_mma_sb256_%2d_2_4   max_err=%.3e\n", type, mx);
    }

    // 2. Speed benchmark on exact Muse-Glimmer shapes (incl. wk_q4k small-N)
    struct Shape { const char* name; uint32_t K, N; int type; int reg_nt, reg_nsg; };
    const Shape shapes[] = {
        {"ffn_gate_iq3s",   6656,  19968, ref::IQ3_S,   4, 4},
        {"ffn_down_iq3s",  19968,   6656, ref::IQ3_S,   2, 4},
        {"ffn_gate_q4k",    6656,  19968, ref::Q4_K,    2, 2},
        {"ffn_down_q4k",   19968,   6656, ref::Q4_K,    2, 4},
        {"ffn_gate_iq3xxs", 6656,  19968, ref::IQ3_XXS, 4, 4},
        {"attn_q_q4k",      6656,   4096, ref::Q4_K,    2, 4},
        {"attn_o_iq3s",     4096,   6656, ref::IQ3_S,   4, 4},
        {"wk_q4k",          6656,    256, ref::Q4_K,    2, 4},
        {"lm_head_q4k",     6656, 202048, ref::Q4_K,    2, 4},
    };
    const uint32_t max_k = 19968, max_n = 202048;
    auto bW = cx.alloc(max_n * ref::row_bytes(ref::Q4_K, max_k));
    auto bX = cx.alloc(8 * max_k * 4);
    auto bXh = cx.alloc(8 * max_k * 2);
    auto bY = cx.alloc(8 * max_n * 4);
    std::memset(bW.ptr, 0x3C, 64 * 1024 * 1024);

    struct Cfg { int nt, nsg; };
    const Cfg sb_cfgs[] = {{1,1}, {2,1}, {1,2}, {2,2}, {4,2}, {1,4}, {2,4}, {4,4}};
    for (const auto& s : shapes) {
        const uint32_t rb = (uint32_t)ref::row_bytes(s.type, (int)s.K);
        const double w_gb = (double)s.N * rb / 1e9;
        std::printf("\n=== %s (%ux%u, %.1f MB) ===\n", s.name, s.K, s.N, w_gb * 1e3);
        for (int ntok : {6, 7}) {
            mtl::Constants c; c.b(23, true);
            const std::string rfn = "muse_mma_reg_" + std::to_string(s.type) + "_" +
                                    std::to_string(s.reg_nt) + "_" + std::to_string(s.reg_nsg);
            auto rp = cx.pipeline(lib, rfn, c);
            MuseRegArgs a{s.K, s.N, (uint32_t)ntok, rb, s.K, s.N};
            const uint32_t rrpt = (uint32_t)(8 * s.reg_nt);
            mtl::Dispatch rd{&rp, {mtl::Arg::B(bW), mtl::Arg::B(bX), mtl::Arg::B(bY), mtl::Arg::V(a)},
                             {(s.N + rrpt - 1) / rrpt, 1, 1}, {(uint32_t)(s.reg_nsg * 32), 1, 1}};
            cx.run({rd}, 2);
            double rms = cx.run({rd}, 8) * 1000.0 / 8.0;
            std::printf("  T=%d [BASE] %-24s %6.3f ms  %6.1f GB/s\n", ntok, rfn.c_str(), rms, w_gb / (rms / 1000.0));

            double best_ms = 1e30;
            std::string best_fn;
            for (const auto& cg : sb_cfgs) {
                const std::string fn = "muse_mma_sb256_" + std::to_string(s.type) + "_" +
                                       std::to_string(cg.nt) + "_" + std::to_string(cg.nsg);
                auto p = cx.pipeline(lib, fn, c);
                const uint32_t rpt = (uint32_t)(8 * cg.nt * cg.nsg);
                mtl::Dispatch d{&p, {mtl::Arg::B(bW), mtl::Arg::B(bXh), mtl::Arg::B(bY), mtl::Arg::V(a)},
                                {(s.N + rpt - 1) / rpt, 1, 1}, {(uint32_t)(cg.nsg * 32), 1, 1}};
                cx.run({d}, 2);
                double ms = cx.run({d}, 8) * 1000.0 / 8.0;
                if (ms < best_ms) { best_ms = ms; best_fn = fn; }
                std::printf("  T=%d        %-24s %6.3f ms  %6.1f GB/s\n", ntok, fn.c_str(), ms, w_gb / (ms / 1000.0));
            }
            std::printf("  --> WINNER T=%d: %s  %.3f ms (%.1f GB/s, %.2fx vs reg)\n",
                        ntok, best_fn.c_str(), best_ms, w_gb / (best_ms / 1000.0), rms / best_ms);
        }
    }
    return 0;
}
