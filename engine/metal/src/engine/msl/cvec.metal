// metal/src/engine/msl/cvec.metal - runtime control vector on the residual stream (include/strata/kernels/cvec.hpp).
//
// After layer l's FFN write, every stream c in [0, hc) of every token t in [0, T) becomes:
//   write (if a.write):  h <- R[t][c] + bo[t] * 2 * sigmoid(inj[t][c] / hc)   (bitwise gr_norm's folded write)
//   project (mode == 0): h <- h - s_l * (h . v_l) * v_l                       (when *on != 0 && s_l != 0)
//   add     (mode == 1): h <- h + v_l                                         (when *on != 0 && s_l != 0)
//
// One threadgroup per (stream c = tg.x, token t = tg.y), 256 threads (8 simdgroups of 32).
// Supports n_embd up to 4096 (MAXK = 16 elements per thread).

#include <metal_stdlib>
using namespace metal;

struct CvecArgs {
    uint mode;     // 0 = project, 1 = add
    uint layer;
    uint n;
    uint hc;
    uint r_ld;
    uint bo_ld;
    uint inj_ld;
    uint write;
};

kernel void cvec_apply(device float* R [[buffer(0)]],
                       device const float* dir [[buffer(1)]],
                       device const float* s_l [[buffer(2)]],
                       device const int* on [[buffer(3)]],
                       device const float* bo [[buffer(4)]],
                       device const float* inj [[buffer(5)]],
                       constant CvecArgs& a [[buffer(6)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int MAXK = 16;
    threadgroup float part[8];
    const uint c = tg.x;
    const uint t = tg.y;
    const uint n = a.n;
    const float s = s_l[a.layer];
    const bool steer = (*on != 0) && (s != 0.0f);
    if (!steer && a.write == 0u) return;

    device float* r = R + (ulong(t) * a.r_ld + ulong(c) * n);
    device const float* v = dir + ulong(a.layer) * n;
    // Bitwise identical to gr.metal's gr_norm folded residual write
    const float w = a.write ? 2.0f / (1.0f + exp(-inj[ulong(t) * a.inj_ld + c] / float(a.hc))) : 0.0f;
    device const float* b = a.write ? (bo + ulong(t) * a.bo_ld) : nullptr;

    float x[MAXK];
    float dot = 0.0f;
    for (int k = 0; k < MAXK; ++k) {
        const uint d = uint(tid) + uint(k) * 256u;
        if (d < n) {
            float xv = r[d];
            if (a.write) xv = fma(b[d], w, xv);
            x[k] = xv;
            if (steer && a.mode == 0u) dot = fma(xv, v[d], dot);
        }
    }
    if (steer && a.mode == 0u) {
        dot = simd_sum(dot);
        if (lane == 0) part[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[i];
        dot = tot * s;
    }
    for (int k = 0; k < MAXK; ++k) {
        const uint d = uint(tid) + uint(k) * 256u;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = (a.mode == 0u) ? fma(-dot, v[d], xv) : (xv + v[d]);
            r[d] = xv;
        }
    }
}
