// engine/metal/kernels/dory.metal - Standalone Metal 4 kernels for NVIDIA-Nemotron-Labs-Dory2.0-4B.
// Compiled after quant.metal, units.metal, mma.metal (never alters shared .metal files).
// Implements:
//   - Token embedding lookup (F32, BF16, Q8_0, Q4_K, Q6_K)
//   - RMSNorm + optional loop conditioning (scale/shift) with dual FP32 + FP16 emit
//   - Elementwise & loop seam ops: add, add_bias, gate_add, mul_vec, entry_cond, state_update, relu2
//   - Rectangular Gated DeltaProduct (GDP): conv1d+silu [v,k,q], register-resident step (hk=8, hv=96, sk=64, sv=32, m=3),
//     gating BEFORE 8-group 384-dim RMSNorm * ssm_norm
//   - NoPE GQA-3 FP16 Full Attention (decode, split-K decode, tiled simdgroup_half8x8 BQ=16 prefill)
//   - GPU argmax

#include <metal_simdgroup_matrix>

// ---- 1. Embedding lookup -------------------------------------------------------------------------------------------
template <int F>
kernel void dory_embed(device const uchar* W [[buffer(0)]],
                       device const int* toks [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant uint4& a [[buffer(3)]], // x=n_embd, y=row_bytes, z=T
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    if (t >= a.z) return;
    const uint n = a.x;
    const uint rb = a.y;
    const int tok = max(0, toks[t]);
    device const uchar* row = W + ulong(tok) * ulong(rb);
    device float* dst = out + ulong(t) * ulong(n);
    constexpr int UNIT = fmt<F>::UNIT;
    constexpr int UPB = fmt<F>::QK / UNIT;
    const int n_units = int(n) / UNIT;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int u = int(tid); u < n_units; u += 128) {
        const int k0 = (u * UNIT) / 128 * 128;
        float w[UNIT];
        int p0, p1;
        DW<F>::run(row, u, k0, w, p0, p1, tab);
        device float* o = dst + k0;
        constexpr int H = UNIT / 2;
        for (int j = 0; j < H; ++j) {
            o[p0 + j] = w[j];
            o[p1 + j] = w[H + j];
        }
    }
}
#define DEMB_(F) template [[host_name("dory_embed_" #F)]] kernel decltype(dory_embed<F>) dory_embed<F>;
#define DEMB(F) DEMB_(F)
DEMB(T_F32) DEMB(T_BF16) DEMB(T_Q8_0) DEMB(T_Q4_K) DEMB(T_Q6_K)

// ---- 2. Norms, Conditioning & Elementwise Ops ----------------------------------------------------------------------
struct DoryNormArgs {
    uint n;
    uint T;
    float eps;
    uint has_cond;   // 1: apply scale/shift after norm
    uint emit_f16;   // 0: f32 only, 1: f32 + half (xh)
};

// RMSNorm (+ optional loop scale/shift), grid=(T), tg=(256)
kernel void dory_rms_cond(device const float* x [[buffer(0)]],
                          device const float* norm_w [[buffer(1)]],
                          device const float* scale [[buffer(2)]],
                          device const float* shift [[buffer(3)]],
                          device float* y [[buffer(4)]],
                          device half* yh [[buffer(5)]],
                          constant DoryNormArgs& a [[buffer(6)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    device const float* xr = x + ulong(t) * n;
    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float v = xr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) total += red[k];
    const float inv = rsqrt(total / float(n) + a.eps);

    device float* yr = y + ulong(t) * n;
    device half* yhr = yh + ulong(t) * n;
    for (uint i = tid; i < n; i += 256u) {
        float v = xr[i] * inv * norm_w[i];
        if (a.has_cond) v = fma(v, scale[i], shift[i]);
        yr[i] = v;
        if (a.emit_f16) yhr[i] = half(v);
    }
}

// Entry conditioning for k > 0:
// cur = rms_norm(loop_input, entry_norm, eps) * entry_scale + entry_shift (+ input_h * input_mix if input_mixing)
struct DoryEntryArgs {
    uint n;
    uint T;
    float eps;
    uint input_mixing;
    uint emit_f16;
};
kernel void dory_entry_cond(device const float* loop_in [[buffer(0)]],
                            device const float* input_h [[buffer(1)]],
                            device const float* entry_norm [[buffer(2)]],
                            device const float* entry_scale [[buffer(3)]],
                            device const float* entry_shift [[buffer(4)]],
                            device const float* input_mix [[buffer(5)]],
                            device float* out [[buffer(6)]],
                            device half* out_h [[buffer(7)]],
                            constant DoryEntryArgs& a [[buffer(8)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    device const float* xr = loop_in + ulong(t) * n;
    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        const float v = xr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) total += red[k];
    const float inv = rsqrt(total / float(n) + a.eps);

    device const float* ih = input_h + ulong(t) * n;
    device float* yr = out + ulong(t) * n;
    device half* yhr = out_h + ulong(t) * n;
    for (uint i = tid; i < n; i += 256u) {
        float v = fma(xr[i] * inv * entry_norm[i], entry_scale[i], entry_shift[i]);
        if (a.input_mixing) v = fma(ih[i], input_mix[i], v);
        yr[i] = v;
        if (a.emit_f16) yhr[i] = half(v);
    }
}

// out = a + b (also works for loop_input = state + input_h)
kernel void dory_add(device const float* a [[buffer(0)]],
                     device const float* b [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     constant uint& n [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < n) out[gid] = a[gid] + b[gid];
}

// residual = residual + cur * (has_gate ? gate[i % dim] : 1.0f)
struct DoryGateAddArgs { uint n; uint dim; uint has_gate; uint emit_f16; };
kernel void dory_gate_add(device float* residual [[buffer(0)]],
                          device const float* cur [[buffer(1)]],
                          device const float* gate [[buffer(2)]],
                          constant DoryGateAddArgs& a [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    float v = cur[gid];
    if (a.has_gate) v *= gate[gid % a.dim];
    residual[gid] += v;
}

// Copy buffer: dst = src (and optional half dst_h)
kernel void dory_copy_f32(device const float* src [[buffer(0)]],
                          device float* dst [[buffer(1)]],
                          constant uint& n [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

// x[t, i] *= vec[i]
kernel void dory_mul_vec(device float* x [[buffer(0)]],
                         device const float* vec [[buffer(1)]],
                         constant uint2& a [[buffer(2)]], // x=total, y=dim
                         uint gid [[thread_position_in_grid]]) {
    if (gid < a.x) x[gid] *= vec[gid % a.y];
}

// Fused: x[t, i] *= vec[i]; xh[t, i] = half(x[t, i])
kernel void dory_mul_vec_f16(device float* x [[buffer(0)]],
                             device half* xh [[buffer(1)]],
                             device const float* vec [[buffer(2)]],
                             constant uint3& a [[buffer(3)]], // x=total, y=dim, z=emit_f16
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= a.x) return;
    const float v = x[gid] * vec[gid % a.y];
    x[gid] = v;
    if (a.z) xh[gid] = half(v);
}

// Fused: out[i] = a[i] + b[i]; out_h[i] = half(out[i])
kernel void dory_add_f16(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         device half* out_h [[buffer(3)]],
                         constant uint2& cfg [[buffer(4)]], // x=total, y=emit_f16
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= cfg.x) return;
    const float v = a[gid] + b[gid];
    out[gid] = v;
    if (cfg.y) out_h[gid] = half(v);
}

// Fused layer boundary: residual += cur * (has_gate ? gate : 1); then RMSNorm(+cond) -> y, yh
struct DoryBoundaryArgs { uint n, T; float eps; uint has_gate, has_cond, emit_f16; };
kernel void dory_gate_add_rms_cond(device float* residual [[buffer(0)]],
                                   device const float* cur [[buffer(1)]],
                                   device const float* gate [[buffer(2)]],
                                   device const float* norm_w [[buffer(3)]],
                                   device const float* scale [[buffer(4)]],
                                   device const float* shift [[buffer(5)]],
                                   device float* y [[buffer(6)]],
                                   device half* yh [[buffer(7)]],
                                   constant DoryBoundaryArgs& a [[buffer(8)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    const ulong off = ulong(t) * n;
    device float* hr = residual + off;
    device const float* cr = cur + off;
    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float c = cr[i];
        if (a.has_gate) c *= gate[i];
        const float h = hr[i] + c;
        hr[i] = h;
        s2 += h * h;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) total += red[k];
    const float inv = rsqrt(total / float(n) + a.eps);

    device float* yr = y + off;
    device half* yhr = yh + off;
    for (uint i = tid; i < n; i += 256u) {
        float v = hr[i] * inv * norm_w[i];
        if (a.has_cond) v = fma(v, scale[i], shift[i]);
        yr[i] = v;
        if (a.emit_f16) yhr[i] = half(v);
    }
}

// Adaptive-delta state update:
// beta = sigmoid(su[gid] + su_bias[d]) * alpha_sp[d]
// new_state = state + beta * (cur - state)
// state = state + (new_state - state) * exit_gate[d]
// Notice mathematically: state += (exit_gate * beta) * (cur - state)!
kernel void dory_state_update(device float* state [[buffer(0)]],
                              device const float* cur [[buffer(1)]],
                              device const float* su [[buffer(2)]],
                              device const float* su_bias [[buffer(3)]],
                              device const float* alpha_sp [[buffer(4)]],
                              device const float* exit_gate [[buffer(5)]],
                              constant uint2& a [[buffer(6)]], // x=total, y=dim
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= a.x) return;
    const uint d = gid % a.y;
    const float s = state[gid];
    const float sig = 1.0f / (1.0f + exp(-(su[gid] + su_bias[d])));
    const float beta = sig * alpha_sp[d];
    const float new_s = fma(beta, cur[gid] - s, s);
    state[gid] = fma(new_s - s, exit_gate[d], s);
}

// Squared-ReLU with optional FP16 emit
kernel void dory_relu2(device float* x [[buffer(0)]],
                       device half* xh [[buffer(1)]],
                       constant uint2& a [[buffer(2)]], // x=total, y=emit_f16
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= a.x) return;
    const float v = max(0.0f, x[gid]);
    const float r = v * v;
    x[gid] = r;
    if (a.y) xh[gid] = half(r);
}

// Float -> Half conversion
kernel void dory_f32_to_f16(device const float* x [[buffer(0)]],
                            device half* xh [[buffer(1)]],
                            constant uint& n [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < n) xh[gid] = half(x[gid]);
}

// Add broadcast bias (for state_update if used standalone)
kernel void dory_add_bias_vec(device float* x [[buffer(0)]],
                              device const float* b [[buffer(1)]],
                              constant uint2& a [[buffer(2)]], // x=total, y=dim
                              uint gid [[thread_position_in_grid]]) {
    if (gid < a.x) x[gid] += b[gid % a.y];
}

// ---- 3. Rectangular Gated DeltaProduct (Dory 2.0) ------------------------------------------------------------------
// CRITICAL ORDER: mixed = concat(v, k, q) -> v:[0, m*vd), k:[m*vd, m*(vd+kd)), q:[m*(vd+kd), cd)
// Depthwise causal conv1d (d_conv=4) + SiLU. conv_state: [3, cd] (oldest..newest).
struct DoryConvArgs {
    uint C;      // cd = 11264
    uint T;
    uint dv;     // m * vd = 9216
    uint dk;     // m * kd = 1536
    uint dq;     // kd = 512
    uint commit;
};
kernel void dory_gdp_conv_silu(device const float* v [[buffer(0)]],        // [T, dv]
                               device const float* k [[buffer(1)]],        // [T, dk]
                               device const float* q [[buffer(2)]],        // [T, dq]
                               device const float* conv_w [[buffer(3)]],   // [C, 4]
                               device float* conv_state [[buffer(4)]],     // [3, C]
                               device float* out [[buffer(5)]],            // [T, C]
                               constant DoryConvArgs& a [[buffer(6)]],
                               uint c [[thread_position_in_grid]]) {
    if (c >= a.C) return;
    float s0 = conv_state[c];
    float s1 = conv_state[a.C + c];
    float s2 = conv_state[2u * a.C + c];
    device const float* w = conv_w + ulong(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint t = 0; t < a.T; ++t) {
        float x;
        if (c < a.dv) x = v[ulong(t) * ulong(a.dv) + ulong(c)];
        else if (c < a.dv + a.dk) x = k[ulong(t) * ulong(a.dk) + ulong(c - a.dv)];
        else x = q[ulong(t) * ulong(a.dq) + ulong(c - a.dv - a.dk)];
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        out[ulong(t) * ulong(a.C) + ulong(c)] = y / (1.0f + exp(-y));
        s0 = s1; s1 = s2; s2 = x;
    }
    if (a.commit) {
        conv_state[c] = s0;
        conv_state[a.C + c] = s1;
        conv_state[2u * a.C + c] = s2;
    }
}

// Register-resident rectangular GDP recurrence:
// hk=8, hv=96 (group = hv/hk = 12, so kh = h / 12), sk=64, sv=32, m=3.
// State layout: S[hv=96, sv=32, sk=64] (contiguous rows of sk=64 floats).
// Grid: (hv=96, 1, 1), TG: (128, 1, 1) = 4 simdgroups, 8 rows of sv=32 per simdgroup,
// each lane holds 2 floats of sk=64 (float2 sreg[8] = 16 regs/thread -> ZERO spill!).
struct DoryGdpArgs {
    uint H;          // hv = 96
    uint HK;         // hk = 8
    uint SK;         // sk = 64
    uint SV;         // sv = 32
    uint M;          // m = 3
    uint C;          // cd = 11264
    uint T;
    uint commit;
    float l2_eps;    // 1e-6
    float out_scale; // 1.0f / sqrt(64.0f) = 0.125f
};
kernel void dory_gdp_step(device const float* mixed [[buffer(0)]],      // [T, C]
                          device const float* alpha_raw [[buffer(1)]],  // [T, H]
                          device const float* beta_raw [[buffer(2)]],   // [T, M*H] (layout [t, s, h])
                          device const float* ssm_a [[buffer(3)]],      // [H]
                          device const float* ssm_dt_b [[buffer(4)]],   // [H]
                          device float* state [[buffer(5)]],            // [H, SV, SK]
                          device float* out [[buffer(6)]],              // [T, H, SV]
                          constant DoryGdpArgs& a [[buffer(7)]],
                          uint h [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31u;
    const uint sid = tid >> 5u; // 0..3 -> 8 rows of SV=32 per simdgroup
    const uint kh = h / (a.H / a.HK); // grouped head mapping (h / 12)
    const uint k0 = lane * 2u;

    const uint vd = a.H * a.SV;        // 3072
    const uint kd = a.HK * a.SK;       // 512
    const uint k_base = a.M * vd;      // 9216
    const uint q_base = a.M * (vd + kd); // 10752

    threadgroup float q_sh[64];
    threadgroup float k_sh[3 * 64];
    threadgroup float v_sh[3 * 32];
    threadgroup float beta_sh[3];
    threadgroup float decay_sh;

    device float* Sh = state + ulong(h) * ulong(a.SV) * ulong(a.SK);
    float2 sreg[8];
    #pragma unroll
    for (uint ri = 0; ri < 8u; ++ri) {
        const uint row = sid * 8u + ri;
        sreg[ri] = *(device const float2*)(Sh + ulong(row) * ulong(a.SK) + k0);
    }

    const float a_h = ssm_a[h];
    const float dt_b = ssm_dt_b[h];

    for (uint t = 0; t < a.T; ++t) {
        device const float* mt = mixed + ulong(t) * ulong(a.C);
        if (tid < a.SK) q_sh[tid] = mt[q_base + kh * a.SK + tid];
        for (uint s = 0; s < a.M; ++s) {
            if (tid < a.SK) k_sh[s * 64u + tid] = mt[k_base + s * kd + kh * a.SK + tid];
            if (tid < a.SV) v_sh[s * 32u + tid] = mt[s * vd + h * a.SV + tid];
        }
        if (tid == 0) {
            const float ar = alpha_raw[ulong(t) * ulong(a.H) + h] + dt_b;
            const float sp = (ar > 20.0f) ? ar : log(1.0f + exp(ar));
            decay_sh = exp(sp * a_h);
            for (uint s = 0; s < a.M; ++s) {
                const float br = beta_raw[ulong(t) * ulong(a.M * a.H) + ulong(s) * ulong(a.H) + h];
                beta_sh[s] = 1.0f / (1.0f + exp(-br));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // L2-normalize q (sid==0) and k[0..2] (sid==1..3) matching ggml_l2_norm: x / max(sqrt(sum(x^2)), eps)
        if (sid == 0) {
            float2 x = ((threadgroup const float2*)q_sh)[lane];
            float n2 = simd_sum(dot(x, x));
            float inv = 1.0f / max(sqrt(n2), a.l2_eps);
            ((threadgroup float2*)q_sh)[lane] = x * inv;
        } else if (sid <= a.M) {
            const uint s = sid - 1u;
            float2 x = ((threadgroup const float2*)(k_sh + s * 64u))[lane];
            float n2 = simd_sum(dot(x, x));
            float inv = 1.0f / max(sqrt(n2), a.l2_eps);
            ((threadgroup float2*)(k_sh + s * 64u))[lane] = x * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply decay ONCE before Householder step s = 0 (g=0 for s=1..m-1)
        const float dec = decay_sh;
        #pragma unroll
        for (uint ri = 0; ri < 8u; ++ri) sreg[ri] *= dec;

        // Householder steps s = 0..M-1
        for (uint s = 0; s < a.M; ++s) {
            const float2 kv = ((threadgroup const float2*)(k_sh + s * 64u))[lane];
            const float bs = beta_sh[s];
            #pragma unroll
            for (uint ri = 0; ri < 8u; ++ri) {
                const uint row = sid * 8u + ri;
                const float vhat = simd_sum(dot(sreg[ri], kv));
                const float delta = (v_sh[s * 32u + row] - vhat) * bs;
                sreg[ri] = fma(kv, delta, sreg[ri]);
            }
        }

        // Read output ONCE after step s = M-1
        const float2 qv = ((threadgroup const float2*)q_sh)[lane];
        device float* o_tok = out + ulong(t) * ulong(vd) + ulong(h) * ulong(a.SV);
        #pragma unroll
        for (uint ri = 0; ri < 8u; ++ri) {
            const uint row = sid * 8u + ri;
            const float y = simd_sum(dot(sreg[ri], qv)) * a.out_scale;
            if (lane == 0) o_tok[row] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.commit) {
        #pragma unroll
        for (uint ri = 0; ri < 8u; ++ri) {
            const uint row = sid * 8u + ri;
            *(device float2*)(Sh + ulong(row) * ulong(a.SK) + k0) = sreg[ri];
        }
    }
}

// Post-GDP gating BEFORE 8-group RMSNorm:
//   u = out * silu(z)
//   reshape [T, hk=8, gdim=384], RMSNorm(eps) over each 384-element group
//   multiply elementwise by ssm_norm[3072]
// Grid: (T, hk=8), TG: (128, 1, 1)
struct DoryGdpNormArgs { uint vd; uint hk; uint gdim; float eps; uint emit_f16; };
kernel void dory_gdp_gate_norm(device const float* y_in [[buffer(0)]],
                               device const float* z [[buffer(1)]],
                               device const float* ssm_norm [[buffer(2)]],
                               device float* out [[buffer(3)]],
                               device half* out_h [[buffer(4)]],
                               constant DoryGdpNormArgs& a [[buffer(5)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint g = tg.y;
    const uint base = g * a.gdim;
    const ulong off = ulong(t) * ulong(a.vd) + ulong(base);
    float vals[4]; // gdim = 384, tg = 128 -> 3 elements per thread
    float s2 = 0.0f;
    for (uint i = 0; i < 3u; ++i) {
        const uint idx = tid + i * 128u;
        const float zv = z[off + idx];
        const float u = y_in[off + idx] * (zv / (1.0f + exp(-zv)));
        vals[i] = u;
        s2 += u * u;
    }
    s2 = simd_sum(s2);
    threadgroup float red[4];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(a.gdim) + a.eps);
    for (uint i = 0; i < 3u; ++i) {
        const uint idx = tid + i * 128u;
        const float v = vals[i] * inv * ssm_norm[base + idx];
        out[off + idx] = v;
        if (a.emit_f16) out_h[off + idx] = half(v);
    }
}

// ---- 4. NoPE Full Attention (FP16 KV cache, n_head=24, n_head_kv=8, D=128) -----------------------------------------
struct DoryKvArgs { uint n_head_kv; uint head_dim; uint pos0; uint T; };
kernel void dory_kv_store_f16(device const float* K [[buffer(0)]],
                              device const float* V [[buffer(1)]],
                              device half* K_cache [[buffer(2)]],
                              device half* V_cache [[buffer(3)]],
                              constant DoryKvArgs& a [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint kvh = tg.y;
    const uint D = a.head_dim;
    const uint stride = a.n_head_kv * D;
    const ulong src_off = ulong(t) * stride + ulong(kvh) * D;
    const ulong dst_off = ulong(a.pos0 + t) * stride + ulong(kvh) * D;
    for (uint d = tid; d < D; d += 32u) {
        K_cache[dst_off + d] = half(K[src_off + d]);
        V_cache[dst_off + d] = half(V[src_off + d]);
    }
}

struct DoryAttnArgs { uint n_head; uint n_head_kv; uint head_dim; uint pos0; uint T; uint n_splits; float scale; };

// Decode split-K attention: grid (T, ceil(n_head/4), n_splits), tg (128)
kernel void dory_attn_decode_f16(device const float* Q [[buffer(0)]],
                                 device const half* K_cache [[buffer(1)]],
                                 device const half* V_cache [[buffer(2)]],
                                 device float* part_o [[buffer(3)]],
                                 device float* part_ml [[buffer(4)]],
                                 constant DoryAttnArgs& a [[buffer(5)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint qh = tg.y * 4u + sg;
    const uint sp = tg.z;
    const uint D = a.head_dim;
    if (qh >= a.n_head) return;
    const uint kvh = qh / (a.n_head / a.n_head_kv);
    const uint kv_stride = a.n_head_kv * D;
    const uint total_kv = a.pos0 + t + 1u;
    const uint chunk = (total_kv + a.n_splits - 1u) / a.n_splits;
    const uint p_beg = sp * chunk;
    const uint p_end = min(total_kv, p_beg + chunk);

    device float* od = part_o + ((ulong(t) * a.n_splits + sp) * a.n_head + qh) * D;
    device float* ml = part_ml + ((ulong(t) * a.n_splits + sp) * a.n_head + qh) * 2u;
    if (p_beg >= p_end) {
        if (lane == 0) { ml[0] = -INFINITY; ml[1] = 0.0f; }
        od[lane] = od[lane + 32u] = od[lane + 64u] = od[lane + 96u] = 0.0f;
        return;
    }

    device const float* qr = Q + ulong(t) * (a.n_head * D) + qh * D;
    const float q0 = qr[lane] * a.scale;
    const float q1 = qr[lane + 32u] * a.scale;
    const float q2 = qr[lane + 64u] * a.scale;
    const float q3 = qr[lane + 96u] * a.scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    device const half* kp = K_cache + ulong(p_beg) * kv_stride + kvh * D;
    device const half* vp = V_cache + ulong(p_beg) * kv_stride + kvh * D;
    for (uint p = p_beg; p < p_end; ++p, kp += kv_stride, vp += kv_stride) {
        float dot = simd_sum(q0 * float(kp[lane]) + q1 * float(kp[lane + 32u]) +
                             q2 * float(kp[lane + 64u]) + q3 * float(kp[lane + 96u]));
        const float nm = max(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - nm);
        const float beta = exp(dot - nm);
        l = l * alpha + beta;
        o0 = o0 * alpha + beta * float(vp[lane]);
        o1 = o1 * alpha + beta * float(vp[lane + 32u]);
        o2 = o2 * alpha + beta * float(vp[lane + 64u]);
        o3 = o3 * alpha + beta * float(vp[lane + 96u]);
        m = nm;
    }
    od[lane] = o0; od[lane + 32u] = o1; od[lane + 64u] = o2; od[lane + 96u] = o3;
    if (lane == 0) { ml[0] = m; ml[1] = l; }
}

// Merge Split-K partials: grid (T, n_head), tg (32)
kernel void dory_attn_reduce(device const float* part_o [[buffer(0)]],
                             device const float* part_ml [[buffer(1)]],
                             device float* O [[buffer(2)]],
                             device half* Oh [[buffer(3)]],
                             constant DoryAttnArgs& a [[buffer(4)]],
                             constant uint& emit_f16 [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint qh = tg.y;
    const uint D = a.head_dim;
    float m = -INFINITY, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint sp = 0; sp < a.n_splits; ++sp) {
        device const float* ml = part_ml + ((ulong(t) * a.n_splits + sp) * a.n_head + qh) * 2u;
        const float ms = ml[0], ls = ml[1];
        if (ls <= 0.0f) continue;
        device const float* po = part_o + ((ulong(t) * a.n_splits + sp) * a.n_head + qh) * D;
        const float nm = max(m, ms);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - nm);
        const float beta = exp(ms - nm);
        l = l * alpha + ls * beta;
        o0 = o0 * alpha + po[lane] * beta;
        o1 = o1 * alpha + po[lane + 32u] * beta;
        o2 = o2 * alpha + po[lane + 64u] * beta;
        o3 = o3 * alpha + po[lane + 96u] * beta;
        m = nm;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const ulong off = ulong(t) * (a.n_head * D) + ulong(qh) * D;
    const float r0 = o0 * inv_l, r1 = o1 * inv_l, r2 = o2 * inv_l, r3 = o3 * inv_l;
    O[off + lane] = r0; O[off + lane + 32u] = r1; O[off + lane + 64u] = r2; O[off + lane + 96u] = r3;
    if (emit_f16) {
        Oh[off + lane] = half(r0); Oh[off + lane + 32u] = half(r1);
        Oh[off + lane + 64u] = half(r2); Oh[off + lane + 96u] = half(r3);
    }
}

static inline short dory_mma_fm(ushort l) { return short(((l >> 2) & 4) + ((l >> 1) & 3)); }

// Tiled FlashAttention prefill (BQ=16 query tokens x BK=32 KV tokens, 1 Q head per threadgroup).
// 100% simdgroup_half8x8 tile utilization for Dory's GQA-3 (n_head=24, n_head_kv=8, D=128).
// Grid: (ceil(T/16), n_head), TG: (128, 1, 1) = 4 simdgroups, ~16.5 KB TG memory.
kernel void dory_attn_prefill_f16(device const float* Q [[buffer(0)]],
                                  device const half* K_cache [[buffer(1)]],
                                  device const half* V_cache [[buffer(2)]],
                                  device float* O [[buffer(3)]],
                                  device half* Oh [[buffer(4)]],
                                  constant DoryAttnArgs& a [[buffer(5)]],
                                  constant uint& emit_f16 [[buffer(6)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    const uint t0 = tg.x * 16u;
    const uint qh = tg.y;
    const uint kvh = qh / (a.n_head / a.n_head_kv);
    const uint kv_stride = a.n_head_kv * 128u;
    const uint t_last = min(t0 + 16u, a.T) - 1u;
    const uint p_end_max = a.pos0 + t_last + 1u;

    threadgroup half Q_tg[16u * 136u];
    threadgroup half KV_tg[32u * 136u];
    threadgroup float S_tg[16u * 32u];
    threadgroup half P_tg[16u * 32u];
    threadgroup float m_tg[16];
    threadgroup float l_tg[16];
    threadgroup float alpha_tg[16];

    // Load Q[t0..t0+15, qh, 0..127] scaled by 1/sqrt(128)
    {
        const uint qr = tid >> 3;           // 0..15
        const uint qc = (tid & 7u) * 16u;   // 0,16..112
        threadgroup half* qdst = Q_tg + qr * 136u + qc;
        if (t0 + qr < a.T) {
            device const float* qsrc = Q + ulong(t0 + qr) * (a.n_head * 128u) + qh * 128u + qc;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                *(threadgroup half4*)(qdst + i * 4) = half4(*(device const float4*)(qsrc + i * 4) * a.scale);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) *(threadgroup half4*)(qdst + i * 4) = half4(0);
        }
        if (tid < 16u) { m_tg[tid] = -INFINITY; l_tg[tid] = 0.0f; alpha_tg[tid] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_blk = uint(sg) >> 1;      // 0 or 1
    const uint col0 = (uint(sg) & 1u) * 16u; // 0 or 16
    const uint col1 = col0 + 8u;
    const uint d_off = (uint(sg) & 1u) * 64u;
    const short fm = dory_mma_fm(lane);

    simdgroup_float8x8 mo[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) mo[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint kv_r = tid >> 2;          // 0..31
    const uint kv_c = (tid & 3u) * 32u;  // 0,32,64,96

    for (uint p0 = 0; p0 < p_end_max; p0 += 32u) {
        const uint p = p0 + kv_r;
        threadgroup half* dst = KV_tg + kv_r * 136u + kv_c;
        if (p < p_end_max) {
            device const half* src = K_cache + ulong(p) * kv_stride + kvh * 128u + kv_c;
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = *(device const half4*)(src + i * 4);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T (16 x 32)
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0; k < 128u; k += 8u) {
            simdgroup_half8x8 mq, mk0, mk1;
            simdgroup_load(mq, Q_tg + row_blk * (8u * 136u) + k, 136u);
            simdgroup_load(mk0, KV_tg + col0 * 136u + k, 136u, ulong2(0, 0), true);
            simdgroup_load(mk1, KV_tg + col1 * 136u + k, 136u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms0, mq, mk0, ms0);
            simdgroup_multiply_accumulate(ms1, mq, mk1, ms1);
        }
        simdgroup_store(ms0, S_tg + row_blk * (8u * 32u) + col0, 32u);
        simdgroup_store(ms1, S_tg + row_blk * (8u * 32u) + col1, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Causal online softmax per row (4 rows per simdgroup)
        for (uint i = 0; i < 4u; ++i) {
            const uint r = sg * 4u + i;
            const uint row_t = t0 + r;
            const uint pos_q = a.pos0 + row_t;
            const bool valid = (row_t < a.T) && (p0 + lane <= pos_q);
            const float s = valid ? S_tg[r * 32u + lane] : -INFINITY;
            const float rmax = simd_max(s);
            const float mo_old = m_tg[r];
            const float nm = max(mo_old, rmax);
            const float alpha = (mo_old == -INFINITY || nm == -INFINITY) ? 0.0f : exp(mo_old - nm);
            const float pv = (valid && nm != -INFINITY) ? exp(s - nm) : 0.0f;
            const float rsum = simd_sum(pv);
            P_tg[r * 32u + lane] = half(pv);
            if (lane == 0) {
                m_tg[r] = nm;
                l_tg[r] = l_tg[r] * alpha + rsum;
                alpha_tg[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V tile [32, 128]
        if (p < p_end_max) {
            device const half* src = V_cache + ulong(p) * kv_stride + kvh * 128u + kv_c;
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = *(device const half4*)(src + i * 4);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = O * alpha + P @ V
        const float a_r = alpha_tg[row_blk * 8u + uint(fm)];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            mo[j].thread_elements()[0] *= a_r;
            mo[j].thread_elements()[1] *= a_r;
        }
        for (uint k = 0; k < 32u; k += 8u) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, P_tg + row_blk * (8u * 32u) + k, 32u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, KV_tg + k * 136u + d_off + uint(j * 8), 136u);
                simdgroup_multiply_accumulate(mo[j], mp, mv, mo[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized outputs for valid rows in [t0..min(t0+16, T))
    const uint r_out = row_blk * 8u + uint(fm);
    const float lg = l_tg[r_out];
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    threadgroup float O_row[16u * 128u];
    const uint o_stride = a.n_head * 128u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mo[j].thread_elements()[0] *= inv_l;
        mo[j].thread_elements()[1] *= inv_l;
        simdgroup_store(mo[j], O_row + row_blk * (8u * 128u) + d_off + uint(j * 8), 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16u * 128u; i += 128u) {
        const uint r = i >> 7;
        const uint d = i & 127u;
        if (t0 + r < a.T) {
            const float v = O_row[i];
            const ulong off = ulong(t0 + r) * o_stride + ulong(qh) * 128u + d;
            O[off] = v;
            if (emit_f16) Oh[off] = half(v);
        }
    }
}

// ---- 5. Fast GPU Argmax --------------------------------------------------------------------------------------------
kernel void dory_argmax_f32(device const float* logits [[buffer(0)]],
                            device int* out [[buffer(1)]],
                            constant uint& V [[buffer(2)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    device const float* row = logits + ulong(tg.x) * V;
    float bv = -INFINITY;
    int bi = 0;
    for (uint i = tid; i < V; i += 256u) {
        const float v = row[i];
        if (v > bv) { bv = v; bi = int(i); }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float rv[8];
    threadgroup int ri[8];
    if (lane == 0) { rv[sg] = bv; ri[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fv = rv[0]; int fi = ri[0];
        for (int k = 1; k < 8; ++k) {
            if (rv[k] > fv || (rv[k] == fv && ri[k] < fi)) { fv = rv[k]; fi = ri[k]; }
        }
        out[tg.x] = fi;
    }
}
