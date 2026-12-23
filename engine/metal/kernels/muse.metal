// engine/metal/kernels/muse.metal - Standalone Metal 4 kernels for Muse-Glimmer-1.5-30B + DFlash-2.
// Compiled after quant.metal, units.metal, mma.metal, dense_mm.metal, gemv.metal (with STRATA_METAL_F16=1).
// ZERO modifications to any shared .metal file.

// ---- 1. Embedding lookup (with optional unweighted RMSNorm for Muse-Glimmer target) ------------------------------

template <int F>
kernel void muse_embed(device const uchar* W [[buffer(0)]], device const int* toks [[buffer(1)]],
                       device float* out [[buffer(2)]], constant uint4& a [[buffer(3)]], // x=n_embd, y=row_bytes, z=do_norm, w=T
                       constant float& eps [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, H = UNIT / 2;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = tg.x;
    const uint n = a.x;
    const uint rb = a.y;
    const bool do_norm = (a.z != 0);
    const int tok = toks[t];
    device const uchar* row = W + ulong(max(tok, 0)) * rb;
    device float* o = out + ulong(t) * n;

    const int n_units = int(n) / UNIT;
    float sum2 = 0.0f;
    for (int u = int(tid); u < n_units; u += 128) {
        const int k0 = (u * UNIT) / 128 * 128;
        float w[UNIT];
        int p0, p1;
        DW<F>::run(row, u, k0, w, p0, p1, tab);
        for (int j = 0; j < H; ++j) {
            o[k0 + p0 + j] = w[j];
            o[k0 + p1 + j] = w[H + j];
            sum2 += w[j] * w[j] + w[H + j] * w[H + j];
        }
    }
    if (!do_norm) return;

    sum2 = simd_sum(sum2);
    threadgroup float red[4];
    if (lane == 0) red[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) red[0] = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(n) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = red[0];
    for (uint i = tid; i < n; i += 128) o[i] *= sc;
}

#define ME_(F) template [[host_name("muse_embed_" #F)]] kernel decltype(muse_embed<F>) muse_embed<F>;
#define ME(F) ME_(F)
ME(T_Q4_K) ME(T_Q5_K) ME(T_Q6_K) ME(T_Q8_0) ME(T_IQ3_XXS) ME(T_IQ3_S) ME(T_BF16) ME(T_F32)

// ---- 2. RMSNorm + fused xprep (fp32 + s16 + xh16 raw & k-quant planes) + fused post_norm/res_add ------------------

struct MuseNormArgs {
    uint n;
    uint T;
    float eps;
    uint xp_plane; // floats/halves per prepared plane (T * n, or max_t * n)
};

// General RMSNorm: y[t, i] = x[t, i] * rsqrt(mean(x^2) + eps) * (w ? w[i] : 1)
kernel void muse_rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          device float* y [[buffer(2)]], constant MuseNormArgs& a [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    device const float* xr = x + ulong(t) * n;
    device float* yr = y + ulong(t) * n;
    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = xr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = red[0];
    for (uint i = tid; i < n; i += 256) yr[i] = xr[i] * sc * w[i];
}

// Fused RMSNorm -> fp32 out + half raw plane + half k-quant plane + s16 sums (exact match to units.metal X16<Q4_K/Q5_K/IQ3_*>)
// Layout of xp_buf:
//   [0, xp_plane) floats: s16 sums? NO -> keep simple fixed layout:
//   xh_raw: [0, xp_plane) half
//   xh_kq:  [xp_plane, 2 * xp_plane) half
//   s16:    float buffer separate (buffer(4))
//   y_f32:  optional float buffer (buffer(2))
// One TG (256 threads) per token.
kernel void muse_rms_norm_xprep(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                                device float* y [[buffer(2)]], device half* xh [[buffer(3)]],
                                device float* s16 [[buffer(4)]], constant MuseNormArgs& a [[buffer(5)]],
                                uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    const uint s16n = n >> 4;
    device const float* xr = x + ulong(t) * n;
    device float* yr = y + ulong(t) * n;
    device half* hr = xh + ulong(t) * n;
    device half* hk = xh + a.xp_plane + ulong(t) * n;
    device float* sr = s16 + ulong(t) * s16n;

    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = xr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = red[0];

    // Write y, xh_raw, xh_kq and compute per-16 sums (half-simdgroup = 16 lanes = 1 group of 16)
    const uint base_tid = tid & ~15u;
    const uint sub = tid & 15u;
    for (uint g = base_tid; g < n; g += 256) {
        const uint idx = g + sub;
        const float v = xr[idx] * sc * w[idx];
        yr[idx] = v;
        hr[idx] = half(v);
        hk[idx] = half((sub & 1u) ? v * 0.00390625f : v);
        // Reduce across 16 consecutive lanes (0..15 or 16..31)
        float ps = v;
        ps += simd_shuffle_xor(ps, 8);
        ps += simd_shuffle_xor(ps, 4);
        ps += simd_shuffle_xor(ps, 2);
        ps += simd_shuffle_xor(ps, 1);
        if (sub == 0) sr[idx >> 4] = ps;
    }
}

// Fused RMSNorm -> fp16 matrix operand (for prefill gemm_f16)
kernel void muse_rms_norm_f16(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                              device float* y [[buffer(2)]], device half* yh [[buffer(3)]],
                              constant MuseNormArgs& a [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    device const float* xr = x + ulong(t) * n;
    device float* yr = y + ulong(t) * n;
    device half* hr = yh + ulong(t) * n;
    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = xr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = red[0];
    for (uint i = tid; i < n; i += 256) {
        const float v = xr[i] * sc * w[i];
        yr[i] = v;
        hr[i] = half(v);
    }
}

// Standalone xprep forMuse (writes fp32 y? no, reads fp32 x and writes xh_raw, xh_kq, s16)
kernel void muse_xprep_f16(device const float* x [[buffer(0)]], device half* xh [[buffer(1)]],
                           device float* s16 [[buffer(2)]], constant MuseNormArgs& a [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    const uint s16n = n >> 4;
    device const float* xr = x + ulong(t) * n;
    device half* hr = xh + ulong(t) * n;
    device half* hk = xh + a.xp_plane + ulong(t) * n;
    device float* sr = s16 + ulong(t) * s16n;
    const uint base_tid = tid & ~15u;
    const uint sub = tid & 15u;
    for (uint g = base_tid; g < n; g += 256) {
        const uint idx = g + sub;
        const float v = xr[idx];
        hr[idx] = half(v);
        hk[idx] = half((sub & 1u) ? v * 0.00390625f : v);
        float ps = v;
        ps += simd_shuffle_xor(ps, 8);
        ps += simd_shuffle_xor(ps, 4);
        ps += simd_shuffle_xor(ps, 2);
        ps += simd_shuffle_xor(ps, 1);
        if (sub == 0) sr[idx >> 4] = ps;
    }
}

// Fused post-norm + residual add: res[t, i] += rms_norm(cur[t], w_post, eps_post)[i]
kernel void muse_post_norm_res_add(device const float* cur [[buffer(0)]], device const float* w_post [[buffer(1)]],
                                   device float* res [[buffer(2)]], constant MuseNormArgs& a [[buffer(3)]],
                                   uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    device const float* cr = cur + ulong(t) * n;
    device float* rr = res + ulong(t) * n;
    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = cr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = red[0];
    for (uint i = tid; i < n; i += 256) rr[i] += cr[i] * sc * w_post[i];
}

// Fused layer boundary: res += rms_norm(cur, w_post, eps_post); y = rms_norm(res, w_next, eps_next) + xh_raw + xh_kq + s16!
struct MuseBoundaryArgs {
    uint n;
    uint T;
    float eps_post;
    float eps_next;
    uint xp_plane;
    uint emit_f16; // 0: xh_raw+xh_kq+s16 (gemv16), 1: only xh_raw (gemm_f16)
};

kernel void muse_post_norm_add_next_xprep(device const float* cur [[buffer(0)]], device const float* w_post [[buffer(1)]],
                                          device float* res [[buffer(2)]], device const float* w_next [[buffer(3)]],
                                          device float* y [[buffer(4)]], device half* xh [[buffer(5)]],
                                          device float* s16 [[buffer(6)]], constant MuseBoundaryArgs& a [[buffer(7)]],
                                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    const uint s16n = n >> 4;
    device const float* cr = cur + ulong(t) * n;
    device float* rr = res + ulong(t) * n;
    device float* yr = y + ulong(t) * n;
    device half* hr = xh + ulong(t) * n;
    device half* hk = xh + a.xp_plane + ulong(t) * n;
    device float* sr = s16 + ulong(t) * s16n;

    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = cr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps_post);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc_post = red[0];

    float s2n = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = rr[i] + cr[i] * sc_post * w_post[i];
        rr[i] = v;
        s2n += v * v;
    }
    s2n = simd_sum(s2n);
    if (lane == 0) red[sg] = s2n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps_next);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc_next = red[0];

    if (a.emit_f16) {
        for (uint i = tid; i < n; i += 256) {
            const float v = rr[i] * sc_next * w_next[i];
            yr[i] = v;
            hr[i] = half(v);
        }
    } else {
        const uint base_tid = tid & ~15u;
        const uint sub = tid & 15u;
        for (uint g = base_tid; g < n; g += 256) {
            const uint idx = g + sub;
            const float v = rr[idx] * sc_next * w_next[idx];
            yr[idx] = v;
            hr[idx] = half(v);
            hk[idx] = half((sub & 1u) ? v * 0.00390625f : v);
            float ps = v;
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            if (sub == 0) sr[idx >> 4] = ps;
        }
    }
}

// Residual add in-place: a[i] += b[i]
kernel void muse_add_inplace(device float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                             constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) a[gid] += b[gid];
}

// Fused layer boundary (raw fp32 out for gemv_mma16_2r / muse_mma16_2r): res += rms_norm(cur, w_post, eps_post); y = rms_norm(res, w_next, eps_next)
kernel void muse_post_norm_add_next_norm(device const float* cur [[buffer(0)]], device const float* w_post [[buffer(1)]],
                                         device float* res [[buffer(2)]], device const float* w_next [[buffer(3)]],
                                         device float* y [[buffer(4)]], constant MuseBoundaryArgs& a [[buffer(5)]],
                                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    device const float* cr = cur + ulong(t) * n;
    device float* rr = res + ulong(t) * n;
    device float* yr = y + ulong(t) * n;

    float s2 = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = cr[i];
        s2 += v * v;
    }
    s2 = simd_sum(s2);
    threadgroup float red[8];
    if (lane == 0) red[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps_post);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc_post = red[0];

    float s2n = 0.0f;
    for (uint i = tid; i < n; i += 256) {
        const float v = rr[i] + cr[i] * sc_post * w_post[i];
        rr[i] = v;
        s2n += v * v;
    }
    s2n = simd_sum(s2n);
    if (lane == 0) red[sg] = s2n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        red[0] = rsqrt(tot / float(n) + a.eps_next);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc_next = red[0];
    for (uint i = tid; i < n; i += 256) yr[i] = rr[i] * sc_next * w_next[i];
}

// Raw fp32 SwiGLU: h = silu(gate) * up (for gemv_mma16_2r / muse_mma16_2r)
kernel void muse_silu_mul(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                          device float* h [[buffer(2)]], constant uint& n [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        const float g = gate[gid];
        h[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}

// Copy target hidden residual [T, n_embd] into target_feats[slot, t] (or compact range [t_start..t_start+n_copy))
struct MuseCopyFeatArgs { uint n_embd, n_tok, dst_stride, t_src_off, dst_slot; };
kernel void muse_copy_feat(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                           constant MuseCopyFeatArgs& a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint total = a.n_tok * a.n_embd;
    if (gid >= total) return;
    const uint t = gid / a.n_embd;
    const uint d = gid % a.n_embd;
    dst[ulong(t) * a.dst_stride + ulong(a.dst_slot) * a.n_embd + d] =
        src[ulong(t + a.t_src_off) * a.n_embd + d];
}

// ---- 3. Gated attention mul, SwiGLU + fused xprep, Logit softcap, Argmax ------------------------------------------

kernel void muse_sigmoid_mul(device float* attn [[buffer(0)]], device const float* gate [[buffer(1)]],
                             constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        const float g = gate[gid];
        attn[gid] *= (1.0f / (1.0f + exp(-g)));
    }
}

kernel void muse_silu_mul_f16(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                              device float* h [[buffer(2)]], device half* hh [[buffer(3)]],
                              constant uint& n [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        const float g = gate[gid];
        const float v = (g / (1.0f + exp(-g))) * up[gid];
        h[gid] = v;
        hh[gid] = half(v);
    }
}

kernel void muse_silu_mul_xprep(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                                device float* h [[buffer(2)]], device half* xh [[buffer(3)]],
                                device float* s16 [[buffer(4)]], constant MuseNormArgs& a [[buffer(5)]],
                                uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n = a.n;
    const uint s16n = n >> 4;
    device const float* gr = gate + ulong(t) * n;
    device const float* ur = up + ulong(t) * n;
    device float* hr_f = h + ulong(t) * n;
    device half* hr = xh + ulong(t) * n;
    device half* hk = xh + a.xp_plane + ulong(t) * n;
    device float* sr = s16 + ulong(t) * s16n;
    const uint base_tid = tid & ~15u;
    const uint sub = tid & 15u;
    for (uint g = base_tid; g < n; g += 256) {
        const uint idx = g + sub;
        const float gv = gr[idx];
        const float v = (gv / (1.0f + exp(-gv))) * ur[idx];
        hr_f[idx] = v;
        hr[idx] = half(v);
        hk[idx] = half((sub & 1u) ? v * 0.00390625f : v);
        float ps = v;
        ps += simd_shuffle_xor(ps, 8);
        ps += simd_shuffle_xor(ps, 4);
        ps += simd_shuffle_xor(ps, 2);
        ps += simd_shuffle_xor(ps, 1);
        if (sub == 0) sr[idx >> 4] = ps;
    }
}

struct MuseSoftcapArgs { uint n; float scale; float cap; float inv_cap; };
kernel void muse_logit_scale_softcap(device float* logits [[buffer(0)]], constant MuseSoftcapArgs& a [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    float v = logits[gid] * a.scale;
    if (a.cap > 0.0f) v = a.cap * tanh(v * a.inv_cap);
    logits[gid] = v;
}

kernel void muse_argmax_f32(device const float* logits [[buffer(0)]], device int* out [[buffer(1)]],
                            constant uint& V [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    device const float* row = logits + ulong(tg.x) * V;
    float bv = -INFINITY;
    int bi = 0;
    for (uint i = tid; i < V; i += 256) {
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

// ---- 4. Q4_1 KV format helpers (per-32 elements: half d, half m, 16 bytes packed 4-bit nibbles = 20 B / 32) -------

struct __attribute__((packed)) q4_1_block {
    half d;
    half m;
    uchar qs[16];
};

static inline void q4_1_quant_32(thread const float* x, device uchar* dst, ushort sub) {
    // sub in 0..31: warp/simdgroup holds 32 values
    float v = x[sub];
    float mn = simd_min(v);
    float mx = simd_max(v);
    float d = (mx - mn) * (1.0f / 15.0f);
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    uint q = uint(clamp(int(rint((v - mn) * id)), 0, 15));
    // Pack sub (0..15) in low nibble, sub+16 in high nibble (exact ggml Q4_1 layout!)
    uint q_hi = simd_shuffle_down(q, 16);
    if (sub < 16) dst[4 + sub] = uchar(q | (q_hi << 4));
    if (sub == 0) {
        *(device half*)(dst) = half(d);
        *(device half*)(dst + 2) = half(mn);
    }
}

// ---- 5. QK RMSNorm + RoPE (NORM for target SWA, NoPE for target global, NEOX for DFlash-2) + KV write -------------

struct MuseQkArgs {
    uint n_head;
    uint n_head_kv;
    uint head_dim; // 128
    uint pos0;
    uint ring_cap; // for SWA ring buffer (0 = linear)
    uint use_rope; // 0 = NoPE, 1 = NORM (2j, 2j+1), 2 = NEOX (j, j+64)
    float eps;
    float log_theta; // log(rope_theta)
};

// One simdgroup (32 lanes) per (token, head) for Q (heads 0..n_head-1) and K (heads n_head..n_head+n_head_kv-1).
// V is written directly into KV cache (FP16 ring or Q4_1 linear) by threads in the same dispatch (grid.y = n_head + 2*n_head_kv).
kernel void muse_qk_norm_rope_kv_f16(device float* Q [[buffer(0)]], device float* K [[buffer(1)]],
                                     device const float* V [[buffer(2)]],
                                     device const float* q_norm [[buffer(3)]], device const float* k_norm [[buffer(4)]],
                                     device half* K_cache [[buffer(5)]], device half* V_cache [[buffer(6)]],
                                     device const float* inv_freq [[buffer(7)]],
                                     constant MuseQkArgs& a [[buffer(8)]],
                                     uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint h = tg.y;
    const uint D = a.head_dim; // 128 -> 4 floats per lane
    const uint kv_stride = a.n_head_kv * D;
    const uint pos = a.pos0 + t;
    const uint slot = (a.ring_cap > 0) ? (pos % a.ring_cap) : pos;

    // V copy to FP16 KV cache
    if (h >= a.n_head + a.n_head_kv) {
        const uint vh = h - (a.n_head + a.n_head_kv);
        device const float* vs = V + ulong(t) * kv_stride + vh * D;
        device half* vd = V_cache + ulong(slot) * kv_stride + vh * D;
        for (uint j = lane; j < D; j += 32) vd[j] = half(vs[j]);
        return;
    }

    const bool is_k = (h >= a.n_head);
    const uint lh = is_k ? (h - a.n_head) : h;
    device float* x = is_k ? (K + ulong(t) * kv_stride + lh * D) : (Q + ulong(t) * (a.n_head * D) + lh * D);
    device const float* nw = is_k ? k_norm : q_norm;

    // Load 4 elements per lane (contiguous for NORM, strided for easy access)
    float v[4];
    float s2 = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const uint j = lane * 4u + k;
        v[k] = x[j];
        s2 += v[k] * v[k];
    }
    const float sc = rsqrt(simd_sum(s2) / float(D) + a.eps);
    for (int k = 0; k < 4; ++k) {
        const uint j = lane * 4u + k;
        v[k] = v[k] * sc * nw[j];
    }

    if (a.use_rope == 1u) {
        // NORM RoPE: consecutive pairs (2p, 2p+1) using fp64-precomputed inv_freq + precise trig
        const float fpos = float(pos);
        for (int k = 0; k < 4; k += 2) {
            const uint p = (lane * 4u + k) >> 1;
            const float ang = fpos * inv_freq[p];
            const float cs = precise::cos(ang), sn = precise::sin(ang);
            const float x0 = v[k], x1 = v[k + 1];
            v[k]     = x0 * cs - x1 * sn;
            v[k + 1] = x0 * sn + x1 * cs;
        }
    } else if (a.use_rope == 2u) {
        // NEOX RoPE: split halves (j, j+64) - write temp via shuffle across lanes (half_dim=64 -> 16 lanes apart!)
        const float fpos = float(pos);
        const uint half_d = D >> 1; // 64
        for (int k = 0; k < 4; ++k) {
            const uint j = lane * 4u + k;
            const uint p = (j < half_d) ? j : (j - half_d);
            const float ang = fpos * inv_freq[p];
            const float cs = precise::cos(ang), sn = precise::sin(ang);
            const float partner = simd_shuffle_xor(v[k], 16);
            v[k] = (j < half_d) ? (v[k] * cs - partner * sn) : (partner * sn + v[k] * cs);
        }
    }

    for (int k = 0; k < 4; ++k) x[lane * 4u + k] = v[k];
    if (is_k) {
        device half* kd = K_cache + ulong(slot) * kv_stride + lh * D;
        for (int k = 0; k < 4; ++k) kd[lane * 4u + k] = half(v[k]);
    }
}

// DFlash-2 NEOX RoPE helper for K/Q when Q is already normalized without KV write (noise block) or K-only inject.
kernel void muse_dflash_qk_norm_neox(device float* Q [[buffer(0)]], device float* K [[buffer(1)]],
                                     device const float* q_norm [[buffer(2)]], device const float* k_norm [[buffer(3)]],
                                     device half* K_cache [[buffer(4)]], device const float* V [[buffer(5)]],
                                     device half* V_cache [[buffer(6)]], device const float* inv_freq [[buffer(7)]],
                                     constant MuseQkArgs& a [[buffer(8)]],
                                     constant uint& write_kv [[buffer(9)]], // 1: inject K/V only (no Q), 0: normalize/RoPE Q & K in place
                                     uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint h = tg.y;
    const uint D = a.head_dim; // 128
    const uint kv_stride = a.n_head_kv * D;
    const uint pos = a.pos0 + t;
    const uint slot = (a.ring_cap > 0) ? (pos % a.ring_cap) : pos;

    if (write_kv != 0u) {
        if (h >= a.n_head_kv) {
            const uint vh = h - a.n_head_kv;
            device const float* vs = V + ulong(t) * kv_stride + vh * D;
            device half* vd = V_cache + ulong(slot) * kv_stride + vh * D;
            for (uint j = lane; j < D; j += 32) vd[j] = half(vs[j]);
            return;
        }
        device float* x = K + ulong(t) * kv_stride + h * D;
        float v0[4]; float s2 = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const uint j = k * 32u + lane;
            v0[k] = x[j];
            s2 += v0[k] * v0[k];
        }
        const float sc = rsqrt(simd_sum(s2) / float(D) + a.eps);
        for (int k = 0; k < 4; ++k) v0[k] = v0[k] * sc * k_norm[k * 32u + lane];
        const float fpos = float(pos);
        // k=0 (0..31) pairs with k=2 (64..95); k=1 (32..63) pairs with k=3 (96..127)
        for (int k = 0; k < 2; ++k) {
            const uint p = k * 32u + lane;
            const float ang = fpos * inv_freq[p];
            const float cs = precise::cos(ang), sn = precise::sin(ang);
            const float a0 = v0[k], a1 = v0[k + 2];
            v0[k]     = a0 * cs - a1 * sn;
            v0[k + 2] = a0 * sn + a1 * cs;
        }
        device half* kd = K_cache + ulong(slot) * kv_stride + h * D;
        for (int k = 0; k < 4; ++k) {
            const uint j = k * 32u + lane;
            x[j] = v0[k];
            kd[j] = half(v0[k]);
        }
        return;
    }

    const bool is_k = (h >= a.n_head);
    const uint lh = is_k ? (h - a.n_head) : h;
    device float* x = is_k ? (K + ulong(t) * kv_stride + lh * D) : (Q + ulong(t) * (a.n_head * D) + lh * D);
    device const float* nw = is_k ? k_norm : q_norm;
    float v0[4]; float s2 = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const uint j = k * 32u + lane;
        v0[k] = x[j];
        s2 += v0[k] * v0[k];
    }
    const float sc = rsqrt(simd_sum(s2) / float(D) + a.eps);
    for (int k = 0; k < 4; ++k) v0[k] = v0[k] * sc * nw[k * 32u + lane];
    const float fpos = float(pos);
    for (int k = 0; k < 2; ++k) {
        const uint p = k * 32u + lane;
        const float ang = fpos * inv_freq[p];
        const float cs = precise::cos(ang), sn = precise::sin(ang);
        const float a0 = v0[k], a1 = v0[k + 2];
        v0[k]     = a0 * cs - a1 * sn;
        v0[k + 2] = a0 * sn + a1 * cs;
    }
    for (int k = 0; k < 4; ++k) x[k * 32u + lane] = v0[k];
}

// Target global NoPE QK-norm + Q4_1 KV cache write (grid: (T, n_head + 2*n_head_kv), tg: 32)
// KV layout: [pos, kv_head, 4 blocks * 20 bytes = 80 bytes]
kernel void muse_qk_norm_kv_q4_1(device float* Q [[buffer(0)]], device float* K [[buffer(1)]],
                                 device const float* V [[buffer(2)]],
                                 device const float* q_norm [[buffer(3)]], device const float* k_norm [[buffer(4)]],
                                 device uchar* K_cache [[buffer(5)]], device uchar* V_cache [[buffer(6)]],
                                 constant MuseQkArgs& a [[buffer(7)]],
                                 uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint h = tg.y;
    const uint D = a.head_dim; // 128
    const uint kv_stride = a.n_head_kv * D;
    const uint pos = a.pos0 + t;
    const uint b_per_h = (D / 32u) * 20u; // 80 bytes
    const uint kv_b_stride = a.n_head_kv * b_per_h;

    if (h >= a.n_head + a.n_head_kv) {
        const uint vh = h - (a.n_head + a.n_head_kv);
        device const float* vs = V + ulong(t) * kv_stride + vh * D;
        device uchar* vd = V_cache + ulong(pos) * kv_b_stride + vh * b_per_h;
        for (uint b = 0; b < D / 32u; ++b) {
            float val = vs[b * 32u + lane];
            float mn = simd_min(val);
            float mx = simd_max(val);
            float d = (mx - mn) * (1.0f / 15.0f);
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint q = uint(clamp(int(rint((val - mn) * id)), 0, 15));
            uint q_hi = simd_shuffle_down(q, 16);
            if (lane < 16) vd[b * 20u + 4u + lane] = uchar(q | (q_hi << 4));
            if (lane == 0) {
                *(device half*)(vd + b * 20u) = half(d);
                *(device half*)(vd + b * 20u + 2u) = half(mn);
            }
        }
        return;
    }

    const bool is_k = (h >= a.n_head);
    const uint lh = is_k ? (h - a.n_head) : h;
    device float* x = is_k ? (K + ulong(t) * kv_stride + lh * D) : (Q + ulong(t) * (a.n_head * D) + lh * D);
    device const float* nw = is_k ? k_norm : q_norm;

    float v[4];
    float s2 = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const uint j = k * 32u + lane;
        v[k] = x[j];
        s2 += v[k] * v[k];
    }
    const float sc = rsqrt(simd_sum(s2) / float(D) + a.eps);
    for (int k = 0; k < 4; ++k) {
        const uint j = k * 32u + lane;
        v[k] = v[k] * sc * nw[j];
        x[j] = v[k];
    }
    if (is_k) {
        device uchar* kd = K_cache + ulong(pos) * kv_b_stride + lh * b_per_h;
        for (uint b = 0; b < 4; ++b) {
            float val = v[b];
            float mn = simd_min(val);
            float mx = simd_max(val);
            float d = (mx - mn) * (1.0f / 15.0f);
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint q = uint(clamp(int(rint((val - mn) * id)), 0, 15));
            uint q_hi = simd_shuffle_down(q, 16);
            if (lane < 16) kd[b * 20u + 4u + lane] = uchar(q | (q_hi << 4));
            if (lane == 0) {
                *(device half*)(kd + b * 20u) = half(d);
                *(device half*)(kd + b * 20u + 2u) = half(mn);
            }
        }
    }
}

// ---- 6. GQA-16 Fused Flash Attention (FP16 SWA ring & Split-K Q4_1/FP16 Global) ------------------------------------

struct MuseAttnArgs {
    uint n_head;
    uint n_head_kv;
    uint head_dim;  // 128
    uint pos0;
    uint T;
    uint swa_win;   // 2048 for SWA, 0 for global
    uint ring_cap;  // 2080 for SWA ring, 0 for linear
    uint n_splits;  // Split-K factor for global attention
    float scale;    // 1 / sqrt(128)
};

// FP16 Flash Attention (supports both SWA ring and global linear).
// Grid: (T, n_head / 4), TG: 128 threads (4 simdgroups, each handling 1 Q head!).
// All 4 Q heads in a TG belong to the SAME KV head (GQA 16:1 or 4:1).
kernel void muse_attn_f16(device const float* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
                          device const half* V_cache [[buffer(2)]], device float* O [[buffer(3)]],
                          constant MuseAttnArgs& a [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint qh = tg.y * 4u + sg;
    const uint D = a.head_dim; // 128
    if (qh >= a.n_head) return;
    const uint kvh = qh / (a.n_head / a.n_head_kv);
    const uint kv_stride = a.n_head_kv * D;
    const uint pos_q = a.pos0 + t;
    const uint p_beg = (a.swa_win > 0 && pos_q + 1u > a.swa_win) ? (pos_q + 1u - a.swa_win) : 0u;
    const uint p_end = pos_q + 1u;

    device const float* qr = Q + ulong(t) * (a.n_head * D) + qh * D;
    float q0 = qr[lane] * a.scale;
    float q1 = qr[lane + 32u] * a.scale;
    float q2 = qr[lane + 64u] * a.scale;
    float q3 = qr[lane + 96u] * a.scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    for (uint p = p_beg; p < p_end; ++p) {
        const uint slot = (a.ring_cap > 0) ? (p % a.ring_cap) : p;
        device const half* kp = K_cache + ulong(slot) * kv_stride + kvh * D;
        device const half* vp = V_cache + ulong(slot) * kv_stride + kvh * D;
        float dot = q0 * float(kp[lane]) + q1 * float(kp[lane + 32u]) +
                    q2 * float(kp[lane + 64u]) + q3 * float(kp[lane + 96u]);
        dot = simd_sum(dot);
        const float nm = max(m, dot);
        const float alpha = exp(m - nm);
        const float beta = exp(dot - nm);
        l = l * alpha + beta;
        o0 = o0 * alpha + beta * float(vp[lane]);
        o1 = o1 * alpha + beta * float(vp[lane + 32u]);
        o2 = o2 * alpha + beta * float(vp[lane + 64u]);
        o3 = o3 * alpha + beta * float(vp[lane + 96u]);
        m = nm;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* od = O + ulong(t) * (a.n_head * D) + qh * D;
    od[lane]       = o0 * inv_l;
    od[lane + 32u] = o1 * inv_l;
    od[lane + 64u] = o2 * inv_l;
    od[lane + 96u] = o3 * inv_l;
}

// Split-K Global FP16 attention (for long context decode/verify with --kv-type f16)
// Grid: (T, n_head / 4, n_splits), TG: 128 threads (4 simdgroups, 1 Q head each)
// Partial buffers: part_o [T, n_splits, n_head, D], part_ml [T, n_splits, n_head, 2]
kernel void muse_global_attn_f16_splitk(device const float* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
                                        device const half* V_cache [[buffer(2)]],
                                        device float* part_o [[buffer(3)]], device float* part_ml [[buffer(4)]],
                                        constant MuseAttnArgs& a [[buffer(5)]],
                                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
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
    float q0 = qr[lane] * a.scale;
    float q1 = qr[lane + 32u] * a.scale;
    float q2 = qr[lane + 64u] * a.scale;
    float q3 = qr[lane + 96u] * a.scale;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    for (uint p = p_beg; p < p_end; ++p) {
        device const half* kp = K_cache + ulong(p) * kv_stride + kvh * D;
        device const half* vp = V_cache + ulong(p) * kv_stride + kvh * D;
        float dot = q0 * float(kp[lane]) + q1 * float(kp[lane + 32u]) +
                    q2 * float(kp[lane + 64u]) + q3 * float(kp[lane + 96u]);
        dot = simd_sum(dot);
        const float nm = max(m, dot);
        const float alpha = exp(m - nm);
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

// Direct non-split Global Q4_1 Flash Attention (for prefill T > 8 and short context n_splits == 1).
// Writes normalized output directly to O without touching part_o/part_ml!
// Grid: (T, n_head / 4), TG: 128 threads (4 simdgroups, 1 Q head each)
kernel void muse_global_attn_q4_1(device const float* Q [[buffer(0)]], device const uchar* K_cache [[buffer(1)]],
                                  device const uchar* V_cache [[buffer(2)]], device float* O [[buffer(3)]],
                                  constant MuseAttnArgs& a [[buffer(4)]],
                                  uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint qh = tg.y * 4u + sg;
    const uint D = a.head_dim; // 128 = 4 * 32
    if (qh >= a.n_head) return;
    const uint kvh = qh / (a.n_head / a.n_head_kv);
    const uint b_per_h = 80u;
    const uint kv_b_stride = a.n_head_kv * b_per_h;
    const uint total_kv = a.pos0 + t + 1u;

    device const float* qr = Q + ulong(t) * (a.n_head * D) + qh * D;
    const uint hi = (lane >= 16u) ? 1u : 0u;
    const uint nb = lane & 15u;
    const uint shift = hi * 4u;

    float q0 = qr[lane] * a.scale;
    float q1 = qr[lane + 32u] * a.scale;
    float q2 = qr[lane + 64u] * a.scale;
    float q3 = qr[lane + 96u] * a.scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    device const uchar* kp = K_cache + kvh * b_per_h;
    device const uchar* vp = V_cache + kvh * b_per_h;

    for (uint p = 0; p < total_kv; ++p, kp += kv_b_stride, vp += kv_b_stride) {
        float dk0 = float(*(device const half*)(kp + 0));
        float mk0 = float(*(device const half*)(kp + 2));
        float dk1 = float(*(device const half*)(kp + 20));
        float mk1 = float(*(device const half*)(kp + 22));
        float dk2 = float(*(device const half*)(kp + 40));
        float mk2 = float(*(device const half*)(kp + 42));
        float dk3 = float(*(device const half*)(kp + 60));
        float mk3 = float(*(device const half*)(kp + 62));

        float k0 = float((kp[4 + nb] >> shift) & 0xFu) * dk0 + mk0;
        float k1 = float((kp[24 + nb] >> shift) & 0xFu) * dk1 + mk1;
        float k2 = float((kp[44 + nb] >> shift) & 0xFu) * dk2 + mk2;
        float k3 = float((kp[64 + nb] >> shift) & 0xFu) * dk3 + mk3;

        float dot = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        const float nm = max(m, dot);
        const float alpha = exp(m - nm);
        const float beta = exp(dot - nm);
        l = l * alpha + beta;

        float dv0 = float(*(device const half*)(vp + 0));
        float mv0 = float(*(device const half*)(vp + 2));
        float dv1 = float(*(device const half*)(vp + 20));
        float mv1 = float(*(device const half*)(vp + 22));
        float dv2 = float(*(device const half*)(vp + 40));
        float mv2 = float(*(device const half*)(vp + 42));
        float dv3 = float(*(device const half*)(vp + 60));
        float mv3 = float(*(device const half*)(vp + 62));

        o0 = o0 * alpha + beta * (float((vp[4 + nb] >> shift) & 0xFu) * dv0 + mv0);
        o1 = o1 * alpha + beta * (float((vp[24 + nb] >> shift) & 0xFu) * dv1 + mv1);
        o2 = o2 * alpha + beta * (float((vp[44 + nb] >> shift) & 0xFu) * dv2 + mv2);
        o3 = o3 * alpha + beta * (float((vp[64 + nb] >> shift) & 0xFu) * dv3 + mv3);
        m = nm;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* od = O + ulong(t) * (a.n_head * D) + qh * D;
    od[lane]       = o0 * inv_l;
    od[lane + 32u] = o1 * inv_l;
    od[lane + 64u] = o2 * inv_l;
    od[lane + 96u] = o3 * inv_l;
}

// Split-K Global Q4_1 Flash Attention (loads Q4_1 bytes cleanly, exact match to ggml Q4_1 dequant)
// Grid: (T, n_head / 4, n_splits), TG: 128 threads (4 simdgroups, 1 Q head each)
kernel void muse_global_attn_q4_1_splitk(device const float* Q [[buffer(0)]], device const uchar* K_cache [[buffer(1)]],
                                         device const uchar* V_cache [[buffer(2)]],
                                         device float* part_o [[buffer(3)]], device float* part_ml [[buffer(4)]],
                                         constant MuseAttnArgs& a [[buffer(5)]],
                                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint qh = tg.y * 4u + sg;
    const uint sp = tg.z;
    const uint D = a.head_dim; // 128 = 4 * 32
    if (qh >= a.n_head) return;
    const uint kvh = qh / (a.n_head / a.n_head_kv);
    const uint b_per_h = 80u;
    const uint kv_b_stride = a.n_head_kv * b_per_h;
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
    const uint hi = (lane >= 16u) ? 1u : 0u;
    const uint nb = lane & 15u;
    const uint shift = hi * 4u;

    // Pre-scaled Q values matching ggml Q4_1 nibble layout: lane 0..15 -> low nibble (idx 0..15), 16..31 -> high nibble (16..31)
    float q0 = qr[lane] * a.scale;
    float q1 = qr[lane + 32u] * a.scale;
    float q2 = qr[lane + 64u] * a.scale;
    float q3 = qr[lane + 96u] * a.scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    device const uchar* kp = K_cache + ulong(p_beg) * kv_b_stride + kvh * b_per_h;
    device const uchar* vp = V_cache + ulong(p_beg) * kv_b_stride + kvh * b_per_h;

    for (uint p = p_beg; p < p_end; ++p, kp += kv_b_stride, vp += kv_b_stride) {
        float dk0 = float(*(device const half*)(kp + 0));
        float mk0 = float(*(device const half*)(kp + 2));
        float dk1 = float(*(device const half*)(kp + 20));
        float mk1 = float(*(device const half*)(kp + 22));
        float dk2 = float(*(device const half*)(kp + 40));
        float mk2 = float(*(device const half*)(kp + 42));
        float dk3 = float(*(device const half*)(kp + 60));
        float mk3 = float(*(device const half*)(kp + 62));

        float k0 = float((kp[4 + nb] >> shift) & 0xFu) * dk0 + mk0;
        float k1 = float((kp[24 + nb] >> shift) & 0xFu) * dk1 + mk1;
        float k2 = float((kp[44 + nb] >> shift) & 0xFu) * dk2 + mk2;
        float k3 = float((kp[64 + nb] >> shift) & 0xFu) * dk3 + mk3;

        float dot = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        const float nm = max(m, dot);
        const float alpha = exp(m - nm);
        const float beta = exp(dot - nm);
        l = l * alpha + beta;

        float dv0 = float(*(device const half*)(vp + 0));
        float mv0 = float(*(device const half*)(vp + 2));
        float dv1 = float(*(device const half*)(vp + 20));
        float mv1 = float(*(device const half*)(vp + 22));
        float dv2 = float(*(device const half*)(vp + 40));
        float mv2 = float(*(device const half*)(vp + 42));
        float dv3 = float(*(device const half*)(vp + 60));
        float mv3 = float(*(device const half*)(vp + 62));

        o0 = o0 * alpha + beta * (float((vp[4 + nb] >> shift) & 0xFu) * dv0 + mv0);
        o1 = o1 * alpha + beta * (float((vp[24 + nb] >> shift) & 0xFu) * dv1 + mv1);
        o2 = o2 * alpha + beta * (float((vp[44 + nb] >> shift) & 0xFu) * dv2 + mv2);
        o3 = o3 * alpha + beta * (float((vp[64 + nb] >> shift) & 0xFu) * dv3 + mv3);
        m = nm;
    }

    od[lane] = o0; od[lane + 32u] = o1; od[lane + 64u] = o2; od[lane + 96u] = o3;
    if (lane == 0) { ml[0] = m; ml[1] = l; }
}

// Merge Split-K attention partials: grid (T, n_head), tg 32
kernel void muse_attn_splitk_reduce(device const float* part_o [[buffer(0)]], device const float* part_ml [[buffer(1)]],
                                    device float* O [[buffer(2)]], constant MuseAttnArgs& a [[buffer(3)]],
                                    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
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
        const float alpha = exp(m - nm);
        const float beta = exp(ms - nm);
        l = l * alpha + ls * beta;
        o0 = o0 * alpha + po[lane] * beta;
        o1 = o1 * alpha + po[lane + 32u] * beta;
        o2 = o2 * alpha + po[lane + 64u] * beta;
        o3 = o3 * alpha + po[lane + 96u] * beta;
        m = nm;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* od = O + ulong(t) * (a.n_head * D) + qh * D;
    od[lane]       = o0 * inv_l;
    od[lane + 32u] = o1 * inv_l;
    od[lane + 64u] = o2 * inv_l;
    od[lane + 96u] = o3 * inv_l;
}

// ---- 7. DFlash-2 Kernels (conv1d, non-causal SWA attention, BF16 matvec, top-16 selector) -------------------------

// Exact match to llama_model_dflash::build_dflash2_conv (kernel=2, group_size=16, side=0|1).
// base shape: [n_embd, kernel=2, side=2] (float32).
// dynamic shape: [n_tokens, 2*kernel*n_groups] (float32), reshaped [n_groups, kernel, 2, n_tokens] in GGML column-major:
//   index(g, tap, side, t) = ((t * 2 + side) * kernel + tap) * n_groups + g
// blocks shape: [n_tokens, n_embd] (single block of size n_tokens = block_size).
struct MuseDfConvArgs {
    uint n_embd;
    uint n_tokens;
    uint kernel_size; // 2
    uint group_size;  // 16
    uint side;        // 0 or 1
};

kernel void muse_dflash_conv(device const float* hidden [[buffer(0)]], device const float* dynamic [[buffer(1)]],
                             device const float* base [[buffer(2)]], device float* out [[buffer(3)]],
                             constant MuseDfConvArgs& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint total = a.n_tokens * a.n_embd;
    if (gid >= total) return;
    const uint t = gid / a.n_embd;
    const uint d = gid % a.n_embd;
    const uint n_groups = a.n_embd / a.group_size;
    const uint g = d / a.group_size;
    const uint dyn_stride = 2u * a.kernel_size * n_groups;
    const uint n_taps = min(a.kernel_size, a.n_tokens);

    float acc = 0.0f;
    for (uint tap = 0; tap < n_taps; ++tap) {
        if (t < tap) continue; // left zero padding
        const float coeff = dynamic[ulong(t) * dyn_stride + (a.side * a.kernel_size + tap) * n_groups + g];
        const float bv = base[(a.side * a.kernel_size + tap) * a.n_embd + d];
        const float val = hidden[ulong(t - tap) * a.n_embd + d];
        acc += (coeff + bv) * val;
    }
    out[gid] = acc;
}

// Non-causal SWA-2048 FP16 Flash Attention for DFlash-2 noise block:
// Each query i in [0..B-1] at position pos0 + i attends to:
//   (a) committed ctx KV ring buffer at positions [max(0, pos0 + i - swa_win + 1) .. pos0 - 1]
//   (b) ALL noise block K/V [0..B-1] (non-causal within block!)
// Grid: (B, n_head / 4), TG: 128 (4 simdgroups, 1 Q head each)
struct MuseDfAttnArgs {
    uint n_head;
    uint n_head_kv;
    uint head_dim; // 128
    uint pos0;
    uint B;        // noise block size (e.g. 7)
    uint swa_win;  // 2048
    uint ring_cap; // 2080
    float scale;   // 1/sqrt(128)
};

kernel void muse_dflash_attn_f16(device const float* Q [[buffer(0)]],
                                 device const half* K_ctx [[buffer(1)]], device const half* V_ctx [[buffer(2)]],
                                 device const float* K_blk [[buffer(3)]], device const float* V_blk [[buffer(4)]],
                                 device float* O [[buffer(5)]], constant MuseDfAttnArgs& a [[buffer(6)]],
                                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    const uint qh = tg.y * 4u + sg;
    const uint D = a.head_dim;
    if (qh >= a.n_head) return;
    const uint kvh = qh / (a.n_head / a.n_head_kv);
    const uint kv_stride = a.n_head_kv * D;
    const uint pos_q = a.pos0 + t;
    const uint ctx_beg = (a.swa_win > 0 && pos_q + 1u > a.swa_win) ? (pos_q + 1u - a.swa_win) : 0u;
    const uint ctx_end = a.pos0;

    device const float* qr = Q + ulong(t) * (a.n_head * D) + qh * D;
    float q0 = qr[lane] * a.scale;
    float q1 = qr[lane + 32u] * a.scale;
    float q2 = qr[lane + 64u] * a.scale;
    float q3 = qr[lane + 96u] * a.scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    // (a) committed context KV
    for (uint p = ctx_beg; p < ctx_end; ++p) {
        const uint slot = p % a.ring_cap;
        device const half* kp = K_ctx + ulong(slot) * kv_stride + kvh * D;
        device const half* vp = V_ctx + ulong(slot) * kv_stride + kvh * D;
        float dot = simd_sum(q0 * float(kp[lane]) + q1 * float(kp[lane + 32u]) +
                             q2 * float(kp[lane + 64u]) + q3 * float(kp[lane + 96u]));
        const float nm = max(m, dot);
        const float alpha = exp(m - nm);
        const float beta = exp(dot - nm);
        l = l * alpha + beta;
        o0 = o0 * alpha + beta * float(vp[lane]);
        o1 = o1 * alpha + beta * float(vp[lane + 32u]);
        o2 = o2 * alpha + beta * float(vp[lane + 64u]);
        o3 = o3 * alpha + beta * float(vp[lane + 96u]);
        m = nm;
    }

    // (b) non-causal noise block KV [0..B-1]
    for (uint b = 0; b < a.B; ++b) {
        device const float* kp = K_blk + ulong(b) * kv_stride + kvh * D;
        device const float* vp = V_blk + ulong(b) * kv_stride + kvh * D;
        float dot = simd_sum(q0 * kp[lane] + q1 * kp[lane + 32u] +
                             q2 * kp[lane + 64u] + q3 * kp[lane + 96u]);
        const float nm = max(m, dot);
        const float alpha = exp(m - nm);
        const float beta = exp(dot - nm);
        l = l * alpha + beta;
        o0 = o0 * alpha + beta * vp[lane];
        o1 = o1 * alpha + beta * vp[lane + 32u];
        o2 = o2 * alpha + beta * vp[lane + 64u];
        o3 = o3 * alpha + beta * vp[lane + 96u];
        m = nm;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* od = O + ulong(t) * (a.n_head * D) + qh * D;
    od[lane]       = o0 * inv_l;
    od[lane + 32u] = o1 * inv_l;
    od[lane + 64u] = o2 * inv_l;
    od[lane + 96u] = o3 * inv_l;
}

// Fast BF16 matrix-vector/small-batch GEMV: y[t, r] = dot(W_bf16[r], x[t]) for T tokens.
// Grid: (ceil(n_out / 4), T), TG: 128 (4 simdgroups, 1 row per simdgroup)
struct MuseBf16Args { uint n_in, n_out, T, pad; };
kernel void muse_matvec_bf16(device const ushort* W [[buffer(0)]], device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]], constant MuseBf16Args& a [[buffer(3)]],
                             uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x * 4u + sg;
    const uint t = tg.y;
    if (r >= a.n_out) return;
    device const ushort* wr = W + ulong(r) * a.n_in;
    device const float* xr = x + ulong(t) * a.n_in;
    float acc = 0.0f;
    for (uint i = lane; i < a.n_in; i += 32) {
        acc += as_type<float>(uint(wr[i]) << 16) * xr[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) y[ulong(t) * a.n_out + r] = acc;
}

// Multi-token BF16 GEMV (1 <= T <= 8): reads W ONCE across all T tokens!
// Grid: (ceil(n_out / 4), 1, 1), TG: 128 (4 simdgroups, 1 row per simdgroup)
kernel void muse_matvec_bf16_t8(device const ushort* W [[buffer(0)]], device const float* x [[buffer(1)]],
                                device float* y [[buffer(2)]], constant MuseBf16Args& a [[buffer(3)]],
                                uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x * 4u + sg;
    if (r >= a.n_out) return;
    const uint T = min(a.T, 8u);
    device const ushort* wr = W + ulong(r) * a.n_in;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint n4 = a.n_in & ~3u;
    for (uint i = lane * 4u; i < n4; i += 128u) {
        const ushort4 wv = *(device const ushort4*)(wr + i);
        const float4 wf = as_type<float4>(uint4(wv) << 16);
        for (uint t = 0; t < T; ++t) {
            const float4 xv = *(device const float4*)(x + ulong(t) * a.n_in + i);
            acc[t] += dot(wf, xv);
        }
    }
    for (uint i = n4 + lane; i < a.n_in; i += 32u) {
        const float wf = as_type<float>(uint(wr[i]) << 16);
        for (uint t = 0; t < T; ++t) {
            acc[t] += wf * x[ulong(t) * a.n_in + i];
        }
    }
    for (uint t = 0; t < T; ++t) {
        const float s = simd_sum(acc[t]);
        if (lane == 0) y[ulong(t) * a.n_out + r] = s;
    }
}

// Stage 1: Per-row parallel top-K (K=16) over V logits.
// Each threadgroup (128 threads, 4 simdgroups) handles one (row, chunk). Wait: with 256 chunks * 16 = 4096 partials per row,
// Stage 2 reduces 4096 -> 16 cleanly in 1 TG per row! Very fast on GPU (reads 202K floats once!).
struct MuseTopkArgs { uint V, K, n_chunks, n_rows; };

static inline void top16_insert(thread float* vals, thread int* ids, int K, float v, int id) {
    if (v <= vals[K - 1]) return;
    int pos = K - 1;
    while (pos > 0 && v > vals[pos - 1]) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos] = id;
}

kernel void muse_topk16_stage1(device const float* logits [[buffer(0)]],
                               device float* part_val [[buffer(1)]], device int* part_id [[buffer(2)]],
                               constant MuseTopkArgs& a [[buffer(3)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint row = tg.y;
    const uint ch = tg.x;
    const uint K = a.K; // 16
    const uint csz = (a.V + a.n_chunks - 1u) / a.n_chunks;
    const uint beg = ch * csz;
    const uint end = min(a.V, beg + csz);
    device const float* lr = logits + ulong(row) * a.V;

    // 1 TG = 32 threads (1 simdgroup): each thread scans its strided slice keeping top-16 in registers?
    // Even simpler & less register pressure: 32 threads maintain local top-4 (or top-16) and merge in TG mem!
    // Use 16 slots per TG with serial 16-pass OR 16-slot thread-0 merge of each thread's top-16? Actually top-16 in 128 threads:
    // keep per-thread top-4? No: a single thread could hold all top-16 in a chunk of 790 elements -> keep per-thread top-16!
    //Wait: better use 1 simdgroup per chunk, iteratively find global max in chunk K=16 times?
    // 16 * (790 / 32) = 16 * 25 reads from L1 cache = super fast & zero register spill & exact!
    float tv[16]; int ti[16];
    for (uint k = 0; k < K; ++k) { tv[k] = -INFINITY; ti[k] = -1; }

    for (uint k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = -1;
        for (uint i = beg + tid; i < end; i += 32) {
            const float v = lr[i];
            // Skip already selected ids
            bool skip = false;
            for (uint p = 0; p < k; ++p) {
                if (ti[p] == int(i)) { skip = true; break; }
            }
            if (!skip && v > bv) { bv = v; bi = int(i); }
        }
        // Simd max reduction
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        bv = simd_broadcast(bv, 0);
        bi = simd_broadcast(bi, 0);
        tv[k] = bv;
        ti[k] = bi;
    }

    if (tid < K) {
        const ulong off = (ulong(row) * a.n_chunks + ch) * K + tid;
        part_val[off] = tv[tid];
        part_id[off] = ti[tid];
    }
}

// Stage 2: Reduce n_chunks * K candidates -> final K per row (grid: n_rows, tg: 32)
kernel void muse_topk16_stage2(device const float* part_val [[buffer(0)]], device const int* part_id [[buffer(1)]],
                               device float* out_val [[buffer(2)]], device int* out_id [[buffer(3)]],
                               constant MuseTopkArgs& a [[buffer(4)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint row = tg.x;
    const uint K = a.K;
    const uint total = a.n_chunks * K;
    device const float* pv = part_val + ulong(row) * total;
    device const int* pi = part_id + ulong(row) * total;

    float tv[16]; int ti[16];
    for (uint k = 0; k < K; ++k) { tv[k] = -INFINITY; ti[k] = -1; }

    for (uint k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int bi = -1;
        for (uint i = tid; i < total; i += 32) {
            const int id = pi[i];
            if (id < 0) continue;
            bool skip = false;
            for (uint p = 0; p < k; ++p) {
                if (ti[p] == id) { skip = true; break; }
            }
            const float v = pv[i];
            if (!skip && v > bv) { bv = v; bi = id; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        bv = simd_broadcast(bv, 0);
        bi = simd_broadcast(bi, 0);
        tv[k] = bv;
        ti[k] = bi;
    }

    if (tid < K) {
        out_val[ulong(row) * K + tid] = tv[tid];
        out_id[ulong(row) * K + tid] = ti[tid];
    }
}

// DFlash-2 pairwise selector lattice scorer:
// Produces [n_draft, K + K*K] float buffer:
//   row r = 0..n_draft-1 (corresponds to noise block position 1..n_draft):
//     [0..K)   = float(cand_id[r, k])
//     [K..K+K*K) = score[r, pred_idx, succ_idx] (for r=0, all pred_idx share anchor_id)
// Grid: (K, n_draft), TG: K * 32? Better: (n_draft, K), TG: 32 (1 simdgroup per (row r, predecessor p))!
struct MuseDfSelArgs {
    uint n_draft;
    uint K;        // 16
    uint rank;     // 256
    int anchor_id;
    float softcap; // 0 if disabled
    float inv_cap;
};

kernel void muse_dflash_selector_scores(device const int* cand_ids [[buffer(0)]],      // [n_draft, K]
                                        device const float* unary [[buffer(1)]],       // [n_draft, K]
                                        device const float* gate [[buffer(2)]],        // [n_draft, rank]
                                        device const ushort* pred_bf16 [[buffer(3)]],  // [V, rank]
                                        device const ushort* succ_bf16 [[buffer(4)]],  // [V, rank]
                                        device float* lattice [[buffer(5)]],           // [n_draft, K + K*K]
                                        constant MuseDfSelArgs& a [[buffer(6)]],
                                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint r = tg.x;
    const uint p = tg.y;
    const uint K = a.K;
    const uint R = a.rank;
    const uint row_stride = K + K * K;
    device float* lrow = lattice + ulong(r) * row_stride;

    // Store candidate IDs once from p == 0
    if (p == 0 && lane < K) lrow[lane] = float(cand_ids[r * K + lane]);

    const int pred_id = (r == 0) ? a.anchor_id : cand_ids[(r - 1u) * K + p];
    device const ushort* pr = pred_bf16 + ulong(max(pred_id, 0)) * R;
    device const float* gr = gate + ulong(r) * R;

    // Load conditioned predecessor vector into registers (R=256 -> 8 floats per lane)
    float cond[8];
    const uint chunks = R / 32u;
    for (uint c = 0; c < chunks; ++c) {
        const uint d = c * 32u + lane;
        cond[c] = as_type<float>(uint(pr[d]) << 16) * gr[d];
    }

    for (uint k = 0; k < K; ++k) {
        const int succ_id = cand_ids[r * K + k];
        device const ushort* sr = succ_bf16 + ulong(max(succ_id, 0)) * R;
        float dot = 0.0f;
        for (uint c = 0; c < chunks; ++c) {
            const uint d = c * 32u + lane;
            dot += as_type<float>(uint(sr[d]) << 16) * cond[c];
        }
        dot = simd_sum(dot);
        if (lane == 0) {
            float sc = dot + unary[r * K + k];
            if (a.softcap > 0.0f) sc = a.softcap * tanh(sc * a.inv_cap);
            lrow[K + p * K + k] = sc;
        }
    }
}

// ---- 8. Bank-conflict-free MmaChunk specializations for IQ3_S & IQ3_XXS + instantiated muse_mma16_2r ----------------
// Mirrors mma.metal's winning gemv_mma_2r layout (CHUNK=64, WSTRIDE=72, XSTRIDE=136, B cached in registers, 16 rows/sg)
// using exact quant.metal scale formulas (NO *16 / *8!).

template <typename T> struct MmaChunk<T_IQ3_S, T> {
    enum { CHUNK = 64, WSTRIDE = (sizeof(T) == 2 ? 72 : 68) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint* tab) {
        const int r = int(lane >> 2), sub = int(lane & 3);
        const int rr = min(row0 + r, n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 110ul;
        const int c = (k0 >> 6) & 3;
        const int ib = 2 * c + (sub >> 1);
        const int h = sub & 1;
        const uint qh = b[66 + ib];
        const uint sv = b[106 + (ib >> 1)];
        const T s = T(rdh(b) * float(1 + 2 * ((sv >> (4 * (ib & 1))) & 15)));
        typedef vec<T, 4> T4;
        threadgroup T* wd = w8 + r * WSTRIDE + sub * 16;
        device const ushort* qsp = (device const ushort*)(b + 2 + 8 * ib + 4 * h);
        const ushort p0 = qsp[0], p1 = qsp[1];
        const uint sgb = rd32(b + 74 + 4 * ib);
        const uint sg0 = (sgb >> (8 * (2 * h))) & 255u;
        const uint sg1 = (sgb >> (8 * (2 * h + 1))) & 255u;
        const uint sh0 = uint(8 - 4 * h), sh1 = uint(7 - 4 * h);
        const uint sh2 = uint(6 - 4 * h), sh3 = uint(5 - 4 * h);
        const uint g0 = g_iq3s(tab, uint(p0 & 255u) | ((qh << sh0) & 256u));
        const uint g1 = g_iq3s(tab, uint(p0 >> 8)   | ((qh << sh1) & 256u));
        const uint g2 = g_iq3s(tab, uint(p1 & 255u) | ((qh << sh2) & 256u));
        const uint g3 = g_iq3s(tab, uint(p1 >> 8)   | ((qh << sh3) & 256u));
        auto unpack4 = [&](uint g, uint sg4) -> T4 {
            return T4(
                (sg4 & 1u) ? -T(g & 255u) : T(g & 255u),
                (sg4 & 2u) ? -T((g >> 8) & 255u) : T((g >> 8) & 255u),
                (sg4 & 4u) ? -T((g >> 16) & 255u) : T((g >> 16) & 255u),
                (sg4 & 8u) ? -T((g >> 24) & 255u) : T((g >> 24) & 255u)) * s;
        };
        *(threadgroup T4*)(wd)      = unpack4(g0, sg0);
        *(threadgroup T4*)(wd + 4)  = unpack4(g1, sg0 >> 4);
        *(threadgroup T4*)(wd + 8)  = unpack4(g2, sg1);
        *(threadgroup T4*)(wd + 12) = unpack4(g3, sg1 >> 4);
    }
};

template <typename T> struct MmaChunk<T_IQ3_XXS, T> {
    enum { CHUNK = 64, WSTRIDE = (sizeof(T) == 2 ? 72 : 68) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint* tab) {
        const int r = int(lane >> 2), sub = int(lane & 3);
        const int rr = min(row0 + r, n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 98ul;
        const int c = (k0 >> 6) & 3;
        const int ib = 2 * c + (sub >> 1);
        const int h = sub & 1;
        const uint aux = rd32(b + 66 + 4 * ib);
        const T s = T(rdh(b) * (0.5f + float(aux >> 28)) * 0.5f);
        const uint q4 = rd32(b + 2 + 8 * ib + 4 * h);
        const uint sg0 = ksg(tab, 256, (aux >> (7 * (2 * h))) & 127u);
        const uint sg1 = ksg(tab, 256, (aux >> (7 * (2 * h + 1))) & 127u);
        const uint g0 = g_iq3xxs(tab, q4 & 255u);
        const uint g1 = g_iq3xxs(tab, (q4 >> 8) & 255u);
        const uint g2 = g_iq3xxs(tab, (q4 >> 16) & 255u);
        const uint g3 = g_iq3xxs(tab, (q4 >> 24) & 255u);
        typedef vec<T, 4> T4;
        auto unpack4 = [&](uint g, uint sg4) -> T4 {
            return T4(
                (sg4 & 1u) ? -T(g & 255u) : T(g & 255u),
                (sg4 & 2u) ? -T((g >> 8) & 255u) : T((g >> 8) & 255u),
                (sg4 & 4u) ? -T((g >> 16) & 255u) : T((g >> 16) & 255u),
                (sg4 & 8u) ? -T((g >> 24) & 255u) : T((g >> 24) & 255u)) * s;
        };
        threadgroup T* wd = w8 + r * WSTRIDE + sub * 16;
        *(threadgroup T4*)(wd)      = unpack4(g0, sg0);
        *(threadgroup T4*)(wd + 4)  = unpack4(g1, sg0 >> 4);
        *(threadgroup T4*)(wd + 8)  = unpack4(g2, sg1);
        *(threadgroup T4*)(wd + 12) = unpack4(g3, sg1 >> 4);
    }
};

#define MM_IQ_2R_(F, S) template [[host_name("muse_mma16_2r_" #F "_" #S)]] kernel decltype(gemv_mma_2r<F, S, half>) gemv_mma_2r<F, S, half>;
#define MM_IQ_1R_(F, S) template [[host_name("muse_mma16_" #F "_" #S)]] kernel decltype(gemv_mma_fast<F, S, half>) gemv_mma_fast<F, S, half>;
#define MM_IQ_K_(F, K)  template [[host_name("muse_mma16k_" #F "_" #K)]] kernel decltype(gemv_mma_sk<F, K, half>) gemv_mma_sk<F, K, half>;
#define MM_IQ_2R(F, S) MM_IQ_2R_(F, S)
#define MM_IQ_1R(F, S) MM_IQ_1R_(F, S)
#define MM_IQ_K(F, K)  MM_IQ_K_(F, K)
MM_IQ_2R(T_IQ3_S, 2) MM_IQ_2R(T_IQ3_S, 4) MM_IQ_1R(T_IQ3_S, 4) MM_IQ_K(T_IQ3_S, 4)
MM_IQ_2R(T_IQ3_XXS, 2) MM_IQ_2R(T_IQ3_XXS, 4) MM_IQ_1R(T_IQ3_XXS, 4) MM_IQ_K(T_IQ3_XXS, 4)

// ---- 9. Zero-Barrier Register-Direct simdgroup_half8x8 M=8 GEMM (modeled on llama.cpp mul_mv_mma.metal) ---------
// ZERO threadgroup memory and ZERO barriers inside the K loop!
// Each lane directly fills simdgroup_half8x8 .thread_elements()[0..1] in registers; NSG simdgroups split K;
// ONE single reduction barrier at the very end!

inline short muse_mma_fm(ushort l) { return short(((l >> 2) & 4) + ((l >> 1) & 3)); }
inline short muse_mma_fn(ushort l) { return short((((l >> 2) & 2) << 1) + ((l & 1) << 1)); }

// Generic UNIT==16 fallback (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, IQ1_S) using quant.metal's exact deq<F>.
template <int F>
static inline void reg_dec_16(device const uchar* row, uint ci, thread half* w, threadgroup const uint* tab) {
    constexpr uint UPB = fmt<F>::QK / 16u;
    device const uchar* b = row + (ci / UPB) * fmt<F>::BB;
    float q[16];
    const float s = deq<F>(b, int(ci % UPB), q, tab);
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = half(q[i] * s);
}

template <>
inline void reg_dec_16<T_Q2_0>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 2) * 18u;
    device const ushort* p = (device const ushort*)(b + 2u + 4u * (ci & 3u));
    const ushort a = p[0], c = p[1];
    const float d = rdh(b);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j]     = half(float(int((a >> (2 * j)) & 3u) - 1) * d);
        w[8 + j] = half(float(int((c >> (2 * j)) & 3u) - 1) * d);
    }
}

template <>
inline void reg_dec_16<T_Q8_0>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 1) * 34u;
    device const char* qs = (device const char*)(b + 2u + 16u * (ci & 1u));
    const float d = rdh(b);
    #pragma unroll
    for (int j = 0; j < 16; ++j) w[j] = half(float(qs[j]) * d);
}

template <>
inline void reg_dec_16<T_IQ4_XS>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 4) * 136u;
    const uint ui = (ci & 15u) >> 1;
    const uint hi = ci & 1u;
    const uint sh = *(device const ushort*)(b + 2u);
    const int ls = int((b[4u + (ui >> 1)] >> (4u * (ui & 1u))) & 15u) | int(((sh >> (2u * ui)) & 3u) << 4);
    const half s = half(rdh(b) * float(ls - 32));
    device const uint* p = (device const uint*)(b + 8u + 16u * ui);
    const uint shift = hi * 4u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint v = p[j] >> shift;
        w[4 * j + 0] = half(kvalues_iq4nl[v & 15u]) * s;
        w[4 * j + 1] = half(kvalues_iq4nl[(v >> 8) & 15u]) * s;
        w[4 * j + 2] = half(kvalues_iq4nl[(v >> 16) & 15u]) * s;
        w[4 * j + 3] = half(kvalues_iq4nl[(v >> 24) & 15u]) * s;
    }
}

template <>
inline void reg_dec_16<T_Q2_K>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 4) * 84u;
    const uint ui = ci & 15u;
    const uint n = ui >> 3;
    const uint j = (ui >> 1) & 3u;
    const uint h = ui & 1u;
    const uchar sc = b[8u * n + 2u * j + h];
    const half d1 = half(rdh(b + 80u) * float(sc & 15u));
    const half m1 = half(rdh(b + 82u) * float(sc >> 4));
    device const uint* q4 = (device const uint*)(b + 16u + 32u * n + 16u * h);
    const uint shift = 2u * j;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint v = q4[i] >> shift;
        w[4 * i + 0] = fma(half(v & 3u), d1, -m1);
        w[4 * i + 1] = fma(half((v >> 8) & 3u), d1, -m1);
        w[4 * i + 2] = fma(half((v >> 16) & 3u), d1, -m1);
        w[4 * i + 3] = fma(half((v >> 24) & 3u), d1, -m1);
    }
}

template <>
inline void reg_dec_16<T_Q3_K>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 4) * 110u;
    const uint ui = ci & 15u;
    const uint n = ui >> 3;
    const uint j = (ui >> 1) & 3u;
    const uint h = ui & 1u;
    device const ushort* q2 = (device const ushort*)(b + 32u + 32u * n + 16u * h);
    device const ushort* hm2 = (device const ushort*)(b + 16u * h);
    device const uchar* s = b + 96u;
    const uint is = 8u * n + 2u * j + h;
    const int ls = int(is < 8u ? (s[is] & 15u) : (s[is - 8u] >> 4)) |
                   int(((s[8u + (is & 3u)] >> (2u * (is >> 2))) & 3u) << 4);
    const half dl = half(rdh(b + 108u) * float(ls - 32));
    const uint shift = 2u * j;
    const uint hbit = 4u * n + j;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint qv = uint(q2[i]) >> shift;
        const uint hv = uint(hm2[i]) >> hbit;
        const int c0 = int(qv & 3u) - ((hv & 1u) ? 0 : 4);
        const int c1 = int((qv >> 8) & 3u) - ((hv & 256u) ? 0 : 4);
        w[2 * i + 0] = half(c0) * dl;
        w[2 * i + 1] = half(c1) * dl;
    }
}

template <>
inline void reg_dec_16<T_Q6_K>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 4) * 210u;
    const uint ui = ci & 15u;
    const uint n = ui >> 3;
    const uint hi = (ui >> 2) & 1u;
    const uint p = (ui >> 1) & 1u;
    const uint m = ui & 1u;
    device const ushort* ql2 = (device const ushort*)(b + 64u * n + 32u * p + 16u * m);
    device const ushort* qh2 = (device const ushort*)(b + 128u + 32u * n + 16u * m);
    device const char* sc = (device const char*)(b + 192u);
    const half ds = half(rdh(b + 208u) * float(sc[8u * n + m + 2u * p + 4u * hi]));
    const uint lshift = hi * 4u;
    const uint qhs = 2u * p + 4u * hi;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint lv = uint(ql2[i]) >> lshift;
        const uint hv = uint(qh2[i]) >> qhs;
        const int c0 = int((lv & 15u) | ((hv & 3u) << 4)) - 32;
        const int c1 = int(((lv >> 8) & 15u) | (((hv >> 8) & 3u) << 4)) - 32;
        w[2 * i + 0] = half(c0) * ds;
        w[2 * i + 1] = half(c1) * ds;
    }
}

static inline void sb256_unpack_iq4(uint g, uint sm, half s, thread half* dst) {
    const half4 mag = half4(half(g & 255u), half((g >> 8) & 255u),
                            half((g >> 16) & 255u), half((g >> 24) & 255u));
    const ushort4 sgn = ushort4((sm << 15) & 0x8000u, (sm << 14) & 0x8000u,
                                (sm << 13) & 0x8000u, (sm << 12) & 0x8000u);
    const half4 v = as_type<half4>(as_type<ushort4>(mag) | sgn) * s;
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

template <>
inline void reg_dec_16<T_IQ2_S>(device const uchar* row, uint ci, thread half* w, threadgroup const uint* tab) {
    device const uchar* b = row + (ci >> 4) * 82u;
    const uint ui = ci & 15u;
    const uint ib = ui >> 1;
    const uint h = ui & 1u;
    const uint qh = b[66u + ib];
    const uint sc = b[74u + ib];
    const half s = half(rdh(b) * (0.5f + float((sc >> (4u * h)) & 15u)) * 0.25f);
    const uint l0 = 2u * h;
    const uint idx0 = uint(b[2u + 4u * ib + l0])      | ((qh << (8u - 2u * l0)) & 0x300u);
    const uint idx1 = uint(b[2u + 4u * ib + l0 + 1u]) | ((qh << (6u - 2u * l0)) & 0x300u);
    const uint s0 = b[34u + 4u * ib + l0];
    const uint s1 = b[34u + 4u * ib + l0 + 1u];
    sb256_unpack_iq4(g_iq2s(tab, idx0, 0), s0,      s, w + 0);
    sb256_unpack_iq4(g_iq2s(tab, idx0, 1), s0 >> 4, s, w + 4);
    sb256_unpack_iq4(g_iq2s(tab, idx1, 0), s1,      s, w + 8);
    sb256_unpack_iq4(g_iq2s(tab, idx1, 1), s1 >> 4, s, w + 12);
}

template <>
inline void reg_dec_16<T_IQ2_XS>(device const uchar* row, uint ci, thread half* w, threadgroup const uint* tab) {
    device const uchar* b = row + (ci >> 4) * 74u;
    const uint ui = ci & 15u;
    const uint ib = ui >> 1;
    const uint h = ui & 1u;
    device const ushort* qs = (device const ushort*)(b + 2u);
    const uint v0 = qs[4u * ib + 2u * h];
    const uint v1 = qs[4u * ib + 2u * h + 1u];
    const uint sc = b[66u + ib];
    const half s = half(rdh(b) * (0.5f + float((sc >> (4u * h)) & 15u)) * 0.25f);
    const uint sg0 = ksg(tab, 1024, v0 >> 9);
    const uint sg1 = ksg(tab, 1024, v1 >> 9);
    sb256_unpack_iq4(g_iq2xs(tab, v0 & 511u, 0), sg0,      s, w + 0);
    sb256_unpack_iq4(g_iq2xs(tab, v0 & 511u, 1), sg0 >> 4, s, w + 4);
    sb256_unpack_iq4(g_iq2xs(tab, v1 & 511u, 0), sg1,      s, w + 8);
    sb256_unpack_iq4(g_iq2xs(tab, v1 & 511u, 1), sg1 >> 4, s, w + 12);
}

template <>
inline void reg_dec_16<T_IQ2_XXS>(device const uchar* row, uint ci, thread half* w, threadgroup const uint* tab) {
    device const uchar* b = row + (ci >> 4) * 66u;
    const uint ui = ci & 15u;
    const uint ib = ui >> 1;
    const uint h = ui & 1u;
    const uint a0 = rd32(b + 2u + 8u * ib);
    const uint a1 = rd32(b + 2u + 8u * ib + 4u);
    const half s = half(rdh(b) * (0.5f + float(a1 >> 28)) * 0.25f);
    const uint l0 = 2u * h;
    const uint idx0 = (a0 >> (8u * l0)) & 255u;
    const uint idx1 = (a0 >> (8u * (l0 + 1u))) & 255u;
    const uint sg0 = ksg(tab, 512, (a1 >> (7u * l0)) & 127u);
    const uint sg1 = ksg(tab, 512, (a1 >> (7u * (l0 + 1u))) & 127u);
    sb256_unpack_iq4(g_iq2xxs(tab, idx0, 0), sg0,      s, w + 0);
    sb256_unpack_iq4(g_iq2xxs(tab, idx0, 1), sg0 >> 4, s, w + 4);
    sb256_unpack_iq4(g_iq2xxs(tab, idx1, 0), sg1,      s, w + 8);
    sb256_unpack_iq4(g_iq2xxs(tab, idx1, 1), sg1 >> 4, s, w + 12);
}

template <>
inline void reg_dec_16<T_Q4_K>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 4) * 144u;
    const uint ui = ci & 15u;
    const uint c = ui >> 2;
    const uint hi = (ui >> 1) & 1u;
    const uint m = ui & 1u;
    const float d = rdh(b), dm = rdh(b + 2);
    float sc, mn;
    scale_min_k4(int(2u * c + hi), b + 4, sc, mn);
    const half d1 = half(d * sc), m1 = half(dm * mn);
    device const uint* q4 = (device const uint*)(b + 16u + 32u * c + 16u * m);
    const uint shift = hi * 4u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint v = q4[i] >> shift;
        w[4 * i + 0] = fma(half(v & 15u), d1, -m1);
        w[4 * i + 1] = fma(half((v >> 8) & 15u), d1, -m1);
        w[4 * i + 2] = fma(half((v >> 16) & 15u), d1, -m1);
        w[4 * i + 3] = fma(half((v >> 24) & 15u), d1, -m1);
    }
}

template <>
inline void reg_dec_16<T_Q5_K>(device const uchar* row, uint ci, thread half* w, threadgroup const uint*) {
    device const uchar* b = row + (ci >> 4) * 176u;
    const uint ui = ci & 15u;
    const uint c = ui >> 2;
    const uint hi = (ui >> 1) & 1u;
    const uint m = ui & 1u;
    const float d = rdh(b), dm = rdh(b + 2);
    float sc, mn;
    scale_min_k4(int(2u * c + hi), b + 4, sc, mn);
    const half d1 = half(d * sc), m1 = half(dm * mn);
    device const uint* ql4 = (device const uint*)(b + 48u + 32u * c + 16u * m);
    device const uint* qh4 = (device const uint*)(b + 16u + 16u * m);
    const uint shift = hi * 4u;
    const uint hbit = 2u * c + hi;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint vl = ql4[i] >> shift;
        const uint vh = qh4[i] >> hbit;
        w[4 * i + 0] = fma(half((vl & 15u) | ((vh & 1u) << 4)), d1, -m1);
        w[4 * i + 1] = fma(half(((vl >> 8) & 15u) | (((vh >> 8) & 1u) << 4)), d1, -m1);
        w[4 * i + 2] = fma(half(((vl >> 16) & 15u) | (((vh >> 16) & 1u) << 4)), d1, -m1);
        w[4 * i + 3] = fma(half(((vl >> 24) & 15u) | (((vh >> 24) & 1u) << 4)), d1, -m1);
    }
}

template <>
inline void reg_dec_16<T_IQ3_S>(device const uchar* row, uint ci, thread half* w, threadgroup const uint* tab) {
    device const uchar* b = row + (ci >> 4) * 110u;
    const uint ui = ci & 15u;
    const uint ib = ui >> 1;
    const uint h = ui & 1u;
    const uint qh = b[66u + ib];
    const uint sv = b[106u + (ib >> 1)];
    const half s = half(rdh(b) * float(1u + 2u * ((sv >> (4u * (ib & 1u))) & 15u)));
    device const ushort* qsp = (device const ushort*)(b + 2u + 8u * ib + 4u * h);
    const ushort p0 = qsp[0], p1 = qsp[1];
    const uint sgb = rd32(b + 74u + 4u * ib);
    const uint sg0 = (sgb >> (8u * (2u * h))) & 255u;
    const uint sg1 = (sgb >> (8u * (2u * h + 1u))) & 255u;
    const uint gs[4] = {
        g_iq3s(tab, uint(p0 & 255u) | ((qh << (8u - 4u * h)) & 256u)),
        g_iq3s(tab, uint(p0 >> 8)   | ((qh << (7u - 4u * h)) & 256u)),
        g_iq3s(tab, uint(p1 & 255u) | ((qh << (6u - 4u * h)) & 256u)),
        g_iq3s(tab, uint(p1 >> 8)   | ((qh << (5u - 4u * h)) & 256u)),
    };
    const uint sgs[4] = {sg0, sg0 >> 4, sg1, sg1 >> 4};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint g = gs[k], sm = sgs[k];
        w[4 * k + 0] = ((sm & 1u) ? -half(g & 255u) : half(g & 255u)) * s;
        w[4 * k + 1] = ((sm & 2u) ? -half((g >> 8) & 255u) : half((g >> 8) & 255u)) * s;
        w[4 * k + 2] = ((sm & 4u) ? -half((g >> 16) & 255u) : half((g >> 16) & 255u)) * s;
        w[4 * k + 3] = ((sm & 8u) ? -half((g >> 24) & 255u) : half((g >> 24) & 255u)) * s;
    }
}

template <>
inline void reg_dec_16<T_IQ3_XXS>(device const uchar* row, uint ci, thread half* w, threadgroup const uint* tab) {
    device const uchar* b = row + (ci >> 4) * 98u;
    const uint ui = ci & 15u;
    const uint ib = ui >> 1;
    const uint h = ui & 1u;
    const uint aux = rd32(b + 66u + 4u * ib);
    const half s = half(rdh(b) * (0.5f + float(aux >> 28)) * 0.5f);
    const uint q4 = rd32(b + 2u + 8u * ib + 4u * h);
    const uint sg0 = ksg(tab, 256, (aux >> (7u * (2u * h))) & 127u);
    const uint sg1 = ksg(tab, 256, (aux >> (7u * (2u * h + 1u))) & 127u);
    const uint gs[4] = {
        g_iq3xxs(tab, q4 & 255u),
        g_iq3xxs(tab, (q4 >> 8) & 255u),
        g_iq3xxs(tab, (q4 >> 16) & 255u),
        g_iq3xxs(tab, (q4 >> 24) & 255u),
    };
    const uint sgs[4] = {sg0, sg0 >> 4, sg1, sg1 >> 4};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint g = gs[k], sm = sgs[k];
        w[4 * k + 0] = ((sm & 1u) ? -half(g & 255u) : half(g & 255u)) * s;
        w[4 * k + 1] = ((sm & 2u) ? -half((g >> 8) & 255u) : half((g >> 8) & 255u)) * s;
        w[4 * k + 2] = ((sm & 4u) ? -half((g >> 16) & 255u) : half((g >> 16) & 255u)) * s;
        w[4 * k + 3] = ((sm & 8u) ? -half((g >> 24) & 255u) : half((g >> 24) & 255u)) * s;
    }
}

struct MuseRegArgs { uint n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };

template <int F, int NT, int NSG>
kernel void muse_mma_reg(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
                         device float* Y [[buffer(2)]], constant MuseRegArgs& a [[buffer(3)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1 && !ctab) {
        load_tab<F>(tab, tid, NSG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short fm = muse_mma_fm(lane);
    const short fn = muse_mma_fn(lane);
    const int row0 = int(tg.x) * (8 * NT);

    device const uchar* wrow[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int r = min(row0 + 8 * t + int(fm), int(a.n_out) - 1);
        wrow[t] = W + ulong(r) * a.row_bytes;
    }

    const int t0 = min(int(fn),     int(a.n_tok) - 1);
    const int t1 = min(int(fn + 1), int(a.n_tok) - 1);
    const uint k_lane_off = uint((fm >> 1) * 16 + (fm & 1) * 8);
    device const float4* x0 = (device const float4*)(X + ulong(t0) * a.x_stride + k_lane_off);
    device const float4* x1 = (device const float4*)(X + ulong(t1) * a.x_stride + k_lane_off);

    simdgroup_float8x8 mc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int nch = int(a.n_in) / 64;
    for (int g = int(sg); g < nch; g += NSG) {
        // Load B (8 values of X for token pair (t0, t1)) directly into registers!
        const float4 a0 = x0[16 * g + 0];
        const float4 a1 = x0[16 * g + 1];
        const float4 b0 = x1[16 * g + 0];
        const float4 b1 = x1[16 * g + 1];
        simdgroup_half8x8 mb[8];
        mb[0].thread_elements()[0] = half(a0.x); mb[0].thread_elements()[1] = half(b0.x);
        mb[1].thread_elements()[0] = half(a0.y); mb[1].thread_elements()[1] = half(b0.y);
        mb[2].thread_elements()[0] = half(a0.z); mb[2].thread_elements()[1] = half(b0.z);
        mb[3].thread_elements()[0] = half(a0.w); mb[3].thread_elements()[1] = half(b0.w);
        mb[4].thread_elements()[0] = half(a1.x); mb[4].thread_elements()[1] = half(b1.x);
        mb[5].thread_elements()[0] = half(a1.y); mb[5].thread_elements()[1] = half(b1.y);
        mb[6].thread_elements()[0] = half(a1.z); mb[6].thread_elements()[1] = half(b1.z);
        mb[7].thread_elements()[0] = half(a1.w); mb[7].thread_elements()[1] = half(b1.w);

        const uint ci = uint(4 * g + (fn >> 1));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            half w[16];
            reg_dec_16<F>(wrow[t], ci, w, tab);
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = w[s];
                ma.thread_elements()[1] = w[s + 8];
                simdgroup_multiply_accumulate(mc[t], ma, mb[s], mc[t]);
            }
        }
    }

    // Single reduction across NSG simdgroups at the very end!
    threadgroup float red[NSG * NT * 64];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        red[(int(sg) * NT + t) * 64 + 2 * int(lane) + 0] = mc[t].thread_elements()[0];
        red[(int(sg) * NT + t) * 64 + 2 * int(lane) + 1] = mc[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < NT * 64; idx += NSG * 32) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < NSG; ++k) sum += red[k * (NT * 64) + idx];
        const int t = idx >> 6;
        const int l = (idx & 63) >> 1;
        const int e = idx & 1;
        const int r0 = row0 + 8 * t + int(muse_mma_fm(ushort(l)));
        const int r1 = int(muse_mma_fn(ushort(l))) + e;
        if (r0 < int(a.n_out) && r1 < int(a.n_tok)) {
            Y[ulong(r1) * a.y_stride + uint(r0)] = sum;
        }
    }
}

#define MREG_(F, NT, S) template [[host_name("muse_mma_reg_" #F "_" #NT "_" #S)]] kernel decltype(muse_mma_reg<F, NT, S>) muse_mma_reg<F, NT, S>;
#define MREG(F, NT, S) MREG_(F, NT, S)
#define MREG_SET(F) MREG(F, 1, 4) MREG(F, 2, 4) MREG(F, 4, 4) MREG(F, 2, 2) MREG(F, 4, 2)
MREG_SET(T_Q4_K) MREG_SET(T_Q5_K) MREG_SET(T_Q6_K) MREG_SET(T_Q3_K) MREG_SET(T_Q2_K) MREG_SET(T_Q2_0) MREG_SET(T_Q8_0)
MREG_SET(T_IQ4_XS) MREG_SET(T_IQ3_S) MREG_SET(T_IQ3_XXS) MREG_SET(T_IQ2_S) MREG_SET(T_IQ2_XS) MREG_SET(T_IQ2_XXS)
MREG_SET(T_IQ1_M) MREG_SET(T_IQ1_S)

// ---- 9b. N-split Zero-Barrier Superblock-256 simdgroup_half8x8 M=8 GEMM (half X, branchless IQ3 signs) ---------
// Disjoint rows per simdgroup -> ZERO reduction buffer and ZERO barriers inside/after the K loop!
// Superblock-256 headers (d, dm, scales, qh, sv) are loaded ONCE per 256 weights and reused across c=0..3.

static inline void sb256_scale_min_k4(int j, thread const uchar* q, thread float& d, thread float& m) {
    if (j < 4) {
        d = float(q[j] & 63u);
        m = float(q[j + 4] & 63u);
    } else {
        d = float((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

template <int F> struct Sb256;

template <> struct Sb256<T_Q4_K> {
    enum { BB = 144u };
    float d, dm;
    uchar sc[12];
    inline void load_hdr(device const uchar* bp, uint /*m*/) {
        d = rdh(bp);
        dm = rdh(bp + 2u);
        #pragma unroll
        for (int i = 0; i < 12; ++i) sc[i] = bp[4u + i];
    }
    inline void dec_c(device const uchar* bp, uint c, uint hi, uint m, thread half* w, threadgroup const uint*) const {
        float scf, mnf;
        sb256_scale_min_k4(int(2u * c + hi), sc, scf, mnf);
        const half d1 = half(d * scf), m1 = half(dm * mnf);
        device const uint* q4 = (device const uint*)(bp + 16u + 32u * c + 16u * m);
        const uint shift = hi * 4u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint v = q4[i] >> shift;
            w[4 * i + 0] = fma(half(v & 15u), d1, -m1);
            w[4 * i + 1] = fma(half((v >> 8) & 15u), d1, -m1);
            w[4 * i + 2] = fma(half((v >> 16) & 15u), d1, -m1);
            w[4 * i + 3] = fma(half((v >> 24) & 15u), d1, -m1);
        }
    }
};

template <> struct Sb256<T_Q5_K> {
    enum { BB = 176u };
    float d, dm;
    uchar sc[12];
    uint qh4[4];
    inline void load_hdr(device const uchar* bp, uint m) {
        d = rdh(bp);
        dm = rdh(bp + 2u);
        #pragma unroll
        for (int i = 0; i < 12; ++i) sc[i] = bp[4u + i];
        device const uint* qhp = (device const uint*)(bp + 16u + 16u * m);
        #pragma unroll
        for (int i = 0; i < 4; ++i) qh4[i] = qhp[i];
    }
    inline void dec_c(device const uchar* bp, uint c, uint hi, uint m, thread half* w, threadgroup const uint*) const {
        float scf, mnf;
        sb256_scale_min_k4(int(2u * c + hi), sc, scf, mnf);
        const half d1 = half(d * scf), m1 = half(dm * mnf);
        device const uint* ql4 = (device const uint*)(bp + 48u + 32u * c + 16u * m);
        const uint shift = hi * 4u;
        const uint hbit = 2u * c + hi;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint vl = ql4[i] >> shift;
            const uint vh = qh4[i] >> hbit;
            w[4 * i + 0] = fma(half((vl & 15u) | ((vh & 1u) << 4)), d1, -m1);
            w[4 * i + 1] = fma(half(((vl >> 8) & 15u) | (((vh >> 8) & 1u) << 4)), d1, -m1);
            w[4 * i + 2] = fma(half(((vl >> 16) & 15u) | (((vh >> 16) & 1u) << 4)), d1, -m1);
            w[4 * i + 3] = fma(half(((vl >> 24) & 15u) | (((vh >> 24) & 1u) << 4)), d1, -m1);
        }
    }
};

template <> struct Sb256<T_IQ3_S> {
    enum { BB = 110u };
    float d;
    uint sv32, qh0, qh1;
    inline void load_hdr(device const uchar* bp, uint /*m*/) {
        d = rdh(bp);
        qh0 = rd32(bp + 66u);
        qh1 = rd32(bp + 70u);
        sv32 = rd32(bp + 106u);
    }
    inline void dec_c(device const uchar* bp, uint c, uint hi, uint h, thread half* w, threadgroup const uint* tab) const {
        const uint ib = 2u * c + hi;
        const uint qh = ((ib < 4u ? qh0 : qh1) >> (8u * (ib & 3u))) & 255u;
        const uint sv_nib = (sv32 >> (4u * ib)) & 15u;
        const half s = half(d * float(1u + 2u * sv_nib));
        device const ushort* qsp = (device const ushort*)(bp + 2u + 8u * ib + 4u * h);
        const ushort p0 = qsp[0], p1 = qsp[1];
        const uint sgb = rd32(bp + 74u + 4u * ib);
        const uint sg0 = (sgb >> (8u * (2u * h))) & 255u;
        const uint sg1 = (sgb >> (8u * (2u * h + 1u))) & 255u;
        sb256_unpack_iq4(g_iq3s(tab, uint(p0 & 255u) | ((qh << (8u - 4u * h)) & 256u)), sg0,      s, w + 0);
        sb256_unpack_iq4(g_iq3s(tab, uint(p0 >> 8)   | ((qh << (7u - 4u * h)) & 256u)), sg0 >> 4, s, w + 4);
        sb256_unpack_iq4(g_iq3s(tab, uint(p1 & 255u) | ((qh << (6u - 4u * h)) & 256u)), sg1,      s, w + 8);
        sb256_unpack_iq4(g_iq3s(tab, uint(p1 >> 8)   | ((qh << (5u - 4u * h)) & 256u)), sg1 >> 4, s, w + 12);
    }
};

template <> struct Sb256<T_IQ3_XXS> {
    enum { BB = 98u };
    float d_half;
    inline void load_hdr(device const uchar* bp, uint /*m*/) {
        d_half = rdh(bp) * 0.5f;
    }
    inline void dec_c(device const uchar* bp, uint c, uint hi, uint h, thread half* w, threadgroup const uint* tab) const {
        const uint ib = 2u * c + hi;
        const uint aux = rd32(bp + 66u + 4u * ib);
        const half s = half(d_half * (0.5f + float(aux >> 28)));
        const uint q4 = rd32(bp + 2u + 8u * ib + 4u * h);
        const uint sg0 = ksg(tab, 256, (aux >> (7u * (2u * h))) & 127u);
        const uint sg1 = ksg(tab, 256, (aux >> (7u * (2u * h + 1u))) & 127u);
        sb256_unpack_iq4(g_iq3xxs(tab, q4 & 255u),         sg0,      s, w + 0);
        sb256_unpack_iq4(g_iq3xxs(tab, (q4 >> 8) & 255u),  sg0 >> 4, s, w + 4);
        sb256_unpack_iq4(g_iq3xxs(tab, (q4 >> 16) & 255u), sg1,      s, w + 8);
        sb256_unpack_iq4(g_iq3xxs(tab, (q4 >> 24) & 255u), sg1 >> 4, s, w + 12);
    }
};

template <int F, int NT, int NSG>
kernel void muse_mma_sb256(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
                           device float* Y [[buffer(2)]], constant MuseRegArgs& a [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1 && !ctab) {
        load_tab<F>(tab, tid, NSG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short fm = muse_mma_fm(lane);
    const short fn = muse_mma_fn(lane);
    const int row0 = (int(tg.x) * NSG + int(sg)) * (8 * NT);
    if (row0 >= int(a.n_out)) return;

    device const uchar* wrow[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int r = min(row0 + 8 * t + int(fm), int(a.n_out) - 1);
        wrow[t] = W + ulong(r) * a.row_bytes;
    }

    const int t0 = min(int(fn),     int(a.n_tok) - 1);
    const int t1 = min(int(fn + 1), int(a.n_tok) - 1);
    const uint k_lane_off = uint((fm >> 1) * 16 + (fm & 1) * 8);
    device const half4* x0 = (device const half4*)(X + ulong(t0) * a.x_stride + k_lane_off);
    device const half4* x1 = (device const half4*)(X + ulong(t1) * a.x_stride + k_lane_off);

    const uint sub = uint(fn >> 1);
    const uint hi  = (sub >> 1) & 1u;
    const uint m   = sub & 1u;

    simdgroup_float8x8 mc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sb = int(a.n_in) / 256;
    for (int blk = 0; blk < n_sb; ++blk) {
        const uint boff = uint(blk) * Sb256<F>::BB;
        Sb256<F> hdr[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) hdr[t].load_hdr(wrow[t] + boff, m);

        #pragma unroll
        for (uint c = 0; c < 4u; ++c) {
            const uint g = uint(4 * blk) + c;
            const half4 a0 = x0[16u * g + 0u];
            const half4 a1 = x0[16u * g + 1u];
            const half4 b0 = x1[16u * g + 0u];
            const half4 b1 = x1[16u * g + 1u];
            simdgroup_half8x8 mb[8];
            mb[0].thread_elements()[0] = a0.x; mb[0].thread_elements()[1] = b0.x;
            mb[1].thread_elements()[0] = a0.y; mb[1].thread_elements()[1] = b0.y;
            mb[2].thread_elements()[0] = a0.z; mb[2].thread_elements()[1] = b0.z;
            mb[3].thread_elements()[0] = a0.w; mb[3].thread_elements()[1] = b0.w;
            mb[4].thread_elements()[0] = a1.x; mb[4].thread_elements()[1] = b1.x;
            mb[5].thread_elements()[0] = a1.y; mb[5].thread_elements()[1] = b1.y;
            mb[6].thread_elements()[0] = a1.z; mb[6].thread_elements()[1] = b1.z;
            mb[7].thread_elements()[0] = a1.w; mb[7].thread_elements()[1] = b1.w;

            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                half w[16];
                hdr[t].dec_c(wrow[t] + boff, c, hi, m, w, tab);
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = w[s];
                    ma.thread_elements()[1] = w[s + 8];
                    simdgroup_multiply_accumulate(mc[t], ma, mb[s], mc[t]);
                }
            }
        }
    }

    // Direct epilogue write: ZERO threadgroup memory, ZERO barriers!
    const int c0 = int(fn);
    const int c1 = int(fn + 1);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int r0 = row0 + 8 * t + int(fm);
        if (r0 < int(a.n_out)) {
            if (c0 < int(a.n_tok)) Y[ulong(c0) * a.y_stride + uint(r0)] = mc[t].thread_elements()[0];
            if (c1 < int(a.n_tok)) Y[ulong(c1) * a.y_stride + uint(r0)] = mc[t].thread_elements()[1];
        }
    }
}

template <> struct Sb256<T_IQ4_XS> {
    enum { BB = 136u };
    float d;
    uint sh, sl;
    inline void load_hdr(device const uchar* bp, uint /*m*/) {
        d = rdh(bp);
        sh = *(device const ushort*)(bp + 2u);
        sl = rd32(bp + 4u);
    }
    inline void dec_c(device const uchar* bp, uint c, uint hi, uint m, thread half* w, threadgroup const uint*) const {
        const uint ui = 2u * c + hi;
        const int ls = int((sl >> (4u * ui)) & 15u) | int(((sh >> (2u * ui)) & 3u) << 4);
        const half s = half(d * float(ls - 32));
        device const uint* p = (device const uint*)(bp + 8u + 16u * ui);
        const uint shift = m * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint v = p[j] >> shift;
            w[4 * j + 0] = half(kvalues_iq4nl[v & 15u]) * s;
            w[4 * j + 1] = half(kvalues_iq4nl[(v >> 8) & 15u]) * s;
            w[4 * j + 2] = half(kvalues_iq4nl[(v >> 16) & 15u]) * s;
            w[4 * j + 3] = half(kvalues_iq4nl[(v >> 24) & 15u]) * s;
        }
    }
};

#define MSB_(F, NT, S) template [[host_name("muse_mma_sb256_" #F "_" #NT "_" #S)]] kernel decltype(muse_mma_sb256<F, NT, S>) muse_mma_sb256<F, NT, S>;
#define MSB(F, NT, S) MSB_(F, NT, S)
#define MSB_SET(F) MSB(F, 1, 1) MSB(F, 2, 1) MSB(F, 1, 2) MSB(F, 2, 2) MSB(F, 4, 2) MSB(F, 1, 4) MSB(F, 2, 4) MSB(F, 4, 4)
MSB_SET(T_Q4_K) MSB_SET(T_Q5_K) MSB_SET(T_IQ4_XS) MSB_SET(T_IQ3_S) MSB_SET(T_IQ3_XXS)

// ---- 10. Tiled GQA-16 simdgroup_half8x8 FlashAttention Prefill Kernels (D=128, GQA=16:1, BK=32) -------------------
// Processes 1 query token x all 16 Q heads of one KV head per threadgroup (128 threads = 4 simdgroups).
// Uses ~16.3 KB threadgroup memory; replaces scalar per-head KV loops during prefill (T > 8).

static inline void muse_prefill_gqa16_step(
    threadgroup const half* Q_tg,
    threadgroup const half* KV_tg,
    threadgroup float* S_tg,
    threadgroup half* P_tg,
    threadgroup float* m_tg,
    threadgroup float* l_tg,
    threadgroup float* alpha_tg,
    thread simdgroup_float8x8* mo,
    uint p0, uint p_end,
    ushort sg, ushort lane, short fm,
    uint row_blk, uint col0, uint col1, uint d_off) {
    // 1. S = Q @ K^T (16 x 32)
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

    // 2. Online softmax over BK=32 columns (4 rows per simdgroup)
    const bool valid = (p0 + lane < p_end);
    for (uint i = 0; i < 4u; ++i) {
        const uint r = sg * 4u + i;
        const float s = valid ? S_tg[r * 32u + lane] : -INFINITY;
        const float rmax = simd_max(s);
        const float mo_old = m_tg[r];
        const float nm = max(mo_old, rmax);
        const float alpha = (mo_old == -INFINITY) ? 0.0f : exp(mo_old - nm);
        const float pv = valid ? exp(s - nm) : 0.0f;
        const float rsum = simd_sum(pv);
        P_tg[r * 32u + lane] = half(pv);
        if (lane == 0) {
            m_tg[r] = nm;
            l_tg[r] = l_tg[r] * alpha + rsum;
            alpha_tg[r] = alpha;
        }
    }
    (void)fm;
    (void)mo;
}

static inline void muse_prefill_gqa16_pv(
    threadgroup const half* P_tg,
    threadgroup const half* KV_tg,
    threadgroup const float* alpha_tg,
    thread simdgroup_float8x8* mo,
    uint row_blk, uint d_off, short fm) {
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
}

kernel void muse_attn_f16_prefill(device const float* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]],
                                  device const half* V_cache [[buffer(2)]], device float* O [[buffer(3)]],
                                  constant MuseAttnArgs& a [[buffer(4)]],
                                  uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint kvh = tg.y;
    const uint qh0 = kvh * 16u;
    const uint kv_stride = a.n_head_kv * 128u;
    const uint pos_q = a.pos0 + t;
    const uint p_beg = (a.swa_win > 0u && pos_q + 1u > a.swa_win) ? (pos_q + 1u - a.swa_win) : 0u;
    const uint p_end = pos_q + 1u;

    threadgroup half Q_tg[16u * 136u];
    threadgroup half KV_tg[32u * 136u];
    threadgroup float S_tg[16u * 32u];
    threadgroup half P_tg[16u * 32u];
    threadgroup float m_tg[16];
    threadgroup float l_tg[16];
    threadgroup float alpha_tg[16];

    // Cooperative Q load (128 threads x 16 elements = 16 x 128)
    {
        const uint qr = tid >> 3;
        const uint qc = (tid & 7u) * 16u;
        device const float* qsrc = Q + ulong(t) * (a.n_head * 128u) + (qh0 + qr) * 128u + qc;
        threadgroup half* qdst = Q_tg + qr * 136u + qc;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 qv = *(device const float4*)(qsrc + i * 4) * a.scale;
            *(threadgroup half4*)(qdst + i * 4) = half4(qv);
        }
        if (tid < 16u) { m_tg[tid] = -INFINITY; l_tg[tid] = 0.0f; alpha_tg[tid] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_blk = uint(sg) >> 1;
    const uint col0 = (uint(sg) & 1u) * 16u;
    const uint col1 = col0 + 8u;
    const uint d_off = (uint(sg) & 1u) * 64u;
    const short fm = muse_mma_fm(lane);

    simdgroup_float8x8 mo[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) mo[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint kv_r = tid >> 2;
    const uint kv_c = (tid & 3u) * 32u;

    for (uint p0 = p_beg; p0 < p_end; p0 += 32u) {
        // Load K tile [32, 128]
        const uint p = p0 + kv_r;
        threadgroup half* dst = KV_tg + kv_r * 136u + kv_c;
        if (p < p_end) {
            const uint slot = (a.ring_cap > 0u) ? (p % a.ring_cap) : p;
            device const half* src = K_cache + ulong(slot) * kv_stride + kvh * 128u + kv_c;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                *(threadgroup half4*)(dst + i * 4) = *(device const half4*)(src + i * 4);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        muse_prefill_gqa16_step(Q_tg, KV_tg, S_tg, P_tg, m_tg, l_tg, alpha_tg,
                                mo, p0, p_end, sg, lane, fm, row_blk, col0, col1, d_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V tile [32, 128]
        if (p < p_end) {
            const uint slot = (a.ring_cap > 0u) ? (p % a.ring_cap) : p;
            device const half* src = V_cache + ulong(slot) * kv_stride + kvh * 128u + kv_c;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                *(threadgroup half4*)(dst + i * 4) = *(device const half4*)(src + i * 4);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        muse_prefill_gqa16_pv(P_tg, KV_tg, alpha_tg, mo, row_blk, d_off, fm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float lg = l_tg[row_blk * 8u + uint(fm)];
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    device float* o_base = O + ulong(t) * (a.n_head * 128u) + (qh0 + row_blk * 8u) * 128u + d_off;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mo[j].thread_elements()[0] *= inv_l;
        mo[j].thread_elements()[1] *= inv_l;
        simdgroup_store(mo[j], o_base + uint(j * 8), 128u);
    }
}

kernel void muse_global_attn_q4_1_prefill(device const float* Q [[buffer(0)]], device const uchar* K_cache [[buffer(1)]],
                                          device const uchar* V_cache [[buffer(2)]], device float* O [[buffer(3)]],
                                          constant MuseAttnArgs& a [[buffer(4)]],
                                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint kvh = tg.y;
    const uint qh0 = kvh * 16u;
    const uint b_per_h = 80u;
    const uint kv_b_stride = a.n_head_kv * b_per_h;
    const uint p_end = a.pos0 + t + 1u;

    threadgroup half Q_tg[16u * 136u];
    threadgroup half KV_tg[32u * 136u];
    threadgroup float S_tg[16u * 32u];
    threadgroup half P_tg[16u * 32u];
    threadgroup float m_tg[16];
    threadgroup float l_tg[16];
    threadgroup float alpha_tg[16];

    {
        const uint qr = tid >> 3;
        const uint qc = (tid & 7u) * 16u;
        device const float* qsrc = Q + ulong(t) * (a.n_head * 128u) + (qh0 + qr) * 128u + qc;
        threadgroup half* qdst = Q_tg + qr * 136u + qc;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 qv = *(device const float4*)(qsrc + i * 4) * a.scale;
            *(threadgroup half4*)(qdst + i * 4) = half4(qv);
        }
        if (tid < 16u) { m_tg[tid] = -INFINITY; l_tg[tid] = 0.0f; alpha_tg[tid] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_blk = uint(sg) >> 1;
    const uint col0 = (uint(sg) & 1u) * 16u;
    const uint col1 = col0 + 8u;
    const uint d_off = (uint(sg) & 1u) * 64u;
    const short fm = muse_mma_fm(lane);

    simdgroup_float8x8 mo[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) mo[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint kv_r = tid >> 2;
    const uint blk_i = tid & 3u;

    for (uint p0 = 0u; p0 < p_end; p0 += 32u) {
        const uint p = p0 + kv_r;
        threadgroup half* dst = KV_tg + kv_r * 136u + blk_i * 32u;
        // Dequantize K Q4_1 block [32 elements] directly into KV_tg
        if (p < p_end) {
            device const uchar* blk = K_cache + ulong(p) * kv_b_stride + kvh * b_per_h + blk_i * 20u;
            const half d = *(device const half*)(blk);
            const half mn = *(device const half*)(blk + 2);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uchar q = blk[4 + j];
                dst[j]      = fma(half(q & 0xFu), d, mn);
                dst[j + 16] = fma(half(q >> 4),   d, mn);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        muse_prefill_gqa16_step(Q_tg, KV_tg, S_tg, P_tg, m_tg, l_tg, alpha_tg,
                                mo, p0, p_end, sg, lane, fm, row_blk, col0, col1, d_off);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Dequantize V Q4_1 block [32 elements] directly into KV_tg
        if (p < p_end) {
            device const uchar* blk = V_cache + ulong(p) * kv_b_stride + kvh * b_per_h + blk_i * 20u;
            const half d = *(device const half*)(blk);
            const half mn = *(device const half*)(blk + 2);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uchar q = blk[4 + j];
                dst[j]      = fma(half(q & 0xFu), d, mn);
                dst[j + 16] = fma(half(q >> 4),   d, mn);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) *(threadgroup half4*)(dst + i * 4) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        muse_prefill_gqa16_pv(P_tg, KV_tg, alpha_tg, mo, row_blk, d_off, fm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float lg = l_tg[row_blk * 8u + uint(fm)];
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    device float* o_base = O + ulong(t) * (a.n_head * 128u) + (qh0 + row_blk * 8u) * 128u + d_off;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mo[j].thread_elements()[0] *= inv_l;
        mo[j].thread_elements()[1] *= inv_l;
        simdgroup_store(mo[j], o_base + uint(j * 8), 128u);
    }
}

