// engine/metal/kernels/nemochonk.metal - Mistral 5 NemoChonk-Nano-95B Metal kernels.
//
// Reuses quant.metal (all GGML types including T_MXFP4 = 39) for dequantization and dot products.
// Dense matmuls reuse gemv.metal / mma.metal / dense_mm.metal directly from the host engine.
//
// Exact formulas verified against llama.cpp (src/models/nemochonk.cpp, src/llama-graph.cpp,
// ggml/src/ggml-cpu/ops.cpp):
//   - Wide Residual (3 streams, layout [T, 3, D])
//   - Gated DeltaProduct (P=3 Householder steps, h=24, d=128, v=64, scale=1/sqrt(128))
//   - DSA MQA-16 + Lightning Indexer (4 heads, dim=128, top_k=2048, NoPE, scale=1/16)
//   - Clamped ReLU^2: relu(16 * tanh(x / 16))^2
//   - Latent Shortcut MoE (2-matrix up+down, no gate matrix, latent=768, ff=4096, topk=10,
//     sigmoid router + score-space bias, unbiased probs normalized * 3.16)

// Expects quant.metal compiled ahead of it in cx.compile({"quant.metal", "nemochonk.metal"}).

constant uint NC_D_MODEL = 3072u;
constant uint NC_STREAMS = 3u;
constant uint NC_SSM_H = 24u;
constant uint NC_SSM_D = 128u;
constant uint NC_SSM_V = 64u;
constant uint NC_SSM_R = 3u;
constant uint NC_SSM_CONV_K = 4u;
constant uint NC_SSM_CH = 16896u; // 24 * (128 + 3 * (128 + 64))
constant uint NC_ATTN_QH = 16u;
constant uint NC_ATTN_HD = 256u;
constant uint NC_IDX_H = 4u;
constant uint NC_IDX_D = 128u;
constant uint NC_IDX_TOPK = 2048u;
constant uint NC_MOE_LATENT = 768u;
constant uint NC_MOE_NE = 512u;
constant uint NC_MOE_TOPK = 10u;

// ---- Helper: scalar soft-clamped ReLU^2 (exact match to build_relu_clamp in llama-graph.cpp) ---
static inline float nc_relu2_clamp_f(float x, float limit = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    // Note: tanh(x / limit) > 0 for x > 0
    const float t = (limit > 0.0f) ? (limit * precise::tanh(x / limit)) : x;
    return t * t;
}

// ---- Helper: unit decoder supporting ALL NemoChonk GGUF formats (reuses quant.metal deq<F>) ---
// For types already implemented in quant.metal (IQ2_*, IQ3_*, IQ1_M, IQ4_*, Q8_0, MXFP4, NVFP4),
// delegates straight to deq<F>. Adds exact decoders for IQ1_S, Q3_K, Q4_K, Q5_K, Q6_K, BF16, F32.
template <int F>
static inline float nc_deq_row_unit(device const uchar* row, uint u, thread float* q, threadgroup const uint* tab) {
    const uint upb = fmt<F>::QK / fmt<F>::UNIT;
    const uint bi = u / upb;
    const uint ui = u % upb;
    return deq<F>(row + ulong(bi) * ulong(fmt<F>::BB), int(ui), q, tab);
}

// IQ1_S: 256 values = 16 units of 16; 50 bytes/block
template <>
inline float nc_deq_row_unit<T_IQ1_S>(device const uchar* row, uint u, thread float* q, threadgroup const uint*) {
    const uint bi = u >> 4;
    const uint ui = u & 15u;
    const uint ib = ui >> 1;
    const uint h = ui & 1u;
    device const uchar* b = row + ulong(bi) * 50ul;
    const float d = rdh(b);
    const ushort qh = ushort(b[34 + 2 * ib]) | (ushort(b[35 + 2 * ib]) << 8);
    const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    device const uchar* qs = b + 2 + 4 * ib + 2 * h;
    const uint s0 = uint(qs[0]) | (((uint(qh) >> (3u * (2u * h + 0u))) & 7u) << 8);
    const uint s1 = uint(qs[1]) | (((uint(qh) >> (3u * (2u * h + 1u))) & 7u) << 8);
    const ulong g0 = iq1s_grid[s0];
    const ulong g1 = iq1s_grid[s1];
    for (int j = 0; j < 8; ++j) {
        const uint b0 = uint((g0 >> (8 * j)) & 0xFFu);
        const uint b1 = uint((g1 >> (8 * j)) & 0xFFu);
        q[j]     = float(int(b0) - ((b0 & 0x80u) ? 256 : 0)) + delta;
        q[j + 8] = float(int(b1) - ((b1 & 0x80u) ? 256 : 0)) + delta;
    }
    return dl;
}

template <>
inline float nc_deq_row_unit<T_F32>(device const uchar* row, uint u, thread float* q, threadgroup const uint*) {
    device const float4* p = (device const float4*)(row + ulong(u) * 64ul);
    for (int k = 0; k < 4; ++k) {
        const float4 v = p[k];
        q[4 * k] = v.x; q[4 * k + 1] = v.y; q[4 * k + 2] = v.z; q[4 * k + 3] = v.w;
    }
    return 1.0f;
}

template <>
inline float nc_deq_row_unit<T_BF16>(device const uchar* row, uint u, thread float* q, threadgroup const uint*) {
    device const ushort* p = (device const ushort*)(row + ulong(u) * 32ul);
    for (int k = 0; k < 16; ++k) q[k] = as_type<float>(uint(p[k]) << 16);
    return 1.0f;
}

static inline void nc_sc_min_k4(int j, device const uchar* sc, thread float& s, thread float& m) {
    if (j < 4) { s = float(sc[j] & 63); m = float(sc[j + 4] & 63); }
    else {
        s = float((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
        m = float((sc[j + 4] >> 4)  | ((sc[j]     >> 6) << 4));
    }
}

// Q4_K: 256 values = 8 units of 32; 144 bytes/block (exact match to ggml dequantize_row_q4_K)
// Unit u (0..7): c = u >> 1 (64-block), m = u & 1 (0 = low nibble of 32 bytes, 1 = high nibble)
template <>
inline float nc_deq_row_unit<T_Q4_K>(device const uchar* row, uint u, thread float* q, threadgroup const uint*) {
    device const uchar* b = row + ulong(u >> 3) * 144ul;
    const int ui = int(u & 7u), c = ui >> 1, m = ui & 1;
    const float d = rdh(b), dm = rdh(b + 2);
    float sc, mn;
    nc_sc_min_k4(ui, b + 4, sc, mn);
    const float d0 = d * sc, mm0 = dm * mn;
    device const uchar* qp = b + 16 + 32 * c;
    if (m == 0) {
        for (int j = 0; j < 32; ++j) q[j] = d0 * float(qp[j] & 0xF) - mm0;
    } else {
        for (int j = 0; j < 32; ++j) q[j] = d0 * float(qp[j] >> 4)  - mm0;
    }
    return 1.0f;
}

// Q5_K: 256 values = 8 units of 32; 176 bytes/block (exact match to ggml dequantize_row_q5_K)
template <>
inline float nc_deq_row_unit<T_Q5_K>(device const uchar* row, uint u, thread float* q, threadgroup const uint*) {
    device const uchar* b = row + ulong(u >> 3) * 176ul;
    const int ui = int(u & 7u), c = ui >> 1, m = ui & 1;
    const float d = rdh(b), dm = rdh(b + 2);
    float sc, mn;
    nc_sc_min_k4(ui, b + 4, sc, mn);
    const float d0 = d * sc, mm0 = dm * mn;
    device const uchar* qp = b + 48 + 32 * c;
    device const uchar* hp = b + 16;
    const uchar hbit = uchar(1u << ui);
    if (m == 0) {
        for (int j = 0; j < 32; ++j) q[j] = d0 * float((qp[j] & 0xF) | ((hp[j] & hbit) ? 16 : 0)) - mm0;
    } else {
        for (int j = 0; j < 32; ++j) q[j] = d0 * float((qp[j] >> 4)  | ((hp[j] & hbit) ? 16 : 0)) - mm0;
    }
    return 1.0f;
}

// Q6_K: 256 values = 8 units of 32; 210 bytes/block (exact match to ggml dequantize_row_q6_K)
template <>
inline float nc_deq_row_unit<T_Q6_K>(device const uchar* row, uint u, thread float* q, threadgroup const uint*) {
    device const uchar* b = row + ulong(u >> 3) * 210ul;
    const int ui = int(u & 7u), n = ui >> 2, q32 = ui & 3;
    const int hi_nib = q32 >> 1;      // 0 -> low nibble of ql, 1 -> high nibble of ql
    const int lo_off = q32 & 1;       // 0 -> ql[0..31], 1 -> ql[32..63]
    device const uchar* ql = b + 64 * n + 32 * lo_off;
    device const uchar* qh = b + 128 + 32 * n;
    device const char* sc = (device const char*)(b + 192) + 8 * n + 2 * q32;
    const float d = rdh(b + 208);
    const float d0 = d * float(sc[0]);
    const float d1 = d * float(sc[1]);
    const int qh_sh = 2 * q32;
    for (int l = 0; l < 32; ++l) {
        const uchar qln = hi_nib ? (ql[l] >> 4) : (ql[l] & 0xF);
        const int v = int(qln | (((qh[l] >> qh_sh) & 3) << 4)) - 32;
        q[l] = (l < 16 ? d0 : d1) * float(v);
    }
    return 1.0f;
}

// Q3_K: 256 values = 8 units of 32; 110 bytes/block (exact match to ggml dequantize_row_q3_K)
template <>
inline float nc_deq_row_unit<T_Q3_K>(device const uchar* row, uint u, thread float* q, threadgroup const uint*) {
    device const uchar* b = row + ulong(u >> 3) * 110ul;
    const int ui = int(u & 7u), n = ui >> 2, j = ui & 3;
    device const uchar* hm = b;
    device const uchar* qs = b + 32 + 32 * n;
    device const uchar* s = b + 96;
    const int i0 = 8 * n + 2 * j, i1 = i0 + 1;
    const int l0 = (i0 < 8 ? s[i0] & 0xF : s[i0 - 8] >> 4) | (((s[8 + (i0 & 3)] >> (2 * (i0 >> 2))) & 3) << 4);
    const int l1 = (i1 < 8 ? s[i1] & 0xF : s[i1 - 8] >> 4) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
    const float d = rdh(b + 108);
    const float d0 = d * float(l0 - 32);
    const float d1 = d * float(l1 - 32);
    const uchar hbit = uchar(1u << (4 * n + j));
    for (int k = 0; k < 16; ++k) {
        const int q0 = int((qs[k] >> (2 * j)) & 3)      - ((hm[k]      & hbit) ? 0 : 4);
        const int q1 = int((qs[k + 16] >> (2 * j)) & 3) - ((hm[k + 16] & hbit) ? 0 : 4);
        q[k]      = d0 * float(q0);
        q[k + 16] = d1 * float(q1);
    }
    return 1.0f;
}

// ---- 1. Embedding lookup -> 3-stream Wide Residual [T, 3, D] ----------------------------------
template <int F>
kernel void nc_embed_init(device const uchar* embd_tbl [[buffer(0)]],
                          device const int* tok_ids [[buffer(1)]],
                          device float* streams [[buffer(2)]],
                          constant uint& D [[buffer(3)]],
                          constant uint& T [[buffer(4)]],
                          uint2 tid [[thread_position_in_grid]]) {
    const uint d = tid.x;
    const uint t = tid.y;
    if (d >= D || t >= T) return;
    threadgroup uint dummy_tab[1];
    const uint nb = D / fmt<F>::QK;
    const uint u = d / fmt<F>::UNIT;
    const uint in_u = d % fmt<F>::UNIT;
    const uint tok = uint(tok_ids[t]);
    device const uchar* row = embd_tbl + ulong(tok) * ulong(nb) * ulong(fmt<F>::BB);
    float q[32];
    const float s = nc_deq_row_unit<F>(row, u, q, dummy_tab);
    const float val = s * q[in_u];
    const ulong base = ulong(t) * ulong(NC_STREAMS) * ulong(D) + ulong(d);
    streams[base] = val;
    streams[base + D] = val;
    streams[base + 2u * D] = val;
}
#define INST_EMB(name, F) template [[host_name("nc_embed_init_" #name)]] \
    kernel decltype(nc_embed_init<F>) nc_embed_init<F>
INST_EMB(q4k, T_Q4_K);
INST_EMB(q5k, T_Q5_K);
INST_EMB(q6k, T_Q6_K);
INST_EMB(q80, T_Q8_0);
INST_EMB(bf16, T_BF16);
INST_EMB(f32, T_F32);
#undef INST_EMB

// ---- 2. Wide Residual read + RMSNorm ----------------------------------------------------------
// grid: (T, 1, 1), tg: (256, 1, 1)
kernel void nc_hc_read_norm(device const float* streams [[buffer(0)]],
                            device const float* hc_w [[buffer(1)]],     // [3]
                            device const float* norm_w [[buffer(2)]],   // [D]
                            device float* out [[buffer(3)]],            // [T, D]
                            constant uint& D [[buffer(4)]],
                            constant float& eps [[buffer(5)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint nth [[threads_per_threadgroup]]) {
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    device const float* s0 = streams + ulong(t) * ulong(NC_STREAMS) * ulong(D);
    device const float* s1 = s0 + D;
    device const float* s2 = s0 + 2u * D;
    device float* dst = out + ulong(t) * ulong(D);
    float sum2 = 0.0f;
    for (uint d = tid; d < D; d += nth) {
        const float v = w0 * s0[d] + w1 * s1[d] + w2 * s2[d];
        dst[d] = v;
        sum2 += v * v;
    }
    threadgroup float red[32];
    const float sg = simd_sum(sum2);
    const uint lane = tid & 31u, sid = tid >> 5u;
    if (lane == 0) red[sid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    const uint nsg = (nth + 31u) >> 5u;
    if (sid == 0) {
        tot = simd_sum(lane < nsg ? red[lane] : 0.0f);
        if (lane == 0) red[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = red[0];
    for (uint d = tid; d < D; d += nth) {
        dst[d] *= inv * norm_w[d];
    }
}

// ---- 3. Wide Residual write + mix -------------------------------------------------------------
// ggml_mul_mat(mix [3,3], streams [3, D*T]) + ggml_mul_mat(w [1,3], u [1, D*T])
// new_s[s] = sum_j mix[j + s*3] * old_s[j] + w[s] * u
kernel void nc_hc_write_mix(device float* streams [[buffer(0)]],
                            device const float* mix [[buffer(1)]],      // [9] row-major [s*3 + j]
                            device const float* hc_w [[buffer(2)]],     // [3]
                            device const float* update [[buffer(3)]],   // [T, D]
                            constant uint& D [[buffer(4)]],
                            constant uint& T [[buffer(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= D || t >= T) return;
    const ulong base = ulong(t) * ulong(NC_STREAMS) * ulong(D) + ulong(d);
    const float x0 = streams[base];
    const float x1 = streams[base + D];
    const float x2 = streams[base + 2u * D];
    const float u = update[ulong(t) * ulong(D) + ulong(d)];
    streams[base]          = mix[0] * x0 + mix[1] * x1 + mix[2] * x2 + hc_w[0] * u;
    streams[base + D]      = mix[3] * x0 + mix[4] * x1 + mix[5] * x2 + hc_w[1] * u;
    streams[base + 2u * D] = mix[6] * x0 + mix[7] * x1 + mix[8] * x2 + hc_w[2] * u;
}

// ---- 4. Generic RMSNorm & LayerNorm -----------------------------------------------------------
kernel void nc_rmsnorm(device const float* x [[buffer(0)]],
                       device const float* w [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant uint& D [[buffer(3)]],
                       constant float& eps [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint nth [[threads_per_threadgroup]]) {
    device const float* xr = x + ulong(row) * ulong(D);
    device float* yr = y + ulong(row) * ulong(D);
    float sum2 = 0.0f;
    for (uint d = tid; d < D; d += nth) {
        const float v = xr[d];
        sum2 += v * v;
    }
    threadgroup float red[32];
    const float sg = simd_sum(sum2);
    const uint lane = tid & 31u, sid = tid >> 5u;
    if (lane == 0) red[sid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = (nth + 31u) >> 5u;
    if (sid == 0) {
        const float tot = simd_sum(lane < nsg ? red[lane] : 0.0f);
        if (lane == 0) red[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = red[0];
    for (uint d = tid; d < D; d += nth) yr[d] = xr[d] * inv * w[d];
}

kernel void nc_layernorm(device const float* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device const float* b [[buffer(2)]],
                         device float* y [[buffer(3)]],
                         constant uint& D [[buffer(4)]],
                         constant float& eps [[buffer(5)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint nth [[threads_per_threadgroup]]) {
    device const float* xr = x + ulong(row) * ulong(D);
    device float* yr = y + ulong(row) * ulong(D);
    float sum = 0.0f, sum2 = 0.0f;
    for (uint d = tid; d < D; d += nth) {
        const float v = xr[d];
        sum += v;
        sum2 += v * v;
    }
    threadgroup float red_m[32], red_v[32];
    const float sm = simd_sum(sum);
    const float sv = simd_sum(sum2);
    const uint lane = tid & 31u, sid = tid >> 5u;
    if (lane == 0) { red_m[sid] = sm; red_v[sid] = sv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = (nth + 31u) >> 5u;
    if (sid == 0) {
        const float tm = simd_sum(lane < nsg ? red_m[lane] : 0.0f) / float(D);
        const float tv = simd_sum(lane < nsg ? red_v[lane] : 0.0f) / float(D);
        if (lane == 0) {
            red_m[0] = tm;
            red_v[0] = rsqrt(max(tv - tm * tm, 0.0f) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = red_m[0], inv = red_v[0];
    for (uint d = tid; d < D; d += nth) yr[d] = (xr[d] - mean) * inv * w[d] + b[d];
}

// ---- 5. Clamped ReLU^2 + residual add helpers -------------------------------------------------
kernel void nc_relu2_clamp(device const float* x [[buffer(0)]],
                           device float* y [[buffer(1)]],
                           constant uint& n [[buffer(2)]],
                           constant float& limit [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = nc_relu2_clamp_f(x[i], limit);
}

kernel void nc_add_inplace(device float* dst [[buffer(0)]],
                           device const float* src [[buffer(1)]],
                           constant uint& n [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] += src[i];
}

kernel void nc_add_norm_rmsnorm(device const float* a [[buffer(0)]],
                                device const float* b [[buffer(1)]],
                                device const float* w [[buffer(2)]],
                                device float* y [[buffer(3)]],
                                constant uint& D [[buffer(4)]],
                                constant float& eps [[buffer(5)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint nth [[threads_per_threadgroup]]) {
    device const float* ar = a + ulong(row) * ulong(D);
    device const float* br = b + ulong(row) * ulong(D);
    device float* yr = y + ulong(row) * ulong(D);
    float sum2 = 0.0f;
    for (uint d = tid; d < D; d += nth) {
        const float v = ar[d] + br[d];
        yr[d] = v;
        sum2 += v * v;
    }
    threadgroup float red[32];
    const float sg = simd_sum(sum2);
    const uint lane = tid & 31u, sid = tid >> 5u;
    if (lane == 0) red[sid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = (nth + 31u) >> 5u;
    if (sid == 0) {
        const float tot = simd_sum(lane < nsg ? red[lane] : 0.0f);
        if (lane == 0) red[0] = rsqrt(tot / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = red[0];
    for (uint d = tid; d < D; d += nth) yr[d] *= inv * w[d];
}

// ---- 6. Gated DeltaProduct: Causal Conv1D (k=4) + SiLU ---------------------------------------
// q, k, v projections concatenated per token -> mixed [T, C]
// conv_state [3, C] (oldest..newest). Updated in-place after processing T tokens.
kernel void nc_gdp_conv_silu(device const float* q [[buffer(0)]],        // [T, 3072]
                             device const float* k [[buffer(1)]],        // [T, 9216]
                             device const float* v [[buffer(2)]],        // [T, 4608]
                             device const float* conv_w [[buffer(3)]],   // [C, 4]
                             device float* conv_state [[buffer(4)]],     // [3, C]
                             device float* out [[buffer(5)]],            // [T, C]
                             constant uint& C [[buffer(6)]],
                             constant uint& T [[buffer(7)]],
                             constant uint& dq [[buffer(8)]],
                             constant uint& dk [[buffer(9)]],
                             constant uint& dv [[buffer(10)]],
                             constant uint& commit [[buffer(11)]],
                             uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    float s0 = conv_state[c];
    float s1 = conv_state[C + c];
    float s2 = conv_state[2u * C + c];
    device const float* w = conv_w + ulong(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint t = 0; t < T; ++t) {
        float x;
        if (c < dq) x = q[ulong(t) * ulong(dq) + ulong(c)];
        else if (c < dq + dk) x = k[ulong(t) * ulong(dk) + ulong(c - dq)];
        else x = v[ulong(t) * ulong(dv) + ulong(c - dq - dk)];
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        out[ulong(t) * ulong(C) + ulong(c)] = y / (1.0f + exp(-y));
        s0 = s1; s1 = s2; s2 = x;
    }
    if (commit) {
        conv_state[c] = s0;
        conv_state[C + c] = s1;
        conv_state[2u * C + c] = s2;
    }
}

// ---- 7. Gated DeltaProduct Recurrence (P=3 Householder steps, h=24, d=128, v=64) -------------
// State layout: S[h, v=64, d=128] (transposed like ggml so each row j of v=64 is 128 contiguous floats!)
// grid: (h=24, 1, 1), tg: (64, 1, 1) -> 2 simdgroups, 1 thread per output dim j in [0..63]!
// Wait: each thread owns 128 floats of S[:, j] in registers? No, 128 floats is slightly heavy for reg spill.
// Better: tg = (128, 1, 1) -> 4 simdgroups, threadgroup stores S[128, 64] = 32 KiB? Apple max TG mem is 32 KiB.
// Even better: tg = (64, 1, 1), each thread owns 2 rows? No, keep it ZERO-spill with tg = (256, 1, 1) = 8 simdgroups,
// or read/write S directly from device memory in v-row chunks (with T=1..N loop, 64*128*4 = 32 KiB fits L1 cache!).
// Even cleaner & exact: tg = (64, 4, 1) = 256 threads: 1 row j per x, 4 threads split d=128 (32 floats each = 128 bytes/thread registers!).
// Wait: 32 floats in registers per thread is super fast, zero spills, and exact coalesced L2/shared access!
struct GdpStepArgs {
    uint H;         // 24
    uint D;         // 128
    uint V;         // 64
    uint R;         // 3
    uint C;         // 16896
    uint T;
    uint commit;
    float decay_min; // 0.0 -> disabled (clamped if < 0)
    float l2_eps;    // 1e-6
    float out_scale; // 1.0f / sqrt(128.0f) (matches ggml_gated_delta_net padded S_v=128)
};

kernel void nc_gdp_step(device const float* mixed [[buffer(0)]],      // [T, C]
                        device const float* alpha_raw [[buffer(1)]],  // [T, H]
                        device const float* beta_raw [[buffer(2)]],   // [T, R*H] (layout [t, s, h])
                        device const float* ssm_a [[buffer(3)]],      // [H]
                        device const float* ssm_dt_b [[buffer(4)]],   // [H]
                        device float* state [[buffer(5)]],            // [H, V, D]
                        device float* out [[buffer(6)]],              // [T, H, V]
                        constant GdpStepArgs& a [[buffer(7)]],
                        uint h [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
    // tg = (128, 1, 1) = 4 simdgroups; 1 simdgroup handles 16 rows of V=64 (sequential loop over 16 rows in registers? No, 16*4=64 floats!)
    // Actually each lane holds 4 elements of d=128 (32 lanes * 4 = 128) -> across 16 rows that's 64 floats = fine on Apple GPU!
    // Even simpler: 32 * 4 = 128, store q/k in threadgroup [128], keep S row-by-row in device L1/reg when T=1 or TG for small.
    const uint lane = tid & 31u;
    const uint sid = tid >> 5u; // 0..3 -> 16 rows of V per simdgroup (row = sid*16 + r)
    const uint d0 = lane * 4u;
    threadgroup float q_sh[128];
    threadgroup float k_sh[3 * 128];
    threadgroup float v_sh[3 * 64];
    threadgroup float beta_sh[3];
    threadgroup float decay_sh;

    device float* Sh = state + ulong(h) * ulong(a.V) * ulong(a.D);

    // Load this simdgroup's 16 rows of S[h, row, d0..d0+3] into registers (zero memory traffic inside token loop!)
    float4 sreg[16];
    for (uint ri = 0; ri < 16u; ++ri) {
        const uint row = sid * 16u + ri;
        device const float4* sp = (device const float4*)(Sh + ulong(row) * ulong(a.D) + d0);
        sreg[ri] = *sp;
    }

    const float a_h = ssm_a[h];
    const float dt_b = ssm_dt_b[h];
    const uint q_off = h * a.D;
    const uint k_base = a.H * a.D;
    const uint v_base = a.H * a.D * (1u + a.R);

    for (uint t = 0; t < a.T; ++t) {
        device const float* mt = mixed + ulong(t) * ulong(a.C);
        // Load q[h], k[s, h], v[s, h] into threadgroup memory
        if (tid < a.D) q_sh[tid] = mt[q_off + tid];
        for (uint s = 0; s < a.R; ++s) {
            if (tid < a.D) k_sh[s * 128u + tid] = mt[k_base + s * (a.H * a.D) + h * a.D + tid];
            if (tid < a.V) v_sh[s * 64u + tid] = mt[v_base + s * (a.H * a.V) + h * a.V + tid];
        }
        if (tid == 0) {
            const float ar = alpha_raw[ulong(t) * ulong(a.H) + h] + dt_b;
            // Numerically stable softplus
            const float sp = (ar > 20.0f) ? ar : log(1.0f + exp(ar));
            float g = sp * a_h;
            if (a.decay_min < 0.0f) g = clamp(g, a.decay_min, 0.0f);
            decay_sh = exp(g);
            for (uint s = 0; s < a.R; ++s) {
                const float br = beta_raw[ulong(t) * ulong(a.R * a.H) + ulong(s) * ulong(a.H) + h];
                beta_sh[s] = 1.0f / (1.0f + exp(-br));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // L2-normalize q (simdgroup 0) and k[0..2] (simdgroups 1..3)
        if (sid == 0) {
            float4 x = ((threadgroup const float4*)q_sh)[lane];
            float n2 = simd_sum(dot(x, x));
            float inv = rsqrt(max(n2, a.l2_eps * a.l2_eps));
            ((threadgroup float4*)q_sh)[lane] = x * inv;
        } else if (sid <= a.R) {
            const uint s = sid - 1u;
            float4 x = ((threadgroup const float4*)(k_sh + s * 128u))[lane];
            float n2 = simd_sum(dot(x, x));
            float inv = rsqrt(max(n2, a.l2_eps * a.l2_eps));
            ((threadgroup float4*)(k_sh + s * 128u))[lane] = x * inv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 0: apply decay
        const float dec = decay_sh;
        for (uint ri = 0; ri < 16u; ++ri) sreg[ri] *= dec;

        // Householder steps s = 0..R-1
        for (uint s = 0; s < a.R; ++s) {
            const float4 kv = ((threadgroup const float4*)(k_sh + s * 128u))[lane];
            const float bs = beta_sh[s];
            for (uint ri = 0; ri < 16u; ++ri) {
                const uint row = sid * 16u + ri;
                const float vhat = simd_sum(dot(sreg[ri], kv));
                const float delta = (v_sh[s * 64u + row] - vhat) * bs;
                sreg[ri] = fma(kv, delta, sreg[ri]);
            }
        }

        // Read output using q
        const float4 qv = ((threadgroup const float4*)q_sh)[lane];
        device float* o_tok = out + ulong(t) * ulong(a.H * a.V) + ulong(h) * ulong(a.V);
        for (uint ri = 0; ri < 16u; ++ri) {
            const uint row = sid * 16u + ri;
            const float y = simd_sum(dot(sreg[ri], qv)) * a.out_scale;
            if (lane == 0) o_tok[row] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.commit) {
        for (uint ri = 0; ri < 16u; ++ri) {
            const uint row = sid * 16u + ri;
            *((device float4*)(Sh + ulong(row) * ulong(a.D) + d0)) = sreg[ri];
        }
    }
}

// ---- 8. GDP gate (SiLU) + per-head RMSNorm * ssm_norm ----------------------------------------
// grid: (T * H, 1, 1), tg: (64, 1, 1)
kernel void nc_gdp_gate_norm(device const float* y_in [[buffer(0)]],   // [T, H, V=64]
                             device const float* gate [[buffer(1)]],   // [T, H, V=64]
                             device const float* norm_w [[buffer(2)]], // [H*V]
                             device float* out [[buffer(3)]],          // [T, H*V]
                             constant uint& H [[buffer(4)]],
                             constant uint& V [[buffer(5)]],
                             constant float& eps [[buffer(6)]],
                             uint th [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    const uint h = th % H;
    const ulong off = ulong(th) * ulong(V) + ulong(tid);
    const float gv = gate[off];
    const float val = y_in[off] * (gv / (1.0f + exp(-gv)));
    threadgroup float red[2];
    const float sg = simd_sum(val * val);
    const uint lane = tid & 31u, sid = tid >> 5u;
    if (lane == 0) red[sid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = red[0] + red[1];
    const float inv = rsqrt(tot / float(V) + eps);
    out[off] = val * inv * norm_w[h * V + tid];
}

// ---- 9. DSA KV + Indexer Key Append (FP16 storage) -------------------------------------------
// Appends K[256], V[256] (FP16) and LayerNorm'd K_idx[128] (FP16) at pos0 + t.
// grid: (T, 1, 1), tg: (256, 1, 1)
kernel void nc_dsa_kv_append(device const float* k_in [[buffer(0)]],      // [T, 256]
                             device const float* v_in [[buffer(1)]],      // [T, 256]
                             device const float* kidx_in [[buffer(2)]],   // [T, 128]
                             device const float* ik_norm_w [[buffer(3)]], // [128]
                             device const float* ik_norm_b [[buffer(4)]], // [128]
                             device half* k_cache [[buffer(5)]],          // [n_ctx, 256]
                             device half* v_cache [[buffer(6)]],          // [n_ctx, 256]
                             device half* kidx_cache [[buffer(7)]],       // [n_ctx, 128]
                             constant uint& pos0 [[buffer(8)]],
                             constant float& ln_eps [[buffer(9)]],
                             uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    const ulong dst_kv = ulong(pos0 + t) * ulong(NC_ATTN_HD) + tid;
    k_cache[dst_kv] = half(k_in[ulong(t) * ulong(NC_ATTN_HD) + tid]);
    v_cache[dst_kv] = half(v_in[ulong(t) * ulong(NC_ATTN_HD) + tid]);

    // LayerNorm for kidx[128] using first 128 threads
    if (tid < NC_IDX_D) {
        const float x = kidx_in[ulong(t) * ulong(NC_IDX_D) + tid];
        threadgroup float red_m[4], red_v[4];
        const uint lane = tid & 31u, sid = tid >> 5u;
        const float sm = simd_sum(x);
        const float sv = simd_sum(x * x);
        if (lane == 0) { red_m[sid] = sm; red_v[sid] = sv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = (red_m[0] + red_m[1] + red_m[2] + red_m[3]) / float(NC_IDX_D);
        const float var = (red_v[0] + red_v[1] + red_v[2] + red_v[3]) / float(NC_IDX_D) - mean * mean;
        const float inv = rsqrt(max(var, 0.0f) + ln_eps);
        const float y = (x - mean) * inv * ik_norm_w[tid] + ik_norm_b[tid];
        kidx_cache[ulong(pos0 + t) * ulong(NC_IDX_D) + tid] = half(y);
    }
}

// ---- 10. DSA Lightning Indexer Score ----------------------------------------------------------
// score[t, ik] = sum_{h=0..3} max(dot(q_idx[t, h], k_idx[ik]), 0) * (w[t, h] * scale)
// Causal: ik <= pos0 + t, else -INFINITY.
// grid: (ceil(n_kv / 64), T, 1), tg: (64, 1, 1)
kernel void nc_dsa_indexer_score(device const float* q_idx [[buffer(0)]],   // [T, 4, 128]
                                 device const half* kidx_cache [[buffer(1)]], // [n_ctx, 128]
                                 device const float* w_idx [[buffer(2)]],   // [T, 4]
                                 device float* scores [[buffer(3)]],        // [T, n_kv]
                                 constant uint& n_kv [[buffer(4)]],
                                 constant uint& pos0 [[buffer(5)]],
                                 constant float& w_scale [[buffer(6)]],     // 1/sqrt(4*128)
                                 uint2 gid [[thread_position_in_grid]]) {
    const uint ik = gid.x;
    const uint t = gid.y;
    if (ik >= n_kv) return;
    if (ik > pos0 + t) {
        scores[ulong(t) * ulong(n_kv) + ik] = -INFINITY;
        return;
    }
    device const float4* q0 = (device const float4*)(q_idx + ulong(t) * 512u);
    device const float4* q1 = q0 + 32;
    device const float4* q2 = q0 + 64;
    device const float4* q3 = q0 + 96;
    device const half4* kp = (device const half4*)(kidx_cache + ulong(ik) * 128u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (uint i = 0; i < 32u; ++i) {
        const float4 kv = float4(kp[i]);
        d0 += dot(q0[i], kv);
        d1 += dot(q1[i], kv);
        d2 += dot(q2[i], kv);
        d3 += dot(q3[i], kv);
    }
    device const float* wt = w_idx + ulong(t) * 4u;
    const float sc = (max(d0, 0.0f) * wt[0] + max(d1, 0.0f) * wt[1] +
                      max(d2, 0.0f) * wt[2] + max(d3, 0.0f) * wt[3]) * w_scale;
    scores[ulong(t) * ulong(n_kv) + ik] = sc;
}

// ---- 11. DSA Top-K Selection (top_k = 2048, deterministic binary-threshold + rank) ------------
// For n_kv > 2048: finds exact threshold τ via float32 radix/bit-search (order-preserving uint32 key),
// then emits up to top_k indices with key > τ followed by lowest-index ties with key == τ.
// Deterministic, O(n_kv) per token, handles up to 1M context in zero extra scratch memory!
// grid: (T, 1, 1), tg: (256, 1, 1)
static inline uint f32_ord(float x) {
    const uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void nc_dsa_topk(device const float* scores [[buffer(0)]],   // [T, n_kv]
                        device int* out_idx [[buffer(1)]],          // [T, top_k]
                        constant uint& n_kv [[buffer(2)]],
                        constant uint& pos0 [[buffer(3)]],
                        constant uint& top_k [[buffer(4)]],
                        uint t [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint nth [[threads_per_threadgroup]]) {
    const uint limit = min(n_kv, pos0 + t + 1u);
    device const float* sr = scores + ulong(t) * ulong(n_kv);
    device int* dr = out_idx + ulong(t) * ulong(top_k);
    if (limit <= top_k) {
        for (uint i = tid; i < limit; i += nth) dr[i] = int(i);
        for (uint i = limit + tid; i < top_k; i += nth) dr[i] = -1;
        return;
    }

    threadgroup uint hist[256];
    threadgroup uint prefix_sh;
    threadgroup uint thresh_sh;
    threadgroup uint write_gt;
    threadgroup uint write_eq;

    // 4-pass 8-bit MSB radix select to find exact k-th largest order-preserving uint32 key
    if (tid == 0) { prefix_sh = 0; thresh_sh = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint need = top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pfx = prefix_sh;
        const uint pmask = (shift == 24) ? 0u : (~0u << uint(shift + 8));
        uint local_hits[4] = {0, 0, 0, 0};
        (void)local_hits;
        for (uint i = tid; i < limit; i += nth) {
            const uint key = f32_ord(sr[i]);
            if ((key & pmask) == pfx) {
                const uint bucket = (key >> uint(shift)) & 0xFFu;
                atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint acc = 0u;
            uint pick = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = hist[b];
                if (acc + c >= need) {
                    pick = uint(b);
                    need -= acc;
                    break;
                }
                acc += c;
            }
            prefix_sh = pfx | (pick << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        thresh_sh = prefix_sh;
        write_gt = 0u;
        write_eq = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit indices: first count how many strictly greater than thresh_sh
    const uint thresh = thresh_sh;
    uint gt_local = 0u;
    for (uint i = tid; i < limit; i += nth) {
        if (f32_ord(sr[i]) > thresh) ++gt_local;
    }
    threadgroup uint red[8];
    const uint lane = tid & 31u, sid = tid >> 5u;
    const uint gt_sg = simd_sum(gt_local);
    if (lane == 0) red[sid] = gt_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint tot_gt = 0u;
        for (uint s = 0; s < 8u; ++s) tot_gt += red[s];
        write_gt = 0u;
        write_eq = tot_gt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit strictly > thresh into [0..tot_gt), then == thresh into [tot_gt..top_k)
    // (Deterministic tie-break when many == thresh: scan sequentially by tg thread 0 if tie count > slack?
    //  No, just atomic append is safe for distinct scores, and deterministic ascending order for == ties!)
    for (uint i = tid; i < limit; i += nth) {
        if (f32_ord(sr[i]) > thresh) {
            const uint pos = atomic_fetch_add_explicit((threadgroup atomic_uint*)&write_gt, 1u, memory_order_relaxed);
            if (pos < top_k) dr[pos] = int(i);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint pos = write_eq;
        for (uint i = 0; i < limit && pos < top_k; ++i) {
            if (f32_ord(sr[i]) == thresh) dr[pos++] = int(i);
        }
    }
}

// ---- 12. DSA MQA-16 Split-K Attention + Merge (NoPE, head_dim=256, scale=1/16) ----------------
// Handles BOTH dense causal (use_topk == 0: 0..pos0+t) and sparse top-k (use_topk == 1: indices[t, 0..top_k]).
// grid: (n_splits, T * 16, 1), tg: (64, 1, 1) -> 2 simdgroups, 1 lane handles 8 dims?
// Keep it clean: tg = (32, 1, 1) (1 simdgroup per (split, t, head)), each lane owns 8 floats (256/32 = 8).
struct DsaAttnArgs {
    uint n_kv;
    uint pos0;
    uint top_k;
    uint use_topk;
    uint n_splits;
    float scale; // 1.0f / 16.0f
};

kernel void nc_dsa_mqa_attn(device const float* q [[buffer(0)]],          // [T, 16, 256]
                            device const half* k_cache [[buffer(1)]],     // [n_ctx, 256]
                            device const half* v_cache [[buffer(2)]],     // [n_ctx, 256]
                            device const int* topk_idx [[buffer(3)]],     // [T, top_k] (ignored if use_topk==0)
                            device float* part_o [[buffer(4)]],           // [T, 16, n_splits, 256]
                            device float* part_m [[buffer(5)]],           // [T, 16, n_splits]
                            device float* part_l [[buffer(6)]],           // [T, 16, n_splits]
                            constant DsaAttnArgs& a [[buffer(7)]],
                            uint2 tg_id [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint sp = tg_id.x;
    const uint th = tg_id.y;
    const uint t = th / NC_ATTN_QH;
    const uint len = a.use_topk ? min(a.top_k, a.pos0 + t + 1u) : (a.pos0 + t + 1u);
    const uint chunk = (len + a.n_splits - 1u) / a.n_splits;
    const uint i0 = sp * chunk;
    const uint i1 = min(i0 + chunk, len);

    const ulong po_off = (ulong(th) * ulong(a.n_splits) + sp) * 256u;
    const ulong pml_off = ulong(th) * ulong(a.n_splits) + sp;
    if (i0 >= i1) {
        part_m[pml_off] = -INFINITY;
        part_l[pml_off] = 0.0f;
        return;
    }

    device const float4* qp = (device const float4*)(q + ulong(th) * 256u);
    const float4 q0 = qp[lane * 2u];
    const float4 q1 = qp[lane * 2u + 1u];

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    for (uint i = i0; i < i1; ++i) {
        const int cell = a.use_topk ? topk_idx[ulong(t) * ulong(a.top_k) + i] : int(i);
        if (cell < 0) continue;
        device const half4* kp = (device const half4*)(k_cache + ulong(cell) * 256u);
        device const half4* vp = (device const half4*)(v_cache + ulong(cell) * 256u);
        const float s_part = dot(q0, float4(kp[lane * 2u])) + dot(q1, float4(kp[lane * 2u + 1u]));
        const float score = simd_sum(s_part) * a.scale;
        const float m_new = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        const float p = exp(score - m_new);
        acc0 = acc0 * alpha + p * float4(vp[lane * 2u]);
        acc1 = acc1 * alpha + p * float4(vp[lane * 2u + 1u]);
        l = l * alpha + p;
        m = m_new;
    }
    device float4* op = (device float4*)(part_o + po_off);
    op[lane * 2u] = acc0;
    op[lane * 2u + 1u] = acc1;
    if (lane == 0) {
        part_m[pml_off] = m;
        part_l[pml_off] = l;
    }
}

// grid: (T * 16, 1, 1), tg: (32, 1, 1)
kernel void nc_dsa_mqa_merge(device const float* part_o [[buffer(0)]],
                             device const float* part_m [[buffer(1)]],
                             device const float* part_l [[buffer(2)]],
                             device float* out [[buffer(3)]],            // [T, 16, 256]
                             constant uint& n_splits [[buffer(4)]],
                             uint th [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const ulong base = ulong(th) * ulong(n_splits);
    float m = -INFINITY;
    for (uint s = lane; s < n_splits; s += 32u) m = max(m, part_m[base + s]);
    m = simd_max(m);
    float l = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint s = 0; s < n_splits; ++s) {
        const float ms = part_m[base + s];
        if (ms == -INFINITY) continue;
        const float w = exp(ms - m);
        l += w * part_l[base + s];
        device const float4* op = (device const float4*)(part_o + (base + s) * 256u);
        acc0 += w * op[lane * 2u];
        acc1 += w * op[lane * 2u + 1u];
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float4* dst = (device float4*)(out + ulong(th) * 256u);
    dst[lane * 2u] = acc0 * inv;
    dst[lane * 2u + 1u] = acc1 * inv;
}

// ---- 13. Router: sigmoid + score-space bias + optional REAP mask + top-10 norm * 3.16 ---------
// grid: (T, 1, 1), tg: (256, 1, 1)
kernel void nc_router_sigmoid_topk(device const float* logits [[buffer(0)]],   // [T, 512]
                                   device const float* bias [[buffer(1)]],     // [512]
                                   device const uchar* mask [[buffer(2)]],     // [512] (1=enabled, 0=pruned)
                                   device int* out_ids [[buffer(3)]],          // [T, 10]
                                   device float* out_w [[buffer(4)]],          // [T, 10]
                                   constant uint& n_exp [[buffer(5)]],         // 512
                                   constant uint& top_k [[buffer(6)]],         // 10
                                   constant uint& use_mask [[buffer(7)]],
                                   constant float& w_scale [[buffer(8)]],      // 3.16f
                                   uint t [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]]) {
    device const float* lr = logits + ulong(t) * ulong(n_exp);
    threadgroup float probs[512];
    threadgroup float sel[512];
    for (uint e = tid; e < n_exp; e += 256u) {
        const float p = 1.0f / (1.0f + exp(-lr[e]));
        probs[e] = p;
        sel[e] = (use_mask && mask[e] == 0) ? -INFINITY : (p + bias[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float wsum = 0.0f;
        for (uint k = 0; k < top_k; ++k) {
            float best_s = -INFINITY;
            int best_e = 0;
            for (uint e = 0; e < n_exp; ++e) {
                const float s = sel[e];
                if (s > best_s) { best_s = s; best_e = int(e); }
            }
            sel[best_e] = -INFINITY;
            const float wp = probs[best_e];
            out_ids[ulong(t) * ulong(top_k) + k] = best_e;
            out_w[ulong(t) * ulong(top_k) + k] = wp;
            wsum += wp;
        }
        const float inv = w_scale / max(wsum, 1e-20f);
        for (uint k = 0; k < top_k; ++k) {
            out_w[ulong(t) * ulong(top_k) + k] *= inv;
        }
    }
}

// ---- 14. Latent Shortcut MoE (2-matrix up + down, NO gate, clamped ReLU^2) --------------------
// Reads expert weights either from a direct dense buffer (unit tests / resident) OR via
// ExpertStream's smap + up to 4 arena chunks (chunk_idx = code >> 28, page = code & 0x0FFFFFFFu).
struct NcMoeArgs {
    uint n_in;        // 768 (up) / 4096 (down)
    uint n_out;       // 4096 (up) / 768 (down)
    uint row_bytes;   // bytes per row of this matrix
    uint mat_off;     // byte offset within slot (0 for up, us for down)
    uint top_k;       // 10
    uint layer_ord;   // expert ordinal 0..27 (for smap lookup)
    uint n_exp;       // 512
    uint use_smap;    // 0: direct base buffer c0 with stride=mat_stride; 1: ExpertStream smap+chunks
    ulong mat_stride; // bytes per expert when use_smap==0
    float relu_limit; // 16.0f
};

template <int F>
static inline float nc_dot_row(device const uchar* row, device const float* x, uint n_in,
                               threadgroup const uint* tab, uint lane) {
    const uint n_units = n_in / fmt<F>::UNIT;
    float acc = 0.0f;
    float q[fmt<F>::UNIT];
    for (uint u = lane; u < n_units; u += 32u) {
        const float d = nc_deq_row_unit<F>(row, u, q, tab);
        device const float* xp = x + ulong(u) * ulong(fmt<F>::UNIT);
        float s = 0.0f;
        for (int j = 0; j < fmt<F>::UNIT; ++j) s = fma(q[j], xp[j], s);
        acc = fma(d, s, acc);
    }
    return simd_sum(acc);
}

static inline device const uchar* nc_exp_ptr(device const uchar* c0, device const uchar* c1,
                                             device const uchar* c2, device const uchar* c3,
                                             device const uint* smap, int e, constant NcMoeArgs& a) {
    if (!a.use_smap) return c0 + ulong(e) * a.mat_stride + a.mat_off;
    const uint code = smap[ulong(a.layer_ord) * ulong(a.n_exp) + uint(e)];
    if (code == 0xFFFFFFFFu) return nullptr;
    const uint ci = code >> 28;
    const uint pg = code & 0x0FFFFFFFu;
    device const uchar* base = (ci == 0) ? c0 : (ci == 1) ? c1 : (ci == 2) ? c2 : c3;
    return base + ulong(pg) * 16384ul + a.mat_off;
}

// Each threadgroup computes 4 output rows (1 simdgroup per row) for one (t, k) slot!
// grid: (ceil(n_out / 4), T * top_k, 1), tg: (128, 1, 1)
template <int F>
kernel void nc_moe_up_relu2(device const uchar* c0 [[buffer(0)]],
                            device const uchar* c1 [[buffer(1)]],
                            device const uchar* c2 [[buffer(2)]],
                            device const uchar* c3 [[buffer(3)]],
                            device const uint* smap [[buffer(4)]],
                            device const int* exp_ids [[buffer(5)]],   // [T, top_k]
                            device const float* x_lat [[buffer(6)]],   // [T, 768]
                            device float* h_out [[buffer(7)]],         // [T, top_k, 4096]
                            constant NcMoeArgs& a [[buffer(8)]],
                            uint2 tg_id [[threadgroup_position_in_grid]],
                            uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, ushort(tid), 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tg_id.x * 4u + sid;
    const uint tk = tg_id.y;
    if (row >= a.n_out) return;
    const uint t = tk / a.top_k;
    const int e = exp_ids[tk];
    device const uchar* ep = nc_exp_ptr(c0, c1, c2, c3, smap, e, a);
    if (!ep) {
        if (lane == 0) h_out[ulong(tk) * ulong(a.n_out) + row] = 0.0f;
        return;
    }
    const float val = nc_dot_row<F>(ep + ulong(row) * ulong(a.row_bytes),
                                    x_lat + ulong(t) * ulong(a.n_in),
                                    a.n_in, tab, lane);
    if (lane == 0) {
        h_out[ulong(tk) * ulong(a.n_out) + row] = nc_relu2_clamp_f(val, a.relu_limit);
    }
}

// Each threadgroup computes 4 output rows across all top_k experts for token t and sums weighted!
// grid: (ceil(n_out / 4), T, 1), tg: (128, 1, 1)
template <int F>
kernel void nc_moe_down_sum(device const uchar* c0 [[buffer(0)]],
                            device const uchar* c1 [[buffer(1)]],
                            device const uchar* c2 [[buffer(2)]],
                            device const uchar* c3 [[buffer(3)]],
                            device const uint* smap [[buffer(4)]],
                            device const int* exp_ids [[buffer(5)]],   // [T, top_k]
                            device const float* exp_w [[buffer(6)]],   // [T, top_k]
                            device const float* h_in [[buffer(7)]],    // [T, top_k, 4096]
                            device float* y_out [[buffer(8)]],         // [T, 768]
                            constant NcMoeArgs& a [[buffer(9)]],
                            uint2 tg_id [[threadgroup_position_in_grid]],
                            uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, ushort(tid), 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tg_id.x * 4u + sid;
    const uint t = tg_id.y;
    if (row >= a.n_out) return;
    float sum = 0.0f;
    for (uint k = 0; k < a.top_k; ++k) {
        const uint tk = t * a.top_k + k;
        const int e = exp_ids[tk];
        device const uchar* ep = nc_exp_ptr(c0, c1, c2, c3, smap, e, a);
        if (!ep) continue;
        const float dot = nc_dot_row<F>(ep + ulong(row) * ulong(a.row_bytes),
                                        h_in + ulong(tk) * ulong(a.n_in),
                                        a.n_in, tab, lane);
        sum = fma(exp_w[tk], dot, sum);
    }
    if (lane == 0) y_out[ulong(t) * ulong(a.n_out) + row] = sum;
}

#define INST_MOE(name, F) \
    template [[host_name("nc_moe_up_relu2_" #name)]] kernel decltype(nc_moe_up_relu2<F>) nc_moe_up_relu2<F>; \
    template [[host_name("nc_moe_down_sum_" #name)]] kernel decltype(nc_moe_down_sum<F>) nc_moe_down_sum<F>

INST_MOE(iq1s, T_IQ1_S);
INST_MOE(iq1m, T_IQ1_M);
INST_MOE(iq2xxs, T_IQ2_XXS);
INST_MOE(iq2xs, T_IQ2_XS);
INST_MOE(iq2s, T_IQ2_S);
INST_MOE(iq3xxs, T_IQ3_XXS);
INST_MOE(iq3s, T_IQ3_S);
INST_MOE(q3k, T_Q3_K);
INST_MOE(q4k, T_Q4_K);
INST_MOE(q5k, T_Q5_K);
INST_MOE(q6k, T_Q6_K);
INST_MOE(q80, T_Q8_0);
INST_MOE(mxfp4, T_MXFP4);
#undef INST_MOE

// Helper: generic dense matmul Y[T, M] = W[M, K] * X[T, K] for raw FP32 X (reusing quant.metal decoders).
// Useful for Phase 1 correctness before wiring mma.metal / dense_mm.metal!
// grid: (ceil(M / 4), T, 1), tg: (128, 1, 1)
template <int F>
kernel void nc_matvec_f32(device const uchar* W [[buffer(0)]],
                          device const float* X [[buffer(1)]],
                          device float* Y [[buffer(2)]],
                          constant uint& M [[buffer(3)]],
                          constant uint& K [[buffer(4)]],
                          constant uint& row_bytes [[buffer(5)]],
                          uint2 tg_id [[threadgroup_position_in_grid]],
                          uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, ushort(tid), 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tg_id.x * 4u + sid;
    const uint t = tg_id.y;
    if (row >= M) return;
    const float v = nc_dot_row<F>(W + ulong(row) * ulong(row_bytes),
                                  X + ulong(t) * ulong(K), K, tab, lane);
    if (lane == 0) Y[ulong(t) * ulong(M) + row] = v;
}

#define INST_MV(name, F) \
    template [[host_name("nc_matvec_f32_" #name)]] kernel decltype(nc_matvec_f32<F>) nc_matvec_f32<F>

INST_MV(f32, T_F32);
INST_MV(bf16, T_BF16);
INST_MV(q80, T_Q8_0);
INST_MV(q4k, T_Q4_K);
INST_MV(q5k, T_Q5_K);
INST_MV(q6k, T_Q6_K);
INST_MV(iq4xs, T_IQ4_XS);
#undef INST_MV

// ---- 15. Phase 2 Fast Kernels: Router Pred, Tiled DSA Indexer, Fast Decode MoE, Grouped Prefill MoE ----

// Fast router prediction score kernel for next-layer SSD read-ahead (no top-k needed on GPU)
// grid: (ceil(n_exp / 256), 1, 1), tg: (256, 1, 1)
kernel void nc_router_pred_scores(device const float* logits [[buffer(0)]],
                                  device const float* bias [[buffer(1)]],
                                  device const uchar* mask [[buffer(2)]],
                                  device float* out_scores [[buffer(3)]],
                                  constant uint& n_exp [[buffer(4)]],
                                  constant uint& use_mask [[buffer(5)]],
                                  uint e [[thread_position_in_grid]]) {
    if (e >= n_exp) return;
    if (use_mask && mask[e] == 0) {
        out_scores[e] = -INFINITY;
        return;
    }
    const float p = 1.0f / (1.0f + exp(-logits[e]));
    out_scores[e] = p + bias[e];
}

// Tiled DSA Lightning Indexer Score: BT=8 tokens share each key load (8x DRAM traffic reduction at 128K!)
// grid: (ceil(n_kv / 64), ceil(T / 8), 1), tg: (64, 1, 1)
kernel void nc_dsa_indexer_score_tiled(device const float* q_idx [[buffer(0)]],      // [T, 4, 128]
                                       device const half* kidx_cache [[buffer(1)]],  // [n_ctx, 128]
                                       device const float* w_idx [[buffer(2)]],      // [T, 4]
                                       device float* scores [[buffer(3)]],           // [T, n_kv]
                                       constant uint& n_kv [[buffer(4)]],
                                       constant uint& pos0 [[buffer(5)]],
                                       constant uint& T [[buffer(6)]],
                                       constant float& w_scale [[buffer(7)]],
                                       uint2 tg_id [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const uint t0 = tg_id.y * 8u;
    const uint ik = tg_id.x * 64u + tid;
    const uint nt = min(8u, T - t0);

    threadgroup float qsh[8u * 4u * 128u]; // 16 KiB
    threadgroup float wsh[8u * 4u];
    const uint qn = nt * 512u;
    for (uint i = tid; i < qn; i += 64u) {
        qsh[i] = q_idx[ulong(t0) * 512u + i];
    }
    if (tid < nt * 4u) {
        wsh[tid] = w_idx[ulong(t0) * 4u + tid] * w_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ik >= n_kv) return;
    const uint max_t = pos0 + t0 + nt - 1u;
    if (ik > max_t) {
        for (uint tb = 0; tb < nt; ++tb) {
            scores[ulong(t0 + tb) * ulong(n_kv) + ik] = -INFINITY;
        }
        return;
    }

    device const half4* kp = (device const half4*)(kidx_cache + ulong(ik) * 128u);
    float d[8][4];
    for (uint tb = 0; tb < 8u; ++tb) {
        d[tb][0] = 0.0f; d[tb][1] = 0.0f; d[tb][2] = 0.0f; d[tb][3] = 0.0f;
    }
    for (uint i = 0; i < 32u; ++i) {
        const float4 kv = float4(kp[i]);
        for (uint tb = 0; tb < nt; ++tb) {
            const uint base = tb * 512u + i * 4u;
            d[tb][0] = fma(qsh[base + 0u],   kv.x, fma(qsh[base + 1u],   kv.y, fma(qsh[base + 2u],   kv.z, fma(qsh[base + 3u],   kv.w, d[tb][0]))));
            d[tb][1] = fma(qsh[base + 128u], kv.x, fma(qsh[base + 129u], kv.y, fma(qsh[base + 130u], kv.z, fma(qsh[base + 131u], kv.w, d[tb][1]))));
            d[tb][2] = fma(qsh[base + 256u], kv.x, fma(qsh[base + 257u], kv.y, fma(qsh[base + 258u], kv.z, fma(qsh[base + 259u], kv.w, d[tb][2]))));
            d[tb][3] = fma(qsh[base + 384u], kv.x, fma(qsh[base + 385u], kv.y, fma(qsh[base + 386u], kv.z, fma(qsh[base + 387u], kv.w, d[tb][3]))));
        }
    }
    for (uint tb = 0; tb < nt; ++tb) {
        const uint t = t0 + tb;
        if (ik > pos0 + t) {
            scores[ulong(t) * ulong(n_kv) + ik] = -INFINITY;
        } else {
            const uint wb = tb * 4u;
            const float sc = max(d[tb][0], 0.0f) * wsh[wb + 0u] +
                             max(d[tb][1], 0.0f) * wsh[wb + 1u] +
                             max(d[tb][2], 0.0f) * wsh[wb + 2u] +
                             max(d[tb][3], 0.0f) * wsh[wb + 3u];
            scores[ulong(t) * ulong(n_kv) + ik] = sc;
        }
    }
}

template <int LPR>
static inline float nc_lane_sum(float v) {
    for (int off = LPR / 2; off > 0; off >>= 1) v += simd_shuffle_down(v, off);
    return v;
}

template <int F>
static inline float nc_dot_tg_unit(device const uchar* row, uint u, threadgroup const float* xsh,
                                   thread float* q, threadgroup const uint* tab) {
    const float d = nc_deq_row_unit<F>(row, u, q, tab);
    threadgroup const float* xp = xsh + ulong(u) * ulong(fmt<F>::UNIT);
    float s = 0.0f;
    for (int j = 0; j < fmt<F>::UNIT; ++j) s = fma(q[j], xp[j], s);
    return d * s;
}

// Fast Decode (T=1) MoE Up: stages x_lat[0..768) in TG memory, LPR=8, NR=2, SG=4 (32 rows/TG)
// grid: (ceil(n_out / 32), top_k, 1), tg: (128, 1, 1)
template <int F>
kernel void nc_moe_up_relu2_d1(device const uchar* c0 [[buffer(0)]],
                               device const uchar* c1 [[buffer(1)]],
                               device const uchar* c2 [[buffer(2)]],
                               device const uchar* c3 [[buffer(3)]],
                               device const uint* smap [[buffer(4)]],
                               device const int* exp_ids [[buffer(5)]],
                               device const float* x_lat [[buffer(6)]],
                               device float* h_out [[buffer(7)]],
                               constant NcMoeArgs& a [[buffer(8)]],
                               uint2 tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float xsh[768];
    load_tab<F>(tab, ushort(tid), 128u);
    for (uint i = tid; i < a.n_in; i += 128u) xsh[i] = x_lat[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint li = lane & 7u;
    const uint row0 = tg_id.x * 32u + (sid * 4u + (lane >> 3u)) * 2u;
    const uint tk = tg_id.y;
    const int e = exp_ids[tk];
    device const uchar* ep = nc_exp_ptr(c0, c1, c2, c3, smap, e, a);
    if (!ep) {
        if (li == 0) {
            if (row0 < a.n_out) h_out[ulong(tk) * ulong(a.n_out) + row0] = 0.0f;
            if (row0 + 1u < a.n_out) h_out[ulong(tk) * ulong(a.n_out) + row0 + 1u] = 0.0f;
        }
        return;
    }
    const bool ok0 = row0 < a.n_out;
    const bool ok1 = (row0 + 1u) < a.n_out;
    device const uchar* r0 = ok0 ? (ep + ulong(row0) * ulong(a.row_bytes)) : ep;
    device const uchar* r1 = ok1 ? (ep + ulong(row0 + 1u) * ulong(a.row_bytes)) : ep;
    const uint n_units = a.n_in / fmt<F>::UNIT;
    float acc0 = 0.0f, acc1 = 0.0f;
    float q[fmt<F>::UNIT];
    for (uint u = li; u < n_units; u += 8u) {
        if (ok0) acc0 += nc_dot_tg_unit<F>(r0, u, xsh, q, tab);
        if (ok1) acc1 += nc_dot_tg_unit<F>(r1, u, xsh, q, tab);
    }
    const float v0 = nc_lane_sum<8>(acc0);
    const float v1 = nc_lane_sum<8>(acc1);
    if (li == 0) {
        if (ok0) h_out[ulong(tk) * ulong(a.n_out) + row0] = nc_relu2_clamp_f(v0, a.relu_limit);
        if (ok1) h_out[ulong(tk) * ulong(a.n_out) + row0 + 1u] = nc_relu2_clamp_f(v1, a.relu_limit);
    }
}

// Fast Decode (T=1) MoE Down Part: 1 expert per TG.y, LPR=16, NR=2, SG=4 (16 rows/TG -> 480 TGs!)
// grid: (ceil(n_out / 16), T * top_k, 1), tg: (128, 1, 1)
template <int F>
kernel void nc_moe_down_part(device const uchar* c0 [[buffer(0)]],
                             device const uchar* c1 [[buffer(1)]],
                             device const uchar* c2 [[buffer(2)]],
                             device const uchar* c3 [[buffer(3)]],
                             device const uint* smap [[buffer(4)]],
                             device const int* exp_ids [[buffer(5)]],
                             device const float* exp_w [[buffer(6)]],
                             device const float* h_in [[buffer(7)]],
                             device float* y_part [[buffer(8)]],        // [T * top_k, n_out]
                             constant NcMoeArgs& a [[buffer(9)]],
                             uint2 tg_id [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, ushort(tid), 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint li = lane & 15u;
    const uint row0 = tg_id.x * 16u + (sid * 2u + (lane >> 4u)) * 2u;
    const uint tk = tg_id.y;
    const int e = exp_ids[tk];
    device const uchar* ep = nc_exp_ptr(c0, c1, c2, c3, smap, e, a);
    if (!ep) {
        if (li == 0) {
            if (row0 < a.n_out) y_part[ulong(tk) * ulong(a.n_out) + row0] = 0.0f;
            if (row0 + 1u < a.n_out) y_part[ulong(tk) * ulong(a.n_out) + row0 + 1u] = 0.0f;
        }
        return;
    }
    const bool ok0 = row0 < a.n_out;
    const bool ok1 = (row0 + 1u) < a.n_out;
    device const uchar* r0 = ok0 ? (ep + ulong(row0) * ulong(a.row_bytes)) : ep;
    device const uchar* r1 = ok1 ? (ep + ulong(row0 + 1u) * ulong(a.row_bytes)) : ep;
    device const float* hx = h_in + ulong(tk) * ulong(a.n_in);
    const uint n_units = a.n_in / fmt<F>::UNIT;
    constexpr int NV4 = fmt<F>::UNIT / 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    float q[fmt<F>::UNIT];
    for (uint u = li; u < n_units; u += 16u) {
        device const float4* xp4 = (device const float4*)(hx + ulong(u) * ulong(fmt<F>::UNIT));
        float4 xv[NV4];
        for (int j = 0; j < NV4; ++j) xv[j] = xp4[j];
        if (ok0) {
            const float d0 = nc_deq_row_unit<F>(r0, u, q, tab);
            float s0 = 0.0f;
            for (int j = 0; j < NV4; ++j) {
                s0 = fma(q[4 * j + 0], xv[j].x, s0);
                s0 = fma(q[4 * j + 1], xv[j].y, s0);
                s0 = fma(q[4 * j + 2], xv[j].z, s0);
                s0 = fma(q[4 * j + 3], xv[j].w, s0);
            }
            acc0 = fma(d0, s0, acc0);
        }
        if (ok1) {
            const float d1 = nc_deq_row_unit<F>(r1, u, q, tab);
            float s1 = 0.0f;
            for (int j = 0; j < NV4; ++j) {
                s1 = fma(q[4 * j + 0], xv[j].x, s1);
                s1 = fma(q[4 * j + 1], xv[j].y, s1);
                s1 = fma(q[4 * j + 2], xv[j].z, s1);
                s1 = fma(q[4 * j + 3], xv[j].w, s1);
            }
            acc1 = fma(d1, s1, acc1);
        }
    }
    const float v0 = nc_lane_sum<16>(acc0);
    const float v1 = nc_lane_sum<16>(acc1);
    if (li == 0) {
        const float w = exp_w[tk];
        if (ok0) y_part[ulong(tk) * ulong(a.n_out) + row0] = w * v0;
        if (ok1) y_part[ulong(tk) * ulong(a.n_out) + row0 + 1u] = w * v1;
    }
}

// Deterministic reduction of y_part[T, top_k, n_out] -> y_out[T, n_out]
// grid: (ceil(n_out / 256), T, 1), tg: (256, 1, 1)
kernel void nc_moe_reduce(device const float* y_part [[buffer(0)]],
                          device float* y_out [[buffer(1)]],
                          constant uint& n_out [[buffer(2)]],
                          constant uint& top_k [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= n_out) return;
    float sum = 0.0f;
    for (uint k = 0; k < top_k; ++k) {
        sum += y_part[ulong(t * top_k + k) * ulong(n_out) + d];
    }
    y_out[ulong(t) * ulong(n_out) + d] = sum;
}

// Grouped Prefill MoE Plan: deterministic grouping of (T * top_k) assignments by expert id (0..511).
// Plan layout (int32):
//   [0]                     = g_count
//   [1..512]                = g_exp[512]
//   [513..1025]             = g_start[513]
//   [1026..1026+max_ent)    = e_tok
//   [1026+max_ent..+2*M)    = e_w (float bits)
//   [1026+2*M..+3*M)        = tok_ent (indexed by t * top_k + k)
// grid: (1, 1, 1), tg: (512, 1, 1)
kernel void nc_moe_plan(device const int* ids [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device int* plan [[buffer(2)]],
                        constant uint& n_tok [[buffer(3)]],
                        constant uint& top_k [[buffer(4)]],
                        constant uint& n_exp [[buffer(5)]],
                        constant uint& max_ent [[buffer(6)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const int ne = int(n_tok * top_k);
    const int e = int(tid);
    int cnt = 0;
    if (e < int(n_exp)) {
        for (int i = 0; i < ne; ++i) cnt += (ids[i] == e);
    }
    const int has = (cnt > 0) ? 1 : 0;
    const int pg = simd_prefix_exclusive_sum(has);
    const int pe = simd_prefix_exclusive_sum(cnt);
    threadgroup int s_grp[16], s_ent[16];
    if (lane == 31u) { s_grp[sg] = pg + has; s_ent[sg] = pe + cnt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int og = 0, oe = 0;
        for (uint i = 0; i < 16u; ++i) {
            const int g = s_grp[i], n = s_ent[i];
            s_grp[i] = og; s_ent[i] = oe;
            og += g; oe += n;
        }
        plan[0] = og;
        plan[513 + og] = oe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (has) {
        const int gi = s_grp[sg] + pg;
        const int off = s_ent[sg] + pe;
        plan[1 + gi] = e;
        plan[513 + gi] = off;
        const uint e_tok_off = 1026u;
        const uint e_w_off = 1026u + max_ent;
        const uint tok_ent_off = 1026u + 2u * max_ent;
        int j = 0;
        for (int i = 0; i < ne; ++i) {
            if (ids[i] == e) {
                plan[e_tok_off + uint(off + j)] = i / int(top_k);
                plan[e_w_off + uint(off + j)] = as_type<int>(w[i]);
                plan[tok_ent_off + uint(i)] = off + j;
                ++j;
            }
        }
    }
}

struct NcMoeGrpArgs {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint mat_off;
    uint top_k;
    uint layer_ord;
    uint n_exp;
    uint use_smap;
    uint max_ent;
    uint pad;
    ulong mat_stride;
    float relu_limit;
};

static inline device const uchar* nc_exp_ptr_grp(device const uchar* c0, device const uchar* c1,
                                                 device const uchar* c2, device const uchar* c3,
                                                 device const uint* smap, int e, constant NcMoeGrpArgs& a) {
    if (!a.use_smap) return c0 + ulong(e) * a.mat_stride + a.mat_off;
    const uint code = smap[ulong(a.layer_ord) * ulong(a.n_exp) + uint(e)];
    if (code == 0xFFFFFFFFu) return nullptr;
    const uint ci = code >> 28;
    const uint pg = code & 0x0FFFFFFFu;
    device const uchar* base = (ci == 0) ? c0 : (ci == 1) ? c1 : (ci == 2) ? c2 : c3;
    return base + ulong(pg) * 16384ul + a.mat_off;
}

// Grouped Prefill MoE Up: decodes each weight unit ONCE per batch of up to 8 entries!
// LPR=8, NR=1, SG=4 -> 16 rows/TG. grid: (ceil(n_out / 16), n_exp, 1), tg: (128, 1, 1)
template <int F>
kernel void nc_moe_up_grouped(device const uchar* c0 [[buffer(0)]],
                              device const uchar* c1 [[buffer(1)]],
                              device const uchar* c2 [[buffer(2)]],
                              device const uchar* c3 [[buffer(3)]],
                              device const uint* smap [[buffer(4)]],
                              device const int* plan [[buffer(5)]],
                              device const float* x_lat [[buffer(6)]],
                              device float* h_grp [[buffer(7)]],
                              constant NcMoeGrpArgs& a [[buffer(8)]],
                              uint2 tg_id [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int g_count = plan[0];
    if (int(tg_id.y) >= g_count) return;

    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, ushort(tid), 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint li = lane & 7u;
    const uint row = tg_id.x * 16u + sid * 4u + (lane >> 3u);
    if (row >= a.n_out) return;

    const int e = plan[1 + tg_id.y];
    const int s0 = plan[513 + tg_id.y];
    const int s1 = plan[513 + tg_id.y + 1];
    const uint e_tok_off = 1026u;

    device const uchar* ep = nc_exp_ptr_grp(c0, c1, c2, c3, smap, e, a);
    if (!ep) {
        if (li == 0) {
            for (int ent = s0; ent < s1; ++ent) h_grp[ulong(ent) * ulong(a.n_out) + row] = 0.0f;
        }
        return;
    }

    device const uchar* rptr = ep + ulong(row) * ulong(a.row_bytes);
    const uint n_units = a.n_in / fmt<F>::UNIT;
    float q[fmt<F>::UNIT];
    for (int b0 = s0; b0 < s1; b0 += 8) {
        const int cnt = min(8, s1 - b0);
        int toks[8];
        float acc[8];
        for (int j = 0; j < cnt; ++j) {
            toks[j] = plan[e_tok_off + uint(b0 + j)];
            acc[j] = 0.0f;
        }
        for (uint u = li; u < n_units; u += 8u) {
            const float d = nc_deq_row_unit<F>(rptr, u, q, tab);
            const ulong x_u = ulong(u) * ulong(fmt<F>::UNIT);
            for (int j = 0; j < cnt; ++j) {
                device const float* xp = x_lat + ulong(toks[j]) * ulong(a.n_in) + x_u;
                float s = 0.0f;
                for (int k = 0; k < fmt<F>::UNIT; ++k) s = fma(q[k], xp[k], s);
                acc[j] = fma(d, s, acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float v = nc_lane_sum<8>(acc[j]);
            if (li == 0) h_grp[ulong(b0 + j) * ulong(a.n_out) + row] = nc_relu2_clamp_f(v, a.relu_limit);
        }
    }
}

// Grouped Prefill MoE Down: decodes each weight unit ONCE per batch of up to 8 entries!
// LPR=8, NR=1, SG=4 -> 16 rows/TG. grid: (ceil(n_out / 16), n_exp, 1), tg: (128, 1, 1)
template <int F>
kernel void nc_moe_down_grouped(device const uchar* c0 [[buffer(0)]],
                                device const uchar* c1 [[buffer(1)]],
                                device const uchar* c2 [[buffer(2)]],
                                device const uchar* c3 [[buffer(3)]],
                                device const uint* smap [[buffer(4)]],
                                device const int* plan [[buffer(5)]],
                                device const float* h_grp [[buffer(6)]],
                                device float* y_grp [[buffer(7)]],
                                constant NcMoeGrpArgs& a [[buffer(8)]],
                                uint2 tg_id [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const int g_count = plan[0];
    if (int(tg_id.y) >= g_count) return;

    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, ushort(tid), 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint li = lane & 7u;
    const uint row = tg_id.x * 16u + sid * 4u + (lane >> 3u);
    if (row >= a.n_out) return;

    const int e = plan[1 + tg_id.y];
    const int s0 = plan[513 + tg_id.y];
    const int s1 = plan[513 + tg_id.y + 1];
    const uint e_w_off = 1026u + a.max_ent;

    device const uchar* ep = nc_exp_ptr_grp(c0, c1, c2, c3, smap, e, a);
    if (!ep) {
        if (li == 0) {
            for (int ent = s0; ent < s1; ++ent) y_grp[ulong(ent) * ulong(a.n_out) + row] = 0.0f;
        }
        return;
    }

    device const uchar* rptr = ep + ulong(row) * ulong(a.row_bytes);
    const uint n_units = a.n_in / fmt<F>::UNIT;
    float q[fmt<F>::UNIT];
    for (int b0 = s0; b0 < s1; b0 += 8) {
        const int cnt = min(8, s1 - b0);
        float wv[8];
        float acc[8];
        for (int j = 0; j < cnt; ++j) {
            wv[j] = as_type<float>(plan[e_w_off + uint(b0 + j)]);
            acc[j] = 0.0f;
        }
        for (uint u = li; u < n_units; u += 8u) {
            const float d = nc_deq_row_unit<F>(rptr, u, q, tab);
            const ulong h_u = ulong(u) * ulong(fmt<F>::UNIT);
            for (int j = 0; j < cnt; ++j) {
                device const float* hp = h_grp + ulong(b0 + j) * ulong(a.n_in) + h_u;
                float s = 0.0f;
                for (int k = 0; k < fmt<F>::UNIT; ++k) s = fma(q[k], hp[k], s);
                acc[j] = fma(d, s, acc[j]);
            }
        }
        for (int j = 0; j < cnt; ++j) {
            const float v = nc_lane_sum<8>(acc[j]);
            if (li == 0) y_grp[ulong(b0 + j) * ulong(a.n_out) + row] = wv[j] * v;
        }
    }
}

// Deterministic combine: y_out[t, d] = sum_{k=0..top_k-1} y_grp[tok_ent[t*top_k + k], d]
// grid: (ceil(n_out / 256), T, 1), tg: (256, 1, 1)
kernel void nc_moe_combine_grouped(device const int* plan [[buffer(0)]],
                                   device const float* y_grp [[buffer(1)]],
                                   device float* y_out [[buffer(2)]],
                                   constant uint& n_out [[buffer(3)]],
                                   constant uint& top_k [[buffer(4)]],
                                   constant uint& max_ent [[buffer(5)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= n_out) return;
    const uint tok_ent_off = 1026u + 2u * max_ent;
    float sum = 0.0f;
    for (uint k = 0; k < top_k; ++k) {
        const int ent = plan[tok_ent_off + t * top_k + k];
        sum += y_grp[ulong(ent) * ulong(n_out) + d];
    }
    y_out[ulong(t) * ulong(n_out) + d] = sum;
}

#define INST_MOE2(name, F) \
    template [[host_name("nc_moe_up_relu2_d1_" #name)]]  kernel decltype(nc_moe_up_relu2_d1<F>)  nc_moe_up_relu2_d1<F>; \
    template [[host_name("nc_moe_down_part_" #name)]]    kernel decltype(nc_moe_down_part<F>)    nc_moe_down_part<F>; \
    template [[host_name("nc_moe_up_grouped_" #name)]]   kernel decltype(nc_moe_up_grouped<F>)   nc_moe_up_grouped<F>; \
    template [[host_name("nc_moe_down_grouped_" #name)]] kernel decltype(nc_moe_down_grouped<F>) nc_moe_down_grouped<F>

INST_MOE2(iq1s, T_IQ1_S);
INST_MOE2(iq1m, T_IQ1_M);
INST_MOE2(iq2xxs, T_IQ2_XXS);
INST_MOE2(iq2xs, T_IQ2_XS);
INST_MOE2(iq2s, T_IQ2_S);
INST_MOE2(iq3xxs, T_IQ3_XXS);
INST_MOE2(iq3s, T_IQ3_S);
INST_MOE2(q3k, T_Q3_K);
INST_MOE2(q4k, T_Q4_K);
INST_MOE2(q5k, T_Q5_K);
INST_MOE2(q6k, T_Q6_K);
INST_MOE2(q80, T_Q8_0);
INST_MOE2(mxfp4, T_MXFP4);
#undef INST_MOE2
