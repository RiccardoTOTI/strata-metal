// engine/metal/src/nemochonk/nc_engine.h - Standalone Metal 4 NemoChonk-Nano-95B inference engine.
// Reuses mtl::Context, gguf::File, ExpertStream (2-matrix mode), arena_budget.h, and nemochonk.metal.
#pragma once

#include "engine/stream.h"
#include "gguf_lite.h"
#include "mtl_rt.h"
#include "nc_config.h"
#include "nc_draft.h"
#include "nc_tekken.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace nc {

inline int32_t sample_logits(const float* logits, int V, float temp, float top_p, float min_p, uint64_t& rng_state) {
    if (V <= 0) return 0;
    if (temp <= 0.0f || min_p >= 1.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    float mx = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > mx) mx = logits[i];
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(256);
    const float inv_t = 1.0f / temp;
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
        const float z = (logits[i] - mx) * inv_t;
        if (z > -16.0f) {
            const float p = std::exp(z);
            if (min_p <= 0.0f || p >= min_p) {
                sum += p;
                top.push_back({p, i});
            }
        }
    }
    if (top.empty()) {
        int32_t best = 0;
        for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    double keep = 1.0;
    size_t n_keep = top.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        keep = 0.0;
        n_keep = 0;
        while (n_keep < top.size() && (keep < top_p || n_keep == 0)) {
            keep += top[n_keep].first / sum;
            ++n_keep;
        }
    }
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    const double u = (double)(rng_state >> 11) * (1.0 / (double)(1ull << 53)) * keep;
    double acc = 0.0;
    for (size_t i = 0; i < n_keep; ++i) {
        acc += top[i].first / sum;
        if (acc >= u) return top[i].second;
    }
    return top[0].second;
}

struct EngineOpts {
    std::string model_path;
    uint32_t max_ctx = 131072;
    double arena_gb = -1.0;    // <0: auto from arena_budget.h (safe 24 GB cap)
    uint32_t prompt_chunk = 1024; // prefill chunk size (override via STRATA_METAL_PROMPT_CHUNK)
    int spec_k = 0;               // max suffix-draft tokens per step (opt-in, 0 = off, max 7; --spec / STRATA_METAL_SPEC)
    bool profile = false;
    bool nfcheck = false;
    std::string mask_path;     // optional REAP expert mask (28 x 512 bytes)
    std::string profile_path;  // optional expert profile for cold-start arena ranking
    std::string dump_profile_path; // optional path to dump runtime STRP profile on exit
};

struct GenStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int new_prompt_tokens = 0;
    int completion_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
};

struct StageProfile {
    double dense_ms = 0.0;
    double gdp_ms = 0.0;
    double dsa_ms = 0.0;
    double moe_compute_ms = 0.0;
    double moe_stream_ms = 0.0;
    double lm_head_ms = 0.0;
    uint64_t decode_steps = 0;
    uint64_t prefill_tokens = 0;
    uint64_t spec_rounds = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
};

class Engine {
public:
    bool init(const EngineOpts& opts, std::string& err);
    void reset_cache();

    // Evaluates tokens[0..n) starting at pos0.
    // Returns logits pointer (size n_vocab, valid until next call) if compute_logits==true.
    const float* forward(const int32_t* tokens, uint32_t n, uint32_t pos0, bool compute_logits, std::string& err);

    // Full generation with prefix-cache reuse (exact match on saved GDP boundary).
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int max_new_tokens,
                                  float temp, float top_p, float min_p, uint64_t seed,
                                  const std::function<bool(int32_t)>& on_token,
                                  GenStats& stats, std::string& err);

    int32_t sample(const float* logits, float temp, float top_p, float min_p, uint64_t& rng_state) const;

    const Config& cfg() const { return cfg_; }
    const Tekken& tok() const { return tok_; }
    const EngineOpts& opts() const { return opts_; }
    const StageProfile& stage_profile() const { return prof_; }
    void reset_profile() { prof_ = StageProfile{}; cx_.reset_seg_timing(); }
    void print_profile() const;
    bool dump_profile(const std::string& path) const { return stream_.dump_profile(path); }

    // Packs 28 MoE layers' (up, down) into contiguous STRX v1 file (compatible with ExpertStream).
    static bool pack_experts_strx(const std::string& gguf_path, const std::string& out_path, std::string& err);

private:
    struct WeightRef {
        uint64_t offset = 0;
        int type = -1;
        uint32_t row_bytes = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
    };

    struct LayerWeights {
        WeightRef attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
        // GDP
        WeightRef wq, wk, wv, wo, wg;
        WeightRef ssm_conv1d, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm;
        // DSA
        WeightRef idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
        WeightRef idx_attn_q_b, idx_attn_k, idx_proj;
        // FFN / MoE
        WeightRef ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        WeightRef ffn_up, ffn_down; // dense FFN
        WeightRef hc_moe_read, ffn_pre_exp_norm, ffn_gate_inp, ffn_exp_probs_b;
        WeightRef ffn_latent_down, ffn_latent_up, ffn_routed_norm;
        WeightRef ffn_up_shexp, ffn_down_shexp;
        int up_exp_type = -1, dn_exp_type = -1;
        uint32_t up_exp_rb = 0, dn_exp_rb = 0;
    };

    WeightRef wref(const std::string& name, bool required = true) const;
    const mtl::Pipeline& mv_pipe(int ggml_type);
    const mtl::Pipeline& gemv_pipe(int ggml_type, bool wide, int ntok = 1);
    const mtl::Pipeline& gemv16_pipe(int ggml_type, int lpr, int nr, int sg, int ks, int ntok = 1);
    const mtl::Pipeline& dq_f16_pipe(int ggml_type);
    const mtl::Pipeline& moe_up_pipe(int ggml_type);
    const mtl::Pipeline& moe_dn_pipe(int ggml_type);
    const mtl::Pipeline& moe_up_d1_pipe(int ggml_type);
    const mtl::Pipeline& moe_dn_part_pipe(int ggml_type);
    const mtl::Pipeline& moe_up_grp_pipe(int ggml_type);
    const mtl::Pipeline& moe_dn_grp_pipe(int ggml_type);
    const mtl::Pipeline& moe_up_mm_pipe(int ggml_type);
    const mtl::Pipeline& moe_dn_mm_pipe(int ggml_type);
    const mtl::Pipeline& emb_pipe(int ggml_type);
    void ensure_scratch(uint32_t T);
    struct GdpSnapshot {
        std::vector<int32_t> tokens;
        std::vector<std::vector<float>> conv;
        std::vector<std::vector<float>> state;
    };
    void push_gdp_snapshot(const int32_t* toks, size_t n);
    void restore_gdp_snapshot(const GdpSnapshot& snap);
    bool has_nonfinite(const float* p, size_t n) const;
    void run_forward_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0, bool compute_logits,
                           bool commit_gdp = true, bool all_logits = false);
    void fold_gdp(uint32_t n_accept);

    EngineOpts opts_;
    gguf::File gguf_;
    Config cfg_;
    Tekken tok_;
    mtl::Context cx_;
    strata::metal_engine::ExpertStream stream_;
    mtl::Buffer dense_;
    mtl::Buffer dummy_;
    mtl::Buffer mask_buf_;
    bool use_mask_ = false;
    bool f16_decode_ = true;
    bool use_ctab_ = false;
    bool use_split_moe_ = true;
    bool use_moe_mm_ = true;
    int gemv16_wide_lpr_ = 16;

    int lib_ = -1;
    int lib_dense_ = -1;
    mtl::Pipeline p_hc_rn_, p_hc_wm_, p_rmsnorm_, p_layernorm_, p_relu2_, p_add_, p_add_rms_;
    mtl::Pipeline p_gdp_conv_, p_gdp_step_, p_gdp_step_v4_, p_gdp_gn_;
    mtl::Pipeline p_dsa_kv_, p_dsa_score_, p_dsa_score_tiled_, p_dsa_topk_;
    mtl::Pipeline p_topk_zero_, p_topk_hist_, p_topk_find_, p_topk_collect_, p_topk_finish_;
    mtl::Pipeline p_dsa_attn_, p_dsa_attn_fused_, p_dsa_merge_;
    mtl::Pipeline p_router_, p_router_pred_;
    mtl::Pipeline p_moe_reduce_, p_moe_plan_, p_moe_combine_;
    mtl::Pipeline p_xprep_, p_act_f16_, p_gemm_f16_;
    std::map<int, mtl::Pipeline> p_mv_, p_dq_f16_;
    std::map<std::string, mtl::Pipeline> p_gemv_, p_gemv16_;
    std::map<int, mtl::Pipeline> p_moe_up_, p_moe_dn_, p_moe_up_d1_, p_moe_dn_part_, p_moe_up_grp_, p_moe_dn_grp_, p_moe_up_mm_, p_moe_dn_mm_, p_emb_;

    WeightRef w_tok_embd_, w_output_, w_output_norm_, w_hc_head_read_;
    bool tok_embd_mmap_ = false;
    uint64_t tok_embd_file_off_ = 0;
    std::vector<LayerWeights> lw_;
    std::vector<int> moe_ord_to_layer_; // 28 MoE ordinals -> block index 0..39

    // Persistent state
    std::vector<mtl::Buffer> gdp_conv_;   // [32] each [3, 16896] F32
    std::vector<mtl::Buffer> gdp_state_;  // [32] each [24, 64, 128] F32
    // Verify buffers for speculative prefix-fold (allocated when spec_k > 0)
    std::vector<mtl::Buffer> v_q_, v_k_, v_v_, v_alpha_, v_beta_;
    SuffixDrafter drafter_;
    std::vector<int32_t> draft_buf_;
    std::vector<mtl::Buffer> dsa_k_;      // [8] each [max_ctx, 256] F16
    std::vector<mtl::Buffer> dsa_v_;      // [8] each [max_ctx, 256] F16
    std::vector<mtl::Buffer> dsa_kidx_;   // [8] each [max_ctx, 128] F16
    std::vector<int> dsa_ord_;            // layer -> 0..7
    std::vector<int> gdp_ord_;            // layer -> 0..31

    // Prefix cache snapshots: [0]=prompt-end, [1]=optional post-decode (exact evaluated pos)
    std::vector<int32_t> cached_tokens_;
    std::vector<GdpSnapshot> snaps_;

    // Scratch buffers (resized lazily for max T)
    uint32_t cap_T_ = 0;
    mtl::Buffer b_toks_, b_streams_, b_x_, b_x2_, b_routed_;
    mtl::Buffer b_xp_, b_xh_, b_wh_;
    mtl::Buffer b_q_, b_k_, b_v_, b_gate_, b_mixed_, b_alpha_, b_beta_, b_gdp_y_, b_out_;
    mtl::Buffer b_qidx_, b_kidx_, b_widx_, b_scores_, b_topk_;
    mtl::Buffer b_topk_hist_, b_topk_meta_, b_topk_ckey_, b_topk_cidx_;
    mtl::Buffer b_pend_;
    mtl::Buffer b_part_o_, b_part_m_, b_part_l_;
    mtl::Buffer b_ff_h_, b_router_logits_, b_pred_logits_, b_pred_scores_, b_exp_ids_, b_exp_w_;
    mtl::Buffer b_lat_, b_moe_h_, b_moe_part_, b_moe_plan_, b_moe_y_, b_shexp_h_, b_shexp_y_, b_logits_;

    StageProfile prof_;
};

}  // namespace nc
