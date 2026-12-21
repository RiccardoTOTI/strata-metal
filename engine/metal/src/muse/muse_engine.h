// engine/metal/src/muse/muse_engine.h - Standalone Metal 4 Muse-Glimmer-1.5-30B + DFlash-2 inference engine.
#pragma once

#include "gguf_lite.h"
#include "mtl_rt.h"
#include "muse_bpe.h"
#include "muse_config.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace muse {

enum class KvType { F16, Q4_1 };

struct EngineOpts {
    std::string model_path;
    std::string draft_path;         // optional DFlash-2 GGUF
    uint32_t max_ctx = 131072;
    uint32_t prompt_chunk = 512;    // prefill chunk size (override via STRATA_METAL_PROMPT_CHUNK)
    int spec_k = 7;                 // default n_max=7 when draft_path is set (0 = off)
    KvType kv_type = KvType::Q4_1;  // Q4_1 for global layers, FP16 always for SWA-2048
    bool profile = false;
    bool nfcheck = false;
    bool no_prefix_cache = false;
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
    uint64_t spec_rounds = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    double mean_accept_len = 0.0;
};

struct StageProfile {
    double target_prefill_ms = 0.0;
    double target_decode_ms = 0.0;
    double target_verify_ms = 0.0;
    double dflash_inject_ms = 0.0;
    double dflash_draft_ms = 0.0;
    uint64_t prefill_tokens = 0;
    uint64_t decode_steps = 0;
    uint64_t verify_steps = 0;
    uint64_t verify_tokens = 0;
    uint64_t inject_tokens = 0;
    uint64_t draft_calls = 0;
    uint64_t spec_rounds = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
};

class Engine {
public:
    bool init(const EngineOpts& opts, std::string& err);
    void reset_cache();

    // Evaluates tokens[0..n) starting at pos0.
    // Returns pointer to logits (size n_vocab if !all_logits, or n * n_vocab if all_logits).
    const float* forward(const int32_t* tokens, uint32_t n, uint32_t pos0,
                         bool compute_logits, bool all_logits, bool capture_feats, std::string& err);

    // Full generation with Meta sampling defaults, optional DFlash-2 speculative decoding, and prefix cache reuse.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int max_new_tokens,
                                  float temp, float top_p, int top_k, float min_p, uint64_t seed,
                                  const std::function<bool(int32_t)>& on_token,
                                  GenStats& stats, std::string& err,
                                  const std::function<bool(uint32_t done, uint32_t total)>& on_prefill_progress = {});

    bool has_draft() const { return has_draft_; }
    uint32_t kv_len() const { return kv_len_; }
    const Config& cfg() const { return cfg_; }
    const DFlashConfig& dcfg() const { return dcfg_; }
    const MuseBpe& tok() const { return tok_; }
    const EngineOpts& opts() const { return opts_; }
    const StageProfile& stage_profile() const { return prof_; }
    void reset_profile() { prof_ = StageProfile{}; }
    void print_profile() const;

private:
    struct WeightRef {
        uint64_t offset = 0;
        int type = -1;
        uint32_t row_bytes = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
    };

    struct TargetLayerW {
        WeightRef attn_norm, attn_post_norm;
        WeightRef wq, wk, wv, wg, wo;
        WeightRef q_norm, k_norm;
        WeightRef ffn_norm, ffn_post_norm;
        WeightRef ffn_gate, ffn_up, ffn_down;
        bool is_swa = true;
        int kv_ord = -1;       // index inside swa_k_/swa_v_ or glob_k_/glob_v_
        int feat_slot = -1;    // 0..n_tap-1 if tapped by DFlash-2, else -1
    };

    struct DraftLayerW {
        WeightRef attn_norm, attn_conv_base, attn_conv_proj;
        WeightRef wq, wk, wv, wo;
        WeightRef q_norm, k_norm;
        WeightRef ffn_norm, ffn_conv_base, ffn_conv_proj;
        WeightRef ffn_gate, ffn_up, ffn_down;
    };

    WeightRef wref_t(const gguf::File& f, const std::string& name, bool required = true) const;
    const mtl::Pipeline& embed_pipe(int t);
    const mtl::Pipeline& gemv_pipe(int t, int lpr, int nr, int sg, int ks, int ntok);
    const mtl::Pipeline& gemv16_pipe(int t, int lpr, int nr, int sg, int ks, int ntok);
    const mtl::Pipeline& mma16_pipe(int t, int variant, int sg, int ntok); // variant: nt*10+nsg for muse_mma_reg
    const mtl::Pipeline& sb256_pipe(int t, int nt, int nsg);               // N-split muse_mma_sb256 (half X)
    const mtl::Pipeline& dq_f16_pipe(int t);
    const mtl::Pipeline& gemm_pipe(int tm, int tn, int sg);
    void ensure_scratch(uint32_t T);
    void pick_gemv16_cfg(const WeightRef& w, int ntok, int& lpr, int& nr, int& sg, int& ks) const;
    void encode_linear(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Wbuf, const WeightRef& w,
                       const mtl::Buffer& x_f32, const mtl::Buffer& x_h, const mtl::Buffer& xh_planes,
                       const mtl::Buffer& s16, const mtl::Buffer& y, uint32_t T,
                       bool use_gemm, uint32_t x_off = 0, uint32_t y_off = 0, bool barrier = true);
    void encode_linear_mma(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Wbuf, const WeightRef& w,
                           const mtl::Buffer& x_f32, const mtl::Buffer& x_h, const mtl::Buffer& y, uint32_t T,
                           uint32_t x_off = 0, uint32_t y_off = 0, bool barrier = true);

    void run_target_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0,
                          bool compute_logits, bool all_logits, bool capture_feats,
                          uint32_t feat_src_off = 0, uint32_t feat_count = 0);
    void inject_dflash(uint32_t n_tok, uint32_t pos0);
    std::vector<int32_t> draft_dflash(int32_t id_last, uint32_t pos0, int n_draft,
                                      bool sample, float temp, uint64_t& rng,
                                      std::vector<std::vector<std::pair<int32_t, float>>>* out_q,
                                      uint32_t inject_n_tok = 0, uint32_t inject_pos0 = 0);

    EngineOpts opts_;
    gguf::File gguf_;
    gguf::File dgguf_;
    Config cfg_;
    DFlashConfig dcfg_;
    MuseBpe tok_;
    mtl::Context cx_;
    bool has_draft_ = false;
    bool use_ctab_ = true;
    int gemm_tm_ = 64, gemm_tn_ = 64, gemm_sg_ = 4;

    int lib_dense_ = -1;
    int lib_muse_ = -1;

    // Wrapped zero-copy weight buffers (no extra RAM copy on unified memory!)
    mtl::Buffer wt_;
    mtl::Buffer wd_;

    WeightRef w_tok_embd_, w_output_, w_output_norm_;
    std::vector<TargetLayerW> tlw_;

    WeightRef dw_fc_, dw_enc_norm_, dw_out_norm_;
    WeightRef dw_sel_hidden_, dw_sel_prev_, dw_sel_next_;
    std::vector<DraftLayerW> dlw_;

    // Pipelines
    std::map<int, mtl::Pipeline> p_embed_;
    std::map<std::string, mtl::Pipeline> p_gemv_;
    std::map<std::string, mtl::Pipeline> p_gemv16_;
    std::map<std::string, mtl::Pipeline> p_mma16_;
    std::map<std::string, mtl::Pipeline> p_sb256_;
    std::map<int, mtl::Pipeline> p_dq_f16_;
    std::map<std::string, mtl::Pipeline> p_gemm_;
    mtl::Pipeline p_rms_norm_, p_rms_xprep_, p_rms_f16_, p_xprep_f16_, p_act_f16_;
    mtl::Pipeline p_post_add_, p_boundary_, p_boundary_raw_, p_add_;
    mtl::Pipeline p_copy_feat_, p_sig_mul_, p_silu_mul_, p_silu_f16_, p_silu_xprep_;
    mtl::Pipeline p_softcap_, p_argmax_;
    mtl::Pipeline p_qk_f16_, p_qk_q41_, p_df_qk_;
    mtl::Pipeline p_attn_f16_, p_attn_f16_prefill_, p_gattn_f16_sk_, p_gattn_q41_, p_gattn_q41_prefill_, p_gattn_q41_sk_, p_attn_reduce_;
    mtl::Pipeline p_df_conv_, p_df_attn_f16_, p_bf16_mv_, p_bf16_mv_t8_;
    mtl::Pipeline p_topk1_, p_topk2_, p_df_sel_;

    // KV caches
    std::vector<mtl::Buffer> swa_k_, swa_v_;     // 39 layers, FP16 ring [swa_ring, 2, 128]
    std::vector<mtl::Buffer> glob_k_, glob_v_;   // 13 layers, Q4_1 or FP16 linear [max_ctx, 2, 128]
    std::vector<mtl::Buffer> df_k_, df_v_;       // 5 DFlash-2 layers, FP16 ring [df_swa_ring, 8, 128]

    // Reusable GPU scratch buffers
    uint32_t scratch_T_ = 0;
    uint32_t xp_plane_ = 0;
    uint32_t n_splits_max_ = 16;
    mtl::Buffer dummy_;
    mtl::Buffer b_toks_, b_h_, b_sa_, b_x_, b_xh_, b_xh_planes_, b_s16_;
    mtl::Buffer b_q_, b_k_, b_v_, b_g_, b_o_, b_part_o_, b_part_ml_;
    mtl::Buffer b_fg_, b_fu_, b_ffh_, b_ffhh_;
    mtl::Buffer b_w16_;         // reusable dequantized fp16 weight buffer for prefill gemm_f16
    mtl::Buffer b_inv_freq_;    // [64] fp64-precomputed RoPE inverse frequencies
    mtl::Buffer b_logits_;      // [max_verify, n_vocab]
    mtl::Buffer b_argmax_;      // [max_verify]

    // DFlash-2 scratch buffers
    mtl::Buffer b_tfeats_;      // [max_feat_tok, n_tap * n_embd]
    mtl::Buffer b_df_in_, b_df_dyn_, b_df_conv_, b_df_tmp_;
    mtl::Buffer b_df_q_, b_df_k_, b_df_v_;
    mtl::Buffer b_df_logits_;   // [max_draft, n_vocab]
    mtl::Buffer b_tk_pv_, b_tk_pi_, b_tk_v_, b_tk_i_;
    mtl::Buffer b_sel_gate_, b_sel_lat_;

    // Prefix cache state (+ SWA ring & DFlash-2 KV snapshot from end of prompt prefill)
    std::vector<int32_t> cached_tokens_;
    uint32_t kv_len_ = 0;
    uint32_t df_kv_len_ = 0;
    std::vector<int32_t> snap_tokens_;
    uint32_t snap_len_ = 0;
    std::vector<std::vector<uint8_t>> snap_swa_k_, snap_swa_v_;
    std::vector<std::vector<uint8_t>> snap_df_k_, snap_df_v_;

    StageProfile prof_;
};

}  // namespace muse
