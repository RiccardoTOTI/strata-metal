// engine/metal/src/dory/dory_engine.h - Standalone Metal 4 NVIDIA-Nemotron-Labs-Dory2.0-4B engine.
#pragma once

#include "dory_bpe.h"
#include "dory_config.h"
#include "gguf_lite.h"
#include "mtl_rt.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace dory {

struct EngineOpts {
    std::string model_path;
    uint32_t max_ctx = 65536;
    uint32_t prompt_chunk = 512;
    uint32_t n_loops = 0;               // 0 = use GGUF metadata dory2.num_loops
    int kv_cache_mode = -1;             // -1 = GGUF default, 0 = per_loop, 1 = last_loop
    bool profile = false;
    bool nfcheck = false;
    bool no_prefix_cache = false;
};

struct GenStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int new_prompt_tokens = 0;
    int completion_tokens = 0;
    int reasoning_tokens = 0;
    bool reasoning_budget_hit = false;
    int n_loops = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
};

struct StageProfile {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t prefill_tokens = 0;
    uint64_t decode_steps = 0;
    double prefill_cmd_ms = 0.0;
    double decode_cmd_ms = 0.0;
};

class Engine {
public:
    bool init(const EngineOpts& opts, std::string& err);
    void reset_cache();

    // Ensure loop conditioning buffers are precomputed for n_loops (invalidates cache if changed).
    bool set_loops(uint32_t n_loops, std::string& err);

    // Evaluates tokens[0..n) starting at pos0.
    // Returns pointer to logits (size n_vocab if !all_logits, or n * n_vocab if all_logits).
    const float* forward(const int32_t* tokens, uint32_t n, uint32_t pos0,
                         bool compute_logits, bool all_logits, std::string& err);

    std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int max_new_tokens,
                                  float temp, float top_p, int top_k, float min_p, uint64_t seed,
                                  const std::function<bool(int32_t)>& on_token,
                                  GenStats& stats, std::string& err,
                                  uint32_t loop_override = 0,
                                  const std::function<bool(uint32_t done, uint32_t total)>& on_prefill_progress = {},
                                  int reasoning_budget = -1,
                                  const std::string& reasoning_budget_message = {});

    uint32_t kv_len() const { return kv_len_; }
    uint32_t n_loops() const { return n_loops_; }
    KvCacheMode kv_cache_mode() const { return kv_mode_; }
    const Config& cfg() const { return cfg_; }
    const DoryBpe& tok() const { return tok_; }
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
        bool valid() const { return type >= 0; }
    };

    struct CondWeights {
        WeightRef gamma_w, gamma_b;
        WeightRef beta_w, beta_b;
        WeightRef gate_w, gate_b;
        WeightRef adapter_gate_w, adapter_gate_b;
        WeightRef adapter_up, adapter_down;
    };

    struct PhysLayerW {
        char kind = '-';
        WeightRef attn_norm;
        // '-' MLP
        WeightRef ffn_up, ffn_down;
        // '*' NoPE Attention
        WeightRef wq, wk, wv, wo;
        // 'M' GDP
        WeightRef gdp_q, gdp_k, gdp_v, gdp_z;
        WeightRef ssm_alpha, ssm_beta, ssm_a, ssm_dt, ssm_conv1d, ssm_norm, ssm_out;
        // Conditioning (present for p >= n_input)
        CondWeights cond;
    };

    struct CondBufs {
        mtl::Buffer scale;         // [n_embd]
        mtl::Buffer shift;         // [n_embd]
        mtl::Buffer gate;          // [n_embd]
        mtl::Buffer adapter_gate;  // [adapter_rank]
    };

    struct EntryBufs {
        mtl::Buffer scale;         // [n_embd]
        mtl::Buffer shift;         // [n_embd]
        mtl::Buffer input_mix;     // [n_embd]
        mtl::Buffer exit_gate;     // [n_embd]
    };

    struct PrefixSnapshot {
        std::vector<int32_t> tokens;
        uint32_t n_loops = 0;
        bool pinned = false;
        std::vector<std::vector<float>> gdp_s, gdp_conv;
    };

    WeightRef wref(const std::string& name, bool required = true) const;
    const mtl::Pipeline& embed_pipe(int t);
    const mtl::Pipeline& gemv_pipe(int t, int lpr, int nr, int sg, int ks, int ntok);
    const mtl::Pipeline& gemv16_pipe(int t, int lpr, int nr, int sg, int ks, int ntok);
    const mtl::Pipeline& dq_f16_pipe(int t);
    const mtl::Pipeline& gemm_pipe(int tm, int tn, int sg);

    void pick_q8_gemv16_cfg(const WeightRef& w, int& lpr, int& nr, int& sg, int& ks) const;
    void encode_linear(std::vector<mtl::FlatDispatch>& ds, const WeightRef& w,
                       const mtl::Buffer& x_f32, const mtl::Buffer& x_h, const mtl::Buffer& y,
                       uint32_t T, bool use_gemm, uint32_t x_off = 0, uint32_t y_off = 0, bool barrier = true);

    void ensure_scratch(uint32_t T);
    void allocate_state_slots(uint32_t n_loops);
    void run_layer(std::vector<mtl::FlatDispatch>& ds, uint32_t p, uint32_t v_idx,
                   const CondBufs* cb, const mtl::Buffer& h_buf, uint32_t T, uint32_t pos0,
                   bool use_gemm, bool pre_normed = false,
                   const WeightRef* next_norm_w = nullptr, const CondBufs* next_cb = nullptr);
    void run_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0,
                   bool compute_logits, bool all_logits, bool commit_state);

    void record_kv_tokens(const int32_t* toks, uint32_t n, uint32_t pos0);
    void save_prefix_snapshot(const std::vector<int32_t>& toks, uint32_t len, bool pinned = false);
    bool restore_prefix_snapshot(const std::vector<int32_t>& prompt, size_t& matched);

    EngineOpts opts_;
    gguf::File gguf_;
    Config cfg_;
    DoryBpe tok_;
    mtl::Context cx_;
    KvCacheMode kv_mode_ = KvCacheMode::PerLoop;
    uint32_t n_loops_ = 0;
    uint32_t max_loops_alloc_ = 0;
    bool use_ctab_ = true;
    int gemm_tm_ = 64, gemm_tn_ = 64, gemm_sg_ = 4;
    int q8_lpr_ = 32, q8_nr_ = 1, q8_sg_ = 4, q8_ks_ = 1;
    int q8_wide_lpr_ = 32, q8_wide_nr_ = 1, q8_wide_sg_ = 4, q8_wide_ks_ = 1;
    bool use_fp32_gemv_ = false;
    int gdp_tg_ = 128;

    int lib_dense_ = -1;
    int lib_dory_ = -1;

    mtl::Buffer wt_; // zero-copy wrapped GGUF mmap

    // Global tensors
    WeightRef w_tok_embd_, w_output_, w_output_norm_;
    WeightRef w_cond_up_w_, w_cond_up_b_, w_cond_down_w_, w_cond_down_b_;
    WeightRef w_entry_norm_, w_entry_gamma_w_, w_entry_gamma_b_, w_entry_beta_w_, w_entry_beta_b_;
    WeightRef w_exit_gate_w_, w_exit_gate_b_, w_input_mix_w_, w_input_mix_b_;
    WeightRef w_state_update_w_, w_state_update_b_, w_state_alpha_;
    mtl::Buffer b_state_alpha_sp_; // precomputed softplus(state_alpha) [n_embd]
    std::vector<PhysLayerW> plw_;

    // Precomputed loop conditioning vectors (rebuilt only when n_loops_ changes)
    uint32_t cond_loops_built_ = 0;
    std::vector<EntryBufs> entry_bufs_;              // [n_loops_]
    std::vector<std::vector<CondBufs>> rec_cond_;    // [n_loops_][n_recurrent]
    std::vector<CondBufs> out_cond_;                 // [n_output]

    // Pipelines
    std::map<int, mtl::Pipeline> p_embed_;
    std::map<std::string, mtl::Pipeline> p_gemv_;
    std::map<std::string, mtl::Pipeline> p_gemv16_;
    std::map<int, mtl::Pipeline> p_dq_f16_;
    std::map<std::string, mtl::Pipeline> p_gemm_;
    mtl::Pipeline p_rms_cond_, p_entry_cond_, p_add_, p_add_f16_, p_gate_add_, p_gate_add_rms_, p_copy_, p_mul_vec_, p_mul_vec_f16_;
    mtl::Pipeline p_state_update_, p_relu2_, p_f32_to_f16_, p_add_bias_;
    mtl::Pipeline p_conv_silu_, p_gdp_step_, p_gdp_gate_norm_;
    mtl::Pipeline p_kv_store_, p_attn_dec_, p_attn_red_, p_attn_pre_, p_argmax_;
    std::vector<mtl::FlatDispatch> flat_tape_;

    // Virtual layer mappings (rebuilt when n_loops_ changes)
    std::vector<int> v_to_kv_slot_;   // virtual layer index -> KV buffer index (-1 if not attn)
    std::vector<int> v_to_gdp_slot_;  // virtual layer index -> GDP/conv state index (-1 if not GDP)

    // State caches
    std::vector<mtl::Buffer> kv_k_, kv_v_;        // [n_kv_slots] FP16 [max_ctx, n_head_kv, head_dim]
    std::vector<mtl::Buffer> gdp_s_, gdp_conv_;   // [n_gdp_slots] FP32 S[hv,sv,sk] and conv[3,cd]

    // Prefix cache state (multiple snapshots + live extension, verified against kv_valid_tokens_)
    std::vector<int32_t> cached_tokens_;
    uint32_t kv_len_ = 0;
    std::vector<int32_t> kv_valid_tokens_;
    std::vector<PrefixSnapshot> snaps_;
    size_t max_snaps_ = 8;

    // Reusable scratch buffers
    uint32_t scratch_T_ = 0;
    uint32_t n_splits_max_ = 16;
    mtl::Buffer dummy_;
    mtl::Buffer b_toks_, b_h_, b_input_h_, b_state_, b_loop_in_, b_x_, b_xh_, b_tmp_;
    mtl::Buffer b_ad_h_, b_ad_hh_, b_su_;
    mtl::Buffer b_q_, b_k_, b_v_, b_z_, b_o_, b_oh_, b_part_o_, b_part_ml_;
    mtl::Buffer b_gdp_mixed_, b_gdp_alpha_, b_gdp_beta_, b_gdp_out_, b_gdp_norm_, b_gdp_norm_h_;
    mtl::Buffer b_ffh_, b_ffhh_;
    mtl::Buffer b_w16_;
    mtl::Buffer b_logits_;
    mtl::Buffer b_argmax_;
    mtl::Buffer b_s16_dummy_;

    StageProfile prof_;
};

}  // namespace dory
