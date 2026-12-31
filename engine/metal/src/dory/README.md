# `strata-dory` — Standalone Metal 4 Engine for `Dory2.0-4B`

Standalone **Apple Silicon Metal 4** inference engine for [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) (`Q8_0` GGUF, `4,386,247,392` bytes, `general.architecture: dory2`).

> **Scope:** Completely isolated from `strata`, `strata-nemochonk`, `strata-muse`, and shared `engine/metal/kernels/*.metal`. Only adds `STRATA_BUILD_DORY_METAL` (default `ON`) in `engine/metal/CMakeLists.txt`.

---

## Architecture & Metal 4 Optimizations

`Dory2.0-4B` splits 52 physical layers into `14` input + `24` shared recurrent + `14` output layers (`pattern: M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-`). Running the recurrent block `k` times (`1..4`) scales effective depth from **52 → 124 layers** without adding parameters.

- **Hybrid layers:** Gated DeltaProduct (`M`, `[v, k, q]` order with 8-group × 384-dim RMSNorm applied *after* `out * silu(z)`), NoPE GQA-3 attention (`*`), and ReLU² MLP (`-`).
- **Conditioning:** CPU `fp64` precomputation of all loop conditioning vectors (`c[k]`, `entry_*`, `exit_gate` with `+1.0` bias offset at `k == 0`, recurrent + output `gamma/beta/gate/adapter_gate`) rebuilt only when `n_loops` changes.
- **KV & State modes:** `last_loop` shares recurrent attention KV buffers across loops (GDP and conv states always remain per-loop); `per_loop` keeps separate recurrent KV slots.
- **M4 Pro kernels (`engine/metal/kernels/dory.metal`):**
  - `Q8_0` `gemv16` (`32,1,4,1` for both standard and wide shapes, `T <= 8`, FP32 accumulation with prescaling to prevent FP16 overflow).
  - `gemm_f16` (`64x64x4` tile for prefill `T > 8`).
  - 3 fused boundary kernels (`dory_mul_vec_f16`, `dory_add_f16`, `dory_gate_add_rms_cond`) + zero-malloc `mtl::FlatDispatch` / `cx_.run_graph_flat(...)`.
- **Tokenizer & Tool Parsing (`engine/metal/src/dory/dory_bpe.h`):** Self-contained `pixtral` byte-BPE tokenizer (`12/12` exact match vs Hugging Face `tokenizer.json`), `DoryStreamRouter` (only buffers `<tool_call>` when `tools` is non-empty), XML `<tool_call>` parser with JSON-Schema type coercion, and turn-invariant `truncate_history_thinking` (`trim_ws` fix) + prefix-safe `medium_effort`.
- **Multi-Snapshot Prefix Caching (`engine/metal/src/dory/dory_engine.cpp`):**
  - Stores up to `max_snaps_` (default `8`, env `STRATA_DORY_CACHE_SNAPSHOTS=1..32`) GDP/conv snapshots validated against `kv_valid_tokens_` (exact tokens currently in GPU KV buffers).
  - Splits prefill cleanly at 3 save points:
    1. 2nd `<|im_start|>` (**pinned**): shared `system + tools` boundary reused across new chats.
    2. Last `<|im_start|>`: covers `<think>\n` → `<think></think>` re-rendering when `reasoning_content` is popped on tool rounds, turn transitions, and thinking toggles.
    3. `prompt.size()`: exact continuation.
  - Preserves partial prefill and pinned snapshots on cancellation.
- **HTTP Server (`engine/metal/src/dory/dory_http.h`):** OpenAI-compatible `/v1/chat/completions` (streaming SSE & JSON), `/health`, `/status`, `/metrics`, `/v1/models`, client disconnect abort via `MSG_PEEK | MSG_DONTWAIT` (on both `on_prefill_progress` and `on_token`), per-request `loop_passes` / `n_recurrent_loops`, `reasoning_effort`, `reasoning_budget` / `thinking_token_budget`, and `reasoning_budget_message`.

---

## Build, Run & API Reference

### Build

```bash
cmake -S engine/metal -B build-q4-metal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_ENGINE=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_OWN_CPU_QUANT=ON

cmake --build build-q4-metal --target strata-dory dory_parity -j"$(sysctl -n hw.ncpu)"
```

### Run HTTP Server

```bash
./build-q4-metal/strata-dory \
  --model models/Dory2.0-4B-Q8_0.gguf \
  --context 32768 \
  --loops 2 \
  --kv-cache-mode last_loop \
  --think medium \
  --reasoning-budget 1536 \
  --host 127.0.0.1 \
  --port 10199 \
  --nfcheck
```

### Key CLI Flags & Environment Variables

| Flag / Env | Default | Purpose |
|:---|:---|:---|
| `--loops N` | GGUF metadata | Recurrent loop count `1..4` (can be overridden per request via `loop_passes` or `n_recurrent_loops`) |
| `--kv-cache-mode` | GGUF metadata | `last_loop` (lower memory, shared recurrent KV) or `per_loop` |
| `--think` | `on` | `on`, `off`, or `medium` (injects `{reasoning effort: efficient}` stably across turns) |
| `--reasoning-budget N` | `-1` (off) | Soft cap on `<think>` tokens per round (`0` disables thinking) |
| `--reasoning-budget-message` | `"\n\nOkay, I have thought enough. Time to respond.\n"` | Graceful closing text injected before `</think>` when budget triggers |
| `--prompt-chunk N` | `512` | Prefill chunk size (also `STRATA_METAL_PROMPT_CHUNK`) |
| `--no-prefix-cache` | off | Disable multi-snapshot prefix caching |
| `STRATA_DORY_CACHE_SNAPSHOTS` | `8` | Max prefix snapshots (`1..32`) |
| `--nfcheck` | off | Abort on any non-finite (`NaN`/`Inf`) logit |
| `--profile` | off | Print per-run Metal prefill/decode timing stats |

### Per-Request JSON Overrides (`/v1/chat/completions`)

```json
{
  "loop_passes": 2,
  "reasoning_effort": "medium",
  "reasoning_budget": 1536,
  "reasoning_budget_message": "\n\nOkay, I have thought enough. Time to respond.\n"
}
```

---

## Measured Benchmarks & Parity

Measured on **Apple M4 Pro, 24.0 GiB unified memory (`273 GB/s`)**, macOS 27.3.1 (Build 26C91), `Dory2.0-4B-Q8_0.gguf` (`4.39 GB`, `last_loop`, `--nfcheck`).

### Numerical Parity & Host Checks

| Suite | Result | Notes |
|:---|:---|:---|
| `./build-q4-metal/dory_parity` | **`27/27 PASS`** | Against `fp64` CPU refs: GDP chunk vs `T=1x8` bit-exact (`0.000e+00`), `Q8_0 gemv16` `x=64` stress `4.844e-04`, `gemm_f16_64_64_4` `2.068e-04`, GQA-3 prefill/decode, fused boundary ops, `DoryStreamRouter`, XML tool-call coercion, `turn1->turn2` trim & `medium_effort` prefix invariance |
| Tokenizer parity vs HF `tokenizer.json` | **`12/12 exact match`** | `pixtral` byte-BPE |
| `./scripts/verify_metal.sh` | **`5/5 PASS`** | Zero regressions on `strata`, `serve.test_loop_controls` (`9/9`), `ui.test_strata_ui` (`17/17`), preset dry-runs, path hygiene |
| Prefix cache bit-exactness (`--prompt-chunk 8`) | **`7/7 bit-exact`** | Cached vs `--no-prefix-cache` across tool rounds, Turn 1→2 `<think>` stripping, pinned `sys_end`, and thinking toggles |
| Prefix cache Turn 1→2 + disconnect abort (`k=2`) | **PASS** | Turn 1 tool call with trailing `\n` → Turn 2: `650/674` (`96.4%`, `244.7 ms` vs `1465.8 ms`, `6.0x`); client disconnect (streaming & non-streaming) aborts at `gen=11` tokens out of `4000` with `sys_end` preserved (`581/596`, `97.5%`) |

### Throughput & Context Scaling (`bench/repro_metal.py`, `last_loop`)

| Loops | 0K Decode | 0K `think_math_mod` | 32K Prefill (`~33.1K` tok) | 32K Decode | 32K Warm Reuse | NIAH | RSS / Footprint | Swap |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `k=1` | **`55.9–56.0 tok/s`** (`~215 GB/s`, `78.8%` peak) | `57` (PASS) | — | — | — | — | — | — |
| **`k=2`** | **`38.9–39.3 tok/s`** (`36.8` think) | `PASS` (`1,101` tok) | **`414.5 tok/s`** (`80.2 s`) | **`30.8–30.9 tok/s`** | `33,356` tok in `0.32 s` | **`3/3 PASS`** | `0.54 GB` / `1.99 GB` | `0.0 MB` |
| `k=4` | `23.8–24.3 tok/s` (`23.0` think) | `PASS` (`858` tok, `-22.1%` vs `k=2`) | `252.3 tok/s` (`131.2 s`) | `19.0 tok/s` | `33,214` tok in `0.52 s` | **`3/3 PASS`** | `0.56 GB` / `2.00 GB` | `0.0 MB` |

> At `k=2`, `gemm_f16` `64x64x4` reaches **`568.5 tok/s`** on a 1,008-token prompt (chunk `512`). `per_loop` decode on 0K: `38.0 tok/s` (`k=2`), `24.3 tok/s` (`k=4`).

### Prefix Cache End-to-End Microbenchmark (`k=2`, `--prompt-chunk 512`, `temp=0`)

| Scenario | `cached / prompt` | Hit % | Cached `prompt_ms` | Nocache `prompt_ms` | Speedup |
|:---|---:|---:|---:|---:|---:|
| `s1_high_r1` (cold) | `0 / 611` | `0.0%` | `1,444.0 ms` | `1,136.2 ms` | `0.8x` |
| `s1_high_r2_tool_stripped_rc` | `605 / 699` | `86.6%` | `329.0 ms` | `1,230.5 ms` | **`3.7x`** |
| `s2_high_turn2` (`<think>` stripped) | `693 / 743` | `93.3%` | `249.2 ms` | `1,314.6 ms` | **`5.3x`** |
| `s3_new_chat_shared_sys` (`sys_end` pinned) | `581 / 602` | `96.5%` | `236.3 ms` | `1,122.7 ms` | **`4.8x`** |
| `s4_direct_t1` (`sys_end` pinned) | `581 / 608` | `95.6%` | `235.6 ms` | `1,123.5 ms` | **`4.8x`** |
| `s4_direct_t2` (Turn 1 → 2) | `611 / 638` | `95.8%` | `238.5 ms` | `1,140.8 ms` | **`4.8x`** |
| `s5_toggle_thinking_on` (off → on) | `632 / 638` | `99.1%` | `43.1 ms` | `1,130.1 ms` | **`26.2x`** |

### Agentic QA Suite (`terminal/strata_agent/qa`, `seed=44031`, `--timeout 600`)

| Trial | Loops | Cache Hit (`cached / prompt`) | Turn 1 → 2 Hit | Decode Avg | Turn 1 Time | `stage1` | `stage2` | `[budget]` Hits | Outcome |
|:---|:---:|---:|---:|---:|---:|:---:|:---:|---:|:---|
| `ledger --mode high` (v0, pre-fix) | `k=4` | `0` on tool rounds | `0` | `~20 t/s` | `542 s` | `13/13` | `19/22` | — | Turn 2 hit 12K `<think>` cap; Turn 3 aborted |
| `ledger --mode direct` (v0, pre-fix) | `k=4` | `~99%` Turn 1 rounds | `0` (`-8,662`) | `~20 t/s` | `244 s` | `13/13` | — | — | Turn 2 timeout `480 s` (sleep + 8K content) |
| `ledger --mode direct` (v1, pre-`trim_ws`) | `k=4` | `217,608 / 240,201` (`90.6%`) | `1,540 / 14,869` (`10.4%`) | `~20 t/s` | `299 s` | `13/13` | — | — | Turn 2 timeout (macOS sleep) |
| `ledger --mode high` (v2, all fixes) | `k=4` | `77,966 / 86,712` (`89.9%`) | `7,527 / 7,911` (`95.1%`) | `~20.5 t/s` | `450.4 s` (`-17%`) | `13/13` | — | `0` | Turn 2 timeout (`10,694` tok `<think>`) |
| `ledger --mode direct` (v2, all fixes) | `k=4` | `362,269 / 373,654` (`97.0%`) | `12,296 / 12,455` (`98.7%`) | `~20 t/s` | **`217.2 s`** | `13/13` | — | `0` | Turn 2 timeout `600 s` (rewrote files twice) |
| `ledger --think medium` (Exp 1) | `k=4` | `92,151 / 102,635` (`89.8%`) | `7,240 / 7,577` (`95.6%`) | `~20.5 t/s` | **`234.7 s`** (`-48%` vs `high`) | `13/13` | — | `0` | Turn 2 timeout (`8,271` tok spike on 1 round) |
| `ledger --think medium + b1536` (Exp 2) | `k=4` | `320,178 / 335,830` (`95.3%`) | `7,041 / 7,391` (`95.3%`) | `~20.5 t/s` | `328.6 s` | `13/13` | — | `2` | Turn 2 timeout (21 rounds, truncated re-reads) |
| **`ledger --think medium + b1536`** | **`k=2`** | **`1,279,878 / 1,332,659` (`96.0%`)**\* | `~95%+` | **`31.9 t/s`** | `346.0 s` | **`13/13`** | **`20/22`** (`584.1 s`) | `7` | **First Turn 2 completed**; Turn 3 timeout `600 s` |
| `prefix --think medium + b1536` | `k=4` | `72,714 / 82,031` (`88.6%`) | — | `~20.5 t/s` | timeout `600 s` | — | — | `6` | 6 graceful closes → `bash`, re-entered `<think>` |
| `prefix --think medium + b1536` | `k=2` | `384,802 / 405,642` (`94.9%`) | — | **`32.1 t/s`** | timeout `600 s` | — | — | `4` | 29 edit/test rounds before timeout |

*\*Excluding `strata-agent`'s auto-compaction at `[req 69]` (`26.2K / 32K`), cache hit on `[req 1..68]` is **`97.3%`** (`949,374 / 976,015`). Across all 53 v2 requests with `caffeinate -i`, prefill totaled only `107.3 s` for `494,415` cumulative prompt tokens (`~4,608 eff. tok/s`), while decode consumed `2,356.9 s` (`95.6%`).*

- **Stage 2 (`ledger` `k=2`) remaining failures (`2/22`):**
  1. `initial creation`: legacy CLI `stockctl.py FILE` returned `unknown command: ...jsonl` (subcommand routing bug).
  2. `apply idempotent and legacy query`: `{'coffee': 3, 'tea': 6}` vs expected `{'tea': 9, 'coffee': 0}`.
- **Not reached / not run:** Stage 3–4, `recheck_ledger.py`, and `phrase_found`.

---

## Observed Model Issues & Failure Modes

1. **Overthinking & reflection loops (`95.6%` decode-bound):** On harder turns, `Dory2.0-4B` can burn `8,271–10,694` tokens inside a single `<think>` block (`464–542 s` at `k=4`), starving tool-call rounds.
2. **Verbosity spillover in `--think off`:** Disabling `<think>` does not eliminate reasoning bloat — the model compensates by writing `8,000–10,800` tokens of visible reasoning/rewrites into `content`.
3. **Re-entry after static `--reasoning-budget`:** Graceful closing (`</think>`) cleanly prevents runaway blocks and preserves `98.3%` prefix cache, but on difficult C/multi-file edits (`prefix`), the model may emit a quick exploratory `bash` call and immediately re-enter another `1,536`-token `<think>` loop (`4–6` consecutive triggers).
4. **Harness friction on the base 4B model:**
   - Repeatedly re-reading files truncated by `read` instead of paging with offsets.
   - Rewriting whole files instead of making minimal `edit` patches.
   - Occasional `edit` mismatch errors triggering long debug spirals.
   - Legacy CLI backward-compatibility mistakes (`stockctl.py FILE` vs `apply`).
5. **macOS idle sleep distortion:** Long unattended QA runs without `caffeinate -i` hit artificial wall-clock timeouts (`19–36 min` wall time for a `600 s` turn timeout). Always run long benchmarks under `caffeinate -i`.
6. **Stray `<tool_call>` after forced `</think>`:** When forced out of `<think>` on non-tool prompts, the model can greedily emit `<tool_call>` as the first visible token. Resolved cleanly in `DoryStreamRouter` via `allow_tool_calls = !tools.empty()`.

---

## Improvement Roadmap (Most Immediate → Longest-Term)

### Tier 1 — Immediate (Zero Training, Engine / Runtime)
1. **`--think medium` (`{reasoning effort: efficient}`):** Already implemented and prefix-safe. Cuts `ledger` Turn 1 time by **`-48%`** (`450.4 s → 234.7 s`) while keeping `13/13 PASS`.
2. **`--loops 2` / dynamic per-round `k` routing:** Already supported via per-request `loop_passes`. `k=2` boosts decode from `~20 t/s` to **`31.9–39.3 t/s`** (`~1.6x`) and achieved the first completed `ledger` Turn 2 (`20/22`). Next step: route `k=2` on exploratory rounds (`list`/`read`/`bash`) and `k=4` only on complex `edit`/`write`/fix steps.
3. **`--reasoning-budget` graceful closing:** Already implemented. Eliminates `10K+` token black holes with zero cache loss.
4. **Soft logit scheduling ([AlphaOne / α1](https://arxiv.org/abs/2505.24863), Budget Guidance):** After an α-threshold inside `<think>`, gradually boost `</think>` (`token 13`) logit and/or suppress cyclic reflection triggers (`"Wait"`, `"Actually"`, `"Let me double check"`, `"Hmm"`) instead of a single hard cutoff.
5. **Dynamic Early Exit (DEER):** Monitor entropy/confidence at intermediate thought boundaries to close `<think>` early on easy steps.
6. **Self-Speculative Loop Decoding (`LoopSpec` / `WaveFront`):** Use `k=1` (`56 tok/s` on M4 Pro) to draft 4–8 tokens and verify in parallel using `k=4` batched `gemv16` (`T <= 8`, already supported in `strata-dory`).

### Tier 2 — Short-Term (Training-Free Representation Engineering)
7. **SEAL (*Steerable Reasoning Calibration*):** Extract a contrastive steering vector `S = mean(H_execution) - mean(H_reflection)` from ~100 forward passes and apply `h' = h + α * S` inside `<think>` on a subset of layers (reusing the same residual-stream concept as `engine/metal/src/engine/msl/cvec.metal`). Gives a continuous verbosity slider with zero backward pass or cloud GPU.
8. **ThinkEdit:** Identify and surgically adjust the small subset of attention-head output projections governing reasoning length (`~0.2%` of parameters).

### Tier 3 — Medium-Term (Lightweight LoRA Post-Training)
9. **Rejection Sampling / Shortest-Correct SFT:** Collect `N` agent rollouts locally with `strata-dory`, grade automatically with `grade.py`, keep only *passing and shortest* trajectories (minimal rounds, concise `<think>`), and SFT a LoRA adapter.
10. **DPO / SimPO:** Train LoRA on `(correct & concise)` vs `(verbose / failed / re-read loop)` pairs from the same QA harness.
11. **Length-Aware RL (`O1-Pruner`, `ThinkPrune`, `L1 / LCPO`):** Iterative token-budget RL caps (`ThinkPrune`), length-harmonizing fine-tuning (`O1-Pruner`), or explicit prompt-conditioned token budgets (`L1`).

### Tier 4 — Longest-Term (Highest Agentic Upside)
12. **Harness-RL LoRA ([`harness-adapters-at-scale`](https://huggingface.co/blog/harness-adapters-at-scale)):** Train a LoRA adapter directly inside `strata-agent` with GRPO (`AsyncGRPOTrainer` + OpenEnv). Unlike pure length-penalty RL, it simultaneously cuts `<think>` verbosity, tool-call errors, truncated `read` retries, and unnecessary full-file rewrites.

---

## Zero-Cost Fine-Tuning Infrastructure Guide

### Architecture Note
`Dory2.0-4B` uses custom `dory2` layers (shared 24-layer recurrent block + Gated DeltaProduct + NoPE + loop conditioning). **Unsloth and stock `mlx-lm` do not support it out of the box.** Use **NVIDIA NeMo AutoModel (`Dory2ForCausalLM`)** or a custom PyTorch training loop with `peft` targeting the recurrent Attention/MLP projections (and optionally the loop-conditioning network).

### Free Options

| Option | Free Hardware / Quota | Precision & Stack | Best Fit |
|:---|:---|:---|:---|
| **Modal Starter Tier** *(recommended cloud)* | ~\$30/mo free credits (~25–37 h on **L4 24 GB** / **A10G 24 GB**) | Native **BF16** + CUDA/Triton, persistent volumes, auto-shutdown | Both **LoRA SFT/DPO** and **Harness-RL (GRPO / `trl`)** |
| **Lightning AI Free Tier** | Monthly free credits (persistent Studio, T4 / small GPU) | CUDA PyTorch environment | Interactive debugging & small LoRA runs |
| **Kaggle / Google Colab** | Kaggle: `2× T4 (32 GB)`, ~30 h/week · Colab: `1× T4 (16 GB)` | Turing (`sm_75`), **no native BF16** → FP16 + QLoRA 4-bit (`bitsandbytes`), PyTorch fallback for GDP kernels if Triton lacks `sm_75` | LoRA SFT/DPO (`seq_len` 2K–4K, gradient checkpointing) |
| **Local Apple M4 Pro 24 GB** | Unlimited local (`strata-dory` Metal `k=2` @ `~32–39 t/s`) | Rollout generation + `grade.py` filtering; optional PyTorch MPS LoRA (`k=2`, `seq_len` 2K–4K, `~8 GB` BF16 weights) or zero-backward **SEAL** | **Hybrid workflow** (below) |

### Recommended Zero-Cost Hybrid Workflow
1. **Local rollouts (`$0`, fast):** Generate agent rollouts in `strata-dory` (`k=2`, `--think medium`, `96%` prefix cache) against coding tasks and grade automatically with `grade.py` / unit tests.
2. **Dataset curation:** Build *Shortest-Correct SFT* examples and *DPO* pairs `(short passing vs verbose/failing)`.
3. **Cloud LoRA step (Modal free credits):** Run NeMo AutoModel / PyTorch+PEFT LoRA on L4/A10G BF16 with auto-shutdown.
4. **Merge & re-evaluate:** Merge LoRA → convert to GGUF `Q8_0` → re-benchmark in `strata-dory` on `terminal/strata_agent/qa` (same seed `44031`).
