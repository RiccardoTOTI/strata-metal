# Strata-Metal — Backlog & Upstream Porting Roadmap

Structured backlog of candidate improvements to port and benchmark on **Apple M4 Pro 24 GB** (and verify across M1–M5), sourced from:
- [`qoder3/Strata`](https://github.com/qoder3/Strata) releases **`metal-v0.2.0`** and **`metal-v0.2.1`**
- [`Niko1221/Strata`](https://github.com/Niko1221/Strata) PRs `#9663`, `#9668`, `#9670`, `#9703`
- Community hardware reports (e.g., Apple M2 Pro 32 GB `#879` triage)

> **Policy:** Every kernel/runtime optimization must remain **opt-in via `STRATA_METAL_*` env vars** until verified lossless (parity + `STRATA_METAL_NFCHECK=1` + `bench/repro_metal.py` 3/3 `PASS` / `EXEC_OK`) and measured faster in a same-day A/B run.

---

## P0 — High-Value, Bit-Exact Speedups & Reliability

### 1. Bit-Exact Long-Context Split QSA Top-K & 1-Read `qsa_score_t` — **PORTED & M4-CALIBRATED**
- **Source:** `qoder3/Strata` `metal-v0.2.1` (backported from `Niko1221/Strata` PR `#9670`)
- **M4 Pro 24 GB (20-core) measured findings (`qsa_select_bench` at 523K):**
  - **Prompt split top-k (`qsa_topk_part_p` + `qsa_topk_merge_p`):** `24.36 ms -> 19.62 ms` (**-19.5% faster, 100% bitwise**). Enabled by default (`STRATA_PROMPT_TOPK_SPLIT=0` rollback).
  - **Decode split top-k (`qsa_topk_part` + `qsa_topk_merge`):** `0.151 ms -> 0.087..0.129 ms` (**-16% to -42% faster** for `T = 1..4`, 100% bitwise). Enabled past adaptive thresholds (`384K / 512K / 640K`, override via `STRATA_METAL_TOPK_SPLIT_MIN`).
  - **Decode 1-read `qsa_score_t`:** measured **-22% to -24% faster at `T = 2`** (`0.397 -> 0.306 ms`), but **+5% to +17% slower at `T = 3..8`** on 20-core M4 Pro (both FP16 and FP32 indexer keys) due to reduced threadgroup parallelism vs L2/SLC reuse in 2D `qsa_score`. Auto-gated to `T == 2` by default (`STRATA_METAL_QSA_SCORE_T=0|1|2`).

### 2. Conversation Cache & Metal Prefill Watchdog Reliability Fixes — **PORTED & VERIFIED**
- **Source:** `Niko1221/Strata` PRs `#9668`, `#9703`, `#9663` (ported in `qoder3/Strata` `metal-v0.2.1`)
- **Verified:** `conversation_cache_publication_test` (4,480 cases, 52 injected failures PASS), `conversation_memory_test` (51/51 PASS), `conversation_spill_test` (155/155 PASS), plus `progress_allow(30 + T / 8)` on both `prompt_chain.inc` and `PromptGemm`.

### 3. M2 (`Apple8`) Pre-Check & `NaN (#879)` Compatibility Guard — **DONE (`v0.2.30-metal.1`, Issue #1)**
- Resolved in `v0.2.30-metal.1`: auto-downgrades `HC_MMA=2 -> 1` and `DENSE_MMA=2 -> 1` and disables `SPLIT_MOE` on `!has_family_apple(9)`. Verified by `@leoperleo` on Mac mini M2 Pro 32 GB (`87.8 tok/s` 0K, `3/3 NIAH` at 32K/128K, 0 `#879`).

---

## P1 — Decode & Streaming Speedups (T=1 Balanced, Resident & Looped T=3)

### 4. M4 Pro Calibrated HC & Dense MMA Crossover Tuning — **PORTED & M4-CALIBRATED**
- **Source:** `qoder3/Strata` `metal-v0.2.0` (`gr_down_q8_4_2_r2`, `gr_up_q8_l1`, SROA `gemv16` unroll, `BF16` on `gemv16`)
- **M4 Pro 24 GB (20-core) measured findings:**
  - `gr_down_q8_4_2_r2` + `gr_up_q8_l1` beats `HC_MMA=2` across **`N = 2..5`** (**-31.5% at `N=2`, -21.5% at `N=3`, -13.3% at `N=4`, -2.1% at `N=5`**), while `HC_MMA=2` wins from **`N >= 6`** (**-24.3% at `N=8`**). Crossover calibrated to `ntok >= 6` (`STRATA_METAL_HC_FAST=0` rollback).
  - SROA `gemv16` unroll (`NTOK <= 4 || NR == 1`) + `BF16` on `gemv16` + `Q8_0 shexp_d` on `gemv16` (`10.8 vs 11.4 us`) and `Q6_K 4096x2048` on `mma16` (`78.5 vs 81.4 us`). Kept `IQ4_XS` (`89.6 vs 103.1 us`, `-13.1%`) and `Q4_K` (`84.3 vs 88.5 us`) on `gemv_mma16` for 20-core M4 Pro (`STRATA_METAL_DENSE_MMA_V2=0` rollback).

### 5. Native `BF16` Router Narrowing (`STRATA_METAL_ROUTER_BF16=1`) — **PORTED (OPT-IN)**
- **Source:** `qoder3/Strata` `metal-v0.2.0` (also fixed upstream `init()` bug where `f16_enc_` was false at init time)
- **M4 Pro 24 GB measured verdict:** kept **opt-in (`default OFF`)** because F32 router is slightly faster at `T=8` (`34.71 vs 34.94 ms` GPU, `163.0 vs 162.3 tok/s`), saves `40 MiB` VRAM on 24 GB Macs, and preserves exact F32 routing logits.

### 6. `Cut-2` Zero-Miss Sync Bypass (`STRATA_METAL_CUT_SKIP=1`) — **PORTED & VERIFIED**
- **Source:** `qoder3/Strata` `metal-v0.2.0`
- **M4 Pro 24 GB Balanced (`9.5 GB`) measured verdict:** bypasses `2,223` zero-miss Cut-2 syncs per 100 windows (`8,040 -> 5,817` cuts, `-27.6%`), lifting Balanced `0K` from `130.7 tok/s` baseline -> `137.9 tok/s` (`CUT_SKIP=0`) -> **`139.5 tok/s`** (`CUT_SKIP=1`, **+6.7% total**).

### 7. Fused Shared-Expert `shexp_gu_swiglu_q8_f16` & `MOE_OPT` / `XPREP_MASK` / `FLAT` / `MTLBinaryArchive`
- **Source:** `qoder3/Strata` `metal-v0.2.0` (verify which pieces are already in our tree vs refined there)
- **Check & diff against our branch:**
  - `STRATA_METAL_DENSE_OPT=1` (`shexp_gu_swiglu_q8_f16` — eliminates 80 dispatches & 40 barriers per pass, `rel L2 <= 8.4e-4`).
  - `MOE_OPT` (`MOE_H16_ONLY`, `MOE_NE8`, branchless `half4` XOR `put_signed4h`, exact `2^-6` `h16` prescale).
  - `XPREP_MASK` selective activation planes.
  - `STRATA_METAL_FLAT=1` flat command encoder & `STRATA_METAL_CACHE=1` SHA-256 `MTLBinaryArchive` disk pipeline cache.
  - `STRATA_METAL_REQ_STATS=1` compact per-request Metal delta telemetry.

---

## P2 — Multi-Conversation MFlashKV, Coding Drafter & Looped v4 Turbo

### 8. MFlashKV Zero-Copy Swap Pool & Async Prefill Pipeline
- **Source:** `qoder3/Strata` `metal-v0.2.0`
- **Features:**
  - `STRATA_METAL_KV_SWAP_SLOTS=3` (atomic `fd`-swap + incremental pooled-indexer delta + `>=8K` side-request eviction guard)
  - `STRATA_METAL_KV_PIPE=1` (full-cap async prefill pipeline)
  - `STRATA_METAL_KV_WARM_RESTORE=1` (`MFlashKv::warm_range` + 6-thread parallel snapshot staging)
- **Benefit:** dramatically faster context switching between multiple long conversations (`pi` / agentic sessions).

### 9. Enhanced Coding Suffix Drafter
- **Source:** `qoder3/Strata` `metal-v0.2.0`
- **Features:** `--lookup-chain 7` and `STRATA_SUFFIX_OVERRIDE_CONF` for higher draft acceptance on repetitive code edits.

### 10. Looped v4 Turbo Stack (`--loop-turbo`)
- **Source:** `qoder3/Strata` `metal-v0.2.0`
- **Features:**
  - Cross-Loop QSA Sharing (`18 -> 10` QSA layers) & Cross-Loop GDN Sharing (`54 -> 30` GDN slots)
  - `ACE-LoopPassOnly` (`scripts/build_ace_table.py`) + `!ace_on` guard on Zero-Cut
  - `RLD` cosine-gated damping, oscillation-triggered & mid-`<think>` `T=3 -> T=2` demotion, progressive `LoopCD` ramp
  - Upstream `EMPTY-0229` parser fix

---

## Standard Verification Gate (Before Merging Any Item Above)

1. `./scripts/verify_metal.sh` (all 5 host/preset/hygiene checks `PASS`)
2. GPU kernel parity: `gr_parity`, `mma_parity` (+ `--fast`), `expert_parity` (`EXPERT_F16=1 QUANT_CTAB=1`)
3. Stability: `STRATA_METAL_NFCHECK=1` (`0` non-finite logits)
4. Quality + Speed: same-day greedy (`--temp 0`) before/after on M4 Pro 24 GB with `bench/repro_metal.py` (`3/3 PASS + EXEC_OK`) and `STRATA_METAL_STEPPROF=8`
5. Update `README.md` only with newly measured numbers, then bump and tag next release (`v0.2.28-metal.2`).
