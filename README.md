<h1 align="center">Strata-Metal</h1>

<p align="center">
  <strong>Optimized Apple Silicon Metal 4 decode engine for <code>Qwen4-35B-A3B</code> on 24 GB Unified Memory</strong>
</p>

<p align="center">
  <a href="https://github.com/RiccardoTOTI/strata-metal/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/RiccardoTOTI/strata-metal?label=release&color=007ec6" /></a>
  <a href="https://github.com/RiccardoTOTI/strata-metal/actions/workflows/metal-ci.yml"><img alt="Metal CI" src="https://img.shields.io/github/actions/workflow/status/RiccardoTOTI/strata-metal/metal-ci.yml?label=CI" /></a>
  <a href="https://github.com/RiccardoTOTI/strata-metal/actions/workflows/metal-release.yml"><img alt="Release Build" src="https://img.shields.io/github/actions/workflow/status/RiccardoTOTI/strata-metal/metal-release.yml?label=release%20build" /></a>
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/github/license/RiccardoTOTI/strata-metal?color=007ec6" /></a>
  <a href="https://github.com/RiccardoTOTI/strata-metal/releases"><img alt="Downloads" src="https://img.shields.io/github/downloads/RiccardoTOTI/strata-metal/total?label=downloads&color=4c1" /></a>
  <img alt="Apple Silicon arm64" src="https://img.shields.io/badge/Apple_Silicon-arm64-111111?logo=apple&logoColor=white" />
  <img alt="macOS 26+ Metal 4" src="https://img.shields.io/badge/macOS-26%2B_%C2%B7_Metal_4-0071E3?logo=apple&logoColor=white" />
  <img alt="C++ / Metal MSL" src="https://img.shields.io/badge/C%2B%2B_%2F_Metal-MSL-00599C?logo=cplusplus&logoColor=white" />
</p>

<p align="center">
  <a href="#benchmarks-apple-m4-pro-24-gb-qwen4-35b-a3b-gsq-rco-iq3_xxs"><img alt="Model Qwen4-35B-A3B GSQ-RCO" src="https://img.shields.io/badge/model-Qwen4--35B--A3B_GSQ--RCO-7C3AED" /></a>
  <a href="#benchmarks-apple-m4-pro-24-gb-qwen4-35b-a3b-gsq-rco-iq3_xxs"><img alt="Decode 135+ tok/s Lossless" src="https://img.shields.io/badge/decode-135%2B_tok%2Fs_%C2%B7_Lossless-10B981" /></a>
  <a href="#what-this-fork-adds-over-qoder3strata"><img alt="Context 512K MFlashKV" src="https://img.shields.io/badge/context-512K_%C2%B7_MFlashKV-0EA5E9" /></a>
  <a href="#what-this-fork-adds-over-qoder3strata"><img alt="Zero-Cut Flat Dispatch" src="https://img.shields.io/badge/cuts-0_%C2%B7_Flat_Dispatch-14B8A6" /></a>
  <img alt="RAM 24 GB Unified" src="https://img.shields.io/badge/RAM-24_GB_Unified-6366F1" />
  <a href="https://github.com/RiccardoTOTI/QwenSpark"><img alt="Companion UI QwenSpark" src="https://img.shields.io/badge/menu_bar_UI-QwenSpark-EC4899" /></a>
</p>

**Optimized Apple Silicon Metal 4 decode engine for `Qwen4-35B-A3B` on 24 GB Unified Memory — `135.3 tok/s` mean (`+67.9%` over upstream, 100% lossless, `0` cuts) on Apple M4 Pro.**

Forked from **[qoder3/Strata](https://github.com/qoder3/Strata)** (itself an Apple Silicon Metal 4 fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)**; MIT License, upstream README preserved in [README.upstream.md](README.upstream.md), full credits in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

> **Requirements:** Apple Silicon (`arm64`), **macOS 26+ (Metal 4)**, 24 GB+ Unified Memory (flagship measurements on **Apple M4 Pro 24 GB**, `273 GB/s` peak bandwidth, `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` + `DFlash 2 --spec 8`).

---

## What This Fork Adds (over [`qoder3/Strata`](https://github.com/qoder3/Strata))

Every kernel-level optimization is **opt-in via environment variables**, keeping the default path byte-identical to upstream unless enabled.

1. **Zero-Cut Fast Path for Resident Expert Classes (`STRATA_METAL_ZERO_CUT`, default on when resident)**
   - Marks any arena size class whose unmasked experts fit 100% in wired RAM as permanently resident (`pinned_cls_` in `ExpertStream::make_arena()`).
   - Skips Split-MoE host synchronization cuts, empty `plan_b_` dispatches, and next-layer predictor GEMVs on pinned layers (`40/40` layers at `12.7 GB` lossless or `10.6 GB` REAP-16.5%). Disable with `STRATA_METAL_ZERO_CUT=0`.
2. **MFlashKV Hot-Pool Zero-Cut (`STRATA_METAL_KV_HOT_NOCUT=1`, opt-in)**
   - Tracks an `O(1)` contiguous identity invariant (`max_contig_blk >= n_blks`) inside `MFlashKv` proving `physical_slot == logical_cell` for every active cell while context stays inside the hot RAM pool (`pos0 + ntok <= hot_cells`, e.g. `65,536` tokens) with zero evictions.
   - Eliminates all 10 QSA role-3 host cuts so the full 40-layer window runs in **0 cuts / 1 single Metal command buffer (`run_graph`)** (`resolve = 0.0 ms`), automatically falling back to segmented `resolve_qids` cuts if context overflows to NVMe SSD.
3. **`simdgroup_matrix` Q8_0 Hyper-Connection Kernels (`STRATA_METAL_HC_MMA=1|2|3`, opt-in)**
   - Replaces scalar `gr_down_q8` (`ntok >= 3`) and `gr_up_q8` (`ntok >= 2`) in `engine/metal/kernels/gr.metal` with split-K 8×8 `simdgroup_matrix` kernels (`simdgroup_float8x8` FP32 accumulation, zero threadgroup barriers inside `gr_down`'s K-loop, threadgroup-staged `lo_tg` in `gr_up`).
   - Modes: `1` = FP16 tiles / FP32 accum (`KS=8`), `2` = FP32 tiles / FP32 accum (`KS=8`, near-FP32 parity), `3` = FP16 tiles (`KS=4`).
   - Isolated `gr_parity --bench --ntok 8` on M4 Pro: `158.61 us` (`53.7 GB/s`) → **`48.99 us` (`173.9 GB/s`, `3.23×`)** in FP32 and **`44.62 us` (`191.0 GB/s`, `3.55×`)** in FP16.
4. **Staged Dense `simdgroup_matrix` GEMV & M4 Tile Tuning (`STRATA_METAL_DENSE_MMA=1|2|3`, opt-in)**
   - Adds bank-conflict-free `gemv_mma16` (FP16 tiles, FP32 accum) and `gemv_mma32` (FP32 tiles, FP32 accum) in `engine/metal/kernels/mma.metal` with threadgroup-staged activations (`XSTRIDE = 136/132`) and vectorized `vec<T, 4>` 4-lanes-per-row decoders for `F32`, `BF16`, `Q8_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K`.
   - Dispatched on wide `T >= 6` projections (`+38%` to `+54%` on `gdn_qkv`, `+40%` on `shexp_down`, `+21%` on `Q6_K` LM head in `mma_parity --fast`), paired with M4-tuned `gemv16` `(L, R)` tiles (`L = 1, 2, 4, 8`) for `T = 3..5` (`+11%` to `+53%`).
   - Modes: `1` = `gemv_mma16` + M4 `gemv16` tiles, `2` = `gemv_mma32` + M4 tiles, `3` = M4 tiles only.
5. **FP16 Routed IQ MoE Experts with Arena Streaming (`STRATA_METAL_MOE_F16=1`, opt-in, requires `STRATA_METAL_F16=1`)**
   - Extends `moe_gu16` and `moe_down16` (`engine/metal/kernels/moe.metal`) with `kArena` (`smap`, `W1..W3`) and `QUANT_CTAB` support across all six GSQ-RCO IQ formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`), using `8,2,4` down tiles.
   - Uses $2^{-4}$-prescaled `Dec16` integer grid decoders (`engine/metal/kernels/units.metal`, multiplying the float block scale by `16.0f`) so `|q| <= 1.0`, adding `16×` FP16 accumulation headroom against SwiGLU outliers in `moe_down16`.
6. **FP16 MoE Fast Path & Branchless Sign Decode (`STRATA_METAL_MOE_OPT`, default ON; `=0` to disable)**
   - Adds `MOE_H16_ONLY` (`fc 27`, skips dead FP32 `h` write in `moe_gu16`) and `MOE_NE8` (`fc 28`, processes `ne = 5..8` in a single weight pass for `NR <= 2` in `moe_gu16`/`moe_down16`), vectorized branchless `put_signed4h` (`half4` IEEE-754 sign-bit XOR), and guards the startup threadgroup barrier on `!ctab`.
7. **Consumer-Driven Activation Plane Masking (`STRATA_METAL_XPREP_OPT`, default ON; `=0` to disable)**
   - Computes an exact per-producer bitmask (`XPREP_MASK`, `fc 29`) across `gr.metal`, `gdn.metal`, `qsa.metal`, `glue.metal`, and `quant.metal` from `plan_gemv` / `gemv_xmask`, eliminating dead prescaled float/half planes and unused `S16` reductions.
8. **2×1 Multi-Tile `Q6_K` LM-Head MMA & Fused Shared-Expert SwiGLU (`STRATA_METAL_DENSE_OPT`, default `1`; `=0` to disable)**
   - Dispatches `gemv_mma16_2r_14_2` (`16 rows/simdgroup`, `SG=2`, `ct` aliased onto `wt` TG memory) for `Q6_K` `lm_head` (**`2.940 → 2.597 ms`**, **`141.9 → 160.7 GB/s`**, **`+13.3%`** on M4 Pro).
   - Fuses `ffn_gate_shexp` + `ffn_up_shexp` + `swiglu_prep` (`Q8_0`) into one barrier-free SIMT kernel (`shexp_gu_swiglu_q8_f16<16, 4>`), eliminating **80 dispatches** (`959 → 879`) and 40 global barriers with **0 B extra RAM**.
9. **Flat Graph Dispatch & Persistent `MTLBinaryArchive` Pipeline Cache (`STRATA_METAL_FLAT` & `STRATA_METAL_CACHE`, default ON; `=0` to disable)**
   - Flattens zero-cut decode graphs into `FlatDispatch` arrays (`val[128]`, `kMaxArgs=24`) with PSO + buffer/offset binding deduplication and `O(1)` QSA `pos0` patching (`run_graph_flat`).
   - Persists compiled Metal pipelines in `~/Library/Caches/strata-metal` keyed by SHA-256 of `(GPU, macOS version, mathMode, full MSL source)` with atomic `.tmp`→`rename` flush and automatic recovery on corrupt/stale archives (`-2s` warm startup).
10. **Streaming Profiling & Bandwidth Budget (`STRATA_METAL_PROFILE=1`, `STRATA_METAL_STEPPROF=T`)**
   - Adds `seg_timing` / `seg_filler` counters to `Window::print_prof()` and unlocks safe streaming `stepprof` (non-mutating `GdnArgs.commit = 0`, `R_` save/restore, `run_ds` vs. `run_graph` cut overhead comparison, and per-stage `GB/s` / `GB/tok` budget).
11. **Verification Hygiene Fix (`scripts/verify_metal.sh`)**
   - Excludes `scripts/verify_metal.sh` itself from its own macOS home-path hygiene grep so `./scripts/verify_metal.sh` passes all 5/5 checks cleanly.
12. **Apple8 / M1–M2 Compatibility Guards & 32 GB+ Zero-Cut Auto-Sizing ([#1](https://github.com/RiccardoTOTI/strata-metal/issues/1))**
   - Automatically downgrades `STRATA_METAL_HC_MMA=2` and `STRATA_METAL_DENSE_MMA=2` (FP32 tiles) to mode `1` (FP16 tiles, FP32 accumulation) and disables `STRATA_METAL_SPLIT_MOE` on Apple8/older GPUs (`!has_family_apple(9)`, M1/M2), preventing `#879` non-finite logits while keeping M3/M4/M5 byte-identical.
   - Sizes the default `T=1` expert arena to `12.8 GB` on 32 GB+ Macs in `presets/qwen4-gsq-iq3xxs-metal/render_config.py` so all `10,240/10,240` experts fit resident (`40/40` Zero-Cut, `0` cuts, `STRATA_METAL_FLAT=1`).
13. **M4-Calibrated Phase 4c/4d Kernels, `Cut-2` Bypass, Bit-Exact Split QSA Top-K & Cache Reliability (`v0.2.31-metal.1`, [#3](https://github.com/RiccardoTOTI/strata-metal/pull/3))**
   - **Small-window Q8 HC (`gr_down_q8_4_2_r2` + `gr_up_q8_l1`, `STRATA_METAL_HC_FAST`):** beats `HC_MMA=2` across `N=2..5` (`-13%..-31.5%`, up to `292 GB/s`), crossing over to `HC_MMA` at `N>=6` (`-24.3%` at `N=8`). Pure FP32 scalar (safe on Apple8).
   - **SROA `gemv16` unroll (`NTOK <= 4 || NR == 1`) + `BF16` on `gemv16` + M4 20-core `plan_gemv` calibration:** keeps `IQ4_XS`/`Q4_K`/`Q5_K` on `mma16`, moves `Q8_0 shexp_d` to `gemv16` and `Q6_K 4096→2048` to `mma16`; opt-in `STRATA_METAL_ROUTER_BF16=1` (default OFF on 24 GB Macs to save `40 MiB` VRAM and keep exact F32 router logits).
   - **`Cut-2` zero-miss sync bypass (`STRATA_METAL_CUT_SKIP`, default ON):** pre-signals `ev_cpu` past Cut 2 on zero-miss Split-MoE layers (`-27.6%` host cuts in Balanced `9.5 GB`).
   - **Bit-exact Split QSA Top-K & auto-gated `qsa_score_t` (`#9670`) + cache/watchdog fixes (`#9668`, `#9703`, `#9663`):** `-19.5%` prompt top-k (`523K`), `-16%..-42%` decode top-k (`T=1..4`), `-23%` decode `qsa_score_t` (`T=2`), transactional `ConversationCache::put()`, spill settle wait in `evict_for_ram()`, and bounded prompt watchdog `progress_allow(30 + T/8)`.

---

## Benchmarks (Apple M4 Pro 24 GB, `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`)

All measurements are same-day greedy (`--temp 0`) runs on **Apple M4 Pro 24 GB (`273 GB/s`)** with `DFlash 2 --spec 8 --spec-min-p 0.5`, `512K` MFlashKV (`65,536`-cell hot pool), and `STRATA_METAL_F16=1`.

### 1. 3-Task Code & Math Suite (`bench/repro_metal.py` Prompts, Pre-EOS Decode)

Each task is verified with `repro_metal.py` checks **plus live Python `exec()` unit tests** on generated `LRUCache` and `merge_intervals` code, with decode throughput measured strictly before EOS (`0` post-EOS padding tokens, except REAP `think_math_mod` reaching EOS at 274/320):

| Configuration | Quality (`repro_metal` + `exec()`) | `think_code_lru` (`250 tok`) | `think_math_mod` (`320 tok`) | `direct_code_edit` (`236 tok`) | Mean (`tok/s`) | Speedup |
|:---|:---:|---:|---:|---:|---:|---:|
| **Upstream Baseline** (`qoder3/Strata` `T=1`, `9.5 GB` arena) | **3/3 PASS (`EXEC_OK`)** | `70.23` | `89.69` | `81.93` | **`80.62`** | `1.00×` |
| **This Fork — Lossless** (`12.7 GB` arena, 10,240 experts, `0` cuts) | **3/3 PASS (`EXEC_OK`)** | **`108.59`** | **`155.44`** | **`141.98`** | **`135.34`** | **`1.68×`** |
| **This Fork — REAP 16.5%** (`10.6 GB` arena, `HC_MMA=1`, `0` cuts) | **3/3 PASS (`EXEC_OK`)** | **`125.41`** | **`152.96`** *(eos@274)* | **`132.13`** | **`136.83`** | **`1.70×`** |

> On the lossless run, average accepted tokens per round (`3.51 / 5.61 / 4.72`) was slightly *lower* than baseline (`3.91 / 5.84 / 4.80`), confirming the **`+67.9%` speedup** comes purely from GPU kernel and zero-cut execution speed.

### 2. Controlled 240-Token Reasoning Prompt (Per-Window Latency & Cut Elimination)

| Configuration | Decode (`tok/s`) | Speedup | `T=2` (`ms`) | `T=4` (`ms`) | `T=8` (`ms`) | Cuts | Zero-Cut | Footprint (`GB`) |
|:---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **Upstream Baseline** (`9.5 GB` arena, `SEG_FILL=cut`, `ZERO_CUT=0`) | `66.01` | `1.00×` | `27.13` | `36.98` | `65.84` | `8,730` | `0/40` | `13.3` |
| **Phase 1 Lossless** (`12.7 GB` arena, `Zero-Cut + HC_MMA=2`) | `95.70` | `1.45×` | `19.63` | `28.52` | `42.15` | `900` | `40/40` | `16.4` |
| **Phase 2 Lossless** (`12.7 GB` arena, all 10,240 experts, full stack) | **`102.64`** | **`1.55×`** | **`18.29`** | **`23.24`** | **`35.06`** | **`0`** | **`40/40`** | `16.5` |
| **Phase 2 + REAP 16.5%** (`10.6 GB` arena, `HC_MMA=2` FP32) | `93.68` | `1.42×` | `18.07` | `23.43` | `35.29` | **`0`** | **`40/40`** | `14.5` |
| **Phase 2 + REAP 16.5%** (`10.6 GB` arena, `HC_MMA=1` FP16) | **`100.34`** | **`1.52×`** | **`17.91`** | **`23.39`** | **`35.45`** | **`0`** | **`40/40`** | `14.5` |

> **Per-window latency (`lossless 12.7 GB` full stack vs. baseline):** `T=1` `30.04 → 16.03 ms` (`1.87×`), `T=2` `27.13 → 18.29 ms` (`1.48×`), `T=4` `36.98 → 23.24 ms` (`1.59×`), `T=8` `65.84 → 35.06 ms` (`1.88×`).

### 3. `T=8` GPU Stage Breakdown (`STRATA_METAL_STEPPROF=8`, M4 Pro `273 GB/s` Peak)

| Stage | Phase 1 (`Zero-Cut + HC_MMA`) | Phase 2 (Full Stack) | Achieved BW (`T=8`) |
|:---|---:|---:|---:|
| `experts gate+up` | `9.86 ms` (`85.4 GB/s`) | **`6.85 ms`** | **`136.1 GB/s`** (`+59%`) |
| `gdn dense` | `7.29 ms` (`87.9 GB/s`) | **`6.42 ms`** | **`99.8 GB/s`** |
| `experts down` | `4.58 ms` (`99.9 GB/s`) | **`4.24 ms`** | **`120.1 GB/s`** (`+20%`) |
| `hc` (baseline `12.70 ms`) | `5.44 ms` (`68.3 GB/s`) | **`3.94 ms`** | **`93.0 GB/s`** (`3.22×` vs. base) |
| `lm head` (`Q6_K`) | `3.44 ms` (`121.1 GB/s`) | **`3.02 ms`** | **`138.1 GB/s`** |
| `qsa dense` | `2.64 ms` (`83.9 GB/s`) | **`2.28 ms`** | **`97.0 GB/s`** |
| **Whole `T=8` GPU** | `39.44 ms` (`80.3 GB/s`, `29.4%`) | **`32.53 ms`** | **`101.5 GB/s`** (`37.2%` of `273 GB/s`) |

### 4. Community Benchmarks — Apple M2 Pro 32 GB (`200 GB/s`)

Measured by **[@leoperleo](https://github.com/leoperleo)** ([#1](https://github.com/RiccardoTOTI/strata-metal/issues/1)) on **Mac mini M2 Pro 32 GB (macOS 27.2)** using `bench/repro_metal.py --contexts 0,32768,131072` with the default `setup.sh` config rendered for M2 (`ARENA_GB=12.8`, Zero-Cut `40/40` with all `10,240/10,240` experts resident, `HC_MMA=1` FP16 tiles, `SPLIT_MOE=0`, `DFlash 2 --spec 8 --draft-conf 0.35`):

| 0K Mode | Pass | Think Decode (`tok/s`) | Direct Decode (`tok/s`) | Mean (`tok/s`) | RSS (`GB`) |
|:---|:---:|---:|---:|---:|---:|
| **Default M2 Pro 32 GB** (`ARENA_GB=12.8`, `HC_MMA=1`, `0` cuts) | **3/3** | **`91.2`** | **`81.2`** | **`87.8`** | `15.07` |

| Context | Actual Tokens | Cold Prefill (`tok/s`) | Decode (`tok/s`) | Warm Reuse (`cached` / `TTFT`) | 3-Needle NIAH | RSS (`GB`) |
|:---|---:|---:|---:|:---|:---:|---:|
| **32K** | `32,682` | `417.7` (`78.2s`) | `50.6 / 42.4` | `32,841 tok` in **`0.65s`** | **3/3 (`OK`)** | `15.38` |
| **128K** | `130,984` | `399.1` (`328.2s`) | `43.8 / 46.3` | `131,143 tok` in **`0.73s`** | **3/3 (`OK`)** | `15.27` |

> Zero `#879` non-finite errors, zero swap growth across `0K → 128K`, flat `~15.1–15.4 GB` RSS, and `GR_Q8=1 GR_MMA=2 ./build-q4-metal/gr_parity` **ALL PASS** on M2 Pro.

### 5. `v0.2.31-metal.1` Interleaved Same-Day A/B — Apple M4 Pro 24 GB (20-Core GPU, macOS 27.2.1)

Measured back-to-back with `bench/repro_metal.py` (`DFlash 2 --spec 8 --draft-conf 0.35`, `STRATA_METAL_PROFILE=1`) and `qsa_select_bench --f16`:

| Workload | `v0.2.30-metal.1` | `v0.2.31-metal.1` ([#3](https://github.com/RiccardoTOTI/strata-metal/pull/3)) | Delta |
|:---|---:|---:|---:|
| **0K Resident (`12.7 GB`, `0` cuts)** | `156.8 tok/s` (`T8 GPU 35.66 ms`) | **`163.0 tok/s`** (`T8 GPU 34.71 ms`) | **`+4.0%`** (`-0.95 ms` GPU) |
| **0K Balanced (`9.5 GB`, Split-MoE)** | `130.7 tok/s` (`8,040 cuts/100w`) | **`139.5 tok/s`** (`5,817 cuts/100w`) | **`+6.7%`** (`-27.6%` cuts) |
| **32K Resident (`12.7 GB`) Decode** | `83.3 / 77.9 tok/s` (`3/3 NIAH`) | **`88.2 / 89.6 tok/s`** (`3/3 NIAH`) | **`+10.3%`** mean decode |
| **523K Prompt QSA Top-K (`--f16`)** | `24.36 ms` | **`19.62 ms`** | **`-19.5%`** (bitwise) |
| **523K Decode QSA Top-K (`T=1..4`)** | `0.151 ms` | **`0.087..0.129 ms`** | **`-16%` .. `-42%`** (bitwise) |
| **523K Decode QSA Score (`T=2`)** | `0.397 ms` | **`0.306 ms`** | **`-23%`** (bitwise) |

---

## Quality & Numerical Parity

All new Metal kernels are verified against **double-precision (`fp64`) CPU references** and end-to-end with `STRATA_METAL_NFCHECK=1`:

| Component | Numerical Guarantee / Measured Error | Verification |
|:---|:---|:---|
| **Zero-Cut Fast Path** (`STRATA_METAL_ZERO_CUT`) | **Bit-exact** (skips empty `plan_b_` and unused predictor GEMVs only) | `40/40` resident layers |
| **MFlashKV Hot-Pool Zero-Cut** (`STRATA_METAL_KV_HOT_NOCUT=1`) | **Bit-exact** (`physical_slot == logical_cell` proved by `O(1)` `max_contig_blk >= n_blks`; auto-fallback above `hot_cells`) | `resolve=0.0 ms`, `0` misses/evicts |
| **HC `simdgroup_matrix`** (`HC_MMA=2` FP32 / `HC_MMA=1` FP16) | FP32 (`M3+`): `R rel L2 <= 3.4e-8`, `lo <= 6.6e-7`, `inject <= 6.7e-7`, `mixed <= 1.0e-7`; FP16 (`M1/M2` default): `lo <= 3.2e-4`, `inject <= 4.4e-4`; prepared `xprep` planes **bitwise identical** | `GR_Q8=1 GR_MMA=4` & `GR_MMA=2 ./build-q4-metal/gr_parity` (**ALL PASS** on M4 Pro & M2 Pro) |
| **Dense `simdgroup_matrix`** (`gemv_mma32` / `gemv_mma16`) | `mma32 rel L2 <= 9.6e-7`; `mma16 rel L2 <= 5.0e-4` (FP16 inputs, FP32 accum — higher precision than FP16-accum `gemv16`); **window == 1 token: bitwise** | `./build-q4-metal/mma_parity` & `--fast` (**ALL PASS**) |
| **FP16 Routed IQ MoE** (`STRATA_METAL_MOE_F16=1`) | `h rel L2 ~6.2e-4`, `y rel L2 ~4.3e-4` across all 6 GSQ-RCO IQ formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`); $2^{-4}$ prescaling prevents FP16 SwiGLU overflow | `EXPERT_F16=1 QUANT_CTAB=1 ./build-q4-metal/expert_parity` (**ALL PASS**) |
| **End-to-End Stability & Functional Quality** | Zero NaN/Inf (`STRATA_METAL_NFCHECK=1`) across all modes (`F16=0`, `DENSE_MMA=0`, `MOE_F16=0`, `HC_MMA=1`, `ARENA_GB=9.5` with cuts, corrupt-cache recovery); **240/240** exact greedy token parity between Phase 2 baseline and Sprint 1+2 default stack (`+4.67%` median A/B decode `128.56 → 134.57 tok/s`, `3/3` pairs won, `16.9 GB` footprint, `0 B` extra RAM); **3/3 PASS + `EXEC_OK`** on `LRUCache`, `merge_intervals`, and `(17^25) mod 100 = 57` (`111.93 → 127.64 tok/s`, `+14.0%` pre-EOS mean) | End-to-end suite + `./scripts/verify_metal.sh` (**5/5 PASS**) |

**Lossless vs. REAP 16.5%:**
- **Lossless (`12.7 GB` arena, `HC_MMA=2`)** keeps all `10,240/10,240` experts unpruned with FP32 HC tiles/accumulation (`~16.5 GB` footprint, `135.3 tok/s` suite mean / `102.6 tok/s` reasoning). Recommended default on 24 GB Macs.
- **REAP 16.5% (`10.6 GB` arena, `HC_MMA=1`)** saves `~2.0 GB` RAM (`~14.5 GB` footprint, `136.8 tok/s` suite mean, `3/3 PASS`) by pruning the 16.5% least-routed experts (different token trajectory than the unpruned checkpoint).

---

## Quick Install & Run (macOS 26+ Apple Silicon)

### Option A — Prebuilt Standalone Release (Zero Build)

Every version tag (`v*`) publishes a standalone `macos-arm64-metal4` archive on [GitHub Releases](https://github.com/RiccardoTOTI/strata-metal/releases) (includes `bin/strata`, relocatable `bin/metal/` MSL kernels & quant header, presets, and SHA-256):

```bash
VERSION=v0.2.31-metal.1
curl -fL "https://github.com/RiccardoTOTI/strata-metal/releases/download/${VERSION}/strata-metal-${VERSION}-macos-arm64-metal4.tar.gz" -o strata-metal.tar.gz
tar -xzf strata-metal.tar.gz
cd "strata-metal-${VERSION}-macos-arm64-metal4"

# Download model weights & render configs using the prebuilt binary (no Xcode/CMake needed)
BUILD_DIR="$PWD/bin" ./presets/qwen4-gsq-iq3xxs-metal/setup.sh --skip-build --skip-vision-build
```

### Option B — Build from Source (One Command)

```bash
git clone https://github.com/RiccardoTOTI/strata-metal.git
cd strata-metal

# Build strata + download Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, PLE-Q4, DFlash 2 & configs
./presets/qwen4-gsq-iq3xxs-metal/setup.sh
```

> Already have the model files locally? Pass `--existing-dir /path/to/qwen4-gsq-iq3xxs` (see `presets/qwen4-gsq-iq3xxs-metal/README.md`).

### Enable the Fork Optimization Stack

Pass the opt-in environment variables when starting the server or running `build-q4-metal/strata` directly:

```bash
# 100% Lossless (recommended on 24 GB Mac: all 10,240 experts, 0 cuts, ~16.5-16.9 GB footprint)
# Note: STRATA_METAL_MOE_OPT, XPREP_OPT, FLAT, DENSE_OPT, and CACHE are ON by default in C++ (set =0 to disable).
export STRATA_METAL_ARENA_GB=12.7
export STRATA_METAL_SEG_FILL=off
export STRATA_METAL_F16=1
export STRATA_METAL_HC_MMA=2
export STRATA_METAL_DENSE_MMA=1
export STRATA_METAL_MOE_F16=1
export STRATA_METAL_KV_HOT_NOCUT=1

./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1
```

For lower memory footprint (**`~14.5 GB`**, REAP 16.5%):

```bash
export STRATA_METAL_ARENA_GB=10.6
export STRATA_METAL_EXPERT_MASK=<model_dir>/reap/mask_reap_165.strm
export STRATA_METAL_SEG_FILL=off
export STRATA_METAL_F16=1
export STRATA_METAL_HC_MMA=1
export STRATA_METAL_DENSE_MMA=1
export STRATA_METAL_MOE_F16=1
export STRATA_METAL_KV_HOT_NOCUT=1
```

### Manual Engine Build & Versioned Releases

```bash
cmake -S engine/metal -B build-q4-metal -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_ENGINE=ON -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_OWN_CPU_QUANT=ON -DMETAL_CPP_DIR=./metal-cpp-dl/metal-cpp
cmake --build build-q4-metal --target strata -j
```

**CI & Automated Releases (GitHub Actions on `macos-26`):**
- [`.github/workflows/metal-ci.yml`](.github/workflows/metal-ci.yml) — path-filtered CI on `main` & PRs with `metal-cpp` + `ccache` caching, compiling `q4_lite` `strata` + parity targets and running host C++/Python/preset/packaging checks.
- [`.github/workflows/metal-release.yml`](.github/workflows/metal-release.yml) — builds and publishes standalone `macos-arm64-metal4` tarballs + SHA-256 automatically when pushing a version tag (`git tag v0.2.28-metal.1 && git push origin v0.2.28-metal.1`) or via manual `workflow_dispatch`.

---

## Verification

```bash
# Full verification suite (build, moe_tile_grid_test, runtime_hello, cvec_parity, Python tests, presets, hygiene):
./scripts/verify_metal.sh

# Kernel parity against double-precision CPU references:
GR_Q8=1 GR_MMA=4 ./build-q4-metal/gr_parity
./build-q4-metal/mma_parity
./build-q4-metal/mma_parity --fast
for t in IQ3_S IQ3_XXS IQ2_S IQ2_XS IQ2_XXS IQ1_M; do
  EXPERT_F16=1 QUANT_CTAB=1 ./build-q4-metal/expert_parity --gu $t --dn $t --ntok 8
done
```

---

## License & Credits

Licensed under the **MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Forked from **[qoder3/Strata](https://github.com/qoder3/Strata)**, built on **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.28`, [README.upstream.md](README.upstream.md)).
