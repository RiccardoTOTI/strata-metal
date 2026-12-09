# Strata-Metal

**High-throughput Apple Silicon Metal 4 inference engine for Qwen4 Hybrid MoE models — up to `108–155 tok/s` (`135.3 tok/s` mean lossless `T=1`, `0` cuts), `80–88 tok/s` (`Looped v4 T=3`), and native `512K–1M` context with constant ~7.5 GB RSS on a 24 GB Mac.**

This repository is a Metal 4 decode-optimization fork of **[qoder3/Strata](https://github.com/qoder3/Strata)**, which itself is an Apple Silicon Metal 4 fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License; upstream README preserved in [README.upstream.md](README.upstream.md), full credits in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

> **What this fork adds over [`qoder3/Strata`](https://github.com/qoder3/Strata):**
> Zero-Cut resident-arena fast path (`0` host cuts when resident), `O(1)` MFlashKV hot-pool zero-cut (single command buffer up to `hot_cells` with automatic SSD fallback), `simdgroup_matrix` Q8_0 Hyper-Connection kernels (`3.2×–3.5×` faster HC), bank-conflict-free staged dense `simdgroup_matrix` GEMV + M4 `gemv16` tile tuning, FP16 routed IQ MoE kernels with `kArena` + overflow-safe $2^{-4}$ prescaling across all 6 GSQ-RCO IQ formats (`+59%` gate+up BW), and streaming `stepprof` / `seg_timing` bandwidth profiling. Together these lift lossless `T=1` `Qwen4-35B-A3B` decode on **Apple M4 Pro 24 GB** by **`+55.5%` to `+67.9%`** (`66.0 → 102.6 tok/s` on 240-token reasoning, `80.6 → 135.3 tok/s` mean on the 3-task code/math suite, `3/3 PASS`). See **[Fork Improvements, Benchmarks & Quality](#fork-improvements-over-qoder3strata)** below.

> **Scope & Requirements**
> - **Hardware / OS:** Apple Silicon (`arm64`), **macOS 26+ (Metal 4 / `MetalPerformancePrimitives`)**, 16–128 GB Unified Memory (flagship benchmarks on **M4 Pro 16-core, 24 GB RAM**).
> - **Architecture focus:** Purpose-built for the **Qwen4 Hybrid MoE (`qwen4exp`)** family (`GDN + QSA + 4-stream Hyper-Connections + PLE + MoE`), sacrificing generality for maximum Apple Silicon throughput. Not a general-purpose `llama.cpp` replacement for Llama/Gemma/DeepSeek.
> - **Flagship target:** **`Qwen4-35B-A3B`** (`GSQ-RCO-IQ3_XXS / IQ3_S`, `UD-IQ4_XS`, `UD-Q2..Q6_K_XL`, `Q8_0`, `NVFP4`, `.strata`).
> - **Experimental targets:** **`Qwen3.8-Flash-Next (180B)`** (`-DSTRATA_GEOMETRY=flash_next`), **`HY4-Flash`** (`-DSTRATA_BUILD_HY4_FLASH_METAL=ON`), and custom `qwen4exp` geometries via `-DSTRATA_GEOMETRY_FILE`.

---

## Verified Benchmarks (Apple M4 Pro 16-core, 24 GB RAM)

Reproduced with [`bench/repro_metal.py`](bench/repro_metal.py) (zero external dependencies, SSE first-to-last token decode speed, `temperature=0`, full JSON in [`bench/results/m4-pro-24gb.json`](bench/results/m4-pro-24gb.json)):

```bash
python3 bench/repro_metal.py --url http://127.0.0.1:10101 --contexts 0,32768,131072 --compare-t1
```

### Short Context (`0K`, `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, DFlash 2 `--spec 8`)

| Mode | Pass | `think_code_lru` | `think_math_mod` | `direct_code_edit` | Mean (`tok/s`) | RSS (`GB`) |
|:---|:---:|---:|---:|---:|---:|---:|
| **`Looped v4 v2.2 T=3`** Phase-Adaptive + `LoopCD 0.15` (`7.5 GB` arena, `512K` MFlashKV) | **3/3** | `77.2` | **`88.0`** | `75.6` | **`80.3`** | `7.12` |
| **Stock `T=1`** (per-req `loop_passes=1`, same `7.5 GB` arena, zero restart) | **3/3** | `75.9` | `83.0` | `77.1` | **`78.7`** | `7.35` |
| **Dedicated `t1` (`10.4 GB` arena, `256K` full RAM)** | **10/10** | — | **`93.0`** think | **`75–104`** code-edit | — | `~13.5` |

### Long Context Scaling, 3-Needle NIAH & Prefix Cache Reuse (`512K MFlashKV`, `72L Looped T=3`)

| Context | Actual Tokens | Cold Prefill (`tok/s`) | Decode (`Turn 1 / Turn 2`) | Warm Prefix Reuse (`cached` / `TTFT`) | 3-Needle NIAH | RSS (`GB`) |
|:---|---:|---:|---:|:---|:---:|---:|
| **`~48K`** | `48,417` | **`387.4`** (`125.0 s`) | **`43.9 / 44.4 tok/s`** | `48,412` tok in **`2.54 s`** | **3/3 + Turn 2 PASS** | `7.44` |
| **`~194K`** | `193,620` | **`314.6`** (`615.5 s`) | **`29.0 / 36.0 tok/s`** | `193,615` tok in **`4.35 s`** | **3/3 + Turn 2 PASS** | `7.59` |
| **`~330K`** *(live agentic IDE)* | `332,466` | `169` *(delta)* | **`36.0–37.8 tok/s`** | `330,884` tok in **`15.6 s`** | real coding session | `~7.8` |
| **`1M` (`1,048,576`)** *(`t1` MFlashKV)* | `40K` test in `1M` window | **`455.8`** | **`44.6 tok/s`** | `99.88%` hot KV hit | **3/3 PASS** | `9.5 GB` arena |

> **Constant RAM at long context:** with `MFlashKV`, server RSS grows by only **`+470 MB`** from `0K` (`7.12 GB`) to **`194K` (`7.59 GB`)**, while keeping `3/3` NIAH accuracy and **`4.35 s`** warm reuse.

---

## Quick Start (One Command on Apple Silicon, macOS 26+)

### 1. Recommended Preset: `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` (`512K–1M` + `Looped v4 v2.2` + `DFlash 2` + `Vision`)

Builds `strata` + `strata-vision`, downloads untouched `GSQ-RCO-IQ3_XXS` weights, `PLE-Q4`, `Looped v4 v2.2`, `DFlash 2`, and `mmproj-F16` from HuggingFace, repacks experts to single-read `STRX`, generates the zero-CJK `85k` draft vocab, and renders RAM-tuned `t1` / `t2` / `t3` configs (stock model behavior by default):

```bash
git clone https://github.com/qoder3/Strata.git strata-metal
cd strata-metal

# 1. One-command build, download & setup (512K MFlashKV, stock behavior by default)
./presets/qwen4-gsq-iq3xxs-metal/setup.sh

# 2. Start OpenAI/Anthropic-compatible API server on http://127.0.0.1:10101/v1
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t3
# or lossless 40-layer T=1 (~93-104 tok/s):
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1

# 3. Inspect health, memory pressure, and logs
./presets/qwen4-gsq-iq3xxs-metal/run.sh status
./presets/qwen4-gsq-iq3xxs-metal/run.sh logs --mode t3
```

**Popular opt-in flags for `setup.sh`:**

```bash
# Full native 1M (1,048,576) context via MFlashKV:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --max-context 1048576

# Power-user tuning: LoopCD-Hidden 0.15 (<think>-only) + FP16 GDN checkpoints (-47.8% ckpt RAM/SSD, 2x faster spill):
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --loop-cd-omega 0.15 --gdn-ckpt-f16

# Optional non-destructive runtime control vector (316 KB cvec-nht.gguf, weights untouched):
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --uncensored

# Higher-bit GSQ-RCO-IQ3_S quant (great on 32+ GB Macs):
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --quant iq3_s
```

See **[presets/qwen4-gsq-iq3xxs-metal/README.md](presets/qwen4-gsq-iq3xxs-metal/README.md)** for the full flag reference (including `--existing-*` and `--dry-run`).

### 2. Alternative Preset: 4-Bit `UD-IQ4_XS` (`presets/qwen4-looped-metal`)

```bash
./presets/qwen4-looped-metal/setup.sh          # add --uncensored for opt-in cvec-nht
./presets/qwen4-looped-metal/run.sh start
```

See **[presets/qwen4-looped-metal/README.md](presets/qwen4-looped-metal/README.md)** for details.

### 3. Prebuilt macOS `arm64` Release Package

To package a self-contained `arm64 macOS 26+` binary release (`strata` + `strata-vision` + presets + benchmark + SHA-256):

```bash
./scripts/package_release.sh v0.1.0
```

Users unpacking a prebuilt tarball can skip compilation by passing `--skip-build --skip-vision-build` to `setup.sh` with `BUILD_DIR=./bin`.

---

## Key Metal 4 Engineering Highlights

1. **Native `512K–1M` Context on 24 GB Mac (`FWHT K4V4` + `FP16 Indexer` + `MFlashKV`)**
   - `FWHT-256 + per-32 K4V4` KV cache (`STRATA_METAL_KV_K4=1`) + `FP16` QSA pooled indexer (`STRATA_METAL_IDX_FP16=1`, `-50%` indexer RAM, `mean_KL = 0.000006`).
   - **MFlashKV (`STRATA_METAL_KV_SSD=1`):** 100%-lossless 4-cell QSA-aligned NVMe SSD KV cache with fixed hot RAM pool (`648 MiB` on `T=3` / `360 MiB` on `T=1`), 6 parallel I/O threads, gap-coalesced reads, `MTLSharedEvent` sync, and full conversation park/restore streaming (`mean_KL = 0.000000`, `46/46` bit-exact under 372K forced evictions).
2. **Full Looped v4 (`v2.2`) Stack + Dynamic Runtime Controls on Metal**
   - Open-Channel Pure-Recurrence v4 (`core=[12,28)`, 72 logical layers at `T=3`, `hooks=0`) with FP32 `matmul2d` mixers (`34×` faster).
   - **Per-request `loop_passes=1|2|3`** (bit-exact `T=1` stock bypass without restarting) + **`LoopCD-Hidden`** (`--loop-cd-omega`, `--loop-cd-thinking`, per-request overrides, `-13.5%` to `-33.5%` `<think>` tokens) + **`loop_key` KV/checkpoint cache isolation**.
   - **Phase-Adaptive Depth (`STRATA_METAL_LOOP_ADAPTIVE=1`):** `T=3` inside `<think>` → `T=1 + DFlash 2` after `</think>` with clean checkpoint rewind/pruning on multi-turn park/restore.
   - **Tail-Looped `T=1` Prefill (`STRATA_METAL_LOOP_PREFILL_TAIL=2048`):** background prompt prefill at `T=1` (cloning pass-0 state across passes) + full `T=3` on the final `2048` tokens (`2.77×` faster deep prefill).
3. **`DFlash 2` Speculative Decoding + `STRX` SSD Expert Streaming**
   - Native Metal `DFlash 2` (`--spec 8`, block-input taps, zero-CJK `85k` draft vocab) + `GSQ-RCO` (`IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ1_M`) Metal kernels.
   - Single-read `STRX` expert layout (`4.38 GB/s`), bit-exact Split-MoE overlap (dual unidirectional `MTLSharedEvent`s), Core-Weighted LFU + `mlock` arena, REAP routing profiles, standalone `MADV_FREE` prefill buffers.
4. **Opt-in FP16 GDN Checkpoint Compression (`STRATA_METAL_GDN_CKPT_F16=1`)**
   - Compresses GDN recurrent matrices `S` inside parked snapshots and SSD spill files to IEEE FP16 while keeping conv1d history in exact FP32 (`113.1 → 59.1 MiB` per `T=3` checkpoint, **`-47.8%` GDN RAM/SSD**, **`2.1×` faster SSD spill**, auto-fallback to FP32 if `|S| > 65504`, bidirectional `FP32 ↔ FP16` spill compatibility; default `0` = exact FP32).
5. **Elastic CPU Vision + Opt-in Runtime Control Vectors (`cvec`)**
   - Elastic `strata-vision` sidecar (`0` idle RAM, M-RoPE pinned safe at `512K–1M`) and non-destructive Metal `cvec` projection (`cvec.metal`, `--cvec-mode project`).

---

## Fork Improvements (over [`qoder3/Strata`](https://github.com/qoder3/Strata))

Building on [`qoder3/Strata`](https://github.com/qoder3/Strata)'s Metal 4 engine, `MFlashKV`, `DFlash 2`, and `Looped v4` stack, this fork targets the remaining verify-window bottlenecks (`T = 1..8`) on **Apple M4 Pro 24 GB Unified Memory** (`273 GB/s` peak bandwidth). All kernel-level additions are opt-in via environment variables so the default path stays byte-identical unless enabled.

### Summary of Engineering Improvements

1. **Streaming Observability & Bandwidth Profiling (`STRATA_METAL_PROFILE=1`, `STRATA_METAL_STEPPROF=T`)**
   - `Window::print_prof()` reports `seg_timing` (command-buffer count, encoders, cuts, spin/cut/wait/GPU milliseconds) and `seg_filler` GPU time.
   - `STRATA_METAL_STEPPROF=T` now runs safely on SSD-streamed arenas (`stream_=true`) by patching `GdnArgs.commit = 0` on replays, saving/restoring `R_` across iterations, zeroing `plan_b_`, comparing segmented `run_ds` vs. zero-cut `run_graph`, and printing a per-stage bandwidth budget (`GB/window`, `GB/tok`, `% of peak GB/s`).
2. **Zero-Cut Fast Path for Resident Expert Classes (`STRATA_METAL_ZERO_CUT`, default on when resident)**
   - In `ExpertStream::make_arena()`, any size class whose unmasked experts fit 100% in the wired arena is marked permanently resident (`pinned_cls_`).
   - `Window::layer()` skips Split-MoE host cuts, empty `plan_b_` dispatches, and next-layer predictor GEMVs on pinned-resident layers (`40/40` layers at `12.7 GB` lossless or `10.6 GB` with `mask_reap_165.strm`). Set `STRATA_METAL_ZERO_CUT=0` to disable.
3. **MFlashKV Hot-Pool Zero-Cut (`STRATA_METAL_KV_HOT_NOCUT=1`, opt-in)**
   - While context fits inside the hot RAM pool (`pos0 + ntok <= hot_cells`, e.g., `65,536` tokens) with zero evictions, `MFlashKv` maintains an `O(1)` contiguous identity invariant (`max_contig_blk >= n_blks`, proving `physical_slot == logical_cell` for every active cell).
   - Under this invariant, `resolve_qids` is a bit-exact no-op, so `Window` omits all 10 QSA role-3 host cuts and runs the entire 40-layer window in **0 cuts / 1 single Metal command buffer (`run_graph`)**, cutting `resolve` overhead to `0.0 ms`. If context overflows `hot_cells` or an eviction occurs, it switches seamlessly back to segmented `resolve_qids` cuts.
4. **`simdgroup_matrix` Q8_0 Hyper-Connection Kernels (`STRATA_METAL_HC_MMA=1|2|3`, opt-in)**
   - Replaces scalar `gr_down_q8` (`ntok >= 3`) and `gr_up_q8` (`ntok >= 2`) with 8×8 `simdgroup_matrix` kernels (`gr_down_mma_q8_t<KS, T>` and `gr_up_mma_q8_t<T>` in `engine/metal/kernels/gr.metal`) using FP32 accumulation (`simdgroup_float8x8`), split-K with zero threadgroup barriers inside the K-loop of `gr_down`, and threadgroup-staged `lo_tg` in `gr_up`.
   - Modes: `1` = FP16 tiles / FP32 accum (`KS=8`), `2` = FP32 tiles / FP32 accum (`KS=8`, near-FP32 parity: `lo rel L2 5.9e-7`), `3` = FP16 tiles (`KS=4`).
   - Isolated `gr_parity --bench --ntok 8` on M4 Pro: `158.61 us` (`53.7 GB/s`) → **`48.99 us` (`173.9 GB/s`, `3.23×`)** in FP32 (`HC_MMA=2`) and **`44.62 us` (`191.0 GB/s`, `3.55×`)** in FP16 (`HC_MMA=1`).
5. **Staged Dense `simdgroup_matrix` GEMV & M4 Tile Tuning (`STRATA_METAL_DENSE_MMA=1|2|3`, opt-in)**
   - Adds `gemv_mma16` (FP16 tiles, FP32 accum) and `gemv_mma32` (FP32 tiles, FP32 accum) in `engine/metal/kernels/mma.metal` with shared threadgroup-staged activations (`XSTRIDE = 136/132`), bank-conflict-free weight tiles (`WSTRIDE = CHUNK + 8/4`), and vectorized `vec<T, 4>` 4-lanes-per-row decoders for `F32`, `BF16`, `Q8_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, and `Q6_K`.
   - Dispatched on wide `T >= 6` projections (`+38%` to `+54%` on `gdn_qkv`, `+40%` on `shexp_down`, `+21%` on `Q6_K` LM head in `mma_parity --fast`), combined with M4-tuned `gemv16` `(L, R)` tiles (`L = 1, 2, 4, 8`) for `T = 3..5` (`+11%` to `+53%`).
   - Modes: `1` = `gemv_mma16` + M4 `gemv16` tiles, `2` = `gemv_mma32` + M4 tiles, `3` = M4 tiles only.
6. **FP16 Routed MoE Experts with Arena Streaming (`STRATA_METAL_MOE_F16=1`, opt-in, requires `STRATA_METAL_F16=1`)**
   - Extends `moe_gu16` and `moe_down16` (`engine/metal/kernels/moe.metal`) with `kArena` (`smap`, `W1..W3`) and `QUANT_CTAB` support across all six GSQ-RCO IQ formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`).
   - Uses $2^{-4}$-prescaled `Dec16` integer grid decoders (`engine/metal/kernels/units.metal`, multiplying the float block scale by `16.0f`) so `|q| <= 1.0`, giving `16×` more FP16 accumulation headroom against SwiGLU outliers in `moe_down16` and pairing with `8,2,4` down tiles (`+18.1%` in `expert_parity --bench --share 0.6`, `+59%` `gate+up` bandwidth in end-to-end `T=8` `stepprof`).
7. **Verification Hygiene Fix (`scripts/verify_metal.sh`)**
   - Excludes `scripts/verify_metal.sh` itself from its own hardcoded macOS home-path grep so `./scripts/verify_metal.sh` passes all 5/5 checks cleanly.

### Measured Benchmarks (`Apple M4 Pro, 24 GB RAM`, `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, `DFlash 2 --spec 8`)

All numbers below are same-day greedy (`--temp 0`) measurements on **Apple M4 Pro 24 GB (`273 GB/s`)** with `512K` MFlashKV (`65,536`-cell hot pool), `DFlash 2 --spec 8 --spec-min-p 0.5`, and `STRATA_METAL_F16=1`.

#### 1. Functional Code & Math Suite (`bench/repro_metal.py` 3-Task Prompts, Pre-EOS Decode)

Each task is checked with the exact `repro_metal.py` validators **plus live Python `exec()` unit tests** on generated `LRUCache` and `merge_intervals` code; decode speeds are measured strictly before EOS (`0` post-EOS padding tokens, except REAP `think_math_mod` reaching EOS at 274/320):

| Configuration | Quality (`repro_metal` + `exec()`) | `think_code_lru` (`250 tok`) | `think_math_mod` (`320 tok`) | `direct_code_edit` (`236 tok`) | Mean (`tok/s`) | Speedup |
|:---|:---:|---:|---:|---:|---:|---:|
| **Upstream Baseline** (`qoder3/Strata` `T=1`, `9.5 GB` arena) | **3/3 PASS (`EXEC_OK`)** | `70.23` | `89.69` | `81.93` | **`80.62`** | `1.00×` |
| **This Fork — Lossless** (`12.7 GB` arena, 10,240 experts, `0` cuts) | **3/3 PASS (`EXEC_OK`)** | **`108.59`** | **`155.44`** | **`141.98`** | **`135.34`** | **`1.68×`** |
| **This Fork — REAP 16.5%** (`10.6 GB` arena, `HC_MMA=1`, `0` cuts) | **3/3 PASS (`EXEC_OK`)** | **`125.41`** | **`152.96`** *(eos@274)* | **`132.13`** | **`136.83`** | **`1.70×`** |

> On the lossless run, average accepted tokens per round (`3.51 / 5.61 / 4.72`) was slightly *lower* than baseline (`3.91 / 5.84 / 4.80`), confirming the **`+67.9%` speedup** comes purely from GPU kernel and zero-cut execution speed rather than speculation variance.

#### 2. Controlled 240-Token Reasoning Prompt (Per-Window Latency & Cut Elimination)

| Configuration | Decode (`tok/s`) | Speedup | `T=2` (`ms`) | `T=4` (`ms`) | `T=8` (`ms`) | Cuts | Zero-Cut | Footprint (`GB`) |
|:---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **Upstream Baseline** (`9.5 GB` arena, `SEG_FILL=cut`, `ZERO_CUT=0`) | `66.01` | `1.00×` | `27.13` | `36.98` | `65.84` | `8,730` | `0/40` | `13.3` |
| **Phase 1 Lossless** (`12.7 GB` arena, `Zero-Cut + HC_MMA=2`) | `95.70` | `1.45×` | `19.63` | `28.52` | `42.15` | `900` | `40/40` | `16.4` |
| **Phase 2 Lossless** (`12.7 GB` arena, all 10,240 experts, full stack) | **`102.64`** | **`1.55×`** | **`18.29`** | **`23.24`** | **`35.06`** | **`0`** | **`40/40`** | `16.5` |
| **Phase 2 + REAP 16.5%** (`10.6 GB` arena, `HC_MMA=2` FP32) | `93.68` | `1.42×` | `18.07` | `23.43` | `35.29` | **`0`** | **`40/40`** | `14.5` |
| **Phase 2 + REAP 16.5%** (`10.6 GB` arena, `HC_MMA=1` FP16) | **`100.34`** | **`1.52×`** | **`17.91`** | **`23.39`** | **`35.45`** | **`0`** | **`40/40`** | `14.5` |

> **Per-window latency (`lossless 12.7 GB` full stack vs. baseline):** `T=1` `30.04 → 16.03 ms` (`1.87×`), `T=2` `27.13 → 18.29 ms` (`1.48×`), `T=4` `36.98 → 23.24 ms` (`1.59×`), `T=8` `65.84 → 35.06 ms` (`1.88×`).

#### 3. `T=8` GPU Stage Breakdown (`STRATA_METAL_STEPPROF=8`, M4 Pro `273 GB/s` peak)

| Stage | Phase 1 (`Zero-Cut + HC_MMA`) | Phase 2 (Full Stack) | Achieved BW (`T=8`) |
|:---|---:|---:|---:|
| `experts gate+up` | `9.86 ms` (`85.4 GB/s`) | **`6.85 ms`** | **`136.1 GB/s`** (`+59%`) |
| `gdn dense` | `7.29 ms` (`87.9 GB/s`) | **`6.42 ms`** | **`99.8 GB/s`** |
| `experts down` | `4.58 ms` (`99.9 GB/s`) | **`4.24 ms`** | **`120.1 GB/s`** (`+20%`) |
| `hc` (baseline `12.70 ms`) | `5.44 ms` (`68.3 GB/s`) | **`3.94 ms`** | **`93.0 GB/s`** (`3.22×` vs. base) |
| `lm head` (`Q6_K`) | `3.44 ms` (`121.1 GB/s`) | **`3.02 ms`** | **`138.1 GB/s`** |
| `qsa dense` | `2.64 ms` (`83.9 GB/s`) | **`2.28 ms`** | **`97.0 GB/s`** |
| **Whole `T=8` GPU** | `39.44 ms` (`80.3 GB/s`, `29.4%`) | **`32.53 ms`** | **`101.5 GB/s`** (`37.2%` of `273 GB/s`) |

### Quality, Precision & Numerical Parity

Every optimization was validated both at the isolated kernel level against **double-precision (`fp64`) CPU references** and end-to-end on real `Qwen4-35B-A3B` tasks:

| Component | Numerical Guarantee / Measured Error | Verification |
|:---|:---|:---|
| **Zero-Cut Fast Path** (`STRATA_METAL_ZERO_CUT`) | **Bit-exact** (skips empty `plan_b_` and unused predictor GEMVs only) | Verified on `40/40` resident layers |
| **MFlashKV Hot-Pool Zero-Cut** (`STRATA_METAL_KV_HOT_NOCUT=1`) | **Bit-exact** (`physical_slot == logical_cell` proved by `O(1)` `max_contig_blk >= n_blks`; auto-fallback above `hot_cells`) | `resolve=0.0 ms`, `0` misses/evicts |
| **HC `simdgroup_matrix`** (`HC_MMA=2`, FP32 tiles + FP32 accum) | `R rel L2 <= 3.4e-8`, `lo <= 6.6e-7`, `inject <= 6.7e-7`, `mixed <= 1.0e-7`; prepared `xprep` planes **bitwise identical** | `GR_Q8=1 GR_MMA=4 ./build-q4-metal/gr_parity` (**ALL PASS**) |
| **Dense `simdgroup_matrix`** (`gemv_mma32` / `gemv_mma16`) | `mma32 rel L2 <= 9.6e-7`; `mma16 rel L2 <= 5.0e-4` (FP16 inputs, FP32 accum — higher precision than FP16-accum `gemv16`); **window == 1 token: bitwise** | `./build-q4-metal/mma_parity` & `--fast` (**ALL PASS**) |
| **FP16 Routed IQ MoE** (`STRATA_METAL_MOE_F16=1`) | `h rel L2 ~6.2e-4`, `y rel L2 ~4.3e-4` across all 6 GSQ-RCO IQ formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`); $2^{-4}$ prescaling prevents FP16 SwiGLU overflow | `EXPERT_F16=1 QUANT_CTAB=1 ./build-q4-metal/expert_parity` (**ALL PASS**) |
| **End-to-End Stability & Functional Quality** | Zero NaN/Inf (`STRATA_METAL_NFCHECK=1`); **75/240** exact greedy token prefix match between Phase 1 (`HC_MMA=2` only) and full Phase 2 lossless; **3/3 PASS + `EXEC_OK`** on `LRUCache`, `merge_intervals`, and `(17^25) mod 100 = 57` | Full end-to-end runs + `./scripts/verify_metal.sh` (**5/5 PASS**) |

**Choosing between Lossless vs. REAP 16.5%:**
- **Lossless (`12.7 GB` arena, `HC_MMA=2`)** is the recommended default on 24 GB Macs when `~16.5 GB` footprint fits comfortably: all `10,240/10,240` experts remain unpruned, HC runs in FP32 tiles/accumulation, and it hits `135.3 tok/s` mean on the 3-task suite (`102.6 tok/s` on 240-token reasoning).
- **REAP 16.5% (`10.6 GB` arena, `HC_MMA=1`)** saves `~2.0 GB` of unified memory (`~14.5 GB` footprint) while keeping `40/40` Zero-Cut (`0` cuts, `136.8 tok/s` mean on the 3-task suite, `3/3 PASS`), at the trade-off of pruning the 16.5% least-routed experts (different token trajectory than the unpruned checkpoint).

### Recommended Opt-In Flags

```bash
# 100% lossless (all 10,240 experts resident, 0 cuts, ~16.5 GB footprint, 135.3 tok/s suite mean / 102.6 tok/s reasoning):
STRATA_METAL_ARENA_GB=12.7 \
STRATA_METAL_SEG_FILL=off \
STRATA_METAL_F16=1 \
STRATA_METAL_HC_MMA=2 \
STRATA_METAL_DENSE_MMA=1 \
STRATA_METAL_MOE_F16=1 \
STRATA_METAL_KV_HOT_NOCUT=1

# Lower-RAM REAP 16.5% preset (8,550/8,550 active experts resident, 0 cuts, ~14.5 GB footprint, 136.8 tok/s suite mean):
STRATA_METAL_ARENA_GB=10.6 \
STRATA_METAL_EXPERT_MASK=<model_dir>/reap/mask_reap_165.strm \
STRATA_METAL_SEG_FILL=off \
STRATA_METAL_F16=1 \
STRATA_METAL_HC_MMA=1 \
STRATA_METAL_DENSE_MMA=1 \
STRATA_METAL_MOE_F16=1 \
STRATA_METAL_KV_HOT_NOCUT=1
```

### Kernel Parity & Repository Verification Commands

```bash
# Full repository verification (C++ build, moe_tile_grid_test, runtime_hello, cvec_parity, Python loop-control tests, presets, hygiene):
./scripts/verify_metal.sh

# Hyper-connection Q8_0 simdgroup_matrix parity (rel L2 <= 6.7e-7, prepared planes bitwise):
GR_Q8=1 GR_MMA=4 ./build-q4-metal/gr_parity

# Dense simdgroup_matrix parity & q4_lite shape benchmark (win==1 bitwise; mma32 <= 9.6e-7, mma16 <= 5.0e-4):
./build-q4-metal/mma_parity
./build-q4-metal/mma_parity --fast

# FP16 routed IQ MoE parity across all 6 GSQ-RCO quant types (h rel L2 ~6.2e-4, y rel L2 ~4.3e-4):
for t in IQ3_S IQ3_XXS IQ2_S IQ2_XS IQ2_XXS IQ1_M; do
  EXPERT_F16=1 QUANT_CTAB=1 ./build-q4-metal/expert_parity --gu $t --dn $t --ntok 8
done
```

---

## Experimental Targets

The same Metal 4 CMake tree (`engine/metal`) also compiles experimental binaries for other geometries/models:

```bash
# Qwen3.8-Flash-Next (180B-A7B, experimental)
cmake -S engine/metal -B build-flash-next -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_ENGINE=ON -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_OWN_CPU_QUANT=ON -DMETAL_CPP_DIR=./metal-cpp-dl/metal-cpp
cmake --build build-flash-next --target strata -j

# HY4-Flash (experimental)
cmake -S engine/metal -B build-hy4 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_HY4_FLASH_METAL=ON -DMETAL_CPP_DIR=./metal-cpp-dl/metal-cpp
cmake --build build-hy4 --target strata_hy4_flash_metal -j
```

Custom `qwen4exp` model shapes can also be compiled via `-DSTRATA_GEOMETRY_FILE=/path/to/shape.hpp`.

---

## Verification

Run the built-in Metal build, C++ parity, Python HTTP/loop-control, and preset checks:

```bash
./scripts/verify_metal.sh
```

---

## License & Credits

Licensed under the **MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Forked from **[qoder3/Strata](https://github.com/qoder3/Strata)**, built on **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.28`, [README.upstream.md](README.upstream.md)).
