# Strata — Apple Silicon Metal 4 Fork (`Qwen4-35B-A3B` 512K–1M + Looped v4 `T=3` + DFlash 2 + Uncensored `cvec`)

**Run `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS` / `IQ3_S` or `UD-IQ4_XS`) with Open-Channel Looped v4 (`T=3`, 72 logical layers), native `512K–1M` (`1,048,576`) context via lossless MFlashKV NVMe tiering, DFlash 2 speculative decoding, elastic CPU Vision, and runtime uncensoring (`cvec-nht`, weights untouched) — comfortably on a 24 GB Apple Silicon Mac.**

This is a performance-focused Metal 4 fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.28`, original README preserved in [README.upstream.md](README.upstream.md)), developed and verified on **MacBook Pro Apple M4 Pro (16-core GPU, 24 GB Unified Memory, macOS 26+/27)**.

---

## Quick Start (One Command on Apple Silicon, macOS 26+)

### Recommended: `GSQ-RCO-IQ3_XXS` + Uncensored `cvec` + DFlash 2 + `512K–1M` MFlashKV + Looped v4 `T=3`

One command builds `strata` + `strata-vision`, downloads the turnkey bundle from HuggingFace (untouched `GSQ-RCO-IQ3_XXS` weights + 316 KB runtime uncensoring `qwen4-35b-a3b-cvec-nht.gguf` + `DFlash 2` + `mmproj-F16` + `PLE-Q4` + `Looped v4` adapter), repacks experts into single-read `STRX`, builds the zero-CJK EN+Code+RU draft vocab, and generates RAM-tuned `t1` / `t2` / `t3` configs:

```bash
git clone -b feat/looped-v4-t3-metal https://github.com/qoder3/Strata.git strata-looped
cd strata-looped

# 1. Full one-command setup (512K MFlashKV + Uncensored cvec ON; add --no-cvec for stock, --max-context 1048576 for 1M)
./presets/qwen4-gsq-iq3xxs-metal/setup.sh

# 2. Start OpenAI-compatible server on http://127.0.0.1:10101/v1 (Looped T=3 Phase-Adaptive or lossless T=1)
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t3
# or:
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1

# 3. Check status, memory pressure, and logs
./presets/qwen4-gsq-iq3xxs-metal/run.sh status
./presets/qwen4-gsq-iq3xxs-metal/run.sh logs --mode t3
```

Full preset options (`--quant iq3_s`, `--max-context 1048576`, `--no-cvec`, `--existing-*`, `--reap-mask`, `--dry-run`) are documented in **[presets/qwen4-gsq-iq3xxs-metal/README.md](presets/qwen4-gsq-iq3xxs-metal/README.md)**.

### Alternative: `UD-IQ4_XS` 4-Bit (`presets/qwen4-looped-metal`)

Prefer Unsloth's 4-bit `UD-IQ4_XS` (`256K K8V4` + Looped v4 `T=3`)? Add `--uncensored` to attach the same 316 KB runtime `cvec-nht.gguf`:

```bash
./presets/qwen4-looped-metal/setup.sh --uncensored   # omit --uncensored for stock
./presets/qwen4-looped-metal/run.sh start
```

See **[presets/qwen4-looped-metal/README.md](presets/qwen4-looped-metal/README.md)** for details.

---

## Measured Performance (Apple M4 Pro 16-core, 24 GB Unified Memory)

### Flagship Stack: `GSQ-RCO-IQ3_XXS` + `FWHT K4V4` + `MFlashKV` + `DFlash 2` + `Looped v4`

| Mode & Context | Quality / Parity Gate | Speed (`tok/s`) | Hot KV / `cx_alloc` | Wired Arena (`mlock`) |
|:---|:---|:---|:---|---:|
| **`t1` 256K** (full RAM, 40L) | `10/10`, `KL=0.000`, NIAH `3/3` | **`93.0`** think / **`75–104`** code-edit | `1.51 GiB` KV | `10.4 GB` |
| **`t1` 1M (`1,048,576`)** + MFlashKV `32K` | **40K 3-Needle NIAH `3/3`**, `99.88%` hit | **`455.8`** prefill / **`44.6`** decode @ 40K | `180 MiB` hot / `3.90 GiB` | **`9.5 GB`** |
| **`t3` 256K** Phase-Adaptive (72L `<think>` → 40L) | `9/10` (= full `T=3`), multi-turn PASS | **`83.4`** think / **`66–84`** code-json | `2.72 GiB` (or `324 MiB` SSD) | `7.5 GB` (`9.5 GB` SSD) |
| **`t3` 512K (`524,288`)** + MFlashKV `64K` + `Tail-2K` | **12.3K NIAH+Math `3/3 + 2/2`, `KL=0.00129`, `97.9%` top-1** | **`464.1`** prefill @ 65K (**2.77×**) / **`48.2–64.5`** decode | `648 MiB` hot / `4.3 GiB` | **`7.5 GB`** (`0` swap) |
| **`t3` 1M (`1,048,576`)** + MFlashKV `32K` | `planned 14.6 / 18.8 GB` cap | **`61.5`** decode | `324 MiB` hot / `4.64 GiB` | **`8.0 GB`** |

### Classic 4-Bit Stack (`UD-IQ4_XS` + Looped v4 `T=3`, 256K `K8V4`, `--spec 2`)

| Metric | Baseline (`6.5 GB` LRU) | Wave 1 (`STRX` + Core-LFU) | Wave 2 (Split-MoE + F16) | **Wave 3** | Total Gain |
|---|---:|---:|---:|---:|---:|
| **Long Prefill (9 790 tok, 72L)** | 178.9 tok/s (`54.7 s`) | 213.5 tok/s (`45.9 s`) | 254.0 tok/s (`38.5 s`) | **325.3 tok/s (`30.1 s`)** | **+81.8%** (`-24.6 s`) |
| **Mean Decode (6 benchmarks, 72L)** | 18.05 tok/s | 20.33 tok/s | 22.67 tok/s | **22.75 tok/s** | **+26.0%** |
| **Subagent Prefix Reuse (9.8K sys)** | `44.5 s` TTFT | `1.18 s` RAM / `1.40 s` SSD | `1.18 s` / `1.40 s` | **`1.18 s` RAM / `1.40 s` SSD** | **31–37× faster** |
| **Decode SSD Traffic / Step** | ~114.8 MB/win | 57.0 MB/win | 48.3 MB/win | **48.7 MB/win (`95.5%` hit)** | **-58% SSD I/O** |

---

## What Was Built in This Fork (Diff vs. Upstream `Strata v0.2.28`)

### 1. Native `512K–1M` Context on 24 GB Mac (`FWHT K4V4` + `FP16 Indexer` + `MFlashKV`)
- **Files:** `engine/metal/src/engine/mflash_kv.h`, `engine/metal/src/engine/window.cpp`, `engine/metal/src/engine/msl/qsa_prompt.metal`, `engine/metal/src/engine/msl/qsa_decode.metal`, `engine/src/core/layer.cpp`, `engine/src/program/generate.cpp`
- **FWHT-256 + per-32 `K4V4` (`STRATA_METAL_KV_K4=1`)** and **FP16 QSA pooled indexer (`STRATA_METAL_IDX_FP16=1`, `-50%` indexer RAM, `mean_KL = 0.000006`)**.
- **MFlashKV (`STRATA_METAL_KV_SSD=1`, `STRATA_METAL_KV_HOT_K=64`, `STRATA_METAL_KV_SSD_CACHE=1`):** 100%-lossless 4-cell QSA-aligned NVMe SSD KV tiering with fixed hot RAM pool, 6 parallel I/O threads, gap-coalesced reads, `MTLSharedEvent` synchronization, and full conversation park/restore streaming (`mean_KL = 0.000000`, `46/46` bit-exact under 372K forced evictions).
- **1M Metal fixes:** eliminated unused CUDA-side FP16 `QsaState` allocations (`6–44 GiB` saved), fixed native `1,048,576` RoPE fallback (zero YaRN needed), and pinned the `--vision` M-RoPE device table against `purge_device_allocations()` at `>= 512K`.

### 2. Open-Channel Looped v4 (`T=2`/`T=3`), Phase-Adaptive Depth & Tail-Looped `T=1` Prefill
- **Files:** `engine/metal/src/engine/loop.inc`, `engine/metal/src/engine/window.cpp`, `engine/src/program/generate.cpp`
- Full Open-Channel Looped v4 (`core=[12,28)`, 72 logical layers at `T=3`) in both decode windows and streaming prefill, with FP32 `matmul2d` mixers (`34×` faster).
- **Phase-Adaptive Depth (`STRATA_METAL_LOOP_ADAPTIVE=1`):** runs full `T=3` (72L) inside `<think>` and automatically shifts to `T=1 + DFlash 2` after `</think>`, rewinding `live` and pruning stale checkpoints cleanly so multi-turn conversation parking & SSD spill always succeed (`park` in `~50–70 ms`, `restore` in `~22 ms`).
- **Tail-Looped `T=1` Prefill (`STRATA_METAL_LOOP_PREFILL_TAIL=2048`):** runs background prompt prefill at `T=1` (cloning pass-0 KV/GDN/QSA state across passes) while keeping the final `2048` prompt tokens + all `<think>` decode at full `T=3` — **`2.77×` faster deep prefill (`167.5 → 464.1 tok/s` at 65K)** with `mean_KL = 0.00129` and `3/3` NIAH.

### 3. `GSQ-RCO` (`IQ2`/`IQ3`/`IQ1_M`) Kernels, Runtime Control Vectors (`cvec`) & `DFlash 2` on Metal
- **Files:** `engine/metal/src/engine/msl/cvec.metal`, `engine/metal/src/engine/dflash2.cpp`, `engine/metal/src/engine/window.cpp`, `engine/metal/tools/metal_repack.py`
- Native Metal `GSQ-RCO` quantized MoE/dense kernels (`IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ1_M`), `DFlash 2` speculative decoding (`--spec 8`, block-input taps, zero-CJK 85k draft vocab), REAP saliency telemetry & calibrated lossless routing profiles, and runtime `cvec` steering (`--control-vector-scaled ... --cvec-mode project`) enabling non-destructive uncensoring on Apple Silicon.

### 4. Bit-Exact Split-MoE SSD Overlap, `STRX` Streaming, M4 Pro Prefill Turbo & Persistent Prefix Cache
- **Files:** `engine/metal/src/engine/stream.cpp`, `engine/metal/src/engine/window.cpp`, `engine/metal/src/mtl_rt.mm`, `engine/src/program/conversation_spill.cpp`
- Single-read `STRX` NVMe expert layout (`4.38 GB/s`), bit-exact Split-MoE overlap with dual unidirectional `MTLSharedEvent`s, Core-Weighted LFU + `mlock` arena, M4-native `v2-r4` MoE GEMMs + TG-staged `qsa_flash` + fused `gdn_scanf_8`, standalone prefill scratch with `MADV_FREE_REUSABLE`, and direct-to-SSD persistent conversation & subagent prefix caching.

---

## Upstream Credits & License

Built on top of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License — see [LICENSE](LICENSE) and [README.upstream.md](README.upstream.md)). Model weights, quantizations, adapters, drafters, and control vectors by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [alesha-pro](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF), [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [Strata Engine](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata), and [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B).
