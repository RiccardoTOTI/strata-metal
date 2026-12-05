# Qwen4-35B-A3B (`UD-IQ4_XS` 4-bit) + Looped v4 (`T=3`) on Strata Metal

Run **72-logical-layer Looped v4 (`T=3`) `Qwen4-35B-A3B`** in **4-bit (`UD-IQ4_XS`)** with **native 256K (`262 144`) `K8V4` context**, **single-read `STRX` SSD streaming**, **Split-MoE overlap**, **M4-native ragged prefill**, and **persistent SSD conversation & subagent prefix caching** on a **24 GB Apple Silicon Mac** — achieving **`~21–25 tok/s` decode** and **`~325 tok/s` prefill** (equivalent to `~586 tok/s` on a stock 40-layer Qwen4).

---

## Hardware & OS Requirements

| Component | Minimum (tested) | Recommended |
|---|---|---|
| Chip | Apple Silicon (`arm64`) — tested on **M4 Pro (16 GPU cores)** | M4 Pro / M4 Max / M5+ |
| OS | **macOS 26+** (Metal 4 / `MetalPerformancePrimitives`) | macOS 26+ / 27+ |
| Unified Memory | **24 GB** (`7.2 GB` wired expert arena, `15.6 GB` footprint) | 32–64 GB (auto-scales arena to `11.5–16.5 GB`) |
| Free NVMe SSD | **~68 GB** during one-time install (~48 GB steady-state if shard 1 is removed afterwards) | 80+ GB free |
| Toolchain | Xcode Command Line Tools (`clang++`), Python 3.10+ | Same |

---

## Quick Start (One Command)

From the root of this repository:

```bash
# 1. Build Strata Metal (q4_lite), download weights, build STRX & pack, generate config.json
./presets/qwen4-looped-metal/setup.sh

# 2. Start OpenAI-compatible server on http://127.0.0.1:10101/v1
./presets/qwen4-looped-metal/run.sh start

# 3. Check health & memory pressure
./presets/qwen4-looped-metal/run.sh status
```

Preview every action first without downloading or modifying files:

```bash
./presets/qwen4-looped-metal/setup.sh --dry-run
```

### Reusing Already-Downloaded Weights

If you already have the GGUF, PLE-Q4 table, or Looped v4 adapter on disk, symlink them instead of re-downloading:

```bash
./presets/qwen4-looped-metal/setup.sh \
  --data-dir ./models/qwen4-looped-iq4xs \
  --existing-gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --existing-ple  /path/to/Qwen4-35B-A3B-PLE-Q4.gguf \
  --existing-loop /path/to/loop_adapter_mlx.safetensors
```

### Server Management

```bash
./presets/qwen4-looped-metal/run.sh start   # background daemon (waits until /v1/models is ready)
./presets/qwen4-looped-metal/run.sh fg      # foreground (logs directly to terminal)
./presets/qwen4-looped-metal/run.sh status  # process status, endpoint, memory_pressure
./presets/qwen4-looped-metal/run.sh logs    # tail engine log
./presets/qwen4-looped-metal/run.sh stop    # graceful SIGTERM (flushes SSD conversation cache)
```

---

## Verified Benchmarks (Apple M4 Pro, 16-core GPU, 24 GB RAM)

All runs measured on `Qwen4-35B-A3B UD-IQ4_XS` + `Looped v4 T=3` (**72 logical layers**, `core=[12,28)`), `262 144` `K8V4` context, `--spec 2` suffix drafting:

| Workload | Baseline (`6.5 GB` LRU) | Wave 1 (`STRX` + Core-LFU) | Wave 2 (Split-MoE + F16) | **Wave 3 (Current)** | Gain vs Baseline |
|---|---:|---:|---:|---:|---:|
| **Long Prefill (9 790 tok, 72L)** | 178.9 tok/s (`54.7 s`) | 213.5 tok/s (`45.9 s`) | 254.0 tok/s (`38.5 s`) | **325.3 tok/s (`30.1 s`)** | **+81.8%** (`-24.6 s`) |
| *40-layer equivalent prefill* | *322 tok/s* | *384 tok/s* | *457 tok/s* | ***~586 tok/s*** | **+82%** |
| **Short Prefill (247 tok)** | 68.7 tok/s | 79.6 tok/s | 70.7 tok/s | **90.1 tok/s** | **+31.1%** |
| **Decode: RU Prose** | 19.2 tok/s | 21.0 tok/s | 23.6 tok/s | **23.1 tok/s** | **+20.3%** |
| **Decode: Python Code** | 15.9 tok/s | 18.3 tok/s | 21.0 tok/s | **20.8 tok/s** | **+30.8%** |
| **Decode: Math (CoT)** | 17.6 tok/s | 19.8 tok/s | 22.2 tok/s | **22.4 tok/s** | **+27.3%** |
| **Decode: Logic / Rust** | 19.2 tok/s | 21.8 tok/s | 24.6 tok/s | **24.7 tok/s** | **+28.6%** |
| **Decode @ 10K ctx (cold)** | 17.7 tok/s | 20.3 tok/s | 22.8 tok/s | **22.8 tok/s** | **+28.8%** |
| **Decode @ 10K ctx (cached turn)** | 18.7 tok/s (`1.70 s` TTFT) | 20.8 tok/s (`1.69 s`) | 21.8 tok/s (`1.50 s`) | **22.7 tok/s (`1.59 s`)** | **+21.4%** |
| **Subagent Prefix Reuse (9.8K sys)** | `44.5 s` TTFT | `1.18 s` RAM / `1.40 s` SSD | `1.18 s` / `1.40 s` | **`1.18 s` RAM / `1.40 s` SSD** | **31–37× faster** |
| **Total SSD Traffic (7-prompt suite)** | — | `328.5 GB` | `191.8 GB` | **`149.9 GB`** | **-54.4% vs W1** |

---

## What Changed in This Fork (`feat/looped-v4-t3-metal`)

1. **Open-Channel Looped v4 (`T=3`) on Metal + Streaming Prefill:**
   - Full `v4` open-channel recurrence (`core=[12,28)`, 3 passes = 72 logical layers) in both decode and streaming `prompt_chunk`, `K8V4` 256K KV cache, `T=3` conversation cache, and early host-side device allocation purge so 256K fits comfortably on 24 GB Macs.
2. **Direct-to-SSD Persistent Conversation & Subagent Prefix Cache:**
   - `ConversationSpill::put_streamed` + `spill_direct()` streams large conversation checkpoints straight to SSD across restarts; fixed Qwen4 `root_at` detection past the leading reasoning-effort header so subagents borrow the cached system prompt in `~1.2–1.4 s`.
3. **`STRX` Auto-Shape + Core-Weighted LFU + `STRP` Profiler:**
   - `stream_experts.py` auto-detects `40×256` shapes and packs each expert's `(gate, up, down)` into a single contiguous `F_NOCACHE` read; Core-Weighted LFU prioritizes `[12,28)` experts run 3× per token; `STRATA_METAL_PREFETCH=0` halves decode SSD traffic (`114.8 → 48.7 MB/window`).
4. **Bit-Exact Split-MoE Overlap + Dual `MTLSharedEvent` Fix + F16 Streaming Decode:**
   - Overlaps shared expert across `[Cut 1, Wait 1)` and resident routed experts across `[Wait 1, Wait 2)` while SSD misses complete; splits `run_graph_seg` onto dual unidirectional `MTLSharedEvent`s + multi-CB chunking (`kMaxCutsPerCb = 48`) to eliminate Apple Silicon Metal 4 event races; enables `STRATA_METAL_F16=1` dense GEMV/LM head and `STRATA_METAL_SEG_FILL=cut`.
5. **M4 Pro Prefill Turbo:**
   - **FP32 `matmul2d` Looped v4 mixers** (`gemm_f32_64_64_4`, `gemm_f32_ws_64_64_4`): cuts mixer prefill time from `616 ms → 18 ms` (**34× faster**, lossless FP32).
   - **M4-native ragged MoE GEMMs (`v2-r4`)**: `mm_gu2_r` (`IQ4_XS` `64×32×4`, parallel 64+64 gate/up decode) + `mm_down2_r` (`Q4_K` `64×64×2`, fused `64×64` fast path when `nsub == 4`) — cuts `down` GEMM `1 028 ms → 525 ms` (**1.96× faster**).
   - **Vectorized TG-staged `qsa_flash` + 32-lane SIMD parallel softmax** across all 4 simdgroups (`-1.0 s/chunk` at full QSA budget, `-140 MB` scratch RAM).
   - **`gdn_scanf_8`** fused scan+post, prompt `at_cut()` overlap with shared expert, full-chunk wrap `layer 0` prefetch, **core-pinned prompt eviction** (`64.6%` prompt arena hit rate), resilient 64 MiB stripe `mlock` retry, and Darwin `MADV_FREE_REUSABLE` / `MADV_FREE_REUSE` instant footprint reclaim.

---

## Tuning & Optional Custom Routing Profile

### Key Environment Knobs (configured in `config.json`)

| Variable | Default (24 GB) | Purpose |
|---|---|---|
| `STRATA_METAL_ARENA_GB` | `7.2` | Wired (`mlock`) expert arena size (`4 225` slots holds all `4 096` core experts). Auto-scaled by `render_config.py` for 16–64+ GB Macs. |
| `STRATA_METAL_PROMPT_CHUNK` | `2048` | Prefill chunk size (`2.12 GB` standalone `MADV_FREE_REUSABLE` scratch). `4096` recommended on 48+ GB Macs. |
| `STRATA_METAL_SPLIT_MOE` | `1` | Bit-exact Split-MoE overlap (shared + resident routed experts overlap SSD I/O). |
| `STRATA_METAL_F16` | `1` | FP16 dense GEMV & `Q6_K` LM head acceleration on streaming decode. |
| `STRATA_METAL_PREFETCH` | `0` | Disables speculative next-layer decode prefetch (halves SSD traffic on 4-bit streaming). |
| `STRATA_METAL_GDN_SCANF` | `1` | Fused GDN scan + post kernel (`gdn_scanf_8`) on Apple M4. |
| `STRATA_METAL_PROMPT_QSA` | `flash` | TG-staged SIMD-softmax `qsa_flash` (set `v1` to fall back to split-K). |
| `STRATA_METAL_PROMPT_RAGGED` | `4` | M4-native ragged MoE group size (`4`, `2`, or `0` to disable). |
| `STRATA_METAL_PROMPT_KPROF` | unset | Set `1` to dump exact per-kernel GPU timings for the first `>= 1024`-token chunk. |

### Recording a Custom `STRP` Routing Profile

A general coding + multilingual profile is bundled at `presets/qwen4-looped-metal/default-profile.bin` (`40 KB`). To build one tailored to your own workload:

1. Add `"STRATA_METAL_DUMP_PROFILE": "/path/to/my-profile.bin"` to `env` in `config.json`.
2. Run a representative session (~1 500–3 000 generated tokens across your target languages/codebases).
3. Stop the server gracefully (`run.sh stop`) — Strata atomically writes the ranked `STRP` profile on exit.
4. Point `--expert-profile` and `STRATA_METAL_EXPERT_PROFILE` at `/path/to/my-profile.bin` and remove `STRATA_METAL_DUMP_PROFILE`.

---

## Connecting Clients (Z-Code, OpenCode, Cline, curl)

Point any OpenAI-compatible client at:

- **Base URL:** `http://127.0.0.1:10101/v1`
- **API Key:** any non-empty placeholder (e.g. `local`)
- **Model ID:** `Qwen4-35B-A3B-UD-IQ4_XS`
- **Context Length:** `262144`

Quick smoke test:

```bash
curl -s http://127.0.0.1:10101/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-UD-IQ4_XS",
    "messages": [{"role": "user", "content": "Say hello in 5 words."}],
    "max_tokens": 32,
    "temperature": 0
  }'
```
