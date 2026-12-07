# Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`) on Strata Metal — 256K–1M `FWHT K4V4` + MFlashKV + DFlash 2 + REAP + Looped v4 Phase-Adaptive

Reproducible preset for running **Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS`** on **Apple Silicon (24 GB+ Unified Memory, macOS 26+ Metal 4)** up to its full **native `1,048,576` (`1M`) context** (zero YaRN needed) in three modes:

- **`t1` (Lossless 40-layer, default):** `10.4 GB` wired expert arena at 256K (`9.5 GB` at **1M**!), `99.0%` hit rate, **`93.0 tok/s`** on `<think>` math+code (`10/10` pass), **`44.6 tok/s`** decode at 40K inside a 1M context window.
- **`t2` (Looped v4 `T=2` Phase-Adaptive):** `56` logical layers inside `<think>`, switches to `T=1 + DFlash 2` after `</think>`.
- **`t3` (Looped v4 `T=3` Phase-Adaptive):** `72` logical layers inside `<think>`, switches to `T=1 + DFlash 2` after `</think>` (`9.5 GB` arena at 256K / `9.0 GB` at **512K** / `8.0 GB` at **1M** with MFlashKV) — **`-43%` wall time** and **`+72%` speed (`48.4 -> 83.4 tok/s`)** with exact accuracy parity (`9/10` vs `9/10`).

All three modes share:
- **Metal `FWHT-256 + per-32 K4V4` KV cache** (`STRATA_METAL_KV_K4=1`) + **FP16 QSA indexer** (`STRATA_METAL_IDX_FP16=1`, halves indexer RAM to `0.67 GB` at 1M `T=1`, `mean_KL = 0.000006`, `100%` top-1, `3/3` NIAH).
- **MFlashKV 100%-lossless tiered NVMe SSD QSA KV cache** (`STRATA_METAL_KV_SSD=1`, `--kv-ssd` or auto-on above `262144`): keeps a fixed `32K`-cell hot RAM pool (`180 MiB` across 10 QSA layers on `T=1`, `324 MiB` across 18 QSA layers on `T=3`) backed by an unlinked, 4 KiB-aligned `F_NOCACHE` sparse NVMe file with 6 parallel I/O threads and contiguous 256 KiB run coalescing (`mean_KL = 0.000000`, `46/46` bit-exact parity under 372K forced evictions, `99.88%` hit rate at 40K, full park/restore SSD spill support).
- **DFlash 2 speculative decoding** (`--spec 8`) with a **zero-CJK EN+Code+RU 85k draft vocab** (`build_draft_vocab.py`, `-44 MiB`, `2.97 ms`, 100% lossless).
- **REAP-calibrated lossless routing profile** (`expert-profile-en-code-ru.bin`, calibrated on 25,328 EN/Code/Math/RU tokens) + opt-in CJK-tail router masks (`mask_reap_10.strm`, `mask_reap_165.strm`).
- **Isolated persistent SSD conversation spill cache** (Metal `session_identity` automatically isolates `T=1`, `T=2`, `T=3`, `K4V4`, and `IDX_FP16` snapshots).
- **Optional elastic CPU Vision sidecar** (`strata-vision`, 0 idle RAM when unused) and runtime `cvec` steering.

---

## Measured Performance (Apple M4 Pro 24 GB)

| Mode & Context | Quality / Parity Gate | Speed (`tok/s`) | Hot KV / `cx_alloc` | Arena (`mlock 100%`) |
|:---|:---|:---|:---|---:|
| **`t1` 256K** (full RAM) | `10/10`, `KL=0.000`, NIAH `3/3` | `93.0` think / `75–104` code-edit | `1.51 GiB` KV | `10.4 GB` |
| **`t1` 1M (`1,048,576`)** + MFlashKV `32K` | **40K 3-Needle NIAH `3/3`**, `99.88%` hit | **`455.8` prefill / `44.6` decode** @ 40K | `180 MiB` hot / `3.90 GiB` | **`9.5 GB`** |
| **`t3` 256K** Phase-Adaptive (`ADAPTIVE=1`) | `9/10` (= full `T=3`), multi-turn PASS | `83.4` think / `66–84` code-json | `2.72 GiB` KV (or `324 MiB` w/ SSD) | `7.5 GB` (`9.5 GB` w/ SSD) |
| **`t3` 512K (`524,288`)** + MFlashKV `64K` + `Tail-2K` | **12.3K NIAH+Math `3/3 + 2/2`, `KL=0.00129`, `97.9%` top-1** | **`464.1` prefill @ 65K (2.77×!) / `48.2` decode** | `648 MiB` hot / `4.3 GiB` | **`7.5 GB` (0 swap)** |
| **`t3` 1M (`1,048,576`)** + MFlashKV `32K` | `planned 14.6 / 18.8 GB` cap | **`61.5` decode** | `324 MiB` hot / `4.64 GiB` | **`8.0 GB`** |

---

## Required Weight Files

Place these in `--data-dir` (or pass `--existing-*` to `setup.sh`):

| File | Approx Size | Required? | Notes |
|:---|---:|:---|:---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | ~14 GB | **Yes** | Shard 1 GGUF (used to build `trunk40.gguf`, `pack/`, `trunk40.gguf.experts`) |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | ~11.5 GB | **Yes** | Auto-downloaded by `setup.sh` if omitted |
| `loop_adapter_mlx.safetensors` | 47 MB | For `t2`/`t3` | Auto-downloaded by `setup.sh` (pinned SHA-256) |
| `dflash2-q4_0-sel4.pack` | 212 MB | Recommended | Enables DFlash 2 (`+50–100%` decode speed) |
| `mmproj-F16.gguf` | 858 MB | Optional | Enables elastic CPU Vision (`--vision`) |
| `qwen4-35b-a3b-cvec-nht.gguf` | 316 KB | Optional | Runtime control vector (`--cvec-mode project`) |

> **Copy tip:** If copying an existing model directory from another Mac, resolve symlinks (e.g. `cp -L` or `rsync -L`) for `Qwen4-35B-A3B-PLE-Q4.gguf`.

---

## Quick Start on a Fresh Apple Silicon Mac

```bash
git clone -b feat/looped-v4-t3-metal https://github.com/qoder3/Strata.git strata-looped
cd strata-looped

# 1. Build strata + strata-vision, repack STRX, build zero-CJK draft vocab, render t1/t2/t3 configs
./presets/qwen4-gsq-iq3xxs-metal/setup.sh \
  --data-dir ./models/qwen4-gsq-iq3xxs \
  --existing-gguf    /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --existing-dflash2 /path/to/dflash2-q4_0-sel4.pack \
  --existing-mmproj  /path/to/mmproj-F16.gguf \
  --existing-cvec    /path/to/qwen4-35b-a3b-cvec-nht.gguf

# 2. Launch T=1 lossless (default) or Looped v4 T=3 Phase-Adaptive
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1 --data-dir ./models/qwen4-gsq-iq3xxs
# or:
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t3 --data-dir ./models/qwen4-gsq-iq3xxs

# 3. Inspect health, swap usage, and logs
./presets/qwen4-gsq-iq3xxs-metal/run.sh status --data-dir ./models/qwen4-gsq-iq3xxs
./presets/qwen4-gsq-iq3xxs-metal/run.sh logs   --mode t3 --data-dir ./models/qwen4-gsq-iq3xxs
```

### Opt-in REAP Router Masks

To enable the calibrated CJK-tail router mask (`mask_reap_10.strm` or `mask_reap_165.strm`), pass `--reap-mask 10` or `--reap-mask 165` to `setup.sh` or `render_config.py`:

```bash
.venv/bin/python presets/qwen4-gsq-iq3xxs-metal/render_config.py \
  --repo-root . --data-dir ./models/qwen4-gsq-iq3xxs \
  --mode t3 --reap-mask 165 \
  --out ./models/qwen4-gsq-iq3xxs/configs/config-t3.json
```

### Bundled Artifacts

| File | Purpose |
|:---|:---|
| `expert-profile-en-code-ru.bin` | 100%-lossless REAP-calibrated expert routing profile (`40 KB`) |
| `mask_reap_10.strm` | Opt-in 10% CJK-tail mask (`0.16%` REAP energy, `10 KB`) |
| `mask_reap_165.strm` | Opt-in 16.5% CJK-tail mask (`0.52%` REAP energy, `10 KB`) |
| `build_draft_vocab.py` | Deterministic zero-CJK EN+Code+RU DFlash 2 draft vocab builder |
| `render_config.py` | Portable RAM-aware config generator (`t1`, `t2`, `t3`) |
| `setup.sh` / `run.sh` | One-command setup and server lifecycle scripts |
