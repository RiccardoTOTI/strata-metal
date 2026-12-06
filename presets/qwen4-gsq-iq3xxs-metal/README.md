# Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`) on Strata Metal — 256K `FWHT K4V4` + DFlash 2 + REAP + Looped v4 Phase-Adaptive

Reproducible preset for running **Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS`** on **Apple Silicon (24 GB+ Unified Memory, macOS 26+ Metal 4)** in three modes:

- **`t1` (Lossless 40-layer, default):** `10.4 GB` wired expert arena (`99.0%` hit rate), **`93.0 tok/s`** on `<think>` math+code (`10/10` pass), **`54–104 tok/s`** across prose/code/JSON/edits.
- **`t2` (Looped v4 `T=2` Phase-Adaptive):** `56` logical layers inside `<think>`, switches to `T=1 + DFlash 2` after `</think>` (`9.4 GB` arena).
- **`t3` (Looped v4 `T=3` Phase-Adaptive):** `72` logical layers inside `<think>`, switches to `T=1 + DFlash 2` after `</think>` (`8.6 GB` arena) — **`-43%` wall time** and **`+72%` speed (`48.4 -> 83.4 tok/s`)** with exact accuracy parity (`9/10` vs `9/10`) and multi-turn conversation-cache rewind safety.

All three modes share:
- **Metal `FWHT-256 + per-32 K4V4` KV cache** (`STRATA_METAL_KV_K4=1`, 262,144 max context, `-604 MiB` on `T=1` / `-1.06 GB` on `T=3`, `12.2K 3-Needle NIAH 3/3`, `KL = 0.0001`).
- **DFlash 2 speculative decoding** (`--spec 8`) with a **zero-CJK EN+Code+RU 85k draft vocab** (`build_draft_vocab.py`, `-44 MiB`, `2.97 ms`, 100% lossless).
- **REAP-calibrated lossless routing profile** (`expert-profile-en-code-ru.bin`, calibrated on 25,328 EN/Code/Math/RU tokens) + opt-in CJK-tail router masks (`mask_reap_10.strm`, `mask_reap_165.strm`).
- **Isolated persistent SSD conversation spill cache** (Metal `session_identity` automatically isolates `T=1`, `T=2`, `T=3`, and `K4V4` snapshots).
- **Optional elastic CPU Vision sidecar** (`strata-vision`, 0 idle RAM when unused) and runtime `cvec` steering.

---

## Measured Performance (Apple M4 Pro 24 GB)

| Mode | Quality Gate | `<think>` Bench (`tok/s` / wall) | Code / JSON / Edit (`tok/s`) | Hit Rate / SSD Wait | Arena (`mlock`) |
|:---|:---|:---|:---|:---|---:|
| **`t1` Lossless** | `10/10`, `KL=0.000`, NIAH `3/3` | **`93.0 tok/s` / `5.85 s`** | `74.9 / 86.5 / 104.0` | `99.00%` / `4.50 ms` | `10.4 GB` |
| `t1` + `mask_reap_10` (opt-in) | `9/10`, `top1 4/4`, NIAH `KL 0.015` | `~96 tok/s` | `~80 / 93 / 108` | `99.53%` / `2.37 ms` | `10.4 GB` |
| `t1` + `mask_reap_165` (opt-in) | `9/10` (`7/7` code), NIAH `KL 0.099` | `~100 tok/s` | `86.2 / 100.4 / 112.2` | `99.89%` / `0.67 ms` | `10.4 GB` |
| **`t3` Phase-Adaptive** (`ADAPTIVE=1`) | **`9/10`** (= full `T=3`), multi-turn PASS | **`83.4 tok/s` / `7.00 s`** | `66.5 / 83.6 / 58.0 (think+long)` | `98.8%` w/ `mask_reap_165` | `8.6 GB` |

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
