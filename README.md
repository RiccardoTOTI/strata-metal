<p align="center">
  <img src="ui/static/favicon.svg" alt="Strata-Metal logo" width="64" height="64" />
</p>

<h1 align="center">Strata-Metal</h1>

<p align="center">
  <strong>Apple Silicon Metal 4 inference engines for <code>Qwen4-35B-A3B</code>, <code>NemoChonk-Nano-95B-A7B</code>, and <code>Muse-Glimmer-1.5-30B</code> on 24 GB Unified Memory</strong>
</p>

<p align="center">
  <a href="https://github.com/RiccardoTOTI/strata-metal/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/RiccardoTOTI/strata-metal?label=release&color=007ec6" /></a>
  <a href="https://github.com/RiccardoTOTI/strata-metal/actions/workflows/metal-ci.yml"><img alt="Metal CI" src="https://img.shields.io/github/actions/workflow/status/RiccardoTOTI/strata-metal/metal-ci.yml?label=CI" /></a>
  <a href="https://github.com/RiccardoTOTI/strata-metal/actions/workflows/metal-release.yml"><img alt="Release Build" src="https://img.shields.io/github/actions/workflow/status/RiccardoTOTI/strata-metal/metal-release.yml?label=release%20build" /></a>
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/github/license/RiccardoTOTI/strata-metal?color=007ec6" /></a>
  <a href="https://github.com/RiccardoTOTI/strata-metal/releases"><img alt="Downloads" src="https://img.shields.io/github/downloads/RiccardoTOTI/strata-metal/total?label=downloads&color=4c1" /></a>
  <img alt="Apple Silicon arm64" src="https://img.shields.io/badge/Apple_Silicon-arm64-111111?logo=apple&logoColor=white" />
  <img alt="macOS 26+ Metal 4" src="https://img.shields.io/badge/macOS-26%2B_%C2%B7_Metal_4-0071E3?logo=apple&logoColor=white" />
  <a href="#desktop-app-dmg--built-in-web-ui"><img alt="Built-in Web UI" src="https://img.shields.io/badge/macOS_DMG_%26_Web_UI-strata--ui-38BDF8" /></a>
  <a href="#terminal-coding-agent-strata-agent"><img alt="Terminal Agent" src="https://img.shields.io/badge/Terminal_Agent-strata--agent-22D3EE" /></a>
</p>

<p align="center">
  <a href="#at-a-glance"><img alt="Qwen4 135-163 tok/s" src="https://img.shields.io/badge/Qwen4_35B-135--163_tok%2Fs-0EA5E9" /></a>
  <a href="#at-a-glance"><img alt="NemoChonk 95B 281-315 prefill 24-29 decode" src="https://img.shields.io/badge/NemoChonk_95B_128K-281--315_prefill_%C2%B7_24--29_decode-9333EA" /></a>
  <a href="#at-a-glance"><img alt="Muse-Glimmer 30B 43.1 tok/s" src="https://img.shields.io/badge/Muse--Glimmer_30B_128K-43.1_tok%2Fs_%C2%B7_DFlash--2-F97316" /></a>
  <a href="#technical-details--benchmarks"><img alt="Context 512K MFlashKV" src="https://img.shields.io/badge/context-512K_%2F_128K-14B8A6" /></a>
  <a href="#technical-details--benchmarks"><img alt="Zero-Cut Flat Dispatch" src="https://img.shields.io/badge/M4_Pro_24GB_%26_M2_Pro_32GB-verified-10B981?logo=apple&logoColor=white" /></a>
</p>

---

## At a Glance

Three standalone Metal 4 binaries inside one release, optimized to run large MoE and hybrid models locally on **Apple Silicon (`arm64`)**, **macOS 26+ (Metal 4)**, and **24 GB+ Unified Memory**. Pick whichever workflow fits you:

- **[Desktop App (`.dmg`) & Web UI](#desktop-app-dmg--built-in-web-ui)** for one-click engine switching, downloads, chat, and live Metal telemetry (`./scripts/strata-ui`).
- **[Terminal Coding Agent (`strata-agent`)](#terminal-coding-agent-strata-agent)** for local repo editing, shell commands, MCP, and `SKILL.md` skills straight from your terminal.
- **[OpenAI-Compatible Server](#quick-start)** to plug `bin/strata`, `bin/strata-nemochonk`, or `bin/strata-muse` into any existing client.

| Model | Binary | Max Context | Decode (M4 Pro 24 GB) | Prefill | RAM Footprint |
|:---|:---|:---:|:---|:---|:---:|
| **`Qwen4-35B-A3B`** (`GSQ-RCO-IQ3_XXS`) | `bin/strata` | `512K` | **`135–163 tok/s`** *(lossless, `0` cuts)* | `~400 tok/s` *(M2 Pro 32 GB)* | `14.5–16.5 GB` |
| **`NemoChonk-Nano-95B-A7B`** (`GSQ-RCO-IQ2_XXS`) | `bin/strata-nemochonk` | `128K` | **`28.1 tok/s`** *(0K, `29.1` math)* · **`23.5–25.3 tok/s`** *(32K)* | **`281–315 tok/s`** *(4K–128K)* | `~10.1–12.3 GB` *(RSS)* / `15.9–16.1 GB` *(fp)* |
| **`Muse-Glimmer-1.5-30B`** (`GSQ-RCO-IQ3_S + DFlash-2`) | `bin/strata-muse` | `128K` | **`43.1 tok/s`** *(0K, `--spec 7`)* · **`26.0 tok/s`** *(4K)* · **`20.2 tok/s`** *(32K)* | **`119.1 tok/s`** *(4K)* · **`111.0 tok/s`** *(32K)* | `~1.7 GB` dirty + `~14.3 GB` mmap |
| **`Dory2.0-4B`** (`Q8_0`, looped `k=1..4`) | `bin/strata-dory` | `256K` *(tested `32K`)* | **`55.9–56.0 tok/s`** *(`k=1`)* · **`38.9–39.3 tok/s`** *(`k=2`)* · **`23.8–24.3 tok/s`** *(`k=4`)* | **`414.5 tok/s`** *(`k=2`, 32K)* · **`568.5 tok/s`** *(1K)* | `~0.54 GB` *(RSS)* / `~2.0 GB` *(fp)* |

> Standalone `strata-dory` architecture notes, benchmarks, observed model failure modes, anti-overthinking roadmap, and free fine-tuning guide: **[`engine/metal/src/dory/README.md`](engine/metal/src/dory/README.md)**.

> Verified on **Apple M4 Pro 24 GB (`273 GB/s`)** and **Apple M2 Pro 32 GB (`200 GB/s`)**.

---

## Desktop App (`.dmg`) & Built-in Web UI

<p align="center">
  <img src="docs/images/strata-metal-ui.png" alt="Strata-Metal Web UI showing live Muse-Glimmer 30B telemetry, DFlash acceptance, throughput, and unified memory charts" width="100%" />
</p>

Every release publishes a native macOS `.dmg` installer (`Strata-Metal-<version>-macos-arm64.dmg`) wrapping the same zero-dependency console inside a lightweight `WKWebView` window (models and updates live safely in `~/Library/Application Support/Strata-Metal/`, and existing GGUFs in `~/Desktop/strata-metal/models` are auto-detected).

- **Desktop App (`.dmg`):** download the `.dmg` from **[Releases](https://github.com/RiccardoTOTI/strata-metal/releases/latest)**, drag **`Strata-Metal.app`** to **Applications**, and (since GitHub releases are ad-hoc signed) clear quarantine once:
  ```bash
  xattr -cr /Applications/Strata-Metal.app
  ```
- **Browser / CLI mode:** launch directly from a checkout or extracted tarball (Python 3 stdlib only):
  ```bash
  ./scripts/strata-ui --strata-dir <path_to_strata_metal>   # opens http://127.0.0.1:8090/
  ```

- **One-click engine switching:** start, stop, and configure `Qwen4-35B` (`T=1` / `T=3`), `NemoChonk-Nano-95B`, and `Muse-Glimmer-1.5-30B` (options persist in `~/.config/strata-metal/ui.json`).
- **Real-time SSE telemetry:** live decode/prefill `tok/s`, DFlash acceptance & `tok/step`, KV context usage, rolling 2-minute throughput, real macOS Metal physical memory footprint (`proc_pid_rusage`), and swap charts.
- **Built-in updater & tooling:** one-click **Check / Update Engine** (SHA-256 verified, preserves `models/` and `.venv/`), streaming **Quick Test** chat (with collapsible reasoning), live **Logs**, and resumable curated downloads (**ISTA-DASLab → Unsloth**).

---

## Terminal Coding Agent (`strata-agent`)

<p align="center">
  <img src="docs/images/strata-agent-ui.png" alt="strata-agent MinimalUI rendered terminal preview showing thinking block, inline diff, markdown response, code fence, and sticky bottom status bar" width="100%" />
</p>
<p align="center"><sub><em>Rendered preview of <code>MinimalUI</code> ANSI output (streaming markdown, diff preview, and sticky status bar on a 96×26 terminal).</em></sub></p>

`strata-agent` is a dependency-free terminal coding harness living right alongside the Metal engines (`terminal/strata_agent/`), so engine and agent improvements can be tested together against any running Strata server (`Qwen4-35B`, `NemoChonk-Nano-95B`, or `Muse-Glimmer-1.5-30B`).

```bash
# Start a Strata server first (see Quick Start below), then run the agent in your repo:
python3 terminal/strata.py agent --url http://127.0.0.1:10101 --cwd /path/to/your/repo
```

Useful flags:

| Flag | Purpose |
|:---|:---|
| `--approve ask\|auto\|read-only` | Approval gate for file edits, shell commands, and MCP calls (default: `ask`) |
| `--think on\|off\|low\|medium\|high` | Control reasoning effort per session (also changeable live with `/think`) |
| `--loop-passes 1..3` | Set Looped v4 passes per request (also `/loop`) |
| `--mcp-config <file>` / `--run-config <file>` | Attach external MCP servers (stdio or Streamable HTTP) |
| `--no-sticky-bar` / `--no-color` | Keep plain scrollback output (automatic on `NO_COLOR`, `TERM=dumb`, or pipes) |
| `--prompt "..." --json` / `--non-interactive` | Single-shot scripting or line-by-line QA mode |

- **Minimal interactive UI:** braille spinner while waiting for the first token, incremental markdown rendering (headings, bold/italic, inline code, links, lists, blockquotes, fenced code blocks), colorized unified diffs, and a sticky bottom status bar showing model, KV context, `tok/s`, active modes, and live state.
- **Coding tools & safety:** `read` / `more`, `list`, `search`, `write`, `edit` (with diff preview), and `bash` (sync/async/cancel) with workspace guards and interactive `[y]es / [n]o / [a]lways` confirmation.
- **Context, sessions & extensibility:** tool-pair-safe `/compact`, saved sessions with optional KV slot checkpoints (`/save`, `/list`, `/switch`, `/strip`, `/history`), on-demand `SKILL.md` skills (`/skills`), automatic `AGENTS.md` loading, and MCP integration (`/mcp`).
- **Real-task agentic QA:** includes a multi-turn grading suite adapted from [`antirez/ds4`](https://github.com/antirez/ds4) ([`terminal/strata_agent/qa/README.md`](terminal/strata_agent/qa/README.md)). On `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`32K` context, direct mode), the 4-turn `ledger` trial passed **`33/33`** on `grade.py`, **`9/9`** on `recheck_ledger.py`, retained the recall phrase across 3 automatic compactions, and finished in `517.7 s` with `0` engine/agent errors.

---

## Quick Start

### 1. Download the Prebuilt Release (Zero Build)

Every version tag ships `bin/strata`, `bin/strata-nemochonk`, and `bin/strata-muse` with relocatable `bin/metal/` MSL kernels — no Xcode or CMake required.

```bash
# Resolve the latest published release tag (or set VERSION=vX.Y.Z-metal.1 manually)
VERSION="$(curl -fsSLI -o /dev/null -w '%{url_effective}' https://github.com/RiccardoTOTI/strata-metal/releases/latest)"
VERSION="${VERSION##*/}"
curl -fL "https://github.com/RiccardoTOTI/strata-metal/releases/download/${VERSION}/strata-metal-${VERSION}-macos-arm64-metal4.tar.gz" -o strata-metal.tar.gz
tar -xzf strata-metal.tar.gz
cd "strata-metal-${VERSION}-macos-arm64-metal4"
```

### 2. Run `Qwen4-35B-A3B` (`512K` Context)

```bash
# Download weights & render configs (add --existing-dir <path> if you already have the model)
BUILD_DIR="$PWD/bin" ./presets/qwen4-gsq-iq3xxs-metal/setup.sh --skip-build --skip-vision-build

# Start local OpenAI-compatible server with the recommended lossless M4 Pro 24 GB stack (~16.5 GB footprint, 0 cuts).
# The other flags of the stack (F16, HC_MMA, DENSE_MMA, MOE_F16) are already set in the rendered config.
STRATA_METAL_ARENA_GB=12.7 STRATA_METAL_SEG_FILL=off STRATA_METAL_KV_HOT_NOCUT=1 \
  ./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1
```

> Note: inline `STRATA_METAL_*` overrides in `run.sh` require a release published after `v0.3.25-metal.1` (or a checkout of `main`). On `v0.3.25-metal.1` and earlier tarballs, `config-t1.json` takes precedence over shell variables (edit `config-t1.json` or re-run `render_config.py --arena-gb 12.7`).

### 3. Run `NemoChonk-Nano-95B-A7B` (`128K` Context via SSD Streaming)

```bash
# Recommended: ISTA-DASLab GSQ-RCO-IQ2_XXS (26.21 GiB / 28.14 GB; BF16 token embedding, 95.8% base recovery)
MODEL=<model_dir>/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf

# One-time step: repack MoE experts into a contiguous STRX v1 file (auto-detected on startup)
./bin/strata-nemochonk --model "$MODEL" --pack-experts "${MODEL}.experts"

# Start OpenAI-compatible HTTP/SSE server at 128K context
# Optional: add --expert-profile nc_profile.bin --dump-profile nc_profile.bin for faster cold starts
# Optional: add --spec 6 for lossless speculative decoding on copy/edit/JSON tasks
./bin/strata-nemochonk \
  --model "$MODEL" \
  --context 131072 --arena-gb 11.0 \
  --host 127.0.0.1 --port 10199
```

### 4. Run `Muse-Glimmer-1.5-30B` (`128K` Context + DFlash-2)

```bash
# Recommended: ISTA-DASLab GSQ-RCO-IQ3_S (13.44 GB) + Dec-23 DFlash-2 Q4_K (1.88 GB, 13 BF16 conditioning tensors)
MODEL=<model_dir>/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf
DRAFT=<model_dir>/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf

# Start OpenAI-compatible HTTP/SSE server (Meta sampling defaults: temp=1.0, top_p=0.95, top_k=64; --spec 7 default)
./bin/strata-muse \
  --model "$MODEL" --draft "$DRAFT" \
  --context 131072 --kv-type q4_1 \
  --host 127.0.0.1 --port 10199
```

### 5. Test the Local API

```bash
curl http://127.0.0.1:10199/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64}'
```

*(Note: `run.sh` for Qwen4 prints the exact local endpoint URL when it starts.)*

---

## Technical Details & Benchmarks

<details>
<summary><strong>Build from Source & Tuning Options</strong></summary>

### One-Command Source Setup (`Qwen4-35B-A3B`)

```bash
git clone https://github.com/RiccardoTOTI/strata-metal.git
cd strata-metal
./presets/qwen4-gsq-iq3xxs-metal/setup.sh
```

> Already have the model files locally? Pass `--existing-dir /path/to/qwen4-gsq-iq3xxs` (see `presets/qwen4-gsq-iq3xxs-metal/README.md`).

### Manual CMake Build (`strata`, `strata-nemochonk`, `strata-muse`)

```bash
cmake -S engine/metal -B build-q4-metal -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_ENGINE=ON -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_OWN_CPU_QUANT=ON -DMETAL_CPP_DIR=./metal-cpp-dl/metal-cpp
cmake --build build-q4-metal --target strata strata-nemochonk strata-muse nc_parity muse_parity -j
```

### `Qwen4-35B-A3B` Lower-Memory Mode (REAP 16.5%, `~14.5 GB`)

```bash
STRATA_METAL_ARENA_GB=10.6 STRATA_METAL_SEG_FILL=off STRATA_METAL_HC_MMA=1 STRATA_METAL_KV_HOT_NOCUT=1 \
STRATA_METAL_EXPERT_MASK=<model_dir>/reap/mask_reap_165.strm \
  ./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1
```

> Note: `STRATA_METAL_MOE_OPT`, `XPREP_OPT`, `FLAT`, `DENSE_OPT`, and `CACHE` are ON by default in C++ (set `=0` to disable).

### `NemoChonk-Nano-95B` Environment Flags & Defaults

| Variable / Flag | Default | Purpose |
|:---|:---:|:---|
| `--context` / `-c` | `131072` | Max KV/Indexer context length |
| `STRATA_METAL_ARENA_GB` / `--arena-gb` | `auto` | SSD-streaming expert arena cap (auto up to `12.5` GB with `mmap` embedding, `11.0` without) |
| `STRATA_METAL_PROMPT_CHUNK` / `--prompt-chunk` | `1024` | Prefill chunk size |
| `STRATA_METAL_MOE_MM` | `1` | Matrix-unit `simdgroup_matrix` grouped MoE prefill (`T >= 16`) |
| `STRATA_METAL_F16` | `1` | FP16 `gemv16` decode kernels (`Q8_0` prescaled `2^-7`, `IQ1_M`, `IQ4_XS`, `Q2..Q6_K`; `IQ3_*`/`IQ2_*`/`BF16` stay on faster FP32 `gemv`) |
| `STRATA_METAL_MMAP_EMBD` | `1` | Keep uncompressed `BF16`/`F32` `token_embd.weight` in GGUF `mmap` (saves `1.50 GiB` GPU RAM on ISTA) |
| `STRATA_METAL_CTAB` | `0` | Threadgroup `tab` vs constant lookup table |
| `STRATA_METAL_SPLIT_MOE` | `1` | Split-MoE overlap for hit/miss expert execution |
| `STRATA_METAL_GEMV16_WIDE` | `16` | Wide tile width for `gemv16` (`8` or `16`) |
| `STRATA_METAL_SEG_FILL` | `cut` | GPU filler during segmented cuts (`off\|cut\|always`, via `mtl_rt`) |
| `STRATA_METAL_SPEC` / `--spec` | `0` | Opt-in lossless suffix speculative draft length (`0..7`) |
| `STRATA_METAL_NFCHECK` / `--nfcheck` | `0` | Abort on any NaN/Inf logit |
| `--expert-profile` / `--dump-profile` | *(none)* | Load / save cumulative `STRP` expert routing profile |
| `--pack-experts` | *(none)* | One-time repack of 28 MoE layers into contiguous `STRX` v1 file |
| `STRATA_METAL_EXPERT_MASK` / `--expert-mask` | *(none)* | Optional REAP mask (`28 × 512` B; note: GPU router `use_mask_` is not wired yet) |
| `--temp` / `--top-p` / `--min-p` | `1.0 / 1.0 / 0.005` | Mistral recommended sampling defaults (`--temp 0` for greedy) |

### `Muse-Glimmer-1.5-30B` CLI Flags & Defaults

| Flag | Default | Purpose |
|:---|:---:|:---|
| `--draft` | *(none)* | Optional DFlash-2 drafter GGUF (enables lossless speculative decode) |
| `--spec` | `7` | Max DFlash-2 draft tokens per round when `--draft` is set (`0..7`) |
| `--kv-type` | `q4_1` | Global layer KV cache format (`q4_1` or `f16`; SWA-2048 is always FP16) |
| `--context` / `-c` | `131072` | Maximum context length |
| `--prompt-chunk` | `512` | Prefill chunk size |
| `--reasoning-effort` | `xhigh` | ATEM reasoning strength (`low`, `medium`, `high`, `xhigh`) |
| `--temp` / `--top-p` / `--top-k` / `--min-p` | `1.0 / 0.95 / 64 / 0.0` | Meta recommended sampling defaults (`--temp 0` for greedy) |
| `--no-prefix-cache` | *(off)* | Disable live & SWA+DFlash snapshot prefix cache reuse |

</details>

<details>
<summary><strong>Benchmarks — <code>Qwen4-35B-A3B</code> (M4 Pro 24 GB & M2 Pro 32 GB)</strong></summary>

All M4 Pro measurements are same-day greedy (`--temp 0`) runs on **Apple M4 Pro 24 GB (`273 GB/s`)** with `DFlash 2 --spec 8 --spec-min-p 0.5`, `512K` MFlashKV (`65,536`-cell hot pool), and `STRATA_METAL_F16=1`.

#### 1. 3-Task Code & Math Suite (`bench/repro_metal.py` Prompts, Pre-EOS Decode)

Each task is verified with `repro_metal.py` checks **plus live Python `exec()` unit tests** on generated `LRUCache` and `merge_intervals` code, with decode throughput measured strictly before EOS (`0` post-EOS padding tokens, except REAP `think_math_mod` reaching EOS at 274/320):

| Configuration | Quality (`repro_metal` + `exec()`) | `think_code_lru` (`250 tok`) | `think_math_mod` (`320 tok`) | `direct_code_edit` (`236 tok`) | Mean (`tok/s`) | Speedup |
|:---|:---:|---:|---:|---:|---:|---:|
| **Upstream Baseline** (`qoder3/Strata` `T=1`, `9.5 GB` arena) | **3/3 PASS (`EXEC_OK`)** | `70.23` | `89.69` | `81.93` | **`80.62`** | `1.00×` |
| **This Fork — Lossless** (`12.7 GB` arena, 10,240 experts, `0` cuts) | **3/3 PASS (`EXEC_OK`)** | **`108.59`** | **`155.44`** | **`141.98`** | **`135.34`** | **`1.68×`** |
| **This Fork — REAP 16.5%** (`10.6 GB` arena, `HC_MMA=1`, `0` cuts) | **3/3 PASS (`EXEC_OK`)** | **`125.41`** | **`152.96`** *(eos@274)* | **`132.13`** | **`136.83`** | **`1.70×`** |

> On the lossless run, average accepted tokens per round (`3.51 / 5.61 / 4.72`) was slightly *lower* than baseline (`3.91 / 5.84 / 4.80`), confirming the **`+67.9%` speedup** comes purely from GPU kernel and zero-cut execution speed.

#### 2. Controlled 240-Token Reasoning Prompt (Per-Window Latency & Cut Elimination)

| Configuration | Decode (`tok/s`) | Speedup | `T=2` (`ms`) | `T=4` (`ms`) | `T=8` (`ms`) | Cuts | Zero-Cut | Footprint (`GB`) |
|:---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **Upstream Baseline** (`9.5 GB` arena, `SEG_FILL=cut`, `ZERO_CUT=0`) | `66.01` | `1.00×` | `27.13` | `36.98` | `65.84` | `8,730` | `0/40` | `13.3` |
| **Phase 1 Lossless** (`12.7 GB` arena, `Zero-Cut + HC_MMA=2`) | `95.70` | `1.45×` | `19.63` | `28.52` | `42.15` | `900` | `40/40` | `16.4` |
| **Phase 2 Lossless** (`12.7 GB` arena, all 10,240 experts, full stack) | **`102.64`** | **`1.55×`** | **`18.29`** | **`23.24`** | **`35.06`** | **`0`** | **`40/40`** | `16.5` |
| **Phase 2 + REAP 16.5%** (`10.6 GB` arena, `HC_MMA=2` FP32) | `93.68` | `1.42×` | `18.07` | `23.43` | `35.29` | **`0`** | **`40/40`** | `14.5` |
| **Phase 2 + REAP 16.5%** (`10.6 GB` arena, `HC_MMA=1` FP16) | **`100.34`** | **`1.52×`** | **`17.91`** | **`23.39`** | **`35.45`** | **`0`** | **`40/40`** | `14.5` |

> **Per-window latency (`lossless 12.7 GB` full stack vs. baseline):** `T=1` `30.04 → 16.03 ms` (`1.87×`), `T=2` `27.13 → 18.29 ms` (`1.48×`), `T=4` `36.98 → 23.24 ms` (`1.59×`), `T=8` `65.84 → 35.06 ms` (`1.88×`).

#### 3. `T=8` GPU Stage Breakdown (`STRATA_METAL_STEPPROF=8`, M4 Pro `273 GB/s` Peak)

| Stage | Phase 1 (`Zero-Cut + HC_MMA`) | Phase 2 (Full Stack) | Achieved BW (`T=8`) |
|:---|---:|---:|---:|
| `experts gate+up` | `9.86 ms` (`85.4 GB/s`) | **`6.85 ms`** | **`136.1 GB/s`** (`+59%`) |
| `gdn dense` | `7.29 ms` (`87.9 GB/s`) | **`6.42 ms`** | **`99.8 GB/s`** |
| `experts down` | `4.58 ms` (`99.9 GB/s`) | **`4.24 ms`** | **`120.1 GB/s`** (`+20%`) |
| `hc` (baseline `12.70 ms`) | `5.44 ms` (`68.3 GB/s`) | **`3.94 ms`** | **`93.0 GB/s`** (`3.22×` vs. base) |
| `lm head` (`Q6_K`) | `3.44 ms` (`121.1 GB/s`) | **`3.02 ms`** | **`138.1 GB/s`** |
| `qsa dense` | `2.64 ms` (`83.9 GB/s`) | **`2.28 ms`** | **`97.0 GB/s`** |
| **Whole `T=8` GPU** | `39.44 ms` (`80.3 GB/s`, `29.4%`) | **`32.53 ms`** | **`101.5 GB/s`** (`37.2%` of `273 GB/s`) |

#### 4. Community Benchmarks — Apple M2 Pro 32 GB (`200 GB/s`)

Measured by **[@leoperleo](https://github.com/leoperleo)** ([#1](https://github.com/RiccardoTOTI/strata-metal/issues/1)) on **Mac mini M2 Pro 32 GB (macOS 27.2)** using `bench/repro_metal.py --contexts 0,32768,131072` with the default `setup.sh` config rendered for M2 (`ARENA_GB=12.8`, Zero-Cut `40/40` with all `10,240/10,240` experts resident, `HC_MMA=1` FP16 tiles, `SPLIT_MOE=0`, `DFlash 2 --spec 8 --draft-conf 0.35`):

| 0K Mode | Pass | Think Decode (`tok/s`) | Direct Decode (`tok/s`) | Mean (`tok/s`) | RSS (`GB`) |
|:---|:---:|---:|---:|---:|---:|
| **Default M2 Pro 32 GB** (`ARENA_GB=12.8`, `HC_MMA=1`, `0` cuts) | **3/3** | **`91.2`** | **`81.2`** | **`87.8`** | `15.07` |

| Context | Actual Tokens | Cold Prefill (`tok/s`) | Decode (`tok/s`) | Warm Reuse (`cached` / `TTFT`) | 3-Needle NIAH | RSS (`GB`) |
|:---|---:|---:|---:|:---|:---:|---:|
| **32K** | `32,682` | `417.7` (`78.2s`) | `50.6 / 42.4` | `32,841 tok` in **`0.65s`** | **3/3 (`OK`)** | `15.38` |
| **128K** | `130,984` | `399.1` (`328.2s`) | `43.8 / 46.3` | `131,143 tok` in **`0.73s`** | **3/3 (`OK`)** | `15.27` |

> Zero `#879` non-finite errors, zero swap growth across `0K → 128K`, flat `~15.1–15.4 GB` RSS, and `GR_Q8=1 GR_MMA=2 ./build-q4-metal/gr_parity` **ALL PASS** on M2 Pro.

#### 5. `v0.2.31-metal.1` Interleaved Same-Day A/B — Apple M4 Pro 24 GB (20-Core GPU, macOS 27.2.1)

Measured back-to-back with `bench/repro_metal.py` (`DFlash 2 --spec 8 --draft-conf 0.35`, `STRATA_METAL_PROFILE=1`) and `qsa_select_bench --f16`:

| Workload | `v0.2.30-metal.1` | `v0.2.31-metal.1` ([#3](https://github.com/RiccardoTOTI/strata-metal/pull/3)) | Delta |
|:---|---:|---:|---:|
| **0K Resident (`12.7 GB`, `0` cuts)** | `156.8 tok/s` (`T8 GPU 35.66 ms`) | **`163.0 tok/s`** (`T8 GPU 34.71 ms`) | **`+4.0%`** (`-0.95 ms` GPU) |
| **0K Balanced (`9.5 GB`, Split-MoE)** | `130.7 tok/s` (`8,040 cuts/100w`) | **`139.5 tok/s`** (`5,817 cuts/100w`) | **`+6.7%`** (`-27.6%` cuts) |
| **32K Resident (`12.7 GB`) Decode** | `83.3 / 77.9 tok/s` (`3/3 NIAH`) | **`88.2 / 89.6 tok/s`** (`3/3 NIAH`) | **`+10.3%`** mean decode |
| **523K Prompt QSA Top-K (`--f16`)** | `24.36 ms` | **`19.62 ms`** | **`-19.5%`** (bitwise) |
| **523K Decode QSA Top-K (`T=1..4`)** | `0.151 ms` | **`0.087..0.129 ms`** | **`-16%` .. `-42%`** (bitwise) |
| **523K Decode QSA Score (`T=2`)** | `0.397 ms` | **`0.306 ms`** | **`-23%`** (bitwise) |

</details>

<details>
<summary><strong>Benchmarks — <code>NemoChonk-Nano-95B-A7B</code> (M4 Pro 24 GB &amp; M2 Pro 32 GB)</strong></summary>

#### 1. Apple M4 Pro 24 GB (`273 GB/s`) — `0K–128K` vs `llama.cpp`

Same-day measurements on **Apple M4 Pro 24 GB (`273 GB/s`, macOS 27.2.1)** with `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (`25 GiB` + `22 GiB` `STRX` `.experts` pack), comparing `llama.cpp` (`commit 3e3b487`, `-lm mmap -b 2048 -ub 2048 -fa on`, `8192 MiB` cache) against `strata-nemochonk` (`--context 131072 --arena-gb 11.0 --prompt-chunk 1024 --expert-profile nc_profile.bin --nfcheck`, default Round 3 stack with `moe_mm=1`, `spec=0`):

| Metric | `llama.cpp` (`8 GiB`) | `strata-nc` Round 1 (`11 GB`) | `strata-nc` Round 2 (`11 GB`) | **`strata-nc` Round 3 (`11 GB`)** | R3 vs `llama.cpp` |
|:---|---:|---:|---:|---:|---:|
| **0K Decode Mean** (`3/3` code+math `exec()`) | `16.9 tok/s` | `26.6 tok/s` | `26.6 tok/s` | **`27.3 tok/s`** (`27.0 / 28.5 / 26.5`) | **`+62%`** |
| **4K Prefill** (`3,417` tok) | `164.4 tok/s` | `179.4 tok/s` | `181.0 tok/s` | **`283.8 tok/s`** (`12.33 s`) | **`+73%`** |
| **4K Decode T1 / T2** (`3/3` NIAH) | `13.1 / 15.3 tok/s` | `21.5 / 22.5 tok/s` | `22.2 / 24.4 tok/s` | **`21.8 / 23.8 tok/s`** | **`+66% / +56%`** |
| **4K Warm TTFT** | `3.59 s` | `19.40 s` *(miss)* | `1.67 s` | **`1.85 s`** (`PASS`) | **`1.94× faster`** |
| **32K Prefill** (`27,203` tok) | `171.9 tok/s` | `172.3 tok/s` | `182.7 tok/s` | **`275.5 tok/s`** (`99.14 s`) | **`+60%`** |
| **32K Decode T1 / T2** (`3/3` NIAH) | `14.0 / 15.0 tok/s` | `17.7 / 19.4 tok/s` | `23.1 / 23.7 tok/s` | **`22.0 / 23.5 tok/s`** | **`+57% / +57%`** |
| **32K Warm TTFT** | `3.80 s` | `1.96 s` | `2.10 s` | **`1.84 s`** (`PASS`) | **`2.07× faster`** |
| **128K Prefill** (`108,814` tok) | `134.7 tok/s` (`810 s`) | `164.6 tok/s` (`662 s`) | `156.0 tok/s` (`695 s`) | **`284.8 tok/s`** (`382.61 s`) | **`2.11× faster`** |
| **128K Decode T1 / T2** (`3/3` NIAH) | `14.2 / 15.2 tok/s` | `14.2 / 14.1 tok/s` | `22.9 / 23.4 tok/s` | **`22.1 / 23.3 tok/s`** | **`+56% / +53%`** |
| **128K Warm TTFT** | `4.22 s` | `1.98 s` | `1.89 s` | **`1.87 s`** (`PASS`) | **`2.26× faster`** |
| **RSS (`0K → 128K`)** | `8.11 → 9.97 GB` | `9.87 → 10.19 GB` | `9.77 → 7.78–8.55 GB` | **`9.63 → 10.20 GB`** | `+0.2 GB` |
| **Swap (`0K → 128K`)** | `13.4 → 13.8 GB` | `13.84 → 13.92 GB` | `14.19 → 14.19 GB` | **`14.03 → 14.46 GB`** | stable |

> **Flat 4K→128K prefill & decode:** Round 3 keeps prefill at **`283.8` (4K) → `275.5` (32K) → `284.8 tok/s` (109K)** (`+82.6%` at 128K vs Round 2, **`2.11×` faster than `llama.cpp`**) and decode at **`21.8–23.8` (4K) → `22.0–23.5` (32K) → `22.1–23.3 tok/s` (109K)** with zero NaN/Inf (`--nfcheck`). Across the `618` 109K decode tokens, `Δspin = 35.0 ms/tok`, `Δcut = 5.24 ms/tok`, `Δwait = 3.81 ms/tok`, `hit = 95.5%` / `arena_hit = 91.5%`.
>
> **Opt-in `--spec 6` A/B (`arena=11.0`, `temp=0`, `128` tok, `EXACT GREEDY MATCH: True`):**
> - Repetitive JSON edit (`repeat_edit`): `26.7 → 31.9 tok/s` (`kMinN=3`, `74.2%` acc, `5.45 tok/step`; `33.2 tok/s` with `kMinN=2`, `69.2%` acc, `5.15 tok/step`).
> - Non-repetitive code (`code_0k`): `25.6 → 25.0 tok/s` (`kMinN=3`, `23.8%` acc, `2.43 tok/step`). Kept opt-in (`--spec 0` default).

#### 1b. Apple M4 Pro 24 GB (`273 GB/s`) — ISTA-DASLab `GSQ-RCO-IQ2_XXS` vs Unsloth `UD-IQ2_XXS`

Measured on **2026-12-28** on **Apple M4 Pro 24 GB (`273 GB/s`, macOS 27.3)** with `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf` (`26.21 GiB` + `22.54 GiB` `STRX` `.experts` pack; `dense trunk = 2.16 GiB` resident with `1.50 GiB` `BF16` `token_embd.weight` kept in GGUF `mmap`, vs `3.20 GiB` / `2.78 GiB` for Unsloth), `--context 131072 --prompt-chunk 1024 --nfcheck` (`auto` arena `12.5 GB` = `11.64 GiB` / `6,854` slots, `STRATA_METAL_MMAP_EMBD=1`, data-driven `x16_kind()` routing `Q8_0` prescaled `2^-7` and `IQ1_M` to `gemv16(32,1)` while keeping `IQ3_*`/`IQ2_*`/`BF16` on faster FP32 `gemv`, `dq_unit(IQ1_S)=16`, `pred` router skipped when `prefetch=0`; dense load **`0.71 s`**, cold fill **`4.37 GB/s`**):

| Metric | Unsloth `UD-IQ2_XXS` *(R3, warm)* | ISTA `GSQ-RCO-IQ2_XXS` *(pre-opt, `11 GB`)* | **ISTA `GSQ-RCO-IQ2_XXS` *(opt, auto `12.5 GB`)*** | Notes |
|:---|---:|---:|---:|:---|
| **0K Decode Mean** | `27.3 tok/s` | `27.5 tok/s` *(warm)* | **`28.1 tok/s`** *(`28.1 / 29.1 / 27.0`)* | CLI 256-tok: `22.6 → 29.1 tok/s` (`+28.8%`); `2/3` pass (`direct_code_edit` truncated in `[THINK]` @ `384`) |
| **4K Prefill / Decode** | `283.8 tok/s` · `21.8 / 23.8` | `265.5 tok/s` · `19.9 / 21.7` | **`281.3 tok/s`** · **`21.8 / 24.8`** | Warm TTFT **`0.84 s`** (`2.20×` vs Unsloth `1.85 s`); `11 GB` mmap: `23.6 / 25.3`, `fp=14.85 GB` |
| **32K Prefill / Decode** | `275.5 tok/s` · `22.0 / 23.5` | `314.5 tok/s` · `22.9 / 22.8` | `282.1 tok/s` *(w/ concurrent parity)* · **`23.5 / 25.3`** | Warm TTFT **`0.77 s`** (`2.39×` vs Unsloth `1.84 s`) |
| **128K Prefill / Decode** | `284.8 tok/s` · `22.1 / 23.3` | `280.9 tok/s` · `21.5 / 22.7` *(warm)* | *(not re-run after opt)* | Pre-opt warm TTFT `1.09 s` (vs `1.87 s`) |
| **32K 3-Needle NIAH** *(`max_tokens=2000`)* | `3/3` | **`3/3`** *(`comp=154`, `94.2 s`)* | *(not re-run @ `2000`)* | `0/3` at default `160`-tok cap (`[THINK]`); `0` NaN/Inf (`--nfcheck`) |
| **RSS / `phys_footprint`** | `9.63 → 10.20 GB` / — | `11.68 → 10.49 GB` / `16.24 → 16.39 GB` | **`10.09 → 12.34 GB` / `15.82 → 16.11 GB`** | `-0.28 GB` peak footprint vs pre-opt (and `14.85 GB` @ `11 GB` arena) |

#### 2. Community Benchmarks — Apple M2 Pro 32 GB (`200 GB/s`)

Measured on **2026-12-20** by **[@leoperleo](https://github.com/leoperleo)** on **Mac mini M2 Pro 32 GB (`200 GB/s`)** using the prebuilt **`v0.3.01-metal.1`** binary (`strata-nemochonk --context 131072 --arena-gb 11.0`), `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (SHA-256 verified), and `bench/repro_metal.py` (`0K`, `32K`, `128K`):

| Context | Actual Tokens | Cold Prefill (`tok/s`) | TTFT | Decode (`tok/s`) | 3-Needle NIAH | RSS (`GB`) | Swap Delta |
|:---|---:|---:|---:|---:|:---:|---:|:---:|
| **0K** *(short prompt)* | — | — | `1.0–1.3 s` | **`20.4 tok/s`** *(`75%` of M4 Pro)* | — | `14` | `0` |
| **32K** | `27,264` | **`182 tok/s`** | `150 s` | **`19.0 tok/s`** | **3/3** *(at `max_tokens=2000`)* | `14` | `0` |
| **128K** | `108,949` | **`153 tok/s`** | `713 s` | **`18.9 tok/s`** *(`84%` of M4 Pro)* | — *(truncated @ `160` tok)* | `14` | `0` |

> **Notes from the `v0.3.01-metal.1` M2 Pro run:**
> - Decode scales cleanly with unified memory bandwidth (`75%` at 0K, `84%` at 128K vs M4 Pro `200/273 GB/s`), with flat `14 GB` RSS and zero swap growth.
> - `NemoChonk-Nano-95B` is natively an always-thinking Mistral v15 model (`reasoning_effort ∈ {low, high, max}`); `repro_metal.py`'s `think=False` + `max_tokens=160` NIAH cap truncated inside `[THINK]` (re-tested at 32K with `max_tokens=2000`: **3/3 NIAH**).
> - On `v0.3.01-metal.1`, hitting `max_tokens` without EOS overwrote the Turn 1 prompt-end GDP snapshot (causing `cached_tokens = 0` on Turn 2), and `usage.completion_tokens_details.reasoning_tokens` was not yet emitted.

</details>

<details>
<summary><strong>Benchmarks — <code>Muse-Glimmer-1.5-30B</code> (M4 Pro 24 GB)</strong></summary>

Same-day measurements on **Apple M4 Pro 24 GB (`273 GB/s`, macOS 27.2.1)** with `Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf` (`12 GB`) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.8 GB`), comparing `llama.cpp` (`commit 223a76a`) against `strata-muse` (`--context 131072 --kv-type q4_1`, Meta sampling defaults `temp=1.0, top_p=0.95, top_k=64`, `effort=high`):

| Metric | `llama.cpp` (`223a76a`) | `strata-muse --spec 6` | **`strata-muse --spec 7`** *(default)* | Delta vs `llama.cpp` |
|:---|---:|---:|---:|---:|
| **0K Pass** (`LRU`, `math`, `merge`) | `3/3` | `3/3` (`EXEC_OK`) | **`3/3` (`EXEC_OK`)** | parity |
| **0K Decode Mean** | `30.2 tok/s` (`n_max=6`) | `34.4 tok/s` (`35.4 / 37.1 / 30.6`) | **`36.5 tok/s`** (`36.6 / 38.2 / 34.8`) | **`+13.9%` / `+20.9%`** |
| **4K Prefill Cold** (`3/3` NIAH) | `120.9 tok/s` (`29.40 s`) | `120.7–122.8 tok/s` (`28.84–29.26 s`) | — | parity |
| **4K Decode Cold** (`3/3` NIAH) | `21.1 tok/s` (`n_max=15`) | **`25.1 tok/s`** (`51.8%` acc) | — | **`+19.0%`** |
| **4K Turn 2 Cached / TTFT** | `3,523` / `2.34 s` | **`3,510` / `2.58 s`** *(effort=low: `PASS` in `2.03 s`)* | — | **100% cache hit** |
| **32K Prefill Cold** (`3/3` NIAH) | `68.1` rep. (`241.1 s`, ~`111.9` eff.) | **`111.0 tok/s` (`243.3 s`)** *(v2)* | — | wall-time parity |
| **32K Decode Cold** (`3/3` NIAH) | `15.1 tok/s` (`n_max=15`) | **`20.2 tok/s`** (`56.6%` acc, *v2*) | — | **`+33.8%`** |
| **32K Turn 2 Cached / TTFT** | `26,987` / `2.66 s` | **`26,974` / `3.10 s`** *(v2)* | — | **100% cache hit** |
| **Swap Delta (`0K → 32K`)** | `2503.9 → 2639.9 MB` | **`2044.1 → 2012.1 MB` (0 growth)** | — | stable |

> **Additional measured checks (M4 Pro 24 GB):**
> - **64-token greedy parity (`--spec 0` vs `--spec 6`):** **64/64 exact token-for-token match**, **`37.9 tok/s`** (`2.81×` vs target-only `13.5 tok/s`, `verify=100.58 ms/step`, `df_dft=19.07 ms/call`, `50/83 = 60.2%`, mean len `4.57`). Warm startup: **`141–172 ms`**.
> - **Real memory footprint (`footprint -p`):** **`1,667 MB` dirty** (`1,353 MB` Metal KV/scratch + `126 MB` Malloc Small + `104 MB` SWA/DFlash snapshot + `80 MB` unmapped graphics) plus **`~13.8 GB` zero-copy `mmap()` weights** (`12 GB` target + `1.8 GB` DFlash-2 wired into GPU memory).
> - **Live `pi` agentic harness (`Muse-Glimmer-1.5-30B-Metal`, default `--spec 7`):** Q&A (`--thinking high`, `391`, `21 s`), `read` tool call with numeric `offset=1, limit=20` (`44.5 tok/s` T1, `37.8 tok/s` T2, **`1,248/1,248` cache hit**), and parallel `bash`+`read` in `--mode json` (`41.0 tok/s`, `isError=False` on both, **`1,548/1,548` cache hit**).
> - **Note on Turn 2 `recall` at `effort=high`:** with `max_tokens=1024`, the model can spend the full budget inside `to=self` reasoning (also observed on `llama.cpp` at `4K`). Retested at `4K` with `--effort low`: **`recall=PASS`**, `cached=3,526`, `warm_ttft=2.03 s`.

#### `ISTA-DASLab GSQ-RCO-IQ3_S` vs `Unsloth UD-IQ3_M` (Same-Day M4 Pro 24 GB, `llama.cpp` b13368)

Measured with `strata-muse` (all 14 GSQ-RCO quant formats + `Sb256<T_IQ4_XS>` + branchless `half4` `IQ2_*` kernels) vs `llama-server` b13368 (`-c 131072 -ctk q4_0 -ctv q4_0 -fa on --spec-type draft-dflash --spec-draft-n-max 7`), `temp=1.0, top_p=0.95, top_k=64, effort=low`:

| Engine + Quant + Draft | `0K` Pass | `0K` Mean Decode | Prose IT (`acc`) | `4K` Prefill | `4K` T1 Decode (`acc`) | `4K` T2 Warm TTFT (`cached`) |
|:---|:---:|---:|---:|---:|---:|---:|
| **`strata-muse` · ISTA `GSQ-RCO-IQ3_S` + ISTA `dflash-Q4_K`** *(opt)* | **3/3** | **`43.1 tok/s`** (`67.6%`) | `14.7 tok/s` (`14.3%`) | **`119.1 tok/s`** | `26.0 tok/s` (`50.2%`) | **`1.23 s`** (`3939/3989`, `hit=True`) |
| `strata-muse` · ISTA `GSQ-RCO-IQ3_S` (`--spec 0`) | **3/3** | `13.1 tok/s` | `12.7 tok/s` | — | — | — |
| `strata-muse` · Unsloth `UD-IQ3_M` + Meta `dflash-INT4-Q4_K` | **3/3** | **`45.4 tok/s`** (`68.6%`) | `14.3 tok/s` (`12.6%`) | `120.6 tok/s` | `27.1 tok/s` (`50.2%`) | **`1.17 s`** (`3939/3989`) |
| `llama.cpp` b13368 · ISTA `GSQ-RCO-IQ3_S` + ISTA `dflash-Q4_K` | **3/3** | `41.0 tok/s` (`61.1%`) | **`17.2 tok/s`** (`17.6%`) | `117.0 tok/s` | `35.5 tok/s` (`62.9%`) | `1.78 s` (`3951/4000`) |
| `llama.cpp` b13368 · Unsloth `UD-IQ3_M` + Meta `dflash-INT4-Q4_K` | **3/3** | `41.1 tok/s` (`66.7%`) | `14.0 tok/s` (`13.3%`) | `119.0 tok/s` | `19.8 tok/s` (`30.9%`) | `1.29 s` (`3951/4000`) |

- **Kernel optimization (`GSQ-RCO-IQ3_S`, 64-tok greedy `--profile`, `64/64` exact match):** `verify` **`109.03 → 105.99 ms/step` (`-2.8%`)**, `df_dft` **`20.93 → 20.33 ms/call` (`-2.9%`)**.
- **Drafter A/B on `GSQ-RCO-IQ3_S` (`temp=0.0`, `128 tok`, `--spec 7`):** ISTA Dec-23 `dflash-Q4_K` (`1.88 GB`, 13 BF16 conditioning tensors) beats Meta `dflash-INT4-Q4_K` on `code` (**`45.2` vs `40.9 tok/s`**, `75.5%` vs `66.9%`) and `prose` (**`21.0` vs `19.4 tok/s`**, `25.5%` vs `22.2%`), tying on `math` (`37.5` vs `37.9 tok/s`, both `57.6%`).

</details>

<details>
<summary><strong>Architecture & Metal 4 Optimizations</strong></summary>

### `Qwen4-35B-A3B` (`strata`)
- **Zero-Cut Fast Path (`STRATA_METAL_ZERO_CUT`):** skips empty `plan_b_` and unused predictor GEMVs across all `40/40` resident layers.
- **MFlashKV Hot-Pool Zero-Cut (`STRATA_METAL_KV_HOT_NOCUT=1`):** proves `physical_slot == logical_cell` in `O(1)` when `max_contig_blk >= n_blks` (`resolve=0.0 ms`, `0` misses/evicts; auto-fallback above `hot_cells`).
- **HC & Dense `simdgroup_matrix`:** `HC_MMA=2` (FP32) / `HC_MMA=1` (FP16) and `gemv_mma32` / `gemv_mma16` (bitwise at `window == 1`).
- **FP16 Routed IQ MoE (`STRATA_METAL_MOE_F16=1`):** covers all 6 GSQ-RCO IQ formats with $2^{-4}$ prescaling to prevent FP16 SwiGLU overflow.

### `NemoChonk-Nano-95B-A7B` (`strata-nemochonk`)
Standalone engine (`engine/metal/src/nemochonk/`, `engine/metal/kernels/nemochonk.metal`, zero regressions to Qwen4) running `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `6.7B` active MoE, `40` layers = `32` GDP + `8` DSA MQA-16, `28` 2-matrix Latent Shortcut MoE layers, `512` experts / `top-10`) at **full `128K` context** on **24 GB Unified Memory**:

- **Contiguous `STRX` v1 SSD Streaming (`F_NOCACHE`) + Profiled Arena:** `--pack-experts` repacks `up+down` expert pairs for 1 SSD read per expert (`4.16–4.70 GB/s` cold fill, `3.4–4.1 s` total startup at `--context 131072`). `--dump-profile` / `--expert-profile` saves and reloads `STRP` routing profiles (`95.5–95.7%` hit rate / `91.5–91.8%` arena hit rate measured on Unsloth R3).
- **Latent Shortcut `cuts`/`waits` Overlap + Split-MoE:** routes on the pre-mixer Wide Residual state, signals the host immediately (`begin_layer`), overlaps SSD reads with `ffn_latent_down` + the entire GDP/DSA mixer + shared expert + Pass 1 resident expert hits, and uses `seg_skip_next` when a layer has 0 misses (`-55%` `stream wait`).
- **Fast Dense & MoE Kernels:** reuses `gemv16` (`STRATA_METAL_F16=1`, `XH16=true`, `NR=1` for `NTOK=2..8`; `Q8_0` prescaled `2^-7` in `Dec16` and `IQ1_M` use `gemv16(32,1)` where microbenchmarks show they beat FP32, while `IQ3_*`, `IQ2_*`, and `BF16` stay on faster FP32 `gemv` with `dq_unit(IQ1_S)=16`), keeps uncompressed `BF16`/`F32` `token_embd.weight` in GGUF `mmap` (`STRATA_METAL_MMAP_EMBD=1`, freeing `1.50 GiB` GPU RAM on ISTA and lifting `auto` arena cap to `12.5 GB`), skips predictor router matmul when `prefetch=0`, and uses `dense_mm.metal` MPP `gemm_f16_64_64_4` (`T >= 16`), `float4`-vectorized `nc_moe_up_relu2_d1` / `nc_moe_down_part`, load-balanced **`simdgroup_matrix<half, 8, 8>` Matrix-Unit grouped MoE prefill** (`nc_moe_up_mm` / `nc_moe_down_mm` via Metal indirect dispatch from `nc_moe_plan`, FP32 accumulators, `T >= 16`, `+73.9%` on 4K prefill), grouped `BATCH=8` MoE (`2 <= T < 16`), and 4-way V-split `nc_gdp_step_v4` (`96` TGs, bit-exact to `nc_gdp_step`).
- **Opt-in Lossless Speculative Verification (`--spec N`):** zero-weight `O(1)` `SuffixDrafter` (`nc_draft.h`, n-gram `5..3`, exact equality check) paired with `T=1..8` multi-token verify (`gemv16` `NR=1`, causal DSA, GDP `commit=0` + `fold_gdp(n_accept)` bit-exact prefix fold).
- **Flat 128K DSA Attention:** 2-stage 12-bit Split Top-K across `32` threadgroups (`nc_dsa_topk_zero` / `hist12` / `find12` / `collect12` / `finish12` with deterministic tie-breaking), parallelized `nc_dsa_topk` for prefill, TG-staged `nc_dsa_indexer_score` (`tg=256`, tiled `BT=8` for `T >= 8`), and **Fused MQA-16** (`nc_dsa_mqa_attn_fused`).
- **Self-Contained Serving:** built-in Tekken tokenizer (`tekken-num3`), Mistral v15 chat formatter, prefix-cache GDP snapshots, `--nfcheck`, `--expert-mask`, `--spec`, and OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions`).

### `Muse-Glimmer-1.5-30B` (`strata-muse`)
Standalone engine (`engine/metal/src/muse/`, `engine/metal/kernels/muse.metal`, zero changes to shared `.metal` files, Qwen4, or NemoChonk) running `Muse-Glimmer-1.5-30B-UD-IQ3_M` (`52` layers: `39` SWA-2048 FP16 ring + `13` Global Q4_1/FP16 NoPE) with **DFlash-2** (`5`-layer speculative drafter, default `--spec 7`):

- **Hybrid Register-Direct Decode Kernels:** combines N-split superblock-256 `muse_mma_sb256` (`half4` X, zero barriers, **`186.8 GB/s`** on `lm_head_q4k`, **`169.1 GB/s`** on `ffn_gate/up_q4k`), K-split `muse_mma_reg` (`float4` X) on `IQ3_S`/`IQ3_XXS`/`ffn_down`/`attn_*`, and multi-token `muse_matvec_bf16_t8` (reads DFlash-2 BF16 matrices once per draft step).
- **Fused DFlash-2 Draft + Target Verify:** fuses target-feature KV injection with draft-block execution in a single Metal command buffer (`dflash_inject < 0.2%` of decode time), paired with exact greedy and rejection-sampling verification.
- **Tiled GQA-16 FlashAttention Prefill:** `muse_attn_f16_prefill` and `muse_global_attn_q4_1_prefill` (`simdgroup_half8x8`, `BK=32`, `~16.3 KB` TG memory) boost 32K prefill from `75.6` to **`111.0 tok/s` (`+46.8%`)**.
- **Prompt-End SWA+DFlash KV Snapshot:** snapshots the `~83 MiB` SWA-2048 ring and `~10 MiB` DFlash-2 KV cache at the end of prefill for **100% multi-turn prefix reuse** even after long generations (`warm_ttft`: **`2.0–3.1 s`** at `4K` and `32K`).
- **ATEM Serving & `pi` Compatibility:** built-in `inkling2`/`gpt-4o` byte-BPE tokenizer (15/15 exact parity vs `llama-server`), stateful `O(1)` streaming `AtemStreamRouter` (`self → reasoning_content`, `user/commentary → content`), `Transfer-Encoding: chunked`, `Expect: 100-continue`, and JSON-Schema-typed ATEM `tool_calls`.

</details>

<details>
<summary><strong>Quality, Numerical Parity & Verification</strong></summary>

All new Metal kernels are verified against **double-precision (`fp64`) CPU references** and end-to-end with `STRATA_METAL_NFCHECK=1`:

| Component | Numerical Guarantee / Measured Error | Verification |
|:---|:---|:---|
| **Zero-Cut Fast Path** (`STRATA_METAL_ZERO_CUT`) | **Bit-exact** (skips empty `plan_b_` and unused predictor GEMVs only) | `40/40` resident layers |
| **MFlashKV Hot-Pool Zero-Cut** (`STRATA_METAL_KV_HOT_NOCUT=1`) | **Bit-exact** (`physical_slot == logical_cell` proved by `O(1)` `max_contig_blk >= n_blks`; auto-fallback above `hot_cells`) | `resolve=0.0 ms`, `0` misses/evicts |
| **HC `simdgroup_matrix`** (`HC_MMA=2` FP32 / `HC_MMA=1` FP16) | FP32 (`M3+`): `R rel L2 <= 3.4e-8`, `lo <= 6.6e-7`, `inject <= 6.7e-7`, `mixed <= 1.0e-7`; FP16 (`M1/M2` default): `lo <= 3.2e-4`, `inject <= 4.4e-4`; prepared `xprep` planes **bitwise identical** | `GR_Q8=1 GR_MMA=4` & `GR_MMA=2 ./build-q4-metal/gr_parity` (**ALL PASS** on M4 Pro & M2 Pro) |
| **Dense `simdgroup_matrix`** (`gemv_mma32` / `gemv_mma16`) | `mma32 rel L2 <= 9.6e-7`; `mma16 rel L2 <= 5.0e-4` (FP16 inputs, FP32 accum — higher precision than FP16-accum `gemv16`); **window == 1 token: bitwise** | `./build-q4-metal/mma_parity` & `--fast` (**ALL PASS**) |
| **FP16 Routed IQ MoE** (`STRATA_METAL_MOE_F16=1`) | `h rel L2 ~6.2e-4`, `y rel L2 ~4.3e-4` across all 6 GSQ-RCO IQ formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`); $2^{-4}$ prescaling prevents FP16 SwiGLU overflow | `EXPERT_F16=1 QUANT_CTAB=1 ./build-q4-metal/expert_parity` (**ALL PASS**) |
| **End-to-End Stability & Functional Quality** | Zero NaN/Inf (`STRATA_METAL_NFCHECK=1`) across all modes (`F16=0`, `DENSE_MMA=0`, `MOE_F16=0`, `HC_MMA=1`, `ARENA_GB=9.5` with cuts, corrupt-cache recovery); **240/240** exact greedy token parity between Phase 2 baseline and Sprint 1+2 default stack (`+4.67%` median A/B decode `128.56 → 134.57 tok/s`, `3/3` pairs won, `16.9 GB` footprint, `0 B` extra RAM); **3/3 PASS + `EXEC_OK`** on `LRUCache`, `merge_intervals`, and `(17^25) mod 100 = 57` (`111.93 → 127.64 tok/s`, `+14.0%` pre-EOS mean) | End-to-end suite + `./scripts/verify_metal.sh` (**5/5 PASS**) |
| **NemoChonk-Nano-95B Kernels** (`strata-nemochonk`) | FP32 kernels `rel L2 = 0.0 .. 3.2e-7` vs `fp64` (incl. `nc_matvec_f32_iq1s..iq3s`); `nc_dsa_topk_split_109k` & `all_ties`: **`2048/2048` exact indices**; `nc_gdp_step_v4` & `nc_gdp_fold_*`: **bit-exact (`0.0`)**; `nc_moe_d1_split_*`: **bit-exact**; `nc_moe_mm_*` (`T=32`, 6 types): `rel L2 <= 4.86e-4`; `gemv16_*` (`NTOK=1,4,7`, incl. `IQ1_M`, `IQ3_*`, and `Q8_0` large-activation overflow stress test `rel_l2=1.62e-4`): `rel L2 <= 1.14e-3` (tol `2e-3`); zero NaN/Inf (`--nfcheck`) across `0K → 32K`, **100% greedy match** with `--spec 6` | `./build-q4-metal/nc_parity` (**124/124 ALL PASS**) |
| **Muse-Glimmer-1.5-30B Kernels** (`strata-muse`) | `attn_f16_prefill` `max_err=1.325e-05`, `global_attn_q4_1_prefill` `1.858e-04`, `global_attn_q4_1_splitk` `1.490e-07`, `dflash2_topk16` **`0.000e+00`**, `matvec_bf16_t8` `1.907e-06`, `mma_sb256` (`Q4_K`/`Q5_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS`) + `mma_reg` across all 14 GSQ-RCO quant formats (`rel <= 4.63e-4`), ATEM schema-typed tool calls & repeated `tool_call_id` regression; **64/64 exact greedy match** (`--spec 0` vs `--spec 7`), **3/3 PASS** (`EXEC_OK`), **3/3 NIAH** (`4K`/`32K`) | `./build-q4-metal/muse_parity` (**41/41 ALL PASS**) |
| **Dory2.0-4B Kernels** (`strata-dory`) | GDP conv/step chunk vs `T=1x8` **bit-exact (`0.000e+00`)**, `Q8_0 gemv16` `x=64` stress `4.844e-04`, `gemm_f16_64_64_4` `2.068e-04`, GQA-3 prefill/decode, fused boundary ops, `DoryStreamRouter`, XML tool calls, `turn1->turn2` trim & `medium_effort` prefix invariance; **7/7 bit-exact** cached vs `--no-prefix-cache` (`chunk=8`), **3/3 NIAH** (`32K`), zero NaN/Inf (`--nfcheck`) | `./build-q4-metal/dory_parity` (**27/27 ALL PASS**) |

**Lossless vs. REAP 16.5% (`Qwen4-35B-A3B`):**
- **Lossless (`12.7 GB` arena, `HC_MMA=2`)** keeps all `10,240/10,240` experts unpruned with FP32 HC tiles/accumulation (`~16.5 GB` footprint, `135.3 tok/s` suite mean / `102.6 tok/s` reasoning). Recommended default on 24 GB Macs.
- **REAP 16.5% (`10.6 GB` arena, `HC_MMA=1`)** saves `~2.0 GB` RAM (`~14.5 GB` footprint, `136.8 tok/s` suite mean, `3/3 PASS`) by pruning the 16.5% least-routed experts (different token trajectory than the unpruned checkpoint).

### Verification Commands

```bash
# Full verification suite (build, moe_tile_grid_test, runtime_hello, cvec_parity, Python tests, presets, hygiene):
./scripts/verify_metal.sh

# NemoChonk-Nano-95B kernel parity (124 tests against fp64 references):
./build-q4-metal/nc_parity

# Muse-Glimmer-1.5-30B + DFlash-2 kernel & ATEM parity (41 tests):
./build-q4-metal/muse_parity

# Dory2.0-4B kernel, tokenizer & prefix-invariance parity (27 tests):
./build-q4-metal/dory_parity

# Qwen4 kernel parity against double-precision CPU references:
GR_Q8=1 GR_MMA=4 ./build-q4-metal/gr_parity
./build-q4-metal/mma_parity
./build-q4-metal/mma_parity --fast
for t in IQ3_S IQ3_XXS IQ2_S IQ2_XS IQ2_XXS IQ1_M; do
  EXPERT_F16=1 QUANT_CTAB=1 ./build-q4-metal/expert_parity --gu $t --dn $t --ntok 8
done
```

### CI & Automated Releases (GitHub Actions on `macos-26`)
- [`.github/workflows/metal-ci.yml`](.github/workflows/metal-ci.yml) — path-filtered CI on `main` & PRs with `metal-cpp` + `ccache` caching, compiling `q4_lite` `strata` + parity targets and running host C++/Python/preset/packaging checks.
- [`.github/workflows/metal-release.yml`](.github/workflows/metal-release.yml) — builds and publishes standalone `macos-arm64-metal4` tarballs + Python wheels + SHA-256 automatically when pushing a version tag (`git tag vX.Y.Z-metal.1 && git push origin vX.Y.Z-metal.1`) or via manual `workflow_dispatch`.

</details>

---

## License & Credits

Licensed under the **MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Forked from **[qoder3/Strata](https://github.com/qoder3/Strata)**, built on **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.28`, [README.upstream.md](README.upstream.md)).
Agentic QA fixtures in `terminal/strata_agent/qa/` are adapted from **[antirez/ds4](https://github.com/antirez/ds4)** under the MIT License ([LICENSE-ds4](terminal/strata_agent/qa/LICENSE-ds4)).
