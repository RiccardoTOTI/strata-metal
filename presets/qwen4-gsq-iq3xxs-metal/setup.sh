#!/usr/bin/env bash
# Portable setup script for Qwen4-35B-A3B GSQ-RCO-IQ3_XXS on Strata Metal (Apple Silicon, macOS 26+).
# Builds Strata Metal (q4_lite) + optional elastic CPU strata-vision, repacks experts to STRX,
# builds zero-CJK DFlash 2 draft vocab, installs REAP-calibrated routing profile, and renders
# portable configs for T=1, Looped T=2 Phase-Adaptive, and Looped T=3 Phase-Adaptive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

METAL_CPP_URL="https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip"
METAL_CPP_SHA256="4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4"

PLE_Q4_URL="https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q4.gguf"
LOOP_ADAPTER_URL="https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/main/mlx/default_t3/loop_adapter_mlx.safetensors"
LOOP_ADAPTER_SHA256="524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a"

DATA_DIR="$REPO_ROOT/models/qwen4-gsq-iq3xxs"
PORT="10101"
ARENA_GB=""
PROMPT_CHUNK=""
MAX_CONTEXT="262144"
REAP_MASK="none"
SKIP_BUILD=0
SKIP_VISION_BUILD=0
SKIP_DOWNLOAD=0
SKIP_STRX=0
VERIFY_STRX=1
DRY_RUN=0

EXISTING_GGUF=""
EXISTING_PLE=""
EXISTING_LOOP=""
EXISTING_DFLASH2=""
EXISTING_MMPROJ=""
EXISTING_CVEC=""

usage() {
  cat <<EOF
Usage: $0 [options]

Builds Strata Metal (q4_lite) + strata-vision and configures Qwen4-35B-A3B GSQ-RCO-IQ3_XXS
with FWHT-256 K4V4 256K KV cache, DFlash 2 zero-CJK 85k drafter, REAP-calibrated lossless
routing profile, and Phase-Adaptive Depth (T=3/T=2 inside <think> -> T=1 after </think>).

Options:
  --data-dir <DIR>         Model & artifact directory (default: <repo>/models/qwen4-gsq-iq3xxs)
  --port <PORT>            HTTP API port (default: 10101)
  --arena-gb <GB>          Override expert arena GB (default: auto by RAM & mode)
  --prompt-chunk <N>       Prefill chunk size (default: 2048 on <=36 GB, 4096 on >=48 GB)
  --max-context <N>        Max context length (default: 262144)
  --reap-mask <MODE>       REAP router mask: none (default, lossless) | 10 | 165 | <path>
  --existing-gguf <FILE>   Path to GSQ-RCO-IQ3_XXS shard 1 GGUF (symlinked into --data-dir)
  --existing-ple <FILE>    Path to Qwen4-35B-A3B-PLE-Q4.gguf (symlinked; downloaded if omitted)
  --existing-loop <FILE>   Path to loop_adapter_mlx.safetensors (symlinked; downloaded if omitted)
  --existing-dflash2 <F>   Path to dflash2-q4_0-sel4.pack (optional, enables DFlash 2)
  --existing-mmproj <FILE> Path to mmproj-F16.gguf (optional, enables elastic CPU Vision)
  --existing-cvec <FILE>   Path to qwen4-35b-a3b-cvec-nht.gguf (optional, enables cvec steering)
  --skip-build             Reuse existing build-q4-metal/strata
  --skip-vision-build      Skip building build-vision/bin/strata-vision
  --skip-download          Never download missing PLE / loop adapter
  --skip-strx              Skip building trunk40.gguf.experts (not recommended)
  --no-verify              Skip SHA-256 verification after building trunk40.gguf.experts
  --dry-run                Print planned commands without modifying files
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)         DATA_DIR="$2"; shift 2 ;;
    --port)             PORT="$2"; shift 2 ;;
    --arena-gb)         ARENA_GB="$2"; shift 2 ;;
    --prompt-chunk)     PROMPT_CHUNK="$2"; shift 2 ;;
    --max-context)      MAX_CONTEXT="$2"; shift 2 ;;
    --reap-mask)        REAP_MASK="$2"; shift 2 ;;
    --existing-gguf)    EXISTING_GGUF="$2"; shift 2 ;;
    --existing-ple)     EXISTING_PLE="$2"; shift 2 ;;
    --existing-loop)    EXISTING_LOOP="$2"; shift 2 ;;
    --existing-dflash2) EXISTING_DFLASH2="$2"; shift 2 ;;
    --existing-mmproj)  EXISTING_MMPROJ="$2"; shift 2 ;;
    --existing-cvec)    EXISTING_CVEC="$2"; shift 2 ;;
    --skip-build)       SKIP_BUILD=1; shift ;;
    --skip-vision-build) SKIP_VISION_BUILD=1; shift ;;
    --skip-download)    SKIP_DOWNLOAD=1; shift ;;
    --skip-strx)        SKIP_STRX=1; shift ;;
    --no-verify)        VERIFY_STRX=0; shift ;;
    --dry-run)          DRY_RUN=1; shift ;;
    -h|--help)          usage; exit 0 ;;
    *)                  echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

log()  { printf '\033[1;36m[strata-gsq-setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[strata-gsq-setup]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[strata-gsq-setup]\033[0m ERROR: %s\n' "$*" >&2; exit 1; }

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  [dry-run] %q' "$1"; shift
    for a in "$@"; do printf ' %q' "$a"; done
    printf '\n'
  else
    "$@"
  fi
}

[[ "$(uname -s)" == "Darwin" ]] || die "This preset targets Apple Silicon macOS (Metal 4)."
[[ "$(uname -m)" == "arm64" ]]  || die "Apple Silicon (arm64) is required."

MACOS_VER="$(sw_vers -productVersion)"
MACOS_MAJOR="${MACOS_VER%%.*}"
RAM_GIB="$(( $(sysctl -n hw.memsize) / 1073741824 ))"
NCPUS="$(sysctl -n hw.ncpu)"
log "Host: macOS ${MACOS_VER} (arm64), ${RAM_GIB} GiB unified memory, ${NCPUS} CPU cores"
[[ "$MACOS_MAJOR" -ge 26 ]] || warn "macOS ${MACOS_VER} detected; Metal 4 requires macOS 26+."
command -v clang++ >/dev/null 2>&1 || die "Xcode Command Line Tools missing. Run: xcode-select --install"

PYTHON_BIN="$(command -v python3 || true)"
for cand in python3.13 python3.12 python3.11 python3.10; do
  if command -v "$cand" >/dev/null 2>&1; then PYTHON_BIN="$(command -v "$cand")"; break; fi
done
[[ -n "$PYTHON_BIN" ]] || die "Python >= 3.10 required."
"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "Python >= 3.10 required."

# 1. Python virtualenv & CMake
VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  log "Creating virtualenv at $VENV_DIR"
  run_cmd "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] $VENV_PY -m pip install -q -r $REPO_ROOT/terminal/requirements.txt"
else
  "$VENV_PY" -m pip install -q --upgrade pip
  "$VENV_PY" -m pip install -q -r "$REPO_ROOT/terminal/requirements.txt"
fi

CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "$CMAKE_BIN" ]]; then
  if [[ -x "$VENV_DIR/bin/cmake" ]]; then
    CMAKE_BIN="$VENV_DIR/bin/cmake"
  else
    log "Installing cmake/ninja into $VENV_DIR"
    run_cmd "$VENV_PY" -m pip install -q -r "$REPO_ROOT/terminal/requirements-build.txt"
    CMAKE_BIN="$VENV_DIR/bin/cmake"
  fi
fi

# 2. Apple metal-cpp headers
METAL_CPP_ROOT="$REPO_ROOT/metal-cpp-dl"
METAL_CPP_DIR="$METAL_CPP_ROOT/metal-cpp"
if [[ "$SKIP_BUILD" -eq 0 && ! -f "$METAL_CPP_DIR/Metal/Metal.hpp" ]]; then
  log "Downloading Apple metal-cpp headers (pinned SHA-256)"
  run_cmd mkdir -p "$METAL_CPP_ROOT"
  ZIP_PATH="$METAL_CPP_ROOT/metal-cpp_26.zip"
  run_cmd curl -fL --retry 3 -o "$ZIP_PATH" "$METAL_CPP_URL"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    GOT_SHA="$(shasum -a 256 "$ZIP_PATH" | awk '{print $1}')"
    [[ "$GOT_SHA" == "$METAL_CPP_SHA256" ]] || die "metal-cpp SHA-256 mismatch: $GOT_SHA"
    unzip -q -o "$ZIP_PATH" -d "$METAL_CPP_ROOT"
    rm -f "$ZIP_PATH"
  fi
fi

# 3. Build Strata Metal (q4_lite) + optional elastic CPU strata-vision
BUILD_DIR="$REPO_ROOT/build-q4-metal"
BINARY="$BUILD_DIR/strata"
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  log "Building Strata Metal (q4_lite) -> $BINARY"
  run_cmd "$CMAKE_BIN" -S "$REPO_ROOT/engine" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_METAL_ENGINE=ON \
    -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_OWN_CPU_QUANT=ON \
    -DSTRATA_BUILD_TESTS=OFF \
    -DMETAL_CPP_DIR="$METAL_CPP_DIR"
  run_cmd "$CMAKE_BIN" --build "$BUILD_DIR" --target strata -j"$NCPUS"
else
  [[ "$DRY_RUN" -eq 1 || -x "$BINARY" ]] || die "--skip-build given, but $BINARY does not exist."
fi

VISION_BUILD_DIR="$REPO_ROOT/build-vision"
if [[ "$SKIP_VISION_BUILD" -eq 0 && -f "$REPO_ROOT/terminal/tools/vision/CMakeLists.txt" ]]; then
  log "Building elastic CPU Vision sidecar -> $VISION_BUILD_DIR/bin/strata-vision"
  run_cmd "$CMAKE_BIN" -S "$REPO_ROOT/terminal/tools/vision" -B "$VISION_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
  run_cmd "$CMAKE_BIN" --build "$VISION_BUILD_DIR" -j"$NCPUS"
fi

# 4. Prepare data directory & link/download model weights
run_cmd mkdir -p "$DATA_DIR/logs" "$DATA_DIR/spill" "$DATA_DIR/configs" "$DATA_DIR/vocabs" "$DATA_DIR/reap"

SHARD1="$DATA_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE_FILE="$DATA_DIR/Qwen4-35B-A3B-PLE-Q4.gguf"
LOOP_FILE="$DATA_DIR/loop_adapter_mlx.safetensors"
DFLASH2_FILE="$DATA_DIR/dflash2-q4_0-sel4.pack"
MMPROJ_FILE="$DATA_DIR/mmproj-F16.gguf"
CVEC_FILE="$DATA_DIR/qwen4-35b-a3b-cvec-nht.gguf"
TRUNK_FILE="$DATA_DIR/trunk40.gguf"
STRX_FILE="$DATA_DIR/trunk40.gguf.experts"
PACK_DIR="$DATA_DIR/pack"
PROFILE_FILE="$DATA_DIR/expert-profile-en-code-ru.bin"
DRAFT_VOCAB="$DATA_DIR/vocabs/draft_vocab_en_code_ru_85k.bin"

link_optional() {
  local src="$1" dest="$2" label="$3"
  if [[ -n "$src" ]]; then
    [[ "$DRY_RUN" -eq 1 || -f "$src" ]] || die "$label not found at: $src"
    local abs_src
    abs_src="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
    [[ "$abs_src" == "$dest" ]] || { log "Linking $label -> $dest"; run_cmd ln -sf "$abs_src" "$dest"; }
  fi
}

link_or_download() {
  local src="$1" dest="$2" url="$3" label="$4" sha="${5:-}"
  link_optional "$src" "$dest" "$label"
  [[ -n "$src" ]] && return 0
  if [[ -f "$dest" && -s "$dest" ]]; then log "Found existing $label: $dest"; return 0; fi
  [[ "$SKIP_DOWNLOAD" -eq 0 ]] || die "--skip-download set, but missing $label ($dest)"
  log "Downloading $label -> $dest"
  run_cmd curl -fL -C - --retry 5 --retry-delay 3 -o "$dest.part" "$url"
  run_cmd mv "$dest.part" "$dest"
  if [[ -n "$sha" && "$DRY_RUN" -eq 0 ]]; then
    local got
    got="$(shasum -a 256 "$dest" | awk '{print $1}')"
    [[ "$got" == "$sha" ]] || die "$label SHA-256 mismatch: $got"
  fi
}

link_optional "$EXISTING_GGUF"    "$SHARD1"       "GSQ-RCO-IQ3_XXS shard 1 GGUF"
link_optional "$EXISTING_DFLASH2" "$DFLASH2_FILE" "DFlash 2 pack"
link_optional "$EXISTING_MMPROJ"  "$MMPROJ_FILE"  "Vision mmproj-F16.gguf"
link_optional "$EXISTING_CVEC"    "$CVEC_FILE"    "Control vector cvec-nht.gguf"
link_or_download "$EXISTING_PLE"  "$PLE_FILE"  "$PLE_Q4_URL"      "Qwen4-35B-A3B PLE-Q4 table (~11.5 GB)"
link_or_download "$EXISTING_LOOP" "$LOOP_FILE" "$LOOP_ADAPTER_URL" "Looped v4 adapter (47 MB)" "$LOOP_ADAPTER_SHA256"

# 5. Build trunk40.gguf, pack/, STRX experts, and zero-CJK draft vocab
if [[ ! -f "$TRUNK_FILE" ]]; then
  [[ "$DRY_RUN" -eq 1 || -f "$SHARD1" ]] || die "Place GSQ-RCO-IQ3_XXS shard 1 at $SHARD1 (or pass --existing-gguf <FILE>)."
  log "Building 40-layer trunk view -> $TRUNK_FILE"
  run_cmd "$VENV_PY" "$REPO_ROOT/terminal/tools/qwen4_split_gguf.py" --gguf "$SHARD1" --out "$TRUNK_FILE"
else
  log "Found existing trunk view: $TRUNK_FILE"
fi

if [[ ! -f "$PACK_DIR/native_experts.txt" || ! -f "$PACK_DIR/tokenizer/vocab.json" ]]; then
  log "Building Strata pack -> $PACK_DIR"
  run_cmd "$VENV_PY" "$REPO_ROOT/terminal/tools/iq_pack.py" --gguf "$TRUNK_FILE" --out "$PACK_DIR" --compat-bf16
else
  log "Found existing pack: $PACK_DIR"
fi

if [[ "$SKIP_STRX" -eq 0 && ! -f "$STRX_FILE" ]]; then
  log "Building STRX single-read expert file -> $STRX_FILE (~11 GB, one-time)"
  STRX_ARGS=(--gguf "$TRUNK_FILE" --out "$STRX_FILE")
  [[ "$VERIFY_STRX" -eq 1 ]] && STRX_ARGS+=(--verify)
  run_cmd "$VENV_PY" "$REPO_ROOT/engine/metal/tools/stream_experts.py" "${STRX_ARGS[@]}"
fi

if [[ ! -f "$DRAFT_VOCAB" && ( "$DRY_RUN" -eq 1 || -f "$PACK_DIR/tokenizer/vocab.json" ) ]]; then
  log "Building zero-CJK EN+Code+RU DFlash 2 draft vocab -> $DRAFT_VOCAB"
  run_cmd "$VENV_PY" "$SCRIPT_DIR/build_draft_vocab.py" \
    --tokenizer-dir "$PACK_DIR/tokenizer" --out "$DRAFT_VOCAB"
fi

# 6. Install bundled REAP-calibrated lossless profile & optional masks
log "Installing REAP-calibrated lossless profile & opt-in masks"
run_cmd cp "$SCRIPT_DIR/expert-profile-en-code-ru.bin" "$PROFILE_FILE"
run_cmd cp "$SCRIPT_DIR/mask_reap_10.strm"  "$DATA_DIR/reap/mask_reap_10.strm"
run_cmd cp "$SCRIPT_DIR/mask_reap_165.strm" "$DATA_DIR/reap/mask_reap_165.strm"

# 7. Render portable configs for T=1, Looped T=2, and Looped T=3 Phase-Adaptive
for mode in t1 t2 t3; do
  OUT_CFG="$DATA_DIR/configs/config-${mode}.json"
  R_ARGS=(
    "$SCRIPT_DIR/render_config.py"
    --repo-root "$REPO_ROOT"
    --data-dir "$DATA_DIR"
    --out "$OUT_CFG"
    --mode "$mode"
    --port "$PORT"
    --max-context "$MAX_CONTEXT"
    --reap-mask "$REAP_MASK"
  )
  [[ -n "$ARENA_GB" ]]     && R_ARGS+=(--arena-gb "$ARENA_GB")
  [[ -n "$PROMPT_CHUNK" ]] && R_ARGS+=(--prompt-chunk "$PROMPT_CHUNK")
  if [[ "$DRY_RUN" -eq 1 ]]; then
    run_cmd "$PYTHON_BIN" "${R_ARGS[@]}"
  else
    "$VENV_PY" "${R_ARGS[@]}"
  fi
done

log "Setup complete!"
cat <<EOF

Next steps:
  Start T=1 lossless (~93-104 tok/s):
    $SCRIPT_DIR/run.sh start --mode t1 --data-dir "$DATA_DIR"

  Start Looped v4 T=3 Phase-Adaptive (72L <think> -> T=1 answer, ~83 tok/s):
    $SCRIPT_DIR/run.sh start --mode t3 --data-dir "$DATA_DIR"

  Status / logs / stop:
    $SCRIPT_DIR/run.sh status --data-dir "$DATA_DIR"
    $SCRIPT_DIR/run.sh logs   --mode t3 --data-dir "$DATA_DIR"
    $SCRIPT_DIR/run.sh stop
EOF
