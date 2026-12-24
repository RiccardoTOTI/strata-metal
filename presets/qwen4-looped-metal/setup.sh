#!/usr/bin/env bash
# Portable one-command installer for Qwen4-35B-A3B UD-IQ4_XS + Looped v4 (T=3) on Strata Metal (Apple Silicon, macOS 26+).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Official pinned sources
METAL_CPP_URL="https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip"
METAL_CPP_SHA256="4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4"

GGUF_SHARD1_URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
GGUF_SHARD1_SHA256="9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
PLE_Q4_URL="https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q4.gguf"
PLE_Q4_SHA256="2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60"
LOOP_ADAPTER_URL="https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/main/mlx/default_t3/loop_adapter_mlx.safetensors"
LOOP_ADAPTER_SHA256="48a982575a45f3da3a5afb3845418cf8ba154d68e696b377ee6262486d498d66"
CVEC_URL="https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/resolve/main/qwen4-35b-a3b-cvec-nht.gguf"
CVEC_SHA256="71a74c303acf736f3b8c04938e124d55dc50465afdefa0a04d90c9c752121c55"

DATA_DIR="$REPO_ROOT/models/qwen4-looped-iq4xs"
PORT="10101"
ARENA_GB=""
PROMPT_CHUNK=""
MAX_CONTEXT="262144"
EFFORT="low"
UNCENSORED=0
SKIP_BUILD=0
SKIP_DOWNLOAD=0
SKIP_STRX=0
VERIFY_STRX=1
DRY_RUN=0
EXISTING_GGUF=""
EXISTING_PLE=""
EXISTING_LOOP=""
EXISTING_CVEC=""
EXISTING_PROFILE=""

usage() {
  cat <<EOF
Usage: $0 [options]

Builds Strata Metal (q4_lite) and prepares Qwen4-35B-A3B UD-IQ4_XS + Looped v4 (T=3)
with STRX single-read SSD streaming, Split-MoE overlap, F16 decode, v2-r4/SIMD-QSA/FP32-loop
prefill, 256K K8V4 context, and persistent SSD conversation caching.

Options:
  --data-dir <DIR>       Model & runtime artifact directory (default: <repo>/models/qwen4-looped-iq4xs)
  --port <PORT>          HTTP API port (default: 10101)
  --arena-gb <GB>        Expert arena size in GB (default: auto by unified RAM; 7.2 on 24 GB Mac)
  --prompt-chunk <N>     Prefill chunk tokens (default: 2048 on <=36 GB, 4096 on >=48 GB)
  --max-context <N>      Max context window (default: 262144)
  --effort <level>       Default reasoning effort: low | medium | high (default: low)
  --existing-gguf <FILE> Reuse an already-downloaded UD-IQ4_XS shard 1 GGUF (symlinked)
  --existing-ple <FILE>  Reuse an already-downloaded Qwen4-35B-A3B-PLE-Q4.gguf (symlinked)
  --existing-loop <FILE> Reuse an already-downloaded loop_adapter_mlx.safetensors (symlinked)
  --uncensored           Enable runtime uncensoring via qwen4-35b-a3b-cvec-nht.gguf (316 KB, weights untouched)
  --existing-cvec <FILE> Reuse an already-downloaded qwen4-35b-a3b-cvec-nht.gguf (implies --uncensored)
  --profile <FILE>       Custom STRP expert routing profile (default: bundled default-profile.bin)
  --skip-build           Reuse existing build-q4-metal/strata binary
  --skip-download        Do not download missing model weights (expect files in --data-dir or --existing-*)
  --skip-strx            Skip building trunk40.gguf.experts (STRX layout; not recommended)
  --no-verify            Skip SHA-256 verification after building trunk40.gguf.experts
  --dry-run              Print planned actions without writing files or downloading
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)      DATA_DIR="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --arena-gb)      ARENA_GB="$2"; shift 2 ;;
    --prompt-chunk)  PROMPT_CHUNK="$2"; shift 2 ;;
    --max-context)   MAX_CONTEXT="$2"; shift 2 ;;
    --effort)        EFFORT="$2"; shift 2 ;;
    --existing-gguf) EXISTING_GGUF="$2"; shift 2 ;;
    --existing-ple)  EXISTING_PLE="$2"; shift 2 ;;
    --existing-loop) EXISTING_LOOP="$2"; shift 2 ;;
    --uncensored)    UNCENSORED=1; shift ;;
    --existing-cvec) EXISTING_CVEC="$2"; UNCENSORED=1; shift 2 ;;
    --profile)       EXISTING_PROFILE="$2"; shift 2 ;;
    --skip-build)    SKIP_BUILD=1; shift ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-strx)     SKIP_STRX=1; shift ;;
    --no-verify)     VERIFY_STRX=0; shift ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

log() { printf '\033[1;36m[strata-setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[strata-setup]\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31m[strata-setup]\033[0m ERROR: %s\n' "$*" >&2; exit 1; }

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  [dry-run] %q' "$1"
    shift
    for a in "$@"; do printf ' %q' "$a"; done
    printf '\n'
  else
    "$@"
  fi
}

# 1. Host checks
[[ "$(uname -s)" == "Darwin" ]] || die "This preset targets Apple Silicon macOS (Metal 4)."
[[ "$(uname -m)" == "arm64" ]]  || die "Apple Silicon (arm64) is required."

MACOS_VER="$(sw_vers -productVersion)"
MACOS_MAJOR="${MACOS_VER%%.*}"
RAM_BYTES="$(sysctl -n hw.memsize)"
RAM_GIB="$((RAM_BYTES / 1073741824))"
NCPUS="$(sysctl -n hw.ncpu)"

log "Host: macOS ${MACOS_VER} (arm64), ${RAM_GIB} GiB unified memory, ${NCPUS} CPU cores"
if [[ "$MACOS_MAJOR" -lt 26 ]]; then
  warn "macOS ${MACOS_VER} detected. Metal 4 (MetalPerformancePrimitives matmul2d) requires macOS 26+."
fi
command -v clang++ >/dev/null 2>&1 || die "Xcode Command Line Tools not found. Run: xcode-select --install"
command -v python3 >/dev/null 2>&1 || die "python3 not found."

# Prefer Python >= 3.10
PYTHON_BIN="$(command -v python3)"
for cand in python3.13 python3.12 python3.11 python3.10; do
  if command -v "$cand" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$cand")"
    break
  fi
done
PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || \
  die "Python >= 3.10 required (found ${PY_VER} at ${PYTHON_BIN}). Install via Homebrew: brew install python@3.12"
log "Python: ${PYTHON_BIN} (${PY_VER})"

# 2. Virtual environment
VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  log "Creating Python virtualenv at $VENV_DIR"
  run_cmd "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
pip_install() {
  if "$VENV_PY" -m pip --version >/dev/null 2>&1; then
    "$VENV_PY" -m pip install -q "$@"
  elif command -v uv >/dev/null 2>&1; then
    uv pip install -q --python "$VENV_PY" "$@"
  else
    "$VENV_PY" -m ensurepip --upgrade >/dev/null 2>&1 || die "Neither pip nor uv available for $VENV_PY"
    "$VENV_PY" -m pip install -q "$@"
  fi
}
log "Ensuring runtime Python dependencies (terminal/requirements.txt)"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] $VENV_PY -m pip install -q -r $REPO_ROOT/terminal/requirements.txt"
elif ! "$VENV_PY" -c "import numpy, jinja2, regex, yaml, tqdm, requests, psutil, zstandard" >/dev/null 2>&1; then
  pip_install -r "$REPO_ROOT/terminal/requirements.txt"
fi

# Ensure cmake is available (use system cmake or install via requirements-build.txt)
CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "$CMAKE_BIN" ]]; then
  if [[ -x "$VENV_DIR/bin/cmake" ]]; then
    CMAKE_BIN="$VENV_DIR/bin/cmake"
  else
    log "Installing cmake/ninja into $VENV_DIR (terminal/requirements-build.txt)"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "  [dry-run] pip_install -r $REPO_ROOT/terminal/requirements-build.txt"
    else
      pip_install -r "$REPO_ROOT/terminal/requirements-build.txt"
    fi
    CMAKE_BIN="$VENV_DIR/bin/cmake"
  fi
fi

# 3. Apple metal-cpp headers (pinned SHA-256)
METAL_CPP_ROOT="$REPO_ROOT/metal-cpp-dl"
METAL_CPP_DIR="$METAL_CPP_ROOT/metal-cpp"
if [[ "$SKIP_BUILD" -eq 0 && ! -f "$METAL_CPP_DIR/Metal/Metal.hpp" ]]; then
  log "Downloading Apple metal-cpp headers (pinned SHA-256)"
  run_cmd mkdir -p "$METAL_CPP_ROOT"
  ZIP_PATH="$METAL_CPP_ROOT/metal-cpp_26.zip"
  run_cmd curl -fL --retry 3 -o "$ZIP_PATH" "$METAL_CPP_URL"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    GOT_SHA="$(shasum -a 256 "$ZIP_PATH" | awk '{print $1}')"
    [[ "$GOT_SHA" == "$METAL_CPP_SHA256" ]] || die "metal-cpp SHA-256 mismatch: expected $METAL_CPP_SHA256, got $GOT_SHA"
    unzip -q -o "$ZIP_PATH" -d "$METAL_CPP_ROOT"
    rm -f "$ZIP_PATH"
  fi
fi

# 4. Build Strata Metal binary (q4_lite geometry)
BUILD_DIR="$REPO_ROOT/build-q4-metal"
BINARY="$BUILD_DIR/strata"
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  log "Configuring & building Strata Metal engine (q4_lite) -> $BINARY"
  run_cmd "$CMAKE_BIN" -S "$REPO_ROOT/engine/metal" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_METAL_ENGINE=ON \
    -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_OWN_CPU_QUANT=ON \
    -DSTRATA_BUILD_TESTS=OFF \
    -DMETAL_CPP_DIR="$METAL_CPP_DIR"
  run_cmd "$CMAKE_BIN" --build "$BUILD_DIR" --target strata -j"$NCPUS"
else
  [[ "$DRY_RUN" -eq 1 || -x "$BINARY" ]] || die "--skip-build given, but $BINARY does not exist."
  log "Reusing existing binary: $BINARY"
fi

# 5. Prepare data directory & acquire model files
run_cmd mkdir -p "$DATA_DIR/logs" "$DATA_DIR/spill"

SHARD1="$DATA_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE_FILE="$DATA_DIR/Qwen4-35B-A3B-PLE-Q4.gguf"
LOOP_FILE="$DATA_DIR/loop_adapter_mlx.safetensors"
TRUNK_FILE="$DATA_DIR/trunk40.gguf"
STRX_FILE="$DATA_DIR/trunk40.gguf.experts"
PACK_DIR="$DATA_DIR/pack"
PROFILE_FILE="$DATA_DIR/profile.bin"

link_or_download() {
  local existing="$1" dest="$2" url="$3" label="$4" expected_sha="${5:-}"
  if [[ -n "$existing" ]]; then
    [[ "$DRY_RUN" -eq 1 || -f "$existing" ]] || die "$label not found at: $existing"
    local abs_src
    abs_src="$(cd "$(dirname "$existing")" && pwd)/$(basename "$existing")"
    if [[ "$abs_src" != "$dest" ]]; then
      log "Linking $label -> $dest"
      run_cmd ln -sf "$abs_src" "$dest"
    fi
    return 0
  fi
  if [[ -f "$dest" && -s "$dest" ]]; then
    log "Found existing $label: $dest"
    return 0
  fi
  if [[ "$SKIP_DOWNLOAD" -eq 1 ]]; then
    die "--skip-download set, but missing $label ($dest)"
  fi
  log "Downloading $label -> $dest (resumable)"
  run_cmd curl -fL -C - --retry 5 --retry-delay 3 -o "$dest.part" "$url"
  if [[ -n "$expected_sha" && "$DRY_RUN" -eq 0 ]]; then
    local got
    got="$(shasum -a 256 "$dest.part" | awk '{print $1}')"
    if [[ "$got" != "$expected_sha" ]]; then
      rm -f "$dest.part"  # otherwise the next curl -C - tries to resume it instead of fetching it again
      die "$label SHA-256 mismatch: expected $expected_sha, got $got (partial file removed, run setup again)"
    fi
  fi
  run_cmd mv "$dest.part" "$dest"
}

link_or_download "$EXISTING_GGUF" "$SHARD1"    "$GGUF_SHARD1_URL" "Qwen4-35B-A3B UD-IQ4_XS shard 1 (~19.9 GB)" "$GGUF_SHARD1_SHA256"
link_or_download "$EXISTING_PLE"  "$PLE_FILE"  "$PLE_Q4_URL"      "Qwen4-35B-A3B PLE-Q4 table (~11.5 GB)" "$PLE_Q4_SHA256"
link_or_download "$EXISTING_LOOP" "$LOOP_FILE" "$LOOP_ADAPTER_URL" "Looped v4 T=3 adapter (47 MB)" "$LOOP_ADAPTER_SHA256"
CVEC_FILE="$DATA_DIR/qwen4-35b-a3b-cvec-nht.gguf"
if [[ "$UNCENSORED" -eq 1 ]]; then
  link_or_download "$EXISTING_CVEC" "$CVEC_FILE" "$CVEC_URL" "Runtime uncensoring cvec-nht.gguf (316 KB)" "$CVEC_SHA256"
fi

# 6. Build trunk40.gguf (40-layer split-tensor view for Strata Metal)
if [[ ! -f "$TRUNK_FILE" ]]; then
  log "Building 40-layer trunk view -> $TRUNK_FILE (~19.9 GB, one-time)"
  run_cmd "$VENV_PY" "$REPO_ROOT/terminal/tools/qwen4_split_gguf.py" \
    --gguf "$SHARD1" --out "$TRUNK_FILE"
else
  log "Found existing trunk view: $TRUNK_FILE"
fi

# 7. Build pack/ (tokenizer + dense metadata + native_experts.txt)
if [[ ! -f "$PACK_DIR/native_experts.txt" || ! -f "$PACK_DIR/tokenizer/vocab.json" ]]; then
  log "Building Strata pack -> $PACK_DIR"
  run_cmd "$VENV_PY" "$REPO_ROOT/terminal/tools/iq_pack.py" \
    --gguf "$TRUNK_FILE" --out "$PACK_DIR" --compat-bf16
else
  log "Found existing pack: $PACK_DIR"
fi

# 8. Build STRX single-read SSD expert layout (trunk40.gguf.experts)
if [[ "$SKIP_STRX" -eq 0 ]]; then
  if [[ ! -f "$STRX_FILE" ]]; then
    log "Building STRX single-read expert file -> $STRX_FILE (~16.2 GB, one-time)"
    STRX_ARGS=(--gguf "$TRUNK_FILE" --out "$STRX_FILE")
    if [[ "$VERIFY_STRX" -eq 1 ]]; then STRX_ARGS+=(--verify); fi
    run_cmd "$VENV_PY" "$REPO_ROOT/engine/metal/tools/stream_experts.py" "${STRX_ARGS[@]}"
  else
    log "Found existing STRX expert file: $STRX_FILE"
  fi
fi

# 9. Install default Core-Weighted STRP routing profile
if [[ -n "$EXISTING_PROFILE" ]]; then
  log "Copying custom routing profile -> $PROFILE_FILE"
  run_cmd cp "$EXISTING_PROFILE" "$PROFILE_FILE"
elif [[ ! -f "$PROFILE_FILE" && -f "$SCRIPT_DIR/default-profile.bin" ]]; then
  log "Installing bundled Core-Weighted routing profile -> $PROFILE_FILE"
  run_cmd cp "$SCRIPT_DIR/default-profile.bin" "$PROFILE_FILE"
fi

# 10. Render portable config.json
CFG_OUT="$DATA_DIR/config.json"
RENDER_ARGS=(
  "$SCRIPT_DIR/render_config.py"
  --repo-root "$REPO_ROOT"
  --data-dir "$DATA_DIR"
  --out "$CFG_OUT"
  --port "$PORT"
  --max-context "$MAX_CONTEXT"
  --effort "$EFFORT"
)
[[ -n "$ARENA_GB" ]]     && RENDER_ARGS+=(--arena-gb "$ARENA_GB")
[[ -n "$PROMPT_CHUNK" ]] && RENDER_ARGS+=(--prompt-chunk "$PROMPT_CHUNK")
[[ "$UNCENSORED" -eq 1 ]] && RENDER_ARGS+=(--cvec "$CVEC_FILE")

log "Generating runtime config -> $CFG_OUT"
if [[ "$DRY_RUN" -eq 1 ]]; then
  run_cmd "$PYTHON_BIN" "${RENDER_ARGS[@]}"
else
  "$VENV_PY" "${RENDER_ARGS[@]}"
fi

log "Setup complete!"
cat <<EOF

Next steps:
  Start server:   $SCRIPT_DIR/run.sh start --data-dir "$DATA_DIR"
  Check status:   $SCRIPT_DIR/run.sh status --data-dir "$DATA_DIR"
  Stop server:    $SCRIPT_DIR/run.sh stop
  API endpoint:   http://127.0.0.1:${PORT}/v1
  Model ID:       Qwen4-35B-A3B-UD-IQ4_XS

Tip: After verifying trunk40.gguf + trunk40.gguf.experts work, you may optionally
remove the original shard 1 file ($SHARD1) to reclaim ~19.9 GB of disk space.
EOF
