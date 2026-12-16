"""OMK entry point (`python -m strata_metal`) wrapping Strata Metal and serve.server."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_TERMINAL_DIR = _PACKAGE_DIR.parent
_REPO_ROOT = _TERMINAL_DIR.parent


def _ensure_import_paths() -> None:
    """Ensure local terminal/ and terminal/tools/ are importable in source checkouts."""
    for cand in (_TERMINAL_DIR, _TERMINAL_DIR / "tools"):
        if cand.is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)


def _detect_apple_gen() -> int:
    """Return Apple Silicon M-series generation (1 for M1, 2 for M2, 4 for M4, etc.), or 0 if unknown."""
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        for tok in brand.split():
            if len(tok) >= 2 and tok[0] == "M" and tok[1:].isdigit():
                return int(tok[1:])
    except Exception:
        pass
    return 0


def default_cache_dir() -> Path:
    """Return a writable cache directory outside the read-only kit folder."""
    home = os.environ.get("HOME")
    if home:
        return Path(home) / "Library" / "Caches" / "strata-metal" / "omk"
    return Path(tempfile.gettempdir()) / "strata-metal-omk"


def resolve_strata_binary(override: str | None = None) -> Path:
    """Locate the native `strata` executable (wheel-bundled binary first, then local build)."""
    if override:
        return Path(override).expanduser().resolve()
    bundled = _PACKAGE_DIR / "bin" / "strata"
    if bundled.is_file():
        return bundled
    local = _REPO_ROOT / "build-q4-metal" / "strata"
    if local.is_file():
        return local
    return bundled


def _ensure_executable(path: Path) -> None:
    if not path.is_file():
        return
    try:
        mode = path.stat().st_mode
        if (mode & 0o111) != 0o111:
            os.chmod(path, mode | 0o755)
    except OSError:
        pass


def _resolve_model_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """Resolve (model_dir, trunk_gguf) from --weights and/or --model-dir."""
    if args.weights:
        w = Path(args.weights).expanduser().resolve()
        if w.is_dir():
            model_dir = w
            trunk = model_dir / "trunk40.gguf"
        else:
            model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else w.parent
            trunk = w
    elif args.model_dir:
        model_dir = Path(args.model_dir).expanduser().resolve()
        trunk = model_dir / "trunk40.gguf"
    else:
        raise ValueError("either --weights or --model-dir is required unless --mock is set")
    return model_dir, trunk


def _first_existing(*candidates: Path) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for `python -m strata_metal`."""
    ap = argparse.ArgumentParser(
        prog="python -m strata_metal",
        description="Launch Strata Metal OpenAI-compatible HTTP server for an OMK kit.",
    )
    ap.add_argument("--mock", action="store_true", help="Run serve.server in mock mode for packaging/HTTP smoke tests")

    # Model paths
    ap.add_argument("--weights", default="", help="Path to trunk40.gguf or model folder")
    ap.add_argument("--model-dir", default="", help="Model directory (defaults to parent of --weights)")
    ap.add_argument("--pack", default="", help="Path to Strata pack directory (default: <model_dir>/pack)")
    ap.add_argument("--tokenizer", default="", help="Path to tokenizer directory (default: <pack>/tokenizer)")
    ap.add_argument("--ple", default="", help="Path to PLE GGUF (default: auto-detect in model_dir)")
    ap.add_argument("--draft", default="", help="Path to DFlash 2 .pack file")
    ap.add_argument("--draft-vocab", default="", help="Path to DFlash 2 draft vocab .bin")
    ap.add_argument("--expert-profile", default="", help="Path to expert-profile .bin")
    ap.add_argument("--mmproj", default="", help="Optional multimodal projector path")
    ap.add_argument("--loop-adapter", default="", help="Optional looped adapter .safetensors")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS", help="Served model name")

    # Server
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8095, help="Bind port (default: 8095)")
    ap.add_argument("--context", type=int, default=131072, help="Maximum context length (default: 131072)")
    ap.add_argument("--cache-dir", default="", help="Writable directory for logs/configs/spill (never inside kit)")
    ap.add_argument("--strata-bin", default="", help="Override path to native strata binary")

    # Metal & engine tuning (mapped to strata args and child env)
    ap.add_argument("--arena-gb", default="12.7", help="Expert arena size in GB (default: 12.7)")
    ap.add_argument("--wire-arena", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--f16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--hc-mma", default="2", choices=["0", "1", "2", "auto"])
    ap.add_argument("--dense-mma", type=int, default=1, choices=[0, 1])
    ap.add_argument("--moe-f16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seg-fill", default="off", choices=["off", "cut"])
    ap.add_argument("--split-moe", type=int, default=1, choices=[0, 1])
    ap.add_argument("--kv-k4", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--idx-fp16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--kv-ssd", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--kv-hot-k", type=int, default=64)
    ap.add_argument("--kv-hot-nocut", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--prompt-chunk", type=int, default=2048)
    ap.add_argument("--expert-cache", type=int, default=64)
    ap.add_argument("--spec", type=int, default=8)
    ap.add_argument("--draft-conf", type=float, default=0.35)
    ap.add_argument("--draft-tap", default="block-input")
    ap.add_argument("--loop-passes", type=int, default=1)
    ap.add_argument("--loop-adaptive", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--prefill-tail", type=int, default=0)
    ap.add_argument("--conv-cache-mib", type=int, default=1024)
    ap.add_argument("--spill-mib", type=int, default=0)
    return ap


def build_config(args: argparse.Namespace) -> dict:
    """Build the serve.server JSON configuration dictionary from parsed CLI arguments."""
    model_dir, trunk = _resolve_model_paths(args)
    pack = Path(args.pack).expanduser().resolve() if args.pack else model_dir / "pack"
    tokenizer = Path(args.tokenizer).expanduser().resolve() if args.tokenizer else pack / "tokenizer"
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else default_cache_dir()
    log_dir = cache_dir / "logs"
    spill_dir = cache_dir / "spill"
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.spill_mib > 0:
        spill_dir.mkdir(parents=True, exist_ok=True)

    exe = resolve_strata_binary(args.strata_bin or None)
    _ensure_executable(exe)

    ple = (
        Path(args.ple).expanduser().resolve()
        if args.ple
        else _first_existing(model_dir / "Qwen4-35B-A3B-PLE-Q4.gguf")
    )
    profile = (
        Path(args.expert_profile).expanduser().resolve()
        if args.expert_profile
        else _first_existing(model_dir / "expert-profile-en-code-ru.bin")
    )
    draft = Path(args.draft).expanduser().resolve() if args.draft else None
    draft_vocab = (
        Path(args.draft_vocab).expanduser().resolve()
        if args.draft_vocab
        else _first_existing(
            model_dir / "draft_vocab_en_code_ru_85k.bin",
            model_dir / "vocabs" / "draft_vocab_en_code_ru_85k.bin",
        )
    )
    loop_adapter = (
        Path(args.loop_adapter).expanduser().resolve()
        if args.loop_adapter
        else None
    )

    engine_args: list[str] = [
        "--pack", str(pack),
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
    ]
    if ple is not None:
        engine_args += ["--ple-gguf", str(ple)]
    if profile is not None:
        engine_args += ["--expert-profile", str(profile)]
    engine_args += [
        "--expert-cache", str(args.expert_cache),
        "--mmap-experts",
        "--prefill", "auto",
    ]

    user_args: list[str] = []
    if draft is not None:
        engine_args += [
            "--draft", "dflash2",
            "--draft-model", str(draft),
            "--draft-tap", args.draft_tap,
            "--draft-fallback", "none",
        ]
        if draft_vocab is not None:
            engine_args += ["--mtp-draft-vocab", str(draft_vocab)]
        engine_args += ["--spec", str(args.spec), "--draft-conf", f"{args.draft_conf:g}"]
        user_args += ["--spec", str(args.spec), "--draft-conf", f"{args.draft_conf:g}", "--draft-tap", args.draft_tap]
        if draft_vocab is not None:
            user_args += ["--mtp-draft-vocab", str(draft_vocab)]

    engine_args += [
        "--max-context", str(args.context),
        "--prompt-cache-root", "1024",
        "--prompt-cache-spread",
        "--conversation-cache-mib", str(args.conv_cache_mib),
        "--conversation-cache-slots", "2",
        "--conversation-cache-min-tokens", "512",
        "--conversation-cache-min-free-mib", "384",
    ]
    if args.spill_mib > 0:
        engine_args += [
            "--conversation-spill-dir", str(spill_dir),
            "--conversation-spill-mib", str(args.spill_mib),
            "--conversation-spill-persist",
        ]

    if args.loop_passes > 1:
        if loop_adapter is not None:
            engine_args += ["--loop-adapter", str(loop_adapter)]
        engine_args += ["--loop-passes", str(args.loop_passes), "--loop-coda", "universal"]

    hc_mma = args.hc_mma
    if hc_mma == "auto":
        gen = _detect_apple_gen()
        hc_mma = "1" if 0 < gen <= 2 else "2"

    env: dict[str, str] = {
        "STRATA_METAL_STREAM": "1",
        "STRATA_HC_Q8": "0",
        "STRATA_PREFILL_CPU_SHARE": "0",
        "STRATA_METAL_KV_V4": "0",
        "STRATA_METAL_KV_K4": "1" if args.kv_k4 else "0",
        "STRATA_METAL_IDX_FP16": "1" if args.idx_fp16 else "0",
        "STRATA_METAL_ARENA_GB": str(args.arena_gb),
        "STRATA_METAL_WIRE_ARENA": "1" if args.wire_arena else "0",
        "STRATA_METAL_PREFETCH": "0",
        "STRATA_METAL_SPLIT_MOE": str(args.split_moe),
        "STRATA_METAL_F16": "1" if args.f16 else "0",
        "STRATA_METAL_SEG_FILL": args.seg_fill,
        "STRATA_METAL_PROMPT_STANDALONE": "1",
        "STRATA_METAL_PROMPT_CHUNK": str(args.prompt_chunk),
        "STRATA_METAL_GDN_SCANF": "1",
        "STRATA_CACHE_MESSAGE_BOUNDARY": "1",
        "STRATA_METAL_HC_MMA": hc_mma,
        "STRATA_METAL_DENSE_MMA": str(args.dense_mma),
        "STRATA_METAL_MOE_F16": "1" if args.moe_f16 else "0",
        "STRATA_METAL_MOE_OPT": "1",
        "STRATA_METAL_XPREP_OPT": "1",
        "STRATA_METAL_FLAT": "1",
        "STRATA_METAL_DENSE_OPT": "1",
        "STRATA_METAL_CACHE": "1",
    }
    if args.kv_ssd:
        env["STRATA_METAL_KV_SSD"] = "1"
        env["STRATA_METAL_KV_HOT_K"] = str(max(8, args.kv_hot_k))
        env["STRATA_METAL_KV_SSD_CACHE"] = "1"
        env["STRATA_METAL_KV_HOT_NOCUT"] = "1" if args.kv_hot_nocut else "0"
    if profile is not None:
        env["STRATA_METAL_EXPERT_PROFILE"] = str(profile)
    if args.loop_passes > 1 and args.loop_adaptive:
        env["STRATA_METAL_LOOP_ADAPTIVE"] = "1"
    if args.loop_passes > 1 and args.prefill_tail > 0:
        env["STRATA_METAL_LOOP_PREFILL_TAIL"] = str(args.prefill_tail)

    cfg: dict = {
        "exe": str(exe),
        "args": engine_args,
        "cwd": str(cache_dir),
        "arch": "qwen4exp",
        "tokenizer": str(tokenizer),
        "model_name": args.model_name,
        "backend": "metal",
        "drafting": "dflash2" if draft is not None else "off",
        "lib_dirs": [],
        "sampling": {"experimental_speed_projection": True},
        "env": env,
        "log": str(log_dir / "strata-metal.log"),
        "host": args.host,
        "port": args.port,
    }
    if draft is not None:
        cfg["dflash2"] = {"pack": str(draft), "tap": args.draft_tap}
        cfg["user_args"] = user_args
    return cfg


def main(argv: list[str] | None = None) -> int:
    """Entry point for `python -m strata_metal`."""
    _ensure_import_paths()
    os.environ["STRATA_NO_PRESET"] = "1"

    parser = build_parser()
    args = parser.parse_args(argv)

    from serve import server as serve_server

    if args.mock:
        return serve_server.main(
            [
                "--engine", "mock",
                "--host", args.host,
                "--port", str(args.port),
                "--no-api-key",
                "--offline",
            ]
        )

    cfg = build_config(args)
    cache_dir = Path(cfg["cwd"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="strata-omk-", suffix=".json", dir=str(cache_dir))
    cfg_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2)
        return serve_server.main(
            [
                "--engine", "strata",
                "--config", str(cfg_path),
                "--host", args.host,
                "--port", str(args.port),
                "--no-api-key",
                "--offline",
            ]
        )
    finally:
        cfg_path.unlink(missing_ok=True)
        cfg_path.with_suffix(".shared-settings.json").unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
