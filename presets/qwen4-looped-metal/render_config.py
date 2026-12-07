#!/usr/bin/env python3
"""Generate a portable Strata Metal config.json for Qwen4-35B-A3B UD-IQ4_XS + Looped v4 T=3."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def detect_ram_gib() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(out) / (1024 ** 3)
    except Exception:
        return 24.0


def default_arena_gb(ram_gib: float) -> str:
    if ram_gib >= 60:
        return "16.5"
    if ram_gib >= 44:
        return "15.5"
    if ram_gib >= 30:
        return "11.5"
    if ram_gib >= 22:
        return "7.2"
    return "3.5"


def default_prompt_chunk(ram_gib: float) -> str:
    return "4096" if ram_gib >= 44 else "2048"


def default_spill_mib(ram_gib: float) -> int:
    return 12288 if ram_gib >= 44 else 6144


def default_conv_cache_mib(ram_gib: float) -> int:
    return 3072 if ram_gib >= 44 else 1536


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Strata Metal config.json for Qwen4-35B-A3B Looped v4 T=3")
    ap.add_argument("--repo-root", required=True, help="Path to Strata fork checkout")
    ap.add_argument("--data-dir", required=True, help="Directory holding trunk40.gguf, pack/, PLE, loop adapter, spill/")
    ap.add_argument("--out", required=True, help="Output config.json path")
    ap.add_argument("--binary", default="", help="Override path to strata binary (default: <repo>/build-q4-metal/strata)")
    ap.add_argument("--trunk", default="", help="Override path to trunk40.gguf")
    ap.add_argument("--ple", default="", help="Override path to Qwen4-35B-A3B-PLE-Q4.gguf")
    ap.add_argument("--loop-adapter", default="", help="Override path to loop_adapter_mlx.safetensors")
    ap.add_argument("--profile", default="", help="Override path to routing profile .bin")
    ap.add_argument("--port", type=int, default=10101)
    ap.add_argument("--max-context", type=int, default=262144)
    ap.add_argument("--arena-gb", default="", help="Expert arena size in GB (default: auto by RAM)")
    ap.add_argument("--prompt-chunk", default="", help="Prefill chunk size (default: 2048 on <=36GB, 4096 on >=48GB)")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--cvec", default="", help="Optional runtime uncensoring control vector .gguf (--cvec-mode project)")
    ap.add_argument("--no-loop", action="store_true", help="Disable Looped v4 T=3 (run stock 40-layer T=1)")
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    data = Path(args.data_dir).resolve()
    binary = Path(args.binary).resolve() if args.binary else repo / "build-q4-metal" / "strata"
    trunk = Path(args.trunk).resolve() if args.trunk else data / "trunk40.gguf"
    pack = data / "pack"
    ple = Path(args.ple).resolve() if args.ple else data / "Qwen4-35B-A3B-PLE-Q4.gguf"
    loop_adapter = Path(args.loop_adapter).resolve() if args.loop_adapter else data / "loop_adapter_mlx.safetensors"
    profile = Path(args.profile).resolve() if args.profile else data / "profile.bin"
    spill_dir = data / "spill"
    log_path = data / "logs" / "strata.log"

    ram_gib = detect_ram_gib()
    arena_gb = args.arena_gb or default_arena_gb(ram_gib)
    prompt_chunk = args.prompt_chunk or default_prompt_chunk(ram_gib)
    conv_mib = default_conv_cache_mib(ram_gib)
    spill_mib = default_spill_mib(ram_gib)

    engine_args = [
        "--pack", str(pack),
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(ple),
    ]
    if profile.exists() or args.profile:
        engine_args += ["--expert-profile", str(profile)]
    engine_args += [
        "--expert-cache", "64",
        "--mmap-experts",
        "--prefill", "auto",
        "--spec", "2",
        "--max-context", str(args.max_context),
        "--prompt-cache-root", "1024",
        "--prompt-cache-spread",
        "--conversation-cache-mib", str(conv_mib),
        "--conversation-cache-slots", "2",
        "--conversation-cache-min-tokens", "512",
        "--conversation-cache-min-free-mib", "384",
        "--conversation-spill-dir", str(spill_dir),
        "--conversation-spill-mib", str(spill_mib),
        "--conversation-spill-persist",
    ]
    if not args.no_loop:
        engine_args += [
            "--loop-adapter", str(loop_adapter),
            "--loop-passes", "3",
        ]
    cvec = Path(args.cvec).resolve() if args.cvec else None
    if cvec is not None:
        engine_args += [
            "--control-vector-scaled", f"{cvec}:1.0",
            "--cvec-mode", "project",
            "--control-vector-layer-range", "1", "39",
        ]

    env = {
        "STRATA_METAL_STREAM": "1",
        "STRATA_HC_Q8": "0",
        "STRATA_PREFILL_CPU_SHARE": "0",
        "STRATA_METAL_KV_V4": "1",
        "STRATA_METAL_ARENA_GB": str(arena_gb),
        "STRATA_METAL_WIRE_ARENA": "1",
        "STRATA_METAL_PREFETCH": "0",
        "STRATA_METAL_SPLIT_MOE": "1",
        "STRATA_METAL_F16": "1",
        "STRATA_METAL_SEG_FILL": "cut",
        "STRATA_METAL_PROMPT_STANDALONE": "1",
        "STRATA_METAL_PROMPT_CHUNK": str(prompt_chunk),
        "STRATA_METAL_GDN_SCANF": "1",
        "STRATA_CACHE_MESSAGE_BOUNDARY": "1",
    }
    if profile.exists() or args.profile:
        env["STRATA_METAL_EXPERT_PROFILE"] = str(profile)

    cfg = {
        "exe": str(binary),
        "args": engine_args,
        "cwd": str(repo),
        "tokenizer": str(pack / "tokenizer"),
        "model_name": "Qwen4-35B-A3B-UD-IQ4_XS",
        "arch": "qwen4exp_q4_lite",
        "backend": "metal",
        "drafting": "off",
        "lib_dirs": [],
        "env": env,
        "loop_direct_t1": False,
        "effort": args.effort,
        "port": args.port,
        "log": str(log_path),
    }
    if not args.no_loop:
        cfg["qwen4_loop"] = str(loop_adapter)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    print(
        f"Wrote {out_path} "
        f"(RAM={ram_gib:.0f} GiB -> arena={arena_gb} GB, chunk={prompt_chunk}, "
        f"ctx={args.max_context}, loop={'OFF' if args.no_loop else 'v4 T=3'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
