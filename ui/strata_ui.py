#!/usr/bin/env python3
"""Minimal, zero-dependency local web control center for Strata-Metal.

Manages lifecycle, options, curated downloads, streaming test chat, logs, and
real-time telemetry (tok/s, KV context, DFlash, unified memory & swap) across:
  - Qwen4-35B-A3B (`strata` via `serve.server`, T=1 and Looped T=3)
  - NemoChonk-Nano-95B-A7B (`strata-nemochonk`)
  - Muse-Glimmer-1.5-30B (`strata-muse` + DFlash-2)
"""

from __future__ import annotations

import argparse
import collections
import copy
import ctypes
import hashlib
import http.server
import json
import os
import pathlib
import re
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Any, Callable

UI_VERSION = "0.1.0"
DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 8090
DEFAULT_API_PORT = 8080
MAX_HISTORY_SAMPLES = 120
MAX_LOG_LINES = 250
MAX_REQUEST_RECORDS = 60
POLL_INTERVAL_S = 1.0

_MUSE_REQ_RE = re.compile(
    r"strata-muse:\s*req\s+#(?P<id>\d+)\s+stream=(?P<stream>\d+)\s+"
    r"prompt=(?P<prompt>\d+)\s+\(cached=(?P<cached>\d+)\)\s+gen=(?P<gen>\d+)\s+"
    r"(?:aborted=(?P<aborted>\d+)\s+)?(?:tools=\d+\s+finish=(?P<finish>\S+)\s+)?"
    r"(?:effort=(?P<effort>\S+)\s+)?pref=(?P<pref>[0-9.]+)t/s\s+dec=(?P<dec>[0-9.]+)t/s"
)


def parse_muse_req_log_line(line: str, ts: float | None = None) -> dict[str, Any] | None:
    """Parse a `strata-muse: req #...` stderr line into a unified request record."""
    m = _MUSE_REQ_RE.search(line or "")
    if not m:
        return None
    req_num = m.group("id")
    aborted = m.group("aborted") == "1"
    finish = "aborted" if aborted else (m.group("finish") or "stop")
    return {
        "id": f"muse-{req_num}",
        "ts": round(ts if ts is not None else time.time(), 2),
        "engine": "muse",
        "source": "engine",
        "prompt_tokens": int(m.group("prompt")),
        "cached_tokens": int(m.group("cached")),
        "output_tokens": int(m.group("gen")),
        "ttft_s": None,
        "wall_s": None,
        "prefill_tok_s": round(float(m.group("pref")), 1),
        "decode_tok_s": round(float(m.group("dec")), 1),
        "finish": finish,
    }


def build_chat_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Build an OpenAI `/v1/chat/completions` streaming payload from a UI chat request."""
    raw_messages = body.get("messages")
    messages: list[dict[str, Any]] = []
    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip()
            if role not in ("system", "developer", "user", "assistant"):
                continue
            content = msg.get("content")
            if isinstance(content, (str, list)):
                messages.append({"role": role, "content": content})
    else:
        prompt = str(body.get("prompt", "")).strip()
        if prompt:
            messages = [{"role": "user", "content": prompt}]

    if not messages:
        raise ValueError("messages or prompt is required")

    system_prompt = str(body.get("system_prompt", "") or "").strip()
    if system_prompt and messages[0].get("role") not in ("system", "developer"):
        messages.insert(0, {"role": "system", "content": system_prompt})

    try:
        max_tokens = max(1, min(int(body.get("max_tokens", 512)), 16384))
    except (TypeError, ValueError):
        max_tokens = 512

    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }

    temp_raw = body.get("temperature")
    if temp_raw is not None and temp_raw != "" and temp_raw != "auto":
        try:
            payload["temperature"] = max(0.0, min(float(temp_raw), 2.0))
        except (TypeError, ValueError):
            pass

    thinking = str(body.get("thinking", "auto") or "auto").strip().lower()
    if thinking == "off":
        payload["enable_thinking"] = False
        payload["reasoning_effort"] = "none"
    elif thinking in ("low", "medium", "high", "xhigh"):
        payload["enable_thinking"] = True
        payload["reasoning_effort"] = thinking

    return payload

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = SCRIPT_DIR / "static"
CONFIG_PATH = pathlib.Path.home() / ".config" / "strata-metal" / "ui.json"

ALLOWED_STATIC_FILES: dict[str, str] = {
    "style.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "favicon.svg": "image/svg+xml; charset=utf-8",
}

ENGINE_IDS = ("qwen4-t1", "qwen4-t3", "nemochonk", "muse")

# Curated model catalog (policy: ISTA-DASLab -> Unsloth -> Gyro -> others).
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "muse": {
        "label": "Muse-Glimmer-1.5-30B (ISTA-DASLab GSQ-RCO-IQ3_S + DFlash-2 Q4_K)",
        "target_subdir": "models/muse-glimmer-1.5-30b-gsq-rco",
        "files": [
            {
                "role": "model",
                "filename": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf",
                "url": "https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf",
                "expected_bytes": 13_440_000_000,
            },
            {
                "role": "draft",
                "filename": "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
                "url": "https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
                "expected_bytes": 1_880_000_000,
            },
        ],
    },
    "nemochonk": {
        "label": "NemoChonk-Nano-95B-A7B-Preview (ISTA-DASLab GSQ-RCO-IQ2_XXS)",
        "target_subdir": "models/nemochonk-nano-95b-gsq-rco-iq2xxs",
        "files": [
            {
                "role": "model",
                "filename": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf",
                "url": "https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf",
                "expected_bytes": 28_141_301_344,
            },
        ],
    },
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "selected_engine": "qwen4-t1",
    "api_port": DEFAULT_API_PORT,
    "qwen4": {
        "boost": True,
        "arena": "12.7",
        "vision": "off",
    },
    "nemochonk": {
        "context": 131072,
        "arena": "11.0",
        "spec": False,
        "custom_model": "",
    },
    "muse": {
        "context": 131072,
        "kv_type": "q4_1",
        "spec": 7,
        "reasoning_effort": "xhigh",
        "custom_model": "",
        "custom_draft": "",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def sanitize_settings(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = deep_merge(DEFAULT_SETTINGS, raw if isinstance(raw, dict) else {})
    if cfg.get("selected_engine") not in ENGINE_IDS:
        cfg["selected_engine"] = "qwen4-t1"
    try:
        port = int(cfg.get("api_port", DEFAULT_API_PORT))
    except (TypeError, ValueError):
        port = DEFAULT_API_PORT
    cfg["api_port"] = port if 1024 <= port <= 65535 else DEFAULT_API_PORT

    q4 = cfg["qwen4"]
    q4["boost"] = bool(q4.get("boost", True))
    q4["arena"] = str(q4.get("arena", "12.7"))
    if q4["arena"] not in ("12.7", "9.5"):
        q4["arena"] = "12.7"
    if q4.get("vision") not in ("off", "gpu", "cpu"):
        q4["vision"] = "off"

    nc = cfg["nemochonk"]
    try:
        nc_ctx = int(nc.get("context", 131072))
    except (TypeError, ValueError):
        nc_ctx = 131072
    nc["context"] = nc_ctx if nc_ctx in (32768, 65536, 131072) else 131072
    nc_arena = str(nc.get("arena", "11.0"))
    nc["arena"] = nc_arena if nc_arena in ("11.0", "8.0", "auto") else "11.0"
    nc["spec"] = bool(nc.get("spec", False))
    nc["custom_model"] = str(nc.get("custom_model", "") or "").strip()

    mu = cfg["muse"]
    try:
        mu_ctx = int(mu.get("context", 131072))
    except (TypeError, ValueError):
        mu_ctx = 131072
    mu["context"] = mu_ctx if mu_ctx in (32768, 65536, 131072) else 131072
    mu["kv_type"] = str(mu.get("kv_type", "q4_1"))
    if mu["kv_type"] not in ("q4_1", "f16"):
        mu["kv_type"] = "q4_1"
    try:
        mu_spec = int(mu.get("spec", 7))
    except (TypeError, ValueError):
        mu_spec = 7
    mu["spec"] = mu_spec if 0 <= mu_spec <= 7 else 7
    mu["reasoning_effort"] = str(mu.get("reasoning_effort", "xhigh"))
    if mu["reasoning_effort"] not in ("low", "medium", "high", "xhigh"):
        mu["reasoning_effort"] = "xhigh"
    mu["custom_model"] = str(mu.get("custom_model", "") or "").strip()
    mu["custom_draft"] = str(mu.get("custom_draft", "") or "").strip()
    return cfg


def load_settings(path: pathlib.Path = CONFIG_PATH) -> tuple[dict[str, Any], bool]:
    if not path.is_file():
        return copy.deepcopy(DEFAULT_SETTINGS), False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return sanitize_settings(data), True
    except (OSError, json.JSONDecodeError):
        return copy.deepcopy(DEFAULT_SETTINGS), False


def save_settings(settings: dict[str, Any], path: pathlib.Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _has_strata_bins(directory: pathlib.Path) -> bool:
    for rel in ("bin/strata", "bin/strata-muse", "bin/strata-nemochonk", "build-q4-metal/strata", "build-q4-metal/strata-muse"):
        p = directory / rel
        if p.is_file() and os.access(p, os.X_OK):
            return True
    return False


def resolve_strata_dir(explicit: str | None = None) -> pathlib.Path:
    if explicit:
        return pathlib.Path(explicit).expanduser().resolve()
    env_dir = os.environ.get("STRATA_METAL_DIR", "").strip()
    if env_dir:
        return pathlib.Path(env_dir).expanduser().resolve()
    repo_root = SCRIPT_DIR.parent
    if _has_strata_bins(repo_root):
        return repo_root
    desktop_dir = pathlib.Path.home() / "Desktop" / "strata-metal"
    if desktop_dir.is_dir():
        return desktop_dir.resolve()
    return repo_root


def _newest_executable(candidates: list[pathlib.Path]) -> pathlib.Path | None:
    found = [p for p in candidates if p.is_file() and os.access(p, os.X_OK)]
    if not found:
        return None
    if len(found) == 1:
        return found[0]
    return max(found, key=lambda p: p.stat().st_mtime)


def _non_empty_file(path: pathlib.Path | None) -> bool:
    if path is None:
        return False
    try:
        resolved = path.resolve()
        return resolved.is_file() and resolved.stat().st_size > 0
    except OSError:
        return False


def _file_info(path: pathlib.Path | None) -> dict[str, Any] | None:
    if path is None or not _non_empty_file(path):
        return None
    try:
        size = path.resolve().stat().st_size
    except OSError:
        return None
    return {
        "path": str(path),
        "name": path.name,
        "size_bytes": size,
        "size_gb": round(size / (1024**3), 2),
    }


def _scan_ggufs(roots: list[pathlib.Path], predicate) -> list[pathlib.Path]:
    matches: list[pathlib.Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            lower = entry.name.lower()
            if entry.is_file() and lower.endswith(".gguf") and not lower.endswith(".part"):
                if predicate(lower) and _non_empty_file(entry):
                    key = str(entry.resolve())
                    if key not in seen:
                        seen.add(key)
                        matches.append(entry)
            elif entry.is_dir():
                try:
                    subs = sorted(entry.iterdir(), key=lambda p: p.name.lower())
                except OSError:
                    continue
                for sub in subs:
                    sub_lower = sub.name.lower()
                    if sub.is_file() and sub_lower.endswith(".gguf") and not sub_lower.endswith(".part"):
                        if predicate(sub_lower) and _non_empty_file(sub):
                            key = str(sub.resolve())
                            if key not in seen:
                                seen.add(key)
                                matches.append(sub)
    return matches


def _pick_by_priority(paths: list[pathlib.Path], tokens: tuple[str, ...]) -> pathlib.Path | None:
    if not paths:
        return None
    for tok in tokens:
        for p in paths:
            if tok in p.name.lower():
                return p
    return paths[0]


def _read_installed_tag(strata_dir: pathlib.Path, bundle_dir: pathlib.Path | None = None) -> str | None:
    marker = strata_dir / "bin" / ".strata-release"
    if marker.is_file():
        try:
            val = marker.read_text(encoding="utf-8").strip()
            if val:
                return val
        except OSError:
            pass
    for base in (strata_dir, bundle_dir):
        if base is None:
            continue
        ver_file = base / "VERSION.txt"
        if ver_file.is_file():
            try:
                for line in ver_file.read_text(encoding="utf-8").splitlines():
                    if line.startswith("version="):
                        val = line.split("=", 1)[1].strip()
                        if val:
                            return val
            except OSError:
                pass
    if (strata_dir / ".git").exists():
        try:
            res = subprocess.run(
                ["git", "-C", str(strata_dir), "describe", "--tags", "--always"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def _qwen4_models_dir(strata_dir: pathlib.Path) -> pathlib.Path:
    env_dir = os.environ.get("LOCAL_LLM_MODELS_DIR", "").strip()
    if env_dir:
        return pathlib.Path(env_dir).expanduser()
    primary = strata_dir / "models" / "qwen4-gsq-iq3xxs"
    if primary.is_dir():
        return primary
    desktop = pathlib.Path.home() / "Desktop" / "strata-metal" / "models" / "qwen4-gsq-iq3xxs"
    if desktop.is_dir():
        return desktop
    return pathlib.Path.home() / ".local" / "share" / "local-llm" / "models" / "qwen4-35b-a3b"


def discover_assets(
    strata_dir: pathlib.Path,
    settings: dict[str, Any] | None = None,
    bundle_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    cfg = sanitize_settings(settings or DEFAULT_SETTINGS)
    scan_roots: list[pathlib.Path] = []
    seen_roots: set[str] = set()
    for candidate_root in (
        strata_dir / "models",
        pathlib.Path.home() / "Desktop" / "strata-metal" / "models",
        pathlib.Path.home() / ".local" / "share" / "local-llm" / "models",
    ):
        key = str(candidate_root)
        if key not in seen_roots:
            seen_roots.add(key)
            scan_roots.append(candidate_root)

    def _resolve_bin(name: str, extra_rel: tuple[str, ...] = ()) -> pathlib.Path | None:
        local_cands = [strata_dir / "bin" / name] + [strata_dir / r for r in extra_rel]
        found = _newest_executable(local_cands)
        if found is not None:
            return found
        if bundle_dir is not None:
            return _newest_executable([bundle_dir / "bin" / name])
        return None

    strata_bin = _resolve_bin("strata", ("build-q4-metal/strata",))
    nc_bin = _resolve_bin("strata-nemochonk", ("build-q4-metal/strata-nemochonk",))
    muse_bin = _resolve_bin("strata-muse", ("build-q4-metal/strata-muse",))
    vision_bin = _resolve_bin("strata-vision", ("build-vision/bin/strata-vision",))

    venv_py = strata_dir / ".venv" / "bin" / "python"
    if not (_non_empty_file(venv_py) and os.access(venv_py, os.X_OK)):
        desktop_py = pathlib.Path.home() / "Desktop" / "strata-metal" / ".venv" / "bin" / "python"
        if _non_empty_file(desktop_py) and os.access(desktop_py, os.X_OK):
            venv_py = desktop_py
    q4_dir = strata_dir / "models" / "qwen4-gsq-iq3xxs"
    if not q4_dir.is_dir():
        alt_q4 = pathlib.Path.home() / "Desktop" / "strata-metal" / "models" / "qwen4-gsq-iq3xxs"
        if alt_q4.is_dir():
            q4_dir = alt_q4
    q4_cfg_t1 = q4_dir / "configs" / "config-t1.json"
    q4_cfg_t3 = q4_dir / "configs" / "config-t3.json"
    mmproj_candidates = _scan_ggufs([q4_dir, _qwen4_models_dir(strata_dir)], lambda n: n.startswith("mmproj"))
    mmproj = _pick_by_priority(mmproj_candidates, ("mmproj-f16.gguf", "mmproj"))

    # NemoChonk model discovery (prioritize ISTA-DASLab GSQ-RCO over Unsloth)
    nc_model: pathlib.Path | None = None
    nc_custom = cfg["nemochonk"].get("custom_model") or os.environ.get("STRATA_NEMOCHONK_MODEL", "").strip()
    if nc_custom:
        cand = pathlib.Path(nc_custom).expanduser()
        if _non_empty_file(cand):
            nc_model = cand
    if nc_model is None:
        nc_all = _scan_ggufs(scan_roots, lambda n: "nemochonk" in n)
        nc_model = _pick_by_priority(nc_all, ("gsq-rco-iq2_xxs", "gsq-rco", "ud-iq2_xxs", "iq2_xxs"))
    nc_experts = pathlib.Path(str(nc_model) + ".experts") if nc_model else None
    nc_profile = (nc_model.parent / "nc_profile.bin") if nc_model else None

    # Muse-Glimmer model discovery (prioritize ISTA-DASLab GSQ-RCO over Unsloth)
    muse_model: pathlib.Path | None = None
    mu_custom = cfg["muse"].get("custom_model") or os.environ.get("STRATA_MUSE_MODEL", "").strip()
    if mu_custom:
        cand = pathlib.Path(mu_custom).expanduser()
        if _non_empty_file(cand):
            muse_model = cand
    if muse_model is None:
        muse_all = _scan_ggufs(scan_roots, lambda n: "muse" in n and "dflash" not in n)
        muse_model = _pick_by_priority(
            muse_all,
            ("gsq-rco-iq3_s", "gsq-rco-iq3_xxs", "gsq-rco", "ud-iq3_m"),
        )

    # Muse DFlash-2 draft discovery (prefer same dir as selected model first)
    muse_draft: pathlib.Path | None = None
    mu_draft_custom = cfg["muse"].get("custom_draft") or os.environ.get("STRATA_MUSE_DRAFT", "").strip()
    if mu_draft_custom:
        cand = pathlib.Path(mu_draft_custom).expanduser()
        if _non_empty_file(cand):
            muse_draft = cand
    if muse_draft is None and muse_model is not None:
        local_drafts = _scan_ggufs([muse_model.parent], lambda n: "dflash" in n)
        muse_draft = _pick_by_priority(local_drafts, ("q4_k", "dflash"))
    if muse_draft is None:
        global_drafts = _scan_ggufs(scan_roots, lambda n: "dflash" in n and ("muse" in n or "glimmer" in n))
        muse_draft = _pick_by_priority(global_drafts, ("q4_k", "dflash"))

    q4_py_ok = _non_empty_file(venv_py) and os.access(venv_py, os.X_OK)
    q4_t1_ready = bool(strata_bin and q4_py_ok and q4_cfg_t1.is_file())
    q4_t3_ready = bool(strata_bin and q4_py_ok and q4_cfg_t3.is_file())
    nc_ready = bool(nc_bin and muse_model_or_none(nc_model))
    muse_ready = bool(muse_bin and muse_model_or_none(muse_model))

    return {
        "installed_tag": _read_installed_tag(strata_dir, bundle_dir=bundle_dir),
        "qwen4-t1": {
            "id": "qwen4-t1",
            "label": "Qwen4-35B T=1",
            "subtitle": "512K · Lossless · Zero-Cut",
            "ready": q4_t1_ready,
            "binary": _file_info(strata_bin),
            "python": str(venv_py) if q4_py_ok else None,
            "config": _file_info(q4_cfg_t1) if q4_cfg_t1.is_file() else None,
            "vision_binary": _file_info(vision_bin),
            "mmproj": _file_info(mmproj),
            "downloadable": False,
        },
        "qwen4-t3": {
            "id": "qwen4-t3",
            "label": "Qwen4-35B T=3",
            "subtitle": "512K · Looped · Low RAM",
            "ready": q4_t3_ready,
            "binary": _file_info(strata_bin),
            "python": str(venv_py) if q4_py_ok else None,
            "config": _file_info(q4_cfg_t3) if q4_cfg_t3.is_file() else None,
            "vision_binary": _file_info(vision_bin),
            "mmproj": _file_info(mmproj),
            "downloadable": False,
        },
        "nemochonk": {
            "id": "nemochonk",
            "label": "NemoChonk 95B",
            "subtitle": "128K · SSD Stream · MoE",
            "ready": nc_ready,
            "binary": _file_info(nc_bin),
            "model": _file_info(nc_model),
            "experts_pack": _file_info(nc_experts) if _non_empty_file(nc_experts) else None,
            "profile": _file_info(nc_profile) if _non_empty_file(nc_profile) else None,
            "downloadable": True,
            "catalog": MODEL_CATALOG["nemochonk"],
        },
        "muse": {
            "id": "muse",
            "label": "Muse-Glimmer 30B",
            "subtitle": "128K · GSQ-RCO · DFlash-2",
            "ready": muse_ready,
            "binary": _file_info(muse_bin),
            "model": _file_info(muse_model),
            "draft": _file_info(muse_draft),
            "downloadable": True,
            "catalog": MODEL_CATALOG["muse"],
        },
    }


def muse_model_or_none(path: pathlib.Path | None) -> bool:
    return path is not None and _non_empty_file(path)


# --- macOS memory & process tree sampling ---

def _parse_size_to_bytes(val_str: str, unit: str) -> int:
    val = float(val_str)
    u = unit.upper()
    if u.startswith("G"):
        return int(val * (1024**3))
    if u.startswith("M"):
        return int(val * (1024**2))
    if u.startswith("K"):
        return int(val * 1024)
    return int(val)


def parse_swapusage(text: str) -> int:
    """Parse `sysctl -n vm.swapusage` output and return used swap in bytes."""
    m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMG]?)", text, re.IGNORECASE)
    if not m:
        return 0
    return _parse_size_to_bytes(m.group(1), m.group(2) or "M")


def parse_vm_stat(text: str, total_bytes: int, swap_used_bytes: int = 0) -> dict[str, int | float]:
    """Parse macOS `vm_stat` output into unified memory metrics."""
    pm = re.search(r"page size of\s+(\d+)\s+bytes", text, re.IGNORECASE)
    page_size = int(pm.group(1)) if pm else 16384

    def _pages(label: str) -> int:
        m = re.search(rf"^{re.escape(label)}:\s*(\d+)\.", text, re.MULTILINE | re.IGNORECASE)
        return int(m.group(1)) if m else 0

    free_pages = _pages("Pages free")
    inactive_pages = _pages("Pages inactive")
    speculative_pages = _pages("Pages speculative")
    compressed_pages = _pages("Pages occupied by compressor")

    available_bytes = (free_pages + inactive_pages + speculative_pages) * page_size
    compressed_bytes = compressed_pages * page_size
    used_bytes = max(0, total_bytes - available_bytes) if total_bytes > 0 else 0
    pressure_pct = round((used_bytes / total_bytes) * 100.0, 1) if total_bytes > 0 else 0.0
    return {
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
        "available_bytes": available_bytes,
        "compressed_bytes": compressed_bytes,
        "swap_used_bytes": swap_used_bytes,
        "pressure_pct": pressure_pct,
    }


def _get_total_memory_bytes() -> int:
    try:
        res = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=1.0, check=False)
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return int(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError):
        return 0


def sample_system_memory(total_bytes: int) -> dict[str, int | float]:
    swap_bytes = 0
    try:
        sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=1.0, check=False)
        if sw.returncode == 0:
            swap_bytes = parse_swapusage(sw.stdout)
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=1.0, check=False)
        if vm.returncode == 0:
            return parse_vm_stat(vm.stdout, total_bytes, swap_bytes)
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "total_bytes": total_bytes,
        "used_bytes": 0,
        "available_bytes": total_bytes,
        "compressed_bytes": 0,
        "swap_used_bytes": swap_bytes,
        "pressure_pct": 0.0,
    }


_RUSAGE_INFO_V4 = 4
_RUSAGE_INFO_V4_SIZE = 296
_RUSAGE_RESIDENT_OFFSET = 64
_RUSAGE_PHYS_FOOTPRINT_OFFSET = 72
_LIBSYSTEM = None
if sys.platform == "darwin":
    try:
        _lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _lib.proc_pid_rusage.restype = ctypes.c_int
        _LIBSYSTEM = _lib
    except OSError:
        _LIBSYSTEM = None


def _pid_phys_footprint(pid: int) -> int | None:
    """Return max(ri_resident_size, ri_phys_footprint) via macOS `proc_pid_rusage`."""
    if _LIBSYSTEM is None or pid <= 0:
        return None
    buf = ctypes.create_string_buffer(_RUSAGE_INFO_V4_SIZE)
    try:
        rc = _LIBSYSTEM.proc_pid_rusage(pid, _RUSAGE_INFO_V4, ctypes.byref(buf))
    except OSError:
        return None
    if rc != 0:
        return None
    resident, footprint = struct.unpack_from("<QQ", buf.raw, _RUSAGE_RESIDENT_OFFSET)
    return int(max(resident, footprint))


def parse_ps_tree_pids(ps_output: str, root_pid: int) -> dict[int, int]:
    """Return `{pid: rss_bytes}` for `root_pid` and all descendants from `ps -axo pid=,ppid=,rss=`."""
    children: dict[int, list[int]] = collections.defaultdict(list)
    rss_kb: dict[int, int] = {}
    for line in ps_output.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            rss = int(parts[2])
        except ValueError:
            continue
        rss_kb[pid] = rss
        children[ppid].append(pid)

    if root_pid not in rss_kb:
        return {}
    result: dict[int, int] = {}
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        if cur in result:
            continue
        result[cur] = rss_kb.get(cur, 0) * 1024
        stack.extend(children.get(cur, ()))
    return result


def parse_ps_tree_rss(ps_output: str, root_pid: int) -> int:
    """Sum RSS bytes for `root_pid` and all descendants from `ps -axo pid=,ppid=,rss=`."""
    return sum(parse_ps_tree_pids(ps_output, root_pid).values())


def sample_process_tree_memory(root_pid: int | None) -> int:
    """Sum real process memory (Metal `ri_phys_footprint` on macOS, RSS fallback) for a tree."""
    if not root_pid or root_pid <= 0:
        return 0
    try:
        res = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,rss="],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode != 0:
            return 0
        tree = parse_ps_tree_pids(res.stdout, root_pid)
        if not tree:
            return 0
        total = 0
        for pid, rss_bytes in tree.items():
            fp = _pid_phys_footprint(pid)
            total += fp if fp is not None else rss_bytes
        return total
    except (OSError, subprocess.SubprocessError):
        return 0


def sample_process_tree_rss(root_pid: int | None) -> int:
    return sample_process_tree_memory(root_pid)


def find_listening_pid(port: int) -> int | None:
    lsof_bin = "/usr/sbin/lsof" if pathlib.Path("/usr/sbin/lsof").is_file() else "lsof"
    try:
        res = subprocess.run(
            [lsof_bin, f"-tiTCP:{port}", "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                line = line.strip()
                if line.isdigit():
                    return int(line)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


# --- Unified metrics normalization ---

def _num(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return float(val)
    return default


def _int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return int(val)
    return default


def normalize_metrics(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize `/metrics` JSON from `strata`, `strata-nemochonk`, and `strata-muse`."""
    empty: dict[str, Any] = {
        "engine_name": "",
        "busy": False,
        "decode_tok_s": 0.0,
        "prefill_tok_s": 0.0,
        "prefill_done": 0,
        "prefill_total": 0,
        "kv_used": 0,
        "kv_max": 0,
        "total_prompt_tokens": 0,
        "total_output_tokens": 0,
        "dflash": None,
    }
    if not isinstance(raw, dict):
        return empty

    out = dict(empty)
    engine = raw.get("engine") if isinstance(raw.get("engine"), dict) else {}
    live = raw.get("live") if isinstance(raw.get("live"), dict) else {}
    totals = raw.get("totals") if isinstance(raw.get("totals"), dict) else {}
    muse_prof = raw.get("muse_profile") if isinstance(raw.get("muse_profile"), dict) else None
    requests = raw.get("requests") if isinstance(raw.get("requests"), list) else []
    latest_req = requests[0] if requests and isinstance(requests[0], dict) else {}
    conv_cache = raw.get("conversation_cache") if isinstance(raw.get("conversation_cache"), dict) else {}

    out["engine_name"] = str(engine.get("name", ""))
    out["busy"] = bool(engine.get("busy", False))
    out["kv_max"] = _int(engine.get("max_context", 0))

    # Flat legacy strata-muse fallback
    if muse_prof is None and ("prefill_ms" in raw or "verify_ms" in raw):
        muse_prof = raw

    decode_tok_s = _num(live.get("tok_s", 0.0))
    prefill_tok_s = _num(live.get("prefill_tok_s_mean", 0.0))
    prefill_done = _int(live.get("prefill_done", 0))
    prefill_total = _int(live.get("prefill_total", 0))
    kv_used = _int(live.get("kv_used", live.get("prompt_tokens", 0)))

    total_prompt = _int(totals.get("prompt_tokens", 0))
    total_output = _int(totals.get("output_tokens", 0))
    total_prompt_ms = _num(totals.get("prompt_ms", 0.0))
    total_decode_ms = _num(totals.get("decode_ms", 0.0))

    if decode_tok_s <= 0.0 and total_output > 0 and total_decode_ms > 0.0:
        decode_tok_s = total_output / (total_decode_ms / 1000.0)
    if prefill_tok_s <= 0.0 and total_prompt > 0 and total_prompt_ms > 0.0:
        prefill_tok_s = total_prompt / (total_prompt_ms / 1000.0)

    if decode_tok_s <= 0.0 and latest_req:
        decode_tok_s = _num(latest_req.get("decode_tok_s", 0.0))
    if prefill_tok_s <= 0.0 and latest_req:
        pr_read = _num(latest_req.get("prompt_read", 0.0))
        pr_ms = _num(latest_req.get("prompt_ms", 0.0))
        if pr_read > 0.0 and pr_ms > 0.0:
            prefill_tok_s = pr_read / (pr_ms / 1000.0)
    if kv_used <= 0 and latest_req:
        kv_used = _int(latest_req.get("prompt_total", 0))
    if kv_used <= 0 and conv_cache:
        kv_used = _int(conv_cache.get("last_prompt", 0))

    dflash_info: dict[str, Any] | None = None
    if muse_prof is not None:
        spec_rounds = _int(muse_prof.get("spec_rounds", 0))
        spec_drafted = _int(muse_prof.get("spec_drafted", 0))
        spec_accepted = _int(muse_prof.get("spec_accepted", 0))
        verify_steps = _int(muse_prof.get("verify_steps", 0))
        p_ms = _num(muse_prof.get("prefill_ms", 0.0))
        p_tok = _num(muse_prof.get("prefill_tokens", 0.0))
        v_ms = _num(muse_prof.get("verify_ms", 0.0))
        inj_ms = _num(muse_prof.get("dflash_inject_ms", 0.0))
        dft_ms = _num(muse_prof.get("dflash_draft_ms", 0.0))
        tot_dec_ms = v_ms + inj_ms + dft_ms
        gen_tok = (spec_accepted + spec_rounds) if spec_rounds > 0 else verify_steps

        if prefill_tok_s <= 0.0 and p_tok > 0.0 and p_ms > 0.0:
            prefill_tok_s = p_tok / (p_ms / 1000.0)
        if decode_tok_s <= 0.0 and gen_tok > 0 and tot_dec_ms > 0.0:
            decode_tok_s = gen_tok / (tot_dec_ms / 1000.0)
        if kv_used <= 0 and p_tok > 0:
            kv_used = int(p_tok)
        if spec_drafted > 0 or spec_rounds > 0:
            accept_pct = round((spec_accepted / spec_drafted) * 100.0, 1) if spec_drafted > 0 else 0.0
            tok_per_step = round((spec_accepted + spec_rounds) / spec_rounds, 2) if spec_rounds > 0 else 1.0
            dflash_info = {
                "rounds": spec_rounds,
                "drafted": spec_drafted,
                "accepted": spec_accepted,
                "accept_pct": accept_pct,
                "tok_per_step": tok_per_step,
            }

    out.update(
        {
            "decode_tok_s": round(decode_tok_s, 2),
            "prefill_tok_s": round(prefill_tok_s, 2),
            "prefill_done": prefill_done,
            "prefill_total": prefill_total,
            "kv_used": kv_used,
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_output,
            "dflash": dflash_info,
        }
    )
    return out


# --- Runtime config & launch command construction ---

def _prepare_qwen4_runtime_config(
    mode: str,
    strata_dir: pathlib.Path,
    settings: dict[str, Any],
    assets: dict[str, Any],
    out_dir: pathlib.Path = pathlib.Path("/tmp"),
) -> pathlib.Path:
    engine_assets = assets[f"qwen4-{mode}"]
    base_cfg_info = engine_assets.get("config")
    if not base_cfg_info:
        raise RuntimeError(f"Missing Qwen4 config-{mode}.json")
    base_cfg_path = pathlib.Path(base_cfg_info["path"])
    cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))

    if engine_assets.get("binary"):
        cfg["exe"] = engine_assets["binary"]["path"]

    q4_opts = settings["qwen4"]
    cfg_env = dict(cfg.get("env") or {})
    if q4_opts.get("boost", True):
        cfg_env.update(
            {
                "STRATA_METAL_ZERO_CUT": "1",
                "STRATA_METAL_KV_HOT_NOCUT": "1",
                "STRATA_METAL_HC_MMA": "2",
                "STRATA_METAL_DENSE_MMA": "1",
                "STRATA_METAL_MOE_F16": "1",
                "STRATA_METAL_MOE_OPT": "1",
                "STRATA_METAL_XPREP_OPT": "1",
                "STRATA_METAL_FLAT": "1",
                "STRATA_METAL_DENSE_OPT": "1",
                "STRATA_METAL_CACHE": "1",
            }
        )
    else:
        cfg_env.update(
            {
                "STRATA_METAL_ZERO_CUT": "0",
                "STRATA_METAL_KV_HOT_NOCUT": "0",
                "STRATA_METAL_HC_MMA": "0",
                "STRATA_METAL_DENSE_MMA": "0",
                "STRATA_METAL_MOE_F16": "0",
                "STRATA_METAL_MOE_OPT": "0",
                "STRATA_METAL_XPREP_OPT": "0",
                "STRATA_METAL_FLAT": "0",
                "STRATA_METAL_DENSE_OPT": "0",
            }
        )
    if mode == "t1":
        cfg_env["STRATA_METAL_ARENA_GB"] = str(q4_opts.get("arena", "12.7"))
    cfg["env"] = cfg_env

    cfg_args = list(cfg.get("args") or [])
    vision_mode = q4_opts.get("vision", "off")
    if vision_mode in ("gpu", "cpu"):
        v_bin = engine_assets.get("vision_binary")
        mmproj = engine_assets.get("mmproj")
        if not v_bin:
            raise RuntimeError("Missing strata-vision binary for Vision mode")
        if not mmproj:
            raise RuntimeError("Missing mmproj-F16.gguf for Vision mode")
        if "--vision" not in cfg_args:
            cfg_args.append("--vision")
        trunk_path = str(strata_dir / "models" / "qwen4-gsq-iq3xxs" / "trunk40.gguf")
        if "--native" in cfg_args:
            idx = cfg_args.index("--native")
            if idx + 1 < len(cfg_args):
                trunk_path = cfg_args[idx + 1]
        existing_vis = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}
        vis_cfg: dict[str, Any] = {
            "exe": v_bin["path"],
            "mmproj": mmproj["path"],
            "model": trunk_path,
            "gpu": vision_mode == "gpu",
            "threads": int(existing_vis.get("threads", 8)),
            "max_tokens": int(existing_vis.get("max_tokens", 512)),
            "elastic": True,
            "elastic_idle_s": int(existing_vis.get("elastic_idle_s", 120)),
        }
        if vision_mode == "gpu":
            vis_cfg["cpu_exe"] = v_bin["path"]
        cfg["vision"] = vis_cfg
    else:
        cfg.pop("vision", None)
        stripped: list[str] = []
        i = 0
        while i < len(cfg_args):
            if cfg_args[i] == "--vision":
                if i + 1 < len(cfg_args) and not str(cfg_args[i + 1]).startswith("--"):
                    i += 2
                else:
                    i += 1
                continue
            stripped.append(cfg_args[i])
            i += 1
        cfg_args = stripped
    cfg["args"] = cfg_args

    out_path = out_dir / f"strata-ui-config-{mode}.json"
    out_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


def _resolve_terminal_dir(strata_dir: pathlib.Path, bundle_dir: pathlib.Path | None = None) -> pathlib.Path:
    for base in (
        strata_dir / "terminal",
        (bundle_dir / "terminal") if bundle_dir is not None else None,
        pathlib.Path.home() / "Desktop" / "strata-metal" / "terminal",
    ):
        if base is not None and (base / "serve" / "server.py").is_file() and (base / "strata_control").is_dir():
            return base
    return strata_dir / "terminal"


def build_launch_command(
    engine_id: str,
    strata_dir: pathlib.Path,
    settings: dict[str, Any],
    assets: dict[str, Any],
    runtime_cfg_dir: pathlib.Path = pathlib.Path("/tmp"),
    bundle_dir: pathlib.Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build `(argv, env)` to launch the requested engine."""
    cfg = sanitize_settings(settings)
    port = str(cfg["api_port"])
    env = dict(os.environ)
    env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")

    if engine_id == "muse":
        ea = assets["muse"]
        if not ea.get("binary"):
            raise RuntimeError("strata-muse binary not found")
        if not ea.get("model"):
            raise RuntimeError("Muse-Glimmer GGUF model not found")
        mu = cfg["muse"]
        cmd = [
            ea["binary"]["path"],
            "--model", ea["model"]["path"],
            "--context", str(mu["context"]),
            "--kv-type", str(mu["kv_type"]),
            "--reasoning-effort", str(mu["reasoning_effort"]),
            "--host", "127.0.0.1",
            "--port", port,
        ]
        spec = int(mu["spec"])
        if spec > 0 and ea.get("draft"):
            cmd.extend(["--draft", ea["draft"]["path"], "--spec", str(spec)])
        else:
            cmd.extend(["--spec", "0"])
        return cmd, env

    if engine_id == "nemochonk":
        ea = assets["nemochonk"]
        if not ea.get("binary"):
            raise RuntimeError("strata-nemochonk binary not found")
        if not ea.get("model"):
            raise RuntimeError("NemoChonk GGUF model not found")
        nc = cfg["nemochonk"]
        model_path = ea["model"]["path"]
        cmd = [
            ea["binary"]["path"],
            "--model", model_path,
            "--context", str(nc["context"]),
            "--prompt-chunk", "1024",
            "--host", "127.0.0.1",
            "--port", port,
            "--nfcheck",
        ]
        if nc["arena"] != "auto":
            cmd.extend(["--arena-gb", str(nc["arena"])])
        if nc["spec"]:
            cmd.extend(["--spec", "6"])
        prof_path = pathlib.Path(model_path).parent / "nc_profile.bin"
        if _non_empty_file(prof_path):
            cmd.extend(["--expert-profile", str(prof_path)])
        cmd.extend(["--dump-profile", str(prof_path)])
        return cmd, env

    if engine_id in ("qwen4-t1", "qwen4-t3"):
        mode = "t1" if engine_id == "qwen4-t1" else "t3"
        ea = assets[engine_id]
        if not ea.get("binary"):
            raise RuntimeError("strata binary not found")
        if not ea.get("python"):
            raise RuntimeError("Missing .venv/bin/python for Qwen4 serve.server")
        if not ea.get("config"):
            raise RuntimeError(f"Missing Qwen4 config-{mode}.json")
        runtime_cfg = _prepare_qwen4_runtime_config(mode, strata_dir, cfg, assets, out_dir=runtime_cfg_dir)
        env["PYTHONPATH"] = str(_resolve_terminal_dir(strata_dir, bundle_dir=bundle_dir))
        cmd = [
            ea["python"],
            "-m", "serve.server",
            "--engine", "strata",
            "--config", str(runtime_cfg),
            "--host", "127.0.0.1",
            "--port", port,
            "--no-api-key",
        ]
        return cmd, env

    raise ValueError(f"Unknown engine id: {engine_id}")


# --- Process supervisor & telemetry hub ---

def _http_get_json(url: str, timeout: float = 1.5) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError):
        return None


class DownloadManager:
    """Runs curated model downloads via `curl -fL -C -` with progress tracking."""

    def __init__(self, strata_dir: pathlib.Path) -> None:
        self.strata_dir = strata_dir
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._cancelled = False
        self._state: dict[str, Any] = {
            "active": False,
            "target": None,
            "filename": None,
            "file_index": 0,
            "file_count": 0,
            "downloaded_bytes": 0,
            "expected_bytes": 0,
            "error": None,
            "completed_at": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, target: str) -> None:
        if target not in MODEL_CATALOG:
            raise ValueError(f"Unknown download target: {target}")
        with self._lock:
            if self._state["active"]:
                raise RuntimeError("A download is already in progress")
            self._cancelled = False
            self._state = {
                "active": True,
                "target": target,
                "filename": None,
                "file_index": 0,
                "file_count": len(MODEL_CATALOG[target]["files"]),
                "downloaded_bytes": 0,
                "expected_bytes": sum(f["expected_bytes"] for f in MODEL_CATALOG[target]["files"]),
                "error": None,
                "completed_at": None,
            }
        threading.Thread(target=self._run, args=(target,), daemon=True).start()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def _run(self, target: str) -> None:
        spec = MODEL_CATALOG[target]
        dest_dir = self.strata_dir / spec["target_subdir"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        files = spec["files"]
        completed_bytes = 0
        error: str | None = None

        try:
            for idx, item in enumerate(files, start=1):
                with self._lock:
                    if self._cancelled:
                        error = "Download cancelled"
                        break
                    self._state["file_index"] = idx
                    self._state["filename"] = item["filename"]

                final_path = dest_dir / item["filename"]
                part_path = dest_dir / (item["filename"] + ".part")
                if _non_empty_file(final_path):
                    completed_bytes += final_path.stat().st_size
                    with self._lock:
                        self._state["downloaded_bytes"] = completed_bytes
                    continue

                proc = subprocess.Popen(
                    ["curl", "-fL", "-C", "-", "--retry", "3", "-o", str(part_path), item["url"]],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                with self._lock:
                    self._proc = proc
                while proc.poll() is None:
                    cur = part_path.stat().st_size if part_path.exists() else 0
                    with self._lock:
                        self._state["downloaded_bytes"] = completed_bytes + cur
                        if self._cancelled:
                            try:
                                proc.terminate()
                            except OSError:
                                pass
                            break
                    time.sleep(0.5)
                _, stderr_bytes = proc.communicate()
                with self._lock:
                    self._proc = None
                if self._cancelled:
                    error = "Download cancelled"
                    break
                if proc.returncode != 0:
                    err_text = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
                    error = f"curl failed ({proc.returncode}): {err_text[-240:]}"
                    break
                part_path.replace(final_path)
                completed_bytes += final_path.stat().st_size
                with self._lock:
                    self._state["downloaded_bytes"] = completed_bytes
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        finally:
            with self._lock:
                self._proc = None
                self._state["active"] = False
                self._state["error"] = error
                self._state["completed_at"] = time.time() if error is None else None


def _numeric_version_parts(tag: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", tag or "")]


def compare_release_tags(a: str | None, b: str | None) -> int:
    """Compare release tags like `v0.3.20-metal.1` vs `v0.3.13-metal.1` (-1/0/1)."""
    sa = (a or "").strip()
    sb = (b or "").strip()
    if sa == sb:
        return 0
    pa = _numeric_version_parts(sa)
    pb = _numeric_version_parts(sb)
    if not pa and not pb:
        return -1 if sa < sb else 1
    n = max(len(pa), len(pb))
    for i in range(n):
        va = pa[i] if i < len(pa) else 0
        vb = pb[i] if i < len(pb) else 0
        if va != vb:
            return -1 if va < vb else 1
    if sa < sb:
        return -1
    return 1 if sa > sb else 0


def verify_file_sha256(path: pathlib.Path, expected_hex: str) -> bool:
    expected = expected_hex.strip().split()[0].lower() if expected_hex else ""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        return False
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected


def safe_extract_tar(tar_path: pathlib.Path, dest_dir: pathlib.Path) -> None:
    """Safely extract a gzip tarball into `dest_dir`, rejecting traversal or absolute paths."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, mode="r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            mpath = pathlib.PurePosixPath(member.name)
            if mpath.is_absolute() or ".." in mpath.parts:
                raise RuntimeError(f"Refusing unsafe archive path: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"Refusing unexpected link in release archive: {member.name}")
            target = (dest_resolved / member.name).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise RuntimeError(f"Archive path escapes destination: {member.name}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest_resolved, members=members, filter="data")
        else:
            tf.extractall(dest_resolved, members=members)


def _replace_dir_clean(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=False)


class UpdateManager:
    """Checks GitHub Releases and applies SHA-256 verified in-place engine updates."""

    def __init__(self, strata_dir: pathlib.Path, repo_slug: str | None = None) -> None:
        self.strata_dir = strata_dir
        self.repo_slug = (repo_slug or os.environ.get("STRATA_METAL_REPO") or "RiccardoTOTI/strata-metal").strip()
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "checking": False,
            "updating": False,
            "stage": "idle",  # idle | checking | downloading | verifying | installing | done | error
            "available": False,
            "installed_tag": None,
            "latest_tag": None,
            "html_url": None,
            "published_at": None,
            "downloaded_bytes": 0,
            "expected_bytes": 0,
            "error": None,
            "restart_required": False,
            "checked_at": None,
            "tar_url_override": None,
            "sha_url_override": None,
        }

    def _snapshot_locked(self) -> dict[str, Any]:
        out = dict(self._state)
        out.pop("tar_url_override", None)
        out.pop("sha_url_override", None)
        return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _fetch_latest_via_redirect(self) -> tuple[str, str]:
        url = f"https://github.com/{self.repo_slug}/releases/latest"
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Strata-Metal-UI"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            final_url = resp.geturl()
        m = re.search(r"/releases/tag/([^/?#]+)", final_url)
        if not m:
            raise RuntimeError(f"Could not determine latest release tag from {final_url}")
        return m.group(1), final_url

    def check(self, installed_tag: str | None) -> dict[str, Any]:
        with self._lock:
            if self._state["checking"] or self._state["updating"]:
                return self._snapshot_locked()
            self._state["checking"] = True
            self._state["stage"] = "checking"
            self._state["error"] = None
            self._state["installed_tag"] = installed_tag

        latest_tag: str | None = None
        html_url: str | None = None
        published_at: str | None = None
        error: str | None = None
        try:
            api_url = f"https://api.github.com/repos/{self.repo_slug}/releases/latest"
            req = urllib.request.Request(
                api_url,
                headers={"Accept": "application/vnd.github+json", "User-Agent": "Strata-Metal-UI"},
            )
            try:
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                latest_tag = str(data.get("tag_name", "")).strip() or None
                html_url = str(data.get("html_url", "")).strip() or None
                published_at = str(data.get("published_at", "")).strip() or None
            except Exception:
                latest_tag, html_url = self._fetch_latest_via_redirect()
        except Exception as exc:  # noqa: BLE001
            error = f"Update check failed: {exc}"

        available = bool(
            error is None
            and latest_tag
            and (not installed_tag or compare_release_tags(latest_tag, installed_tag) > 0)
        )
        with self._lock:
            self._state["checking"] = False
            self._state["stage"] = "error" if error else "idle"
            self._state["error"] = error
            self._state["installed_tag"] = installed_tag
            if latest_tag:
                self._state["latest_tag"] = latest_tag
                self._state["html_url"] = html_url
                self._state["published_at"] = published_at
            self._state["available"] = available
            self._state["checked_at"] = time.time()
            return self._snapshot_locked()

    def apply(
        self,
        installed_tag: str | None,
        stop_engine_fn: Callable[[], None],
        on_updated_fn: Callable[[], None],
        target_tag: str | None = None,
        tar_url: str | None = None,
        sha_url: str | None = None,
        background: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self._state["updating"]:
                raise RuntimeError("An engine update is already in progress")
            tag = (target_tag or self._state.get("latest_tag") or "").strip()
            if not tag:
                raise ValueError("No release tag available — check for updates first")
            self._state["updating"] = True
            self._state["stage"] = "downloading"
            self._state["error"] = None
            self._state["installed_tag"] = installed_tag
            self._state["latest_tag"] = tag
            self._state["downloaded_bytes"] = 0
            self._state["expected_bytes"] = 0
            self._state["restart_required"] = False

        if background:
            threading.Thread(
                target=self._run_apply,
                args=(tag, tar_url, sha_url, stop_engine_fn, on_updated_fn),
                daemon=True,
            ).start()
            return self.snapshot()
        self._run_apply(tag, tar_url, sha_url, stop_engine_fn, on_updated_fn)
        return self.snapshot()

    def _download_file(self, url: str, dest: pathlib.Path, track_progress: bool = False) -> None:
        req = urllib.request.Request(url, headers={"User-Agent": "Strata-Metal-UI"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            expected = 0
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                expected = int(cl)
            if track_progress:
                with self._lock:
                    self._state["expected_bytes"] = expected
            done = 0
            with dest.open("wb") as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if track_progress:
                        with self._lock:
                            self._state["downloaded_bytes"] = done

    def _run_apply(
        self,
        tag: str,
        tar_url: str | None,
        sha_url: str | None,
        stop_engine_fn: Callable[[], None],
        on_updated_fn: Callable[[], None],
    ) -> None:
        pkg = f"strata-metal-{tag}-macos-arm64-metal4"
        base = f"https://github.com/{self.repo_slug}/releases/download/{tag}"
        eff_tar_url = tar_url or f"{base}/{pkg}.tar.gz"
        eff_sha_url = sha_url or f"{base}/{pkg}.sha256"
        error: str | None = None

        try:
            with tempfile.TemporaryDirectory(prefix="strata-update-") as td:
                tmp_dir = pathlib.Path(td)
                tar_path = tmp_dir / f"{pkg}.tar.gz"
                sha_path = tmp_dir / f"{pkg}.sha256"

                self._download_file(eff_sha_url, sha_path, track_progress=False)
                self._download_file(eff_tar_url, tar_path, track_progress=True)

                with self._lock:
                    self._state["stage"] = "verifying"
                expected_sha = sha_path.read_text(encoding="utf-8").strip()
                if not verify_file_sha256(tar_path, expected_sha):
                    raise RuntimeError("SHA-256 verification failed for downloaded archive")

                extract_dir = tmp_dir / "extract"
                extract_dir.mkdir(parents=True, exist_ok=True)
                safe_extract_tar(tar_path, extract_dir)

                pkg_root = extract_dir / pkg
                if not pkg_root.is_dir():
                    subdirs = [p for p in extract_dir.iterdir() if p.is_dir()]
                    if len(subdirs) != 1:
                        raise RuntimeError(f"Unexpected release archive layout for {tag}")
                    pkg_root = subdirs[0]

                if not (pkg_root / "bin").is_dir():
                    raise RuntimeError("Release archive is missing bin/")

                with self._lock:
                    self._state["stage"] = "installing"
                stop_engine_fn()
                self.strata_dir.mkdir(parents=True, exist_ok=True)

                for folder in ("bin", "scripts", "ui", "presets"):
                    src = pkg_root / folder
                    if src.is_dir():
                        _replace_dir_clean(src, self.strata_dir / folder)

                # Ensure executables keep +x permissions
                for bin_dir in (self.strata_dir / "bin", self.strata_dir / "scripts"):
                    if bin_dir.is_dir():
                        for entry in bin_dir.iterdir():
                            if entry.is_file() and entry.suffix not in (".metal", ".h", ".txt", ".json"):
                                try:
                                    entry.chmod(entry.stat().st_mode | 0o111)
                                except OSError:
                                    pass

                ver_src = pkg_root / "VERSION.txt"
                if ver_src.is_file():
                    shutil.copy2(ver_src, self.strata_dir / "VERSION.txt")
                (self.strata_dir / "bin" / ".strata-release").write_text(f"{tag}\n", encoding="utf-8")

            on_updated_fn()
            with self._lock:
                self._state["installed_tag"] = tag
                self._state["available"] = False
                self._state["stage"] = "done"
                self._state["restart_required"] = True
                self._state["updating"] = False
                self._state["error"] = None
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            with self._lock:
                self._state["stage"] = "error"
                self._state["error"] = error
                self._state["updating"] = False


class EngineController:
    """Supervises one active Strata-Metal engine process and samples telemetry."""

    def __init__(
        self,
        strata_dir: pathlib.Path,
        api_port_override: int | None = None,
        bundle_dir: pathlib.Path | None = None,
    ) -> None:
        self.strata_dir = strata_dir
        self.bundle_dir = bundle_dir.resolve() if bundle_dir is not None else None
        self._lock = threading.RLock()
        self._stop_event = threading.Event()

        settings, had_file = load_settings()
        self._persisted_api_port = settings["api_port"]
        self._api_port_overridden = False
        if api_port_override is not None and 1024 <= api_port_override <= 65535:
            settings["api_port"] = api_port_override
            self._api_port_overridden = True
        self.assets = discover_assets(strata_dir, settings, bundle_dir=self.bundle_dir)
        if not had_file:
            if self.assets["muse"]["ready"]:
                settings["selected_engine"] = "muse"
            elif self.assets["qwen4-t1"]["ready"]:
                settings["selected_engine"] = "qwen4-t1"
            elif self.assets["nemochonk"]["ready"]:
                settings["selected_engine"] = "nemochonk"
        self.settings = settings
        self.total_memory_bytes = _get_total_memory_bytes()
        self.downloads = DownloadManager(strata_dir)
        self.updater = UpdateManager(strata_dir)

        self._proc: subprocess.Popen[str] | None = None
        self._active_engine: str | None = None
        self._state: str = "stopped"  # stopped | starting | running | external
        self._last_error: str | None = None
        self._external_pid: int | None = None
        self._started_at: float | None = None
        self._log_lines: collections.deque[str] = collections.deque(maxlen=MAX_LOG_LINES)
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=MAX_HISTORY_SAMPLES)
        self._requests: collections.deque[dict[str, Any]] = collections.deque(maxlen=MAX_REQUEST_RECORDS)
        self._request_ids: set[str] = set()
        self._metrics: dict[str, Any] = normalize_metrics(None)
        self._sys_mem: dict[str, int | float] = sample_system_memory(self.total_memory_bytes)
        self._model_bytes: int = 0
        self._last_asset_refresh = time.monotonic()

        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()

        if os.environ.get("STRATA_UI_NO_UPDATE_CHECK") != "1":
            threading.Timer(2.0, self._startup_update_check).start()

    def _startup_update_check(self) -> None:
        if not self._stop_event.is_set():
            self.check_updates()

    def check_updates(self) -> dict[str, Any]:
        with self._lock:
            tag = self.assets.get("installed_tag")
        self.updater.check(tag)
        return self.snapshot()

    def apply_update(self, target_tag: str | None = None) -> dict[str, Any]:
        with self._lock:
            tag = self.assets.get("installed_tag")
        self.updater.apply(
            installed_tag=tag,
            stop_engine_fn=lambda: self.stop(stop_external=True),
            on_updated_fn=self.refresh_assets,
            target_tag=target_tag,
            background=True,
        )
        return self.snapshot()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.downloads.cancel()
        self.stop(stop_external=False)

    def refresh_assets(self) -> None:
        with self._lock:
            self.assets = discover_assets(self.strata_dir, self.settings, bundle_dir=self.bundle_dir)
            self._last_asset_refresh = time.monotonic()

    def _append_log(self, line: str) -> None:
        with self._lock:
            self._log_lines.append(line.rstrip("\r\n"))

    def record_request(self, rec: dict[str, Any]) -> None:
        rid = str(rec.get("id") or "")
        src = str(rec.get("source") or "")
        pt = _int(rec.get("prompt_tokens", 0))
        ot = _int(rec.get("output_tokens", 0))
        ts = _num(rec.get("ts", 0.0))
        with self._lock:
            if rid and rid in self._request_ids:
                return
            # Cross-source deduplication between UI `/api/chat` and engine `/metrics`/logs
            if src in ("ui", "engine") and (pt > 0 or ot > 0):
                for existing in reversed(self._requests):
                    if _num(existing.get("ts", 0.0)) < ts - 5.0:
                        break
                    if abs(_num(existing.get("ts", 0.0)) - ts) > 5.0:
                        continue
                    if _int(existing.get("prompt_tokens", 0)) != pt or _int(existing.get("output_tokens", 0)) != ot:
                        continue
                    ex_src = str(existing.get("source") or "")
                    if src == "engine" and ex_src == "ui":
                        if rid:
                            self._request_ids.add(rid)
                        return
                    if src == "ui" and ex_src == "engine":
                        # Upgrade the earlier engine row in-place while keeping its id in _request_ids
                        # so subsequent /metrics polls never re-insert it as a duplicate.
                        for key in ("cached_tokens", "prefill_tok_s", "decode_tok_s"):
                            if not rec.get(key) and existing.get(key):
                                rec[key] = existing[key]
                        existing.clear()
                        existing.update(rec)
                        if rid:
                            self._request_ids.add(rid)
                        return
            if len(self._requests) >= MAX_REQUEST_RECORDS:
                evicted = self._requests.popleft()
                evicted_id = str(evicted.get("id") or "")
                self._request_ids.discard(evicted_id)
            self._requests.append(rec)
            if rid:
                self._request_ids.add(rid)

    def clear_requests(self) -> dict[str, Any]:
        with self._lock:
            self._requests.clear()
            self._request_ids.clear()
        return self.snapshot()

    def _merge_qwen4_requests(self, raw_metrics: dict[str, Any] | None) -> None:
        if not isinstance(raw_metrics, dict):
            return
        reqs = raw_metrics.get("requests")
        if not isinstance(reqs, list):
            return
        for item in reversed(reqs[:25]):
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id") or item.get("request_id")
            pt = _int(item.get("prompt_total", item.get("prompt_read", 0)))
            pr_read = _num(item.get("prompt_read", 0.0))
            pr_ms = _num(item.get("prompt_ms", 0.0))
            out_tok = _int(item.get("output_tokens", item.get("completion_tokens", 0)))
            dec = _num(item.get("decode_tok_s", 0.0))
            cached = _int(item.get("cached_tokens", item.get("prompt_cached", 0)))
            ts_val = _num(item.get("ended", item.get("ts", 0.0))) or time.time()
            rid = f"qwen4-{raw_id}" if raw_id is not None else f"qwen4-{round(ts_val, 1)}-{pt}-{out_tok}"
            pref = round(pr_read / (pr_ms / 1000.0), 1) if pr_read > 0 and pr_ms > 0 else 0.0
            first_ms = _num(item.get("first_token_ms", item.get("ttft_ms", 0.0)))
            wall_ms = _num(item.get("wall_ms", item.get("elapsed_ms", 0.0)))
            self.record_request(
                {
                    "id": rid,
                    "ts": round(ts_val, 2),
                    "engine": "qwen4",
                    "source": "engine",
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "output_tokens": out_tok,
                    "ttft_s": round(first_ms / 1000.0, 2) if first_ms > 0 else None,
                    "wall_s": round(wall_ms / 1000.0, 2) if wall_ms > 0 else None,
                    "prefill_tok_s": pref,
                    "decode_tok_s": round(dec, 1),
                    "finish": str(item.get("finish_reason", item.get("status", "stop"))),
                }
            )

    def _stream_logs(self, proc: subprocess.Popen[str], log_path: pathlib.Path) -> None:
        fh = None
        try:
            fh = log_path.open("w", encoding="utf-8", errors="replace")
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._append_log(line)
                    parsed = parse_muse_req_log_line(line)
                    if parsed is not None:
                        self.record_request(parsed)
                    fh.write(line)
                    fh.flush()
        except OSError:
            pass
        finally:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
            rc = proc.poll()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    if self._state in ("starting", "running"):
                        self._state = "stopped"
                        if rc not in (None, 0, -signal.SIGTERM, -signal.SIGKILL):
                            self._last_error = f"Engine exited with code {rc}"
                        self._started_at = None

    def _save_settings_locked(self) -> None:
        to_save = copy.deepcopy(self.settings)
        if self._api_port_overridden:
            to_save["api_port"] = self._persisted_api_port
        save_settings(to_save)

    def update_settings(self, patch: dict[str, Any], restart: bool = False) -> dict[str, Any]:
        with self._lock:
            merged = deep_merge(self.settings, patch)
            self.settings = sanitize_settings(merged)
            if isinstance(patch, dict) and "api_port" in patch:
                self._api_port_overridden = False
                self._persisted_api_port = self.settings["api_port"]
            self._save_settings_locked()
            self.assets = discover_assets(self.strata_dir, self.settings, bundle_dir=self.bundle_dir)
            was_managed = self._proc is not None and self._proc.poll() is None
            target = self.settings["selected_engine"]
        if restart and was_managed:
            self.stop(stop_external=False)
            self.start(target)
        return self.snapshot()

    def start(self, engine_id: str | None = None, options_patch: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if options_patch:
                self.settings = sanitize_settings(deep_merge(self.settings, options_patch))
                if isinstance(options_patch, dict) and "api_port" in options_patch:
                    self._api_port_overridden = False
                    self._persisted_api_port = self.settings["api_port"]
            target = engine_id or self.settings["selected_engine"]
            if target not in ENGINE_IDS:
                raise ValueError(f"Unknown engine: {target}")
            self.settings["selected_engine"] = target
            self._save_settings_locked()
            self.assets = discover_assets(self.strata_dir, self.settings, bundle_dir=self.bundle_dir)

            if self._proc is not None and self._proc.poll() is None:
                if self._active_engine == target:
                    return self.snapshot()
                self._terminate_managed_locked()

            cmd, env = build_launch_command(
                target, self.strata_dir, self.settings, self.assets, bundle_dir=self.bundle_dir
            )
            log_path = pathlib.Path(f"/tmp/strata-ui-{target}.log")
            self._log_lines.clear()
            self._append_log(f"[strata-ui] starting {target}: {' '.join(cmd)}")
            self._last_error = None
            self._metrics = normalize_metrics(None)
            self._model_bytes = 0
            self._active_engine = target
            self._started_at = time.time()

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.strata_dir),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except OSError as exc:
                self._state = "stopped"
                self._last_error = str(exc)
                self._started_at = None
                raise RuntimeError(f"Failed to start {target}: {exc}") from exc

            self._proc = proc
            self._state = "starting"
            threading.Thread(target=self._stream_logs, args=(proc, log_path), daemon=True).start()
        return self.snapshot()

    def _terminate_managed_locked(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + 4.0
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def stop(self, stop_external: bool = True) -> dict[str, Any]:
        ext_pid: int | None = None
        with self._lock:
            has_managed = self._proc is not None and self._proc.poll() is None
            if has_managed:
                self._append_log(f"[strata-ui] stopping {self._active_engine or 'engine'}...")
                self._terminate_managed_locked()
                self._state = "stopped"
                self._active_engine = None
                self._started_at = None
                self._metrics = normalize_metrics(None)
                self._model_bytes = 0
                return self.snapshot()
            if stop_external and self._state == "external":
                ext_pid = self._external_pid or find_listening_pid(self.settings["api_port"])
                self._state = "stopped"
                self._external_pid = None
                self._metrics = normalize_metrics(None)
                self._model_bytes = 0

        if ext_pid:
            try:
                os.kill(ext_pid, signal.SIGTERM)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    try:
                        os.kill(ext_pid, 0)
                        time.sleep(0.15)
                    except OSError:
                        break
                else:
                    os.kill(ext_pid, signal.SIGKILL)
            except OSError:
                pass
        return self.snapshot()

    def _sample_once(self) -> None:
        with self._lock:
            api_port = int(self.settings["api_port"])
            managed_proc = self._proc
            managed_alive = managed_proc is not None and managed_proc.poll() is None
            cur_pid = managed_proc.pid if managed_alive else None

        health = _http_get_json(f"http://127.0.0.1:{api_port}/health", timeout=1.0)
        healthy = bool(health and (health.get("status") == "ok" or health.get("ok") is True))
        metrics_raw = _http_get_json(f"http://127.0.0.1:{api_port}/metrics", timeout=1.2) if healthy else None
        norm = normalize_metrics(metrics_raw) if metrics_raw else None
        if metrics_raw is not None:
            self._merge_qwen4_requests(metrics_raw)

        ext_pid: int | None = None
        if not managed_alive and healthy:
            ext_pid = find_listening_pid(api_port)

        pid_for_rss = cur_pid if managed_alive else ext_pid
        model_bytes = sample_process_tree_memory(pid_for_rss)
        sys_mem = sample_system_memory(self.total_memory_bytes)
        now = time.time()

        with self._lock:
            self._sys_mem = sys_mem
            self._model_bytes = model_bytes
            if managed_alive:
                self._state = "running" if healthy else "starting"
                self._external_pid = None
            elif healthy:
                self._state = "external"
                self._external_pid = ext_pid
            else:
                if self._state == "external":
                    self._state = "stopped"
                    self._external_pid = None
                elif self._state == "running":
                    self._state = "stopped"
                self._metrics = normalize_metrics(None)

            if norm is not None:
                self._metrics = norm

            self._history.append(
                {
                    "t": round(now, 1),
                    "decode_tok_s": self._metrics["decode_tok_s"],
                    "prefill_tok_s": self._metrics["prefill_tok_s"],
                    "model_bytes": model_bytes,
                    "system_used_bytes": sys_mem["used_bytes"],
                }
            )
            if time.monotonic() - self._last_asset_refresh >= 15.0:
                self.assets = discover_assets(self.strata_dir, self.settings, bundle_dir=self.bundle_dir)
                self._last_asset_refresh = time.monotonic()

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._sample_once()
            except Exception as exc:  # noqa: BLE001
                self._append_log(f"[strata-ui] sampler error: {exc}")
            self._stop_event.wait(POLL_INTERVAL_S)

    def logs(self) -> list[str]:
        with self._lock:
            return list(self._log_lines)

    def snapshot(self) -> dict[str, Any]:
        # Sample child manager snapshots outside self._lock to prevent cross-lock nesting.
        dl_snap = self.downloads.snapshot()
        up_snap = self.updater.snapshot()
        with self._lock:
            api_port = int(self.settings["api_port"])
            return {
                "ui_version": UI_VERSION,
                "strata_dir": str(self.strata_dir),
                "bundle_dir": str(self.bundle_dir) if self.bundle_dir else None,
                "state": self._state,
                "active_engine": self._active_engine,
                "api_port": api_port,
                "api_base_url": f"http://127.0.0.1:{api_port}/v1",
                "started_at": self._started_at,
                "last_error": self._last_error,
                "settings": copy.deepcopy(self.settings),
                "assets": copy.deepcopy(self.assets),
                "metrics": copy.deepcopy(self._metrics),
                "system_memory": copy.deepcopy(self._sys_mem),
                "model_bytes": self._model_bytes,
                "history": list(self._history),
                "requests": list(reversed(self._requests))[:50],
                "download": dl_snap,
                "update": up_snap,
            }


# --- HTTP server ---

def _make_handler(controller: EngineController):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return {}
            if length <= 0 or length > 8 * 1024 * 1024:
                return {}
            body = self.rfile.read(length)
            if not body:
                return {}
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                index_file = STATIC_DIR / "index.html"
                if not index_file.is_file():
                    self._send_json(404, {"error": "index.html missing"})
                    return
                self._send_bytes(200, index_file.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/static/"):
                name = path[len("/static/"):]
                ctype = ALLOWED_STATIC_FILES.get(name)
                if not ctype:
                    self._send_json(404, {"error": "not found"})
                    return
                target = (STATIC_DIR / name).resolve()
                if target.parent != STATIC_DIR.resolve() or not target.is_file():
                    self._send_json(404, {"error": "not found"})
                    return
                self._send_bytes(200, target.read_bytes(), ctype)
                return

            if path == "/favicon.svg":
                target = STATIC_DIR / "favicon.svg"
                if target.is_file():
                    self._send_bytes(200, target.read_bytes(), "image/svg+xml; charset=utf-8")
                    return

            if path == "/api/state":
                self._send_json(200, controller.snapshot())
                return

            if path == "/api/logs":
                self._send_json(200, {"lines": controller.logs()})
                return

            if path == "/api/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    while not controller._stop_event.is_set():
                        data = json.dumps(controller.snapshot())
                        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(POLL_INTERVAL_S)
                except (OSError, BrokenPipeError, ConnectionResetError):
                    return
                return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid json"})
                return

            if path == "/api/start":
                try:
                    snap = controller.start(body.get("engine"), body.get("options"))
                    self._send_json(200, snap)
                except (ValueError, RuntimeError) as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/stop":
                stop_ext = bool(body.get("stop_external", True))
                self._send_json(200, controller.stop(stop_external=stop_ext))
                return

            if path == "/api/config":
                patch = body.get("settings") if isinstance(body.get("settings"), dict) else body
                restart = bool(body.get("restart", False))
                try:
                    snap = controller.update_settings(patch, restart=restart)
                    self._send_json(200, snap)
                except (ValueError, RuntimeError) as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/refresh":
                controller.refresh_assets()
                self._send_json(200, controller.snapshot())
                return

            if path == "/api/download":
                target = str(body.get("target", ""))
                try:
                    controller.downloads.start(target)
                    self._send_json(200, controller.snapshot())
                except (ValueError, RuntimeError) as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/download/cancel":
                controller.downloads.cancel()
                self._send_json(200, controller.snapshot())
                return

            if path == "/api/update/check":
                self._send_json(200, controller.check_updates())
                return

            if path == "/api/update/apply":
                try:
                    snap = controller.apply_update(body.get("tag"))
                    self._send_json(200, snap)
                except (ValueError, RuntimeError) as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/requests/clear":
                self._send_json(200, controller.clear_requests())
                return

            if path == "/api/chat":
                self._proxy_chat(body)
                return

            self._send_json(404, {"error": "not found"})

        def _proxy_chat(self, body: dict[str, Any]) -> None:
            snap = controller.snapshot()
            api_port = snap["api_port"]
            engine_name = snap.get("active_engine") or snap["metrics"].get("engine_name") or "engine"
            try:
                payload = build_chat_payload(body)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            req = urllib.request.Request(
                f"http://127.0.0.1:{api_port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.monotonic()
            try:
                upstream = urllib.request.urlopen(req, timeout=600)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                self._send_json(exc.code, {"error": err_body or str(exc)})
                return
            except (OSError, urllib.error.URLError) as exc:
                self._send_json(502, {"error": f"Engine unreachable on port {api_port}: {exc}"})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            ttft_s: float | None = None
            last_usage: dict[str, Any] = {}
            last_timings: dict[str, Any] = {}
            finish = "stop"
            stream_tokens = 0
            try:
                with upstream:
                    for raw_line in upstream:
                        self.wfile.write(raw_line)
                        self.wfile.flush()
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = obj.get("choices")
                        if isinstance(choices, list) and choices:
                            c0 = choices[0]
                            delta = c0.get("delta") or {}
                            if delta.get("content") or delta.get("reasoning_content"):
                                if ttft_s is None:
                                    ttft_s = time.monotonic() - t0
                                stream_tokens += 1
                            if c0.get("finish_reason"):
                                finish = str(c0["finish_reason"])
                        if isinstance(obj.get("usage"), dict):
                            last_usage = obj["usage"]
                        if isinstance(obj.get("timings"), dict):
                            last_timings = obj["timings"]
            except (OSError, BrokenPipeError, ConnectionResetError):
                finish = "aborted"
            finally:
                wall_s = time.monotonic() - t0
                pt = _int(last_usage.get("prompt_tokens", last_timings.get("prompt_n", 0)))
                pt_details = last_usage.get("prompt_tokens_details") if isinstance(last_usage.get("prompt_tokens_details"), dict) else {}
                cached = _int(pt_details.get("cached_tokens", last_timings.get("cache_n", 0)))
                out_tok = _int(last_usage.get("completion_tokens", last_timings.get("predicted_n", stream_tokens)))
                pref = round(_num(last_timings.get("prompt_per_second", 0.0)), 1)
                dec = round(_num(last_timings.get("predicted_per_second", 0.0)), 1)
                if pt > 0 or out_tok > 0:
                    controller.record_request(
                        {
                            "id": f"ui-{int(time.time() * 1000)}",
                            "ts": round(time.time(), 2),
                            "engine": engine_name,
                            "source": "ui",
                            "prompt_tokens": pt,
                            "cached_tokens": cached,
                            "output_tokens": out_tok,
                            "ttft_s": round(ttft_s, 2) if ttft_s is not None else None,
                            "wall_s": round(wall_s, 2),
                            "prefill_tok_s": pref,
                            "decode_tok_s": dec,
                            "finish": finish,
                        }
                    )

    return Handler


class _FastHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer without slow reverse-DNS `socket.getfqdn()` in `server_bind`."""

    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        http.server.socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


def create_server(host: str, port: int, controller: EngineController) -> http.server.ThreadingHTTPServer:
    return _FastHTTPServer((host, port), _make_handler(controller))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strata-Metal minimal local web UI")
    parser.add_argument("--ui-host", default=DEFAULT_UI_HOST, help="UI bind host (default: 127.0.0.1)")
    parser.add_argument("--ui-port", type=int, default=DEFAULT_UI_PORT, help="UI bind port (default: 8090)")
    parser.add_argument("--api-port", type=int, default=None, help="Engine API port override (default: saved or 8080)")
    parser.add_argument("--strata-dir", default=None, help="Path to Strata-Metal writable data/models directory")
    parser.add_argument("--bundle-dir", default=None, help="Optional read-only app bundle resources directory")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")
    args = parser.parse_args(argv)

    strata_dir = resolve_strata_dir(args.strata_dir)
    bundle_dir = pathlib.Path(args.bundle_dir).expanduser().resolve() if args.bundle_dir else None
    controller = EngineController(strata_dir=strata_dir, api_port_override=args.api_port, bundle_dir=bundle_dir)
    server = create_server(args.ui_host, args.ui_port, controller)
    url = f"http://{args.ui_host}:{args.ui_port}/"
    print(f"Strata-Metal UI listening on {url} (strata_dir={strata_dir})", flush=True)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.3)
    finally:
        server.server_close()
        controller.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
