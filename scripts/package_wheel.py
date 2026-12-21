#!/usr/bin/env python3
"""Package an OMK-ready macOS arm64 Python wheel for Strata Metal.

Bundles:
  - strata_metal/__init__.py, strata_metal/__main__.py
  - strata_metal/bin/strata (+ optional strata-vision) and relocatable metal/ MSL sources
  - serve/ runtime package (server.py, server_parts/, chat_template.jinja, web/)
  - strata_control/ runtime package
  - strata_tokenizer.py (from terminal/tools/strata_tokenizer.py)

Uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import re
import zipfile
from pathlib import Path

FIXED_DATE_TIME = (2026, 1, 1, 0, 0, 0)
PEP440_RE = re.compile(
    r"^[0-9]+(\.[0-9]+)*((a|b|rc)[0-9]+)?(\.post[0-9]+)?(\.dev[0-9]+)?$"
)

RUNTIME_REQUIRES = (
    "jinja2>=3.1",
    "regex",
    "psutil",
)


def normalize_pep440(raw: str) -> str:
    """Normalize a git release tag (e.g. v0.2.32-metal.1) to a valid PEP 440 version."""
    v = raw.strip()
    if v.startswith("v"):
        v = v[1:]
    v = re.sub(r"-metal\.([0-9]+)$", r".\1", v)
    v = re.sub(r"-rc\.?([0-9]+)$", r"rc\1", v)
    v = re.sub(r"-alpha\.?([0-9]+)$", r"a\1", v)
    v = re.sub(r"-beta\.?([0-9]+)$", r"b\1", v)
    if not PEP440_RE.match(v):
        raise ValueError(f"cannot normalize version {raw!r} to PEP 440 (got {v!r})")
    return v


def _should_skip_serve(rel: Path) -> bool:
    parts = rel.parts
    if "__pycache__" in parts or "fixtures" in parts:
        return True
    name = rel.name
    if name.startswith("test_") or name == "mcp_fake_server.py":
        return True
    if rel.suffix == ".pyc":
        return True
    # Only include Python files, chat_template.jinja, and web UI assets
    if "web" in parts:
        return False
    return rel.suffix not in (".py", ".jinja")


def _should_skip_strata_control(rel: Path) -> bool:
    parts = rel.parts
    if "__pycache__" in parts:
        return True
    name = rel.name
    if name.startswith("test_") or rel.suffix != ".py":
        return True
    return False


def collect_entries(
    repo_root: Path,
    build_dir: Path,
    vision_bin: Path | None,
) -> list[tuple[str, bytes, int]]:
    """Collect (arcname, data, unix_mode) entries for the wheel."""
    entries: list[tuple[str, bytes, int]] = []

    def add_file(arcname: str, src: Path, mode: int = 0o100644) -> None:
        entries.append((arcname, src.read_bytes(), mode))

    strata_exe = build_dir / "strata"
    if not strata_exe.is_file():
        raise FileNotFoundError(f"missing strata binary: {strata_exe}")

    # 1. strata_metal entry point + bundled native binary & Metal MSL runtime files
    pkg_dir = repo_root / "terminal" / "strata_metal"
    for py in ("__init__.py", "__main__.py"):
        add_file(f"strata_metal/{py}", pkg_dir / py)

    add_file("strata_metal/bin/strata", strata_exe, mode=0o100755)
    nc_exe = build_dir / "strata-nemochonk"
    if nc_exe.is_file():
        add_file("strata_metal/bin/strata-nemochonk", nc_exe, mode=0o100755)
    muse_exe = build_dir / "strata-muse"
    if muse_exe.is_file():
        add_file("strata_metal/bin/strata-muse", muse_exe, mode=0o100755)
    if vision_bin is not None and vision_bin.is_file():
        add_file("strata_metal/bin/strata-vision", vision_bin, mode=0o100755)

    for p in sorted((repo_root / "engine" / "metal" / "kernels").glob("*.metal")):
        add_file(f"strata_metal/bin/metal/kernels/{p.name}", p)
    for p in sorted((repo_root / "engine" / "metal" / "src" / "engine" / "msl").glob("*.metal")):
        add_file(f"strata_metal/bin/metal/engine-msl/{p.name}", p)
    add_file(
        "strata_metal/bin/metal/strata-quant-common.h",
        repo_root / "engine" / "include" / "strata" / "quant" / "strata-quant-common.h",
    )

    # 2. serve/ runtime package
    serve_root = repo_root / "terminal" / "serve"
    for p in sorted(serve_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(serve_root)
        if _should_skip_serve(rel):
            continue
        add_file(f"serve/{rel.as_posix()}", p)

    # 3. strata_control/ runtime package
    sc_root = repo_root / "terminal" / "strata_control"
    for p in sorted(sc_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(sc_root)
        if _should_skip_strata_control(rel):
            continue
        add_file(f"strata_control/{rel.as_posix()}", p)

    # 4. strata_tokenizer module
    add_file(
        "strata_tokenizer.py",
        repo_root / "terminal" / "tools" / "strata_tokenizer.py",
    )

    return entries


def _record_line(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={b64},{len(data)}"


def build_wheel(
    repo_root: Path,
    version: str,
    build_dir: Path,
    vision_bin: Path | None,
    out_dir: Path,
    platform_tag: str = "macosx_14_0_arm64",
) -> tuple[Path, Path]:
    """Build the .whl and .whl.sha256 files and return their paths."""
    pep_ver = normalize_pep440(version)
    dist_name = "strata_metal"
    dist_info = f"{dist_name}-{pep_ver}.dist-info"
    tag = f"py3-none-{platform_tag}"
    whl_name = f"{dist_name}-{pep_ver}-{tag}.whl"

    entries = collect_entries(repo_root, build_dir, vision_bin)

    metadata_lines = [
        "Metadata-Version: 2.1",
        "Name: strata-metal",
        f"Version: {pep_ver}",
        "Summary: Strata Metal Apple Silicon Metal 4 LLM inference engine and OpenAI-compatible HTTP server",
        "License: MIT",
        "Requires-Python: >=3.10",
    ]
    for req in RUNTIME_REQUIRES:
        metadata_lines.append(f"Requires-Dist: {req}")
    metadata_bytes = ("\n".join(metadata_lines) + "\n").encode("utf-8")

    wheel_bytes = (
        "Wheel-Version: 1.0\n"
        "Generator: strata-metal/scripts/package_wheel.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {tag}\n"
    ).encode("utf-8")

    license_bytes = (repo_root / "LICENSE").read_bytes()

    entries.append((f"{dist_info}/METADATA", metadata_bytes, 0o100644))
    entries.append((f"{dist_info}/WHEEL", wheel_bytes, 0o100644))
    entries.append((f"{dist_info}/LICENSE", license_bytes, 0o100644))
    entries.sort(key=lambda item: item[0])

    record_path = f"{dist_info}/RECORD"
    record_lines = [_record_line(name, data) for name, data, _ in entries]
    record_lines.append(f"{record_path},,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")
    entries.append((record_path, record_bytes, 0o100644))

    out_dir.mkdir(parents=True, exist_ok=True)
    whl_path = out_dir / whl_name
    sha_path = out_dir / f"{whl_name}.sha256"

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data, mode in entries:
            zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(zi, data)

    whl_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{whl_sha}  {whl_name}\n", encoding="utf-8")
    return whl_path, sha_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package OMK-ready Strata Metal wheel")
    ap.add_argument("--version", required=True, help="Release version or git tag (e.g. v0.2.32-metal.1)")
    ap.add_argument("--build-dir", required=True, type=Path, help="CMake build dir containing strata")
    ap.add_argument("--vision-bin", type=Path, default=None, help="Optional path to strata-vision binary")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for .whl and .sha256")
    ap.add_argument("--platform-tag", default="macosx_14_0_arm64", help="Wheel platform tag")
    args = ap.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    whl_path, sha_path = build_wheel(
        repo_root=repo_root,
        version=args.version,
        build_dir=args.build_dir.resolve(),
        vision_bin=args.vision_bin.resolve() if args.vision_bin else None,
        out_dir=args.out_dir.resolve(),
        platform_tag=args.platform_tag,
    )
    print(f"Built {whl_path} ({whl_path.stat().st_size} bytes)")
    print(sha_path.read_text(encoding="utf-8").strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
