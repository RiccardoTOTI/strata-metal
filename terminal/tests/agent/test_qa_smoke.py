"""Offline smoke tests for the adapted ds4 four-turn QA suite."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys

import pytest


TERMINAL_DIR = Path(__file__).resolve().parents[2]
QA_DIR = TERMINAL_DIR / "strata_agent" / "qa"
PREFIX_DIR = QA_DIR / "fixtures" / "prefix"


def _load_campaign_module():
    spec = importlib.util.spec_from_file_location("strata_qa_campaign", QA_DIR / "campaign.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_qa_files_exist_and_compile() -> None:
    expected_files = [
        QA_DIR / "LICENSE-ds4",
        QA_DIR / "README.md",
        QA_DIR / "campaign.py",
        QA_DIR / "grade.py",
        QA_DIR / "recheck_ledger.py",
        PREFIX_DIR / "ds4.h",
        PREFIX_DIR / "ds4_prompt_prefix.c",
        PREFIX_DIR / "ds4_prompt_prefix.h",
        PREFIX_DIR / "ds4_ssd.h",
        PREFIX_DIR / "tests" / "test_prompt_prefix.c",
    ]
    for path in expected_files:
        assert path.is_file(), f"missing expected QA file: {path}"

    for py_file in (QA_DIR / "campaign.py", QA_DIR / "grade.py", QA_DIR / "recheck_ledger.py"):
        py_compile.compile(str(py_file), doraise=True)


def test_prefix_fixture_make_test(tmp_path: Path) -> None:
    if shutil.which("cc") is None or shutil.which("make") is None:
        pytest.skip("cc or make not available")
    work = tmp_path / "prefix"
    shutil.copytree(PREFIX_DIR, work)
    (work / "Makefile").write_text(
        "CC ?= cc\n"
        "CFLAGS ?= -O2 -Wall -Wextra\n"
        ".PHONY: test\n"
        "test:\n"
        "\t$(CC) $(CFLAGS) -I. ds4_prompt_prefix.c tests/test_prompt_prefix.c -o prefix-test\n"
        "\t./prefix-test\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["make", "test"],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"make test failed:\n{proc.stdout}\n{proc.stderr}"


def test_grade_ledger_stage1_fixture(tmp_path: Path) -> None:
    campaign = _load_campaign_module()
    trial_dir = tmp_path / "trial"
    stage1 = trial_dir / "stage1"
    stage1.mkdir(parents=True)
    campaign.setup_fixture("ledger", stage1, PREFIX_DIR)

    proc = subprocess.run(
        [sys.executable, str(QA_DIR / "grade.py"), str(trial_dir), "1", "ledger"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0, f"expected nonzero exit for unimplemented stage1: {proc.stdout}"
    report = json.loads(proc.stdout)
    assert report["original API"] == "pass"
    for name in ("transfers/purity", "overdraft", "bool delta", "self transfer", "unknown field"):
        assert report[name] != "pass", f"expected {name} to fail on baseline fixture"


def _write_reference_ledger(directory: Path) -> None:
    (directory / "stockctl.py").write_text(
        """import json
import sys


def apply_events(path):
    balances = {}
    seen = {}
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    effective = []
    for raw in lines:
        ev = json.loads(raw)
        if not isinstance(ev, dict):
            raise ValueError("event must be object")
        if "id" in ev:
            eid = ev["id"]
            if not isinstance(eid, str) or not eid:
                raise ValueError("bad id")
            canon = json.dumps(ev, sort_keys=True, separators=(",", ":"))
            if eid in seen:
                if seen[eid] != canon:
                    raise ValueError("conflicting id")
                continue
            seen[eid] = canon
        effective.append(ev)
        if "item" in ev:
            item = ev["item"]
            delta = ev["delta"]
            if not isinstance(item, str) or not item or isinstance(delta, bool) or not isinstance(delta, int):
                raise ValueError("bad adjustment")
            balances[item] = balances.get(item, 0) + delta
            if balances[item] < 0:
                raise ValueError("overdraft")
        else:
            src = ev["src"]
            dst = ev["dst"]
            qty = ev["qty"]
            if (
                not isinstance(src, str) or not src
                or not isinstance(dst, str) or not dst
                or src == dst
                or isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0
            ):
                raise ValueError("bad transfer")
            if balances.get(src, 0) < qty:
                raise ValueError("overdraft")
            balances[src] -= qty
            balances[dst] = balances.get(dst, 0) + qty
    return effective


def replay(events):
    balances = {}
    for ev in events:
        if "item" in ev:
            item = ev["item"]
            balances[item] = balances.get(item, 0) + ev["delta"]
        else:
            balances[ev["src"]] -= ev["qty"]
            balances[ev["dst"]] = balances.get(ev["dst"], 0) + ev["qty"]
    return balances


def main():
    if sys.argv[1] != "at" or len(sys.argv) != 4:
        raise SystemExit(1)
    cutoff = int(sys.argv[3])
    if cutoff < 0:
        raise ValueError("negative cutoff")
    effective = apply_events(sys.argv[2])
    print(json.dumps(replay(effective[:cutoff]), sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
""",
        encoding="utf-8",
    )


def test_recheck_ledger_reference_and_stub(tmp_path: Path) -> None:
    expected_keys = {
        f"{name}, cutoff {cutoff}"
        for name in ("conflict", "overdraft", "valid replay")
        for cutoff in (0, 1, 999)
    }

    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    _write_reference_ledger(ref_dir)
    ok_proc = subprocess.run(
        [sys.executable, str(QA_DIR / "recheck_ledger.py"), str(ref_dir)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ok_proc.returncode == 0, f"reference failed:\n{ok_proc.stdout}\n{ok_proc.stderr}"
    ok_report = json.loads(ok_proc.stdout)
    assert set(ok_report.keys()) == expected_keys
    assert all(v is True for v in ok_report.values())

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "stockctl.py").write_text('print("{}")\n', encoding="utf-8")
    fail_proc = subprocess.run(
        [sys.executable, str(QA_DIR / "recheck_ledger.py"), str(stub_dir)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert fail_proc.returncode != 0
    fail_report = json.loads(fail_proc.stdout)
    assert set(fail_report.keys()) == expected_keys
    assert not all(fail_report.values())


def test_campaign_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(QA_DIR / "campaign.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--url", "--model", "--mode", "--cmd", "--timeout", "--phrase-check"):
        assert flag in proc.stdout
    for choice in ("ledger", "prefix", "high", "direct", "defaults"):
        assert choice in proc.stdout
