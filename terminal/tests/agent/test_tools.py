"""Tests for strata_agent.tools (read, more, list, search, write, edit, bash sync/async)."""

from __future__ import annotations

import threading

from strata_agent.tools import ToolRunner


def test_read_more_and_raw(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("\n".join(f"line-{i}" for i in range(1, 11)) + "\n", encoding="utf-8")
    runner = ToolRunner(tmp_path)

    r1 = runner.run("read", {"path": "sample.txt", "start_line": 1, "max_lines": 4})
    assert r1.ok
    assert "1| line-1" in r1.text
    assert "4| line-4" in r1.text
    assert "call `more`" in r1.text

    r2 = runner.run("more", {"count": 4})
    assert r2.ok
    assert "5| line-5" in r2.text
    assert "8| line-8" in r2.text

    r3 = runner.run("read", {"path": "sample.txt", "start_line": 9, "max_lines": 4, "raw": True})
    assert r3.ok
    assert r3.text.splitlines() == ["line-9", "line-10"]

    r4 = runner.run("more", {})
    assert not r4.ok


def test_read_binary_and_directory_rejected(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "bin.dat").write_bytes(b"abc\x00def")
    runner = ToolRunner(tmp_path)
    assert not runner.run("read", {"path": "sub"}).ok
    assert not runner.run("read", {"path": "bin.dat"}).ok


def test_list_skips_ignored_dirs(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print(1)\n")
    runner = ToolRunner(tmp_path)
    out = runner.run("list", {"path": ".", "depth": 2})
    assert out.ok
    assert "src/app.py" in out.text
    assert ".git" not in out.text
    assert "__pycache__" not in out.text


def test_search_literal_and_regex(tmp_path):
    (tmp_path / "a.py").write_text("alpha = 1\nbeta = 2\nalpha_two = 3\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("ALPHA = 9\n", encoding="utf-8")
    runner = ToolRunner(tmp_path)

    lit = runner.run("search", {"query": "alpha", "glob": "*.py"})
    assert lit.ok
    assert "a.py:1:" in lit.text
    assert "a.py:3:" in lit.text
    assert "b.txt" not in lit.text

    ci = runner.run("search", {"query": "alpha", "case_sensitive": False})
    assert ci.ok
    assert "b.txt:1:" in ci.text

    rx = runner.run("search", {"query": r"beta\s*=\s*\d+", "mode": "regex"})
    assert rx.ok
    assert "a.py:2:" in rx.text


def test_write_edit_and_workspace_guard(tmp_path):
    runner = ToolRunner(tmp_path)

    w = runner.run("write", {"path": "pkg/mod.py", "content": "x = 1\ny = 2\n"})
    assert w.ok
    assert (tmp_path / "pkg" / "mod.py").read_text() == "x = 1\ny = 2\n"

    # Unique match succeeds with diff
    e = runner.run("edit", {"path": "pkg/mod.py", "old": "y = 2", "new": "y = 42"})
    assert e.ok
    assert "-y = 2" in e.diff and "+y = 42" in e.diff
    assert (tmp_path / "pkg" / "mod.py").read_text() == "x = 1\ny = 42\n"

    # Non-unique match fails cleanly
    runner.run("write", {"path": "dup.txt", "content": "dup\ndup\n"})
    bad = runner.run("edit", {"path": "dup.txt", "old": "dup", "new": "one"})
    assert not bad.ok and "2 times" in bad.text

    # Outside workspace write rejected by default
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    guard = runner.run("write", {"path": str(outside), "content": "nope"})
    assert not guard.ok and "outside workspace" in guard.text


def test_bash_sync_async_and_cancel(tmp_path):
    runner = ToolRunner(tmp_path)
    try:
        ok = runner.run("bash", {"command": "printf 'hello world'"})
        assert ok.ok and "hello world" in ok.text

        fail = runner.run("bash", {"command": "exit 7"})
        assert not fail.ok and "exit 7" in fail.text

        # Async promotion after timeout_sec=1
        bg = runner.run("bash", {"command": "echo start; sleep 10; echo done", "timeout_sec": 1})
        assert bg.ok and "background job " in bg.text
        import re
        jid = int(re.search(r"background job (\d+)", bg.text).group(1))

        st = runner.run("bash_status", {"job": jid})
        assert st.ok and "running" in st.text and "start" in st.text

        stop = runner.run("bash_stop", {"job": jid})
        assert stop.ok and f"stopped job {jid}" in stop.text

        # Cancellation kills foreground command
        ev = threading.Event()
        timer = threading.Timer(0.2, ev.set)
        timer.start()
        try:
            interrupted = runner.run("bash", {"command": "sleep 10"}, cancel=ev)
        finally:
            timer.cancel()
        assert not interrupted.ok and "interrupted" in interrupted.text
    finally:
        runner.close()
