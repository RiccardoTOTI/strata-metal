"""Built-in coding tools matching ds4-agent's toolset, pure stdlib."""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import fnmatch
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time


IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", ".mypy_cache", ".pytest_cache"}


@dataclass
class ToolOutcome:
    ok: bool
    text: str
    summary: str = ""
    diff: str = ""
    ms: int = 0
    truncated: bool = False


@dataclass
class BashJob:
    job_id: int
    command: str
    proc: subprocess.Popen
    started_at: float
    chunks: list[bytes] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    finished_at: float | None = None
    _reader: threading.Thread | None = None

    def append(self, data: bytes) -> None:
        with self.lock:
            self.chunks.append(data)
            # Keep tail bounded to 2 MiB so runaway jobs cannot eat RAM.
            total = sum(len(c) for c in self.chunks)
            while total > 2 * 1024 * 1024 and len(self.chunks) > 1:
                total -= len(self.chunks.pop(0))

    def text(self) -> str:
        with self.lock:
            return b"".join(self.chunks).decode("utf-8", "replace")

    def running(self) -> bool:
        return self.proc.poll() is None


def _kill_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        else:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        try:
            proc.kill()
        except OSError:
            pass


def unified_diff_text(path: str, old: str, new: str, max_lines: int = 80) -> str:
    diff = list(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        )
    )
    if len(diff) > max_lines:
        extra = len(diff) - max_lines
        diff = diff[:max_lines] + [f"... ({extra} more diff lines)"]
    return "\n".join(diff)


def tool_schemas() -> list[dict]:
    """OpenAI function tool declarations matching ds4-agent's compact coding suite."""
    return [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a text file or line range. Use `more` if output is truncated.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path (relative to workspace or absolute)."},
                        "start_line": {"type": "integer", "description": "1-based starting line number (default 1)."},
                        "max_lines": {"type": "integer", "description": "Maximum number of lines to return (default 200)."},
                        "whole": {"type": "boolean", "description": "Read whole file up to the output character cap."},
                        "raw": {"type": "boolean", "description": "Omit line number prefixes."},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "more",
                "description": "Continue reading the remaining lines from the previous `read` call.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer", "description": "Number of lines to read next (default 200)."},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list",
                "description": "List entries in a directory (skips .git, __pycache__, node_modules).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path (default '.')."},
                        "depth": {"type": "integer", "description": "Traversal depth 1..4 (default 2)."},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search files for a literal or regex pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path": {"type": "string", "description": "Directory or file to search (default '.')."},
                        "mode": {"type": "string", "enum": ["literal", "regex"]},
                        "glob": {"type": "string", "description": "Optional filename glob (e.g. '*.py')."},
                        "context": {"type": "integer", "description": "Context lines around each match (0..5)."},
                        "max_results": {"type": "integer", "description": "Maximum matches to return (default 60)."},
                        "case_sensitive": {"type": "boolean"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "Create or overwrite a file atomically.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Replace exactly one occurrence of `old` with `new` in a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old": {"type": "string"},
                        "new": {"type": "string"},
                    },
                    "required": ["path", "old", "new"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command in the workspace. Long commands keep running as background jobs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout_sec": {"type": "integer", "description": "Seconds to wait before promoting to async job."},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash_status",
                "description": "Check status and recent output of a background bash job.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job": {"type": "integer", "description": "Job ID returned by `bash`."},
                        "tail_chars": {"type": "integer", "description": "Recent output characters to show."},
                    },
                    "required": ["job"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash_stop",
                "description": "Terminate a background bash job.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job": {"type": "integer", "description": "Job ID to terminate."},
                    },
                    "required": ["job"],
                },
            },
        },
    ]


MUTATING_TOOLS = {"write", "edit", "bash"}


class ToolRunner:
    """Executes built-in coding tools scoped to a workspace directory."""

    def __init__(
        self,
        cwd: Path,
        *,
        max_output_chars: int = 24000,
        bash_timeout_s: float = 60.0,
        allow_outside_cwd: bool = False,
    ):
        self.cwd = Path(cwd).resolve()
        self.max_output_chars = max(512, int(max_output_chars))
        self.bash_timeout_s = float(bash_timeout_s)
        self.allow_outside_cwd = allow_outside_cwd
        self._last_read: dict | None = None
        self._jobs: dict[int, BashJob] = {}
        self._next_job = 1
        self._jobs_lock = threading.Lock()

    def is_mutating(self, name: str) -> bool:
        return name in MUTATING_TOOLS

    def preview_action(self, name: str, args: dict) -> tuple[str, str]:
        """Short label + optional diff preview before executing (used for approval prompts)."""
        if name == "edit":
            rel = str(args.get("path") or "")
            old = str(args.get("old") or "")
            new = str(args.get("new") or "")
            try:
                p = self._resolve_path(rel, for_write=True)
                if p.is_file():
                    src = p.read_text(encoding="utf-8", errors="replace")
                    if src.count(old) == 1:
                        return f"edit {rel}", unified_diff_text(rel, src, src.replace(old, new, 1))
            except (OSError, ValueError):
                pass
            return f"edit {rel}", ""
        if name == "write":
            rel = str(args.get("path") or "")
            content = str(args.get("content") or "")
            old = ""
            try:
                p = self._resolve_path(rel, for_write=True)
                if p.is_file():
                    old = p.read_text(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
            diff = unified_diff_text(rel, old, content) if old != content else ""
            return f"write {rel} ({len(content)} bytes)", diff
        if name == "bash":
            cmd = str(args.get("command") or "").strip().replace("\n", " ; ")
            return f"bash: {cmd[:120]}", ""
        if name == "read":
            rng = ""
            if args.get("start_line") or args.get("max_lines"):
                s = int(args.get("start_line") or 1)
                n = int(args.get("max_lines") or 200)
                rng = f" ({s}-{s + n - 1})"
            return f"read {args.get('path', '')}{rng}", ""
        if name == "search":
            return f"search {args.get('query', '')!r} in {args.get('path', '.')}", ""
        if name == "list":
            return f"list {args.get('path', '.')}", ""
        return f"{name}", ""

    def run(self, name: str, args: dict, cancel: threading.Event | None = None) -> ToolOutcome:
        t0 = time.monotonic()
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return ToolOutcome(ok=False, text=f"error: unknown tool {name!r}", summary="unknown tool")
        try:
            outcome = handler(args if isinstance(args, dict) else {}, cancel=cancel)
        except Exception as exc:  # noqa: BLE001 - tool errors go back to the model
            outcome = ToolOutcome(ok=False, text=f"error: {exc}", summary=str(exc)[:80])
        outcome.ms = int((time.monotonic() - t0) * 1000)
        return outcome

    def close(self) -> None:
        with self._jobs_lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            _kill_group(job.proc)

    def _resolve_path(self, raw: str, *, for_write: bool = False) -> Path:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("path must be a non-empty string")
        p = Path(raw)
        resolved = (self.cwd / p).resolve() if not p.is_absolute() else p.resolve()
        if for_write and not self.allow_outside_cwd:
            try:
                resolved.relative_to(self.cwd)
            except ValueError:
                raise ValueError(f"path {raw!r} is outside workspace {self.cwd} (use --allow-outside-cwd to override)")
        return resolved

    def _rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.cwd))
        except ValueError:
            return str(p)

    def _cap(self, text: str) -> tuple[str, bool]:
        if len(text) <= self.max_output_chars:
            return text, False
        head = text[: self.max_output_chars]
        return f"{head}\n\n[... truncated: {len(text):,} chars total, showing first {self.max_output_chars:,}]", True

    # ------------------------------------------------------------------ read / more
    def _tool_read(self, args: dict, cancel=None) -> ToolOutcome:
        p = self._resolve_path(str(args.get("path") or ""))
        if not p.exists():
            return ToolOutcome(ok=False, text=f"error: file not found: {self._rel(p)}", summary="not found")
        if p.is_dir():
            return ToolOutcome(ok=False, text=f"error: {self._rel(p)} is a directory; use `list`", summary="is a directory")
        data = p.read_bytes()
        if b"\x00" in data[:4096]:
            return ToolOutcome(ok=False, text=f"error: {self._rel(p)} appears to be a binary file ({len(data):,} bytes)", summary="binary")
        lines = data.decode("utf-8", "replace").splitlines()
        total = len(lines)
        start = max(1, int(args.get("start_line") or 1))
        whole = bool(args.get("whole"))
        raw = bool(args.get("raw"))
        max_lines = total if whole else max(1, min(2000, int(args.get("max_lines") or 200)))
        if start > total and total > 0:
            return ToolOutcome(ok=False, text=f"error: start_line {start} exceeds file length ({total} lines)", summary="out of range")
        end = min(total, start + max_lines - 1)
        body = self._format_lines(lines, start, end, raw=raw)
        body, truncated = self._cap(body)
        more_left = end < total
        if more_left:
            self._last_read = {"path": p, "next_line": end + 1, "total": total, "raw": raw}
            body += f"\n[lines {start}-{end} of {total}; call `more` for line {end + 1}+]"
        else:
            self._last_read = None
        summary = f"{end - start + 1 if total else 0} lines" + (f" (of {total})" if more_left else "")
        return ToolOutcome(ok=True, text=body, summary=summary, truncated=truncated or more_left)

    def _tool_more(self, args: dict, cancel=None) -> ToolOutcome:
        if not self._last_read:
            return ToolOutcome(ok=False, text="error: no previous truncated `read` to continue", summary="nothing pending")
        count = max(1, min(2000, int(args.get("count") or 200)))
        state = self._last_read
        return self._tool_read({
            "path": str(state["path"]),
            "start_line": state["next_line"],
            "max_lines": count,
            "raw": state["raw"],
        })

    @staticmethod
    def _format_lines(lines: list[str], start: int, end: int, *, raw: bool) -> str:
        if not lines:
            return ""
        slice_ = lines[start - 1 : end]
        if raw:
            return "\n".join(slice_)
        width = len(str(end))
        return "\n".join(f"{idx:>{width}}| {line}" for idx, line in enumerate(slice_, start=start))

    # ------------------------------------------------------------------ list
    def _tool_list(self, args: dict, cancel=None) -> ToolOutcome:
        root = self._resolve_path(str(args.get("path") or "."))
        if not root.exists():
            return ToolOutcome(ok=False, text=f"error: directory not found: {self._rel(root)}", summary="not found")
        if not root.is_dir():
            return ToolOutcome(ok=False, text=f"error: {self._rel(root)} is not a directory", summary="not a dir")
        depth = max(1, min(4, int(args.get("depth") or 2)))
        entries: list[str] = []

        def walk(d: Path, level: int) -> None:
            if level > depth or len(entries) >= 500:
                return
            try:
                children = sorted(d.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower()))
            except OSError:
                return
            for child in children:
                if child.name in IGNORE_DIRS:
                    continue
                rel = self._rel(child)
                if child.is_dir():
                    entries.append(rel + "/")
                    if level < depth:
                        walk(child, level + 1)
                else:
                    entries.append(rel)
                if len(entries) >= 500:
                    entries.append("... (truncated at 500 entries)")
                    return

        walk(root, 1)
        text = "\n".join(entries) if entries else "(empty directory)"
        text, truncated = self._cap(text)
        return ToolOutcome(ok=True, text=text, summary=f"{len(entries)} entries", truncated=truncated)

    # ------------------------------------------------------------------ search
    def _tool_search(self, args: dict, cancel=None) -> ToolOutcome:
        query = str(args.get("query") or "")
        if not query:
            return ToolOutcome(ok=False, text="error: query must be non-empty", summary="empty query")
        target = self._resolve_path(str(args.get("path") or "."))
        if not target.exists():
            return ToolOutcome(ok=False, text=f"error: path not found: {self._rel(target)}", summary="not found")
        mode = str(args.get("mode") or "literal")
        glob = args.get("glob")
        context = max(0, min(5, int(args.get("context") or 0)))
        max_results = max(1, min(300, int(args.get("max_results") or 60)))
        case_sensitive = bool(args.get("case_sensitive", True))

        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "--line-number", "--no-heading", "--color", "never"]
            if mode == "literal":
                cmd.append("--fixed-strings")
            if not case_sensitive:
                cmd.append("--ignore-case")
            if context:
                cmd.extend(["-C", str(context)])
            if glob:
                cmd.extend(["--glob", str(glob)])
            cmd.extend(["--max-count", str(max_results), "--", query, str(target)])
            proc = subprocess.run(cmd, cwd=self.cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
            if proc.returncode not in (0, 1):
                return ToolOutcome(ok=False, text=f"error: rg failed: {proc.stderr.strip()[:300]}", summary="rg error")
            lines = proc.stdout.splitlines()[: max_results * (1 + 2 * context)]
            if not lines:
                return ToolOutcome(ok=True, text="no matches", summary="0 matches")
            rel_prefix = str(self.cwd) + os.sep
            cleaned = [ln.replace(rel_prefix, "") for ln in lines]
            text, truncated = self._cap("\n".join(cleaned))
            return ToolOutcome(ok=True, text=text, summary=f"{len(cleaned)} lines", truncated=truncated)

        # Pure-Python fallback when ripgrep is absent.
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(re.escape(query) if mode == "literal" else query, flags)
        matches: list[str] = []
        files = [target] if target.is_file() else self._iter_files(target, glob=str(glob) if glob else None)
        for fp in files:
            try:
                raw = fp.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                flines = raw.decode("utf-8", "replace").splitlines()
            except OSError:
                continue
            rel = self._rel(fp)
            for idx, ln in enumerate(flines):
                if pattern.search(ln):
                    lo = max(0, idx - context)
                    hi = min(len(flines), idx + context + 1)
                    for j in range(lo, hi):
                        matches.append(f"{rel}:{j + 1}: {flines[j]}")
                    if len(matches) >= max_results * (1 + 2 * context):
                        break
            if len(matches) >= max_results * (1 + 2 * context):
                break
        if not matches:
            return ToolOutcome(ok=True, text="no matches", summary="0 matches")
        text, truncated = self._cap("\n".join(matches))
        return ToolOutcome(ok=True, text=text, summary=f"{len(matches)} matches", truncated=truncated)

    def _iter_files(self, root: Path, *, glob: str | None = None):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
            for fn in sorted(filenames):
                if glob and not fnmatch.fnmatch(fn, glob):
                    continue
                yield Path(dirpath) / fn

    # ------------------------------------------------------------------ write / edit
    def _tool_write(self, args: dict, cancel=None) -> ToolOutcome:
        raw_path = str(args.get("path") or "")
        content = args.get("content")
        if not isinstance(content, str):
            return ToolOutcome(ok=False, text="error: content must be a string", summary="bad args")
        p = self._resolve_path(raw_path, for_write=True)
        old = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, p)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        rel = self._rel(p)
        lines_n = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        diff = unified_diff_text(rel, old, content) if old else ""
        return ToolOutcome(
            ok=True,
            text=f"wrote {rel} ({len(content.encode('utf-8')):,} bytes, {lines_n} lines)",
            summary=f"wrote {lines_n} lines",
            diff=diff,
        )

    def _tool_edit(self, args: dict, cancel=None) -> ToolOutcome:
        raw_path = str(args.get("path") or "")
        old = args.get("old")
        new = args.get("new")
        if not isinstance(old, str) or not isinstance(new, str):
            return ToolOutcome(ok=False, text="error: `old` and `new` must be strings", summary="bad args")
        if old == "":
            return ToolOutcome(ok=False, text="error: `old` must not be empty", summary="empty match")
        p = self._resolve_path(raw_path, for_write=True)
        if not p.is_file():
            return ToolOutcome(ok=False, text=f"error: file not found: {self._rel(p)}", summary="not found")
        src = p.read_text(encoding="utf-8")
        count = src.count(old)
        if count == 0:
            return ToolOutcome(ok=False, text=f"error: `old` text not found in {self._rel(p)}", summary="0 matches")
        if count > 1:
            return ToolOutcome(
                ok=False,
                text=f"error: `old` text matched {count} times in {self._rel(p)}; include more context for a unique match",
                summary=f"{count} matches",
            )
        updated = src.replace(old, new, 1)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            tmp.write_text(updated, encoding="utf-8")
            os.replace(tmp, p)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        rel = self._rel(p)
        diff = unified_diff_text(rel, src, updated)
        return ToolOutcome(ok=True, text=f"edited {rel}\n{diff}", summary="edited", diff=diff)

    # ------------------------------------------------------------------ bash (sync + async)
    def _tool_bash(self, args: dict, cancel=None) -> ToolOutcome:
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return ToolOutcome(ok=False, text="error: command must be non-empty", summary="empty command")
        timeout_s = float(args.get("timeout_sec") or self.bash_timeout_s)
        timeout_s = max(1.0, min(600.0, timeout_s))
        extra = {} if os.name == "nt" else {"start_new_session": True}
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=self.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            **extra,
        )
        with self._jobs_lock:
            jid = self._next_job
            self._next_job += 1
            job = BashJob(job_id=jid, command=cmd, proc=proc, started_at=time.monotonic())
            self._jobs[jid] = job

        def reader() -> None:
            try:
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read1(8192) if hasattr(proc.stdout, "read1") else proc.stdout.read(8192)
                    if not chunk:
                        break
                    job.append(chunk)
            except (OSError, ValueError):
                pass
            finally:
                job.finished_at = time.monotonic()

        t = threading.Thread(target=reader, daemon=True)
        job._reader = t
        t.start()

        deadline = time.monotonic() + timeout_s
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                _kill_group(proc)
                t.join(timeout=1.0)
                return ToolOutcome(ok=False, text="error: command interrupted by user", summary="interrupted")
            if time.monotonic() >= deadline:
                out = job.text()[-4000:]
                return ToolOutcome(
                    ok=True,
                    text=(
                        f"[running as background job {jid}, pid={proc.pid}; "
                        f"use bash_status(job={jid}) or bash_stop(job={jid})]\n{out}"
                    ).rstrip(),
                    summary=f"bg job {jid}",
                )
            time.sleep(0.05)

        t.join(timeout=2.0)
        rc = proc.returncode
        out = job.text()
        with self._jobs_lock:
            self._jobs.pop(jid, None)
        out, truncated = self._cap(out)
        prefix = f"exit {rc}"
        body = f"{prefix}\n{out}".rstrip()
        return ToolOutcome(ok=(rc == 0), text=body, summary=prefix, truncated=truncated)

    def _tool_bash_status(self, args: dict, cancel=None) -> ToolOutcome:
        jid = int(args.get("job") or 0)
        tail = max(200, min(self.max_output_chars, int(args.get("tail_chars") or 6000)))
        with self._jobs_lock:
            job = self._jobs.get(jid)
        if job is None:
            return ToolOutcome(ok=False, text=f"error: unknown bash job {jid}", summary="not found")
        state = "running" if job.running() else f"exit {job.proc.returncode}"
        elapsed = (job.finished_at or time.monotonic()) - job.started_at
        out = job.text()
        if len(out) > tail:
            out = "[... earlier output omitted ...]\n" + out[-tail:]
        return ToolOutcome(
            ok=True,
            text=f"job {jid} ({state}, {elapsed:.1f}s, pid={job.proc.pid})\n{out}".rstrip(),
            summary=state,
        )

    def _tool_bash_stop(self, args: dict, cancel=None) -> ToolOutcome:
        jid = int(args.get("job") or 0)
        with self._jobs_lock:
            job = self._jobs.get(jid)
        if job is None:
            return ToolOutcome(ok=False, text=f"error: unknown bash job {jid}", summary="not found")
        if not job.running():
            return ToolOutcome(ok=True, text=f"job {jid} already exited with {job.proc.returncode}", summary="already stopped")
        _kill_group(job.proc)
        if job._reader is not None:
            job._reader.join(timeout=1.5)
        return ToolOutcome(ok=True, text=f"stopped job {jid} (pid={job.proc.pid})", summary="stopped")
