"""Minimal dependency-free terminal UI with spinner, basic markdown, and sticky status bar."""

from __future__ import annotations

import os
import re
import shutil
import signal
import sys
import threading
import time

from strata_agent import WAITING_MARKER
from strata_agent.config import AgentConfig
from strata_agent.loop import TurnStats
from strata_agent.session import Session
from strata_agent.tools import ToolOutcome

_SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_FENCE_OPEN_RE = re.compile(r"^(\s*)```([^\s`]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*`{3,}\s*$")
_HRULE_RE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_QUOTE_RE = re.compile(r"^(\s*)>\s?(.*)$")
_ULIST_RE = re.compile(r"^(\s*)([-*])\s+(.*)$")
_OLIST_RE = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_BLOCK_PREFIX_RE = re.compile(r"^\s*(?:$|#{1,6}(?:\s|$)|`{1,3}|>|[-*](?:\s|$)|\d+[.)]?(?:\s|$)|[-*_](?:\s*[-*_])*$)")


def _fmt_tokens(n: int) -> str:
    if n >= 1000:
        return f"{n / 1000:.1f}k" if n < 100000 else f"{n // 1000}k"
    return str(n)


def _color_enabled(no_color: bool, stream) -> bool:
    if no_color or os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def _rl_wrap(seq: str) -> str:
    """Wrap ANSI escapes for GNU/libedit readline prompt width calculation."""
    return f"\001{seq}\002"


def _find_closing(text: str, start: int, delim: str) -> int:
    """Return index of closing delim starting at >= start, or -1 if absent."""
    idx = text.find(delim, start)
    while idx != -1:
        if delim == "*" and (
            (idx + 1 < len(text) and text[idx + 1] == "*")
            or (idx > 0 and text[idx - 1] == "*")
        ):
            idx = text.find(delim, idx + 1)
            continue
        return idx
    return -1


def render_inline_markdown(text: str, *, color: bool = True, _depth: int = 0) -> str:
    """Render basic inline markdown (`code`, **bold**, *italic*, [label](url))."""
    if not color or not text or _depth > 3:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Inline code: `...` or ``...``
        if ch == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            ticks = text[i:j]
            end = text.find(ticks, j)
            if end != -1 and end > j:
                out.append(f"\033[36m{text[j:end]}\033[0m")
                i = end + len(ticks)
                continue
            out.append(ticks)
            i = j
            continue

        # Link: [label](url)
        if ch == "[":
            close_br = text.find("]", i + 1)
            if close_br > i + 1 and close_br + 1 < n and text[close_br + 1] == "(":
                close_par = text.find(")", close_br + 2)
                if close_par > close_br + 2:
                    label = text[i + 1:close_br]
                    url = text[close_br + 2:close_par]
                    rendered_label = render_inline_markdown(label, color=True, _depth=_depth + 1)
                    out.append(f"\033[4;36m{rendered_label}\033[0m\033[2m ({url})\033[0m")
                    i = close_par + 1
                    continue

        # Bold: **...**
        if ch == "*" and i + 1 < n and text[i + 1] == "*":
            if i + 2 < n and text[i + 2] != " ":
                end = text.find("**", i + 2)
                if end > i + 2 and text[end - 1] != " ":
                    inner = render_inline_markdown(text[i + 2:end], color=True, _depth=_depth + 1)
                    # Re-apply bold after any nested resets.
                    inner = inner.replace("\033[0m", "\033[0m\033[1m")
                    out.append(f"\033[1m{inner}\033[0m")
                    i = end + 2
                    continue
            out.append("**")
            i += 2
            continue

        # Italic: *...* (avoid matching intraword multiplication like a*b*c)
        if ch == "*" and (i == 0 or not text[i - 1].isalnum()):
            if i + 1 < n and text[i + 1] not in (" ", "*"):
                end = _find_closing(text, i + 1, "*")
                if end > i + 1 and text[end - 1] != " ":
                    if end + 1 >= n or not text[end + 1].isalnum():
                        inner = render_inline_markdown(text[i + 1:end], color=True, _depth=_depth + 1)
                        inner = inner.replace("\033[0m", "\033[0m\033[3m")
                        out.append(f"\033[3m{inner}\033[0m")
                        i = end + 1
                        continue

        out.append(ch)
        i += 1
    return "".join(out)


class MarkdownStream:
    """Incremental line-aware markdown formatter for streamed terminal output."""

    def __init__(self, *, color: bool = True, width: int = 80):
        self.color = color
        self.width = width
        self._buf = ""
        self._in_code = False
        self._line_partial = False

    def reset(self) -> None:
        self._buf = ""
        self._in_code = False
        self._line_partial = False

    def _render_line(self, line: str) -> str:
        if not self.color:
            return line
        if self._in_code:
            if _FENCE_CLOSE_RE.match(line):
                self._in_code = False
                return "\033[2m╰\033[0m"
            return f"\033[2m│ \033[0m{line}"

        m = _FENCE_OPEN_RE.match(line)
        if m:
            self._in_code = True
            lang = m.group(2)
            label = f"╭ {lang}" if lang else "╭ code"
            return f"{m.group(1)}\033[2m{label}\033[0m"

        if _HRULE_RE.match(line):
            return f"\033[2m{'─' * min(40, max(12, self.width - 4))}\033[0m"

        m = _HEADING_RE.match(line)
        if m:
            inner = render_inline_markdown(m.group(2), color=True)
            inner = inner.replace("\033[0m", "\033[0m\033[1;36m")
            return f"\033[1;36m{inner}\033[0m"

        m = _QUOTE_RE.match(line)
        if m:
            inner = render_inline_markdown(m.group(2), color=True)
            inner = inner.replace("\033[0m", "\033[0m\033[2;3m")
            return f"{m.group(1)}\033[2m│ \033[0m\033[2;3m{inner}\033[0m"

        m = _ULIST_RE.match(line)
        if m:
            inner = render_inline_markdown(m.group(3), color=True)
            return f"{m.group(1)}\033[36m• \033[0m{inner}"

        m = _OLIST_RE.match(line)
        if m:
            inner = render_inline_markdown(m.group(3), color=True)
            return f"{m.group(1)}\033[36m{m.group(2)} \033[0m{inner}"

        return render_inline_markdown(line, color=True)

    def _safe_prefix_end(self, text: str) -> int:
        """Return safe char count to emit early on a plain-text line before newline."""
        if not text:
            return 0
        # Wait if the start still looks like a block-level markdown prefix.
        if not self._line_partial and _BLOCK_PREFIX_RE.match(text):
            return 0
        # Find the last whitespace boundary while not inside an inline marker.
        last_ws = -1
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in ("`", "*", "["):
                # Wait for newline once an inline marker opens on the current tail.
                return max(0, last_ws)
            if ch.isspace():
                last_ws = i + 1
            i += 1
        return max(0, last_ws)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self.color:
            return chunk
        self._buf += chunk
        out: list[str] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if self._line_partial:
                out.append(render_inline_markdown(line, color=True) + "\n")
                self._line_partial = False
            else:
                out.append(self._render_line(line) + "\n")

        # Stream plain prose word-by-word so the terminal feels instant before '\n'.
        if self._buf and not self._in_code:
            cut = self._safe_prefix_end(self._buf)
            if cut > 0:
                out.append(self._buf[:cut])
                self._buf = self._buf[cut:]
                self._line_partial = True
        return "".join(out)

    def flush(self) -> str:
        if not self.color or not self._buf:
            self._buf = ""
            self._line_partial = False
            return ""
        tail = self._buf
        self._buf = ""
        if self._line_partial:
            self._line_partial = False
            return render_inline_markdown(tail, color=True)
        return self._render_line(tail)


class _Spinner:
    """Thread-safe braille spinner shown while waiting for the first token."""

    def __init__(self, out, lock: threading.RLock, *, interval: float = 0.08):
        self._out = out
        self._lock = lock
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._label = "waiting"
        self._started_at = 0.0
        self._drawn = False
        self._idx = 0

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and not self._stop.is_set()

    def start(self, label: str = "waiting") -> None:
        self.stop()
        with self._lock:
            self._label = label
            self._started_at = time.monotonic()
            self._stop = threading.Event()
            self._idx = 0
            self._drawn = False
            self._draw_locked()
            t = threading.Thread(target=self._run, args=(self._stop,), daemon=True)
            self._thread = t
            t.start()

    def _draw_locked(self) -> None:
        frame = _SPINNER_FRAMES[self._idx % len(_SPINNER_FRAMES)]
        self._idx += 1
        elapsed = max(0.0, time.monotonic() - self._started_at)
        self._out.write(f"\r\033[K\033[36m{frame}\033[0m \033[2m{self._label}… {elapsed:.1f}s\033[0m")
        self._out.flush()
        self._drawn = True

    def _run(self, stop: threading.Event) -> None:
        while not stop.wait(self._interval):
            with self._lock:
                if stop.is_set():
                    break
                self._draw_locked()

    def stop(self) -> None:
        with self._lock:
            stop = self._stop
            t = self._thread
            self._thread = None
            stop.set()
        if t is not None and t is not threading.current_thread():
            t.join(timeout=0.5)
        with self._lock:
            if self._drawn:
                self._out.write("\r\033[K")
                self._out.flush()
                self._drawn = False


class MinimalUI:
    """Calm, compact terminal interface with spinner, basic markdown, diffs, and sticky status bar."""

    def __init__(
        self,
        *,
        no_color: bool = False,
        out=None,
        err=None,
        show_thinking: bool = True,
        spinner: bool = True,
        markdown: bool = True,
        sticky_status: bool = True,
    ):
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr
        self.color = _color_enabled(no_color, self.out)
        self.show_thinking = show_thinking
        self.spinner_enabled = bool(spinner and self.color)
        self.markdown_enabled = bool(markdown and self.color)
        self.sticky_enabled = bool(sticky_status and self.color)
        self._lock = threading.RLock()
        self._spinner = _Spinner(self.out, self._lock)
        self._md = MarkdownStream(color=self.markdown_enabled, width=self._term_size()[0])
        self._in_reasoning = False
        self._wrote_content = False
        self._wrote_reasoning = False
        self._sticky_active = False
        self._sticky_rows = 0
        self._resized = False
        self._prev_winch = None
        self._model_label = "strata"
        self._activity = "ready"
        self._last_stats = TurnStats()
        self._last_session: Session | None = None
        self._last_cfg: AgentConfig | None = None
        self._setup_readline()

    def _term_size(self) -> tuple[int, int]:
        size = shutil.get_terminal_size((80, 24))
        return max(20, int(size.columns)), max(6, int(size.lines))

    def _setup_readline(self) -> None:
        if not getattr(sys.stdin, "isatty", lambda: False)():
            return
        try:
            import readline  # noqa: F401 - enables arrow keys and history editing
        except ImportError:
            pass

    def _install_winch(self) -> None:
        if self._prev_winch is not None or not hasattr(signal, "SIGWINCH"):
            return
        if threading.current_thread() is not threading.main_thread():
            return

        def _on_winch(_signum, _frame):
            self._resized = True

        self._prev_winch = signal.signal(signal.SIGWINCH, _on_winch)

    def _restore_winch(self) -> None:
        if self._prev_winch is None or not hasattr(signal, "SIGWINCH"):
            return
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGWINCH, self._prev_winch)
        self._prev_winch = None

    def _c(self, code: str, text: str) -> str:
        if not self.color:
            return text
        return f"\033[{code}m{text}\033[0m"

    def _dim(self, text: str) -> str:
        return self._c("2", text)

    def _accent(self, text: str) -> str:
        return self._c("36", text)

    def _green(self, text: str) -> str:
        return self._c("32", text)

    def _red(self, text: str) -> str:
        return self._c("31", text)

    def _yellow(self, text: str) -> str:
        return self._c("33", text)

    def _rule(self) -> str:
        cols, _ = self._term_size()
        width = min(88, max(40, cols))
        return self._dim("─" * width)

    def _status_segments(
        self,
        stats: TurnStats | None = None,
        session: Session | None = None,
        cfg: AgentConfig | None = None,
    ) -> list[tuple[int, str]]:
        """Return (priority, text) status items; lower priority numbers drop first on narrow terminals."""
        st = stats if stats is not None else self._last_stats
        sess = session if session is not None else self._last_session
        conf = cfg if cfg is not None else self._last_cfg
        if conf is None:
            return []
        ctx_used = st.prompt_tokens or (sess.last_prompt_tokens if sess is not None else 0)
        pct = f" ({int(round(100 * ctx_used / conf.ctx_tokens))}%)" if conf.ctx_tokens > 0 and ctx_used > 0 else ""
        items: list[tuple[int, str]] = [(10, f"ctx {_fmt_tokens(ctx_used)}/{_fmt_tokens(conf.ctx_tokens)}{pct}")]
        if st.completion_tokens:
            items.append((3, f"+{st.completion_tokens} tok"))
        if st.tok_per_s > 0:
            items.append((9, f"{st.tok_per_s:.1f} tok/s"))
        if st.tool_calls:
            items.append((4, f"{st.tool_calls} tool{'s' if st.tool_calls != 1 else ''}"))
        if st.cached_tokens:
            items.append((2, f"cache {_fmt_tokens(st.cached_tokens)}"))
        items.append((7, f"think:{conf.think}"))
        if conf.loop_passes is not None:
            items.append((6, f"loop:{conf.loop_passes}"))
        items.append((5, f"approve:{conf.approve}"))
        return items

    def _status_text(self, stats: TurnStats | None = None, session: Session | None = None, cfg: AgentConfig | None = None) -> str:
        items = self._status_segments(stats, session, cfg)
        if not items:
            return f" {self._model_label} · {self._activity} "
        return " · ".join(text for _, text in items)

    def _format_sticky_bar(self, cols: int) -> str:
        if cols <= 0:
            return ""
        right = self._activity
        items = [(11, self._model_label)] + self._status_segments()
        # Drop lowest-priority segments before truncating mid-token so standard 80-100 col bars stay crisp.
        reserve_right = (len(right) + 3) if (right and cols >= 48) else 0
        budget = max(1, cols - 2 - reserve_right)
        active = list(range(len(items)))
        while True:
            left = " · ".join(items[i][1] for i in active)
            if len(left) <= budget or len(active) <= 1:
                break
            drop_pos = min(active, key=lambda idx: (items[idx][0], -idx))
            active.remove(drop_pos)
        left = " · ".join(items[i][1] for i in active)
        if len(left) > budget:
            left = left[: max(0, budget - 1)] + "…"
        if reserve_right and len(left) + len(right) + 4 <= cols:
            gap = cols - len(left) - len(right) - 2
            line = f" {left}{' ' * gap}{right} "
        else:
            line = f" {left}".ljust(cols)
        return f"\033[48;5;236;38;5;252m{line}\033[0m"

    def _enter_sticky_locked(self) -> None:
        if not self.sticky_enabled:
            return
        cols, rows = self._term_size()
        if rows < 6:
            return
        self._sticky_active = True
        self._sticky_rows = rows
        self._md.width = cols
        self._install_winch()
        # Reserve the bottom row via DECSTBM and park cursor inside the scroll region.
        self.out.write(f"\033[1;{rows - 1}r\033[{rows - 1};1H")
        self._draw_sticky_locked(force_region=False)

    def _draw_sticky_locked(self, *, force_region: bool = False) -> None:
        if not self._sticky_active:
            return
        cols, rows = self._term_size()
        self._md.width = cols
        if rows < 6:
            return
        need_region = force_region or self._resized or rows != self._sticky_rows
        self._resized = False
        bar = self._format_sticky_bar(cols)
        if need_region:
            self._sticky_rows = rows
            self.out.write(f"\0337\033[1;{rows - 1}r\033[{rows};1H\033[K{bar}\0338")
        else:
            self.out.write(f"\0337\033[{rows};1H\033[K{bar}\0338")
        self.out.flush()

    def _set_activity(self, activity: str) -> None:
        with self._lock:
            self._activity = activity
            if self._sticky_active:
                self._draw_sticky_locked()

    def update_state(self, *, cfg: AgentConfig | None = None, session: Session | None = None, activity: str | None = None) -> None:
        """Refresh cached status metrics and redraw the sticky bar when active."""
        with self._lock:
            if cfg is not None:
                self._last_cfg = cfg
            if session is not None:
                self._last_session = session
            if activity is not None:
                self._activity = activity
            if self._sticky_active:
                self._draw_sticky_locked()

    def banner(self, cfg: AgentConfig, *, model_label: str, skills_count: int, mcp_tools: int) -> None:
        bits = [
            model_label or "strata",
            cfg.url,
            cfg.cwd.name or str(cfg.cwd),
            f"ctx {_fmt_tokens(cfg.ctx_tokens)}",
            f"approve:{cfg.approve}",
        ]
        if cfg.think != "default":
            bits.append(f"think:{cfg.think}")
        if cfg.loop_passes is not None:
            bits.append(f"loop:{cfg.loop_passes}")
        if skills_count:
            bits.append(f"skills:{skills_count}")
        if mcp_tools:
            bits.append(f"mcp:{mcp_tools}")
        with self._lock:
            self._model_label = model_label or "strata"
            self._last_cfg = cfg
            self._activity = "ready"
            if self.sticky_enabled and not self._sticky_active:
                self._enter_sticky_locked()
            self.out.write(self._accent("strata-agent") + self._dim("  " + " · ".join(bits)) + "\n")
            self.out.write(self._dim("Type a task, or /help for commands. Ctrl+C cancels, Ctrl+D exits.") + "\n")
            self.out.write(self._rule() + "\n")
            if self._sticky_active:
                self._draw_sticky_locked()
            self.out.flush()

    def read_input(self) -> str | None:
        self._spinner.stop()
        with self._lock:
            self._activity = "ready"
            if self._sticky_active:
                self._draw_sticky_locked()
        try:
            prompt = f"{_rl_wrap(chr(27) + '[36m')}› {_rl_wrap(chr(27) + '[0m')}" if self.color else "> "
            return input(prompt)
        except EOFError:
            with self._lock:
                self.out.write("\n")
                self.out.flush()
            return None

    def begin_assistant(self) -> None:
        self._spinner.stop()
        with self._lock:
            self._in_reasoning = False
            self._wrote_content = False
            self._wrote_reasoning = False
            self._md.reset()
            self._activity = "waiting…"
            if self._sticky_active:
                self._draw_sticky_locked()
        if self.spinner_enabled:
            self._spinner.start("waiting")

    def stream_reasoning(self, chunk: str) -> None:
        if not self.show_thinking or not chunk:
            return
        self._spinner.stop()
        with self._lock:
            if not self._in_reasoning:
                self._in_reasoning = True
                self._activity = "thinking…"
                if self._sticky_active:
                    self._draw_sticky_locked()
                self.out.write(self._dim("╭ thinking\n"))
            self._wrote_reasoning = True
            self.out.write(self._c("2;3", chunk) if self.color else chunk)
            self.out.flush()

    def stream_content(self, chunk: str) -> None:
        if not chunk:
            return
        self._spinner.stop()
        with self._lock:
            if self._in_reasoning:
                self._in_reasoning = False
                self.out.write(self._dim("\n╰\n"))
            if not self._wrote_content:
                self._activity = "streaming…"
                if self._sticky_active:
                    self._draw_sticky_locked()
            self._wrote_content = True
            rendered = self._md.feed(chunk) if self.markdown_enabled else chunk
            if rendered:
                self.out.write(rendered)
                self.out.flush()

    def end_assistant(self) -> None:
        self._spinner.stop()
        with self._lock:
            tail = self._md.flush() if self.markdown_enabled else ""
            if tail:
                self.out.write(tail)
            if self._in_reasoning:
                self._in_reasoning = False
                self.out.write(self._dim("\n╰\n"))
            elif self._wrote_content:
                self.out.write("\n")
            self._md.reset()
            self._activity = "ready"
            if self._sticky_active:
                self._draw_sticky_locked()
            self.out.flush()

    def render_diff(self, diff: str) -> None:
        if not diff:
            return
        with self._lock:
            for line in diff.splitlines():
                if line.startswith(("+++", "---")):
                    self.out.write("  " + self._dim(line) + "\n")
                elif line.startswith("@@"):
                    self.out.write("  " + self._accent(line) + "\n")
                elif line.startswith("+"):
                    self.out.write("  " + self._green(line) + "\n")
                elif line.startswith("-"):
                    self.out.write("  " + self._red(line) + "\n")
                else:
                    self.out.write("  " + self._dim(line) + "\n")
            self.out.flush()

    def show_tool_call(self, label: str, *, diff: str = "") -> None:
        self._spinner.stop()
        short_label = label if len(label) <= 28 else label[:27] + "…"
        with self._lock:
            self._activity = f"tool: {short_label}"
            self.out.write(self._accent("› ") + label + "\n")
            if self._sticky_active:
                self._draw_sticky_locked()
            self.out.flush()
        if diff:
            self.render_diff(diff)

    def show_tool_result(self, name: str, outcome: ToolOutcome, *, show_diff: bool = False) -> None:
        self._spinner.stop()
        if show_diff and outcome.diff:
            self.render_diff(outcome.diff)
        mark = self._green("✓") if outcome.ok else self._red("✗")
        summary = outcome.summary or ("ok" if outcome.ok else "error")
        timing = f" · {outcome.ms} ms" if outcome.ms > 0 else ""
        with self._lock:
            self.out.write(f"  {mark} {self._dim(summary + timing)}\n")
            self._activity = "waiting…"
            if self._sticky_active:
                self._draw_sticky_locked()
            self.out.flush()

    def confirm_action(self, label: str) -> str:
        """Ask approval for a mutating tool call: returns 'yes', 'no', or 'always'."""
        self._spinner.stop()
        self._set_activity("awaiting approval")
        try:
            if self.color:
                prompt = f"  {_rl_wrap(chr(27) + '[33m')}allow {label[:60]}? [y]es / [n]o / [a]lways: {_rl_wrap(chr(27) + '[0m')}"
            else:
                prompt = f"  allow {label[:60]}? [y]es / [n]o / [a]lways: "
            ans = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            with self._lock:
                self.out.write("\n")
                self.out.flush()
            return "no"
        if ans in ("a", "always"):
            return "always"
        if ans in ("y", "yes"):
            return "yes"
        return "no"

    def show_status(self, stats: TurnStats, session: Session, cfg: AgentConfig) -> None:
        self._spinner.stop()
        with self._lock:
            self._last_stats = stats
            self._last_session = session
            self._last_cfg = cfg
            self._activity = "ready"
            if self._sticky_active:
                self._draw_sticky_locked()
                return
            self.out.write(self._dim("  " + self._status_text(stats, session, cfg)) + "\n")
            self.out.flush()

    def info(self, msg: str) -> None:
        self._spinner.stop()
        with self._lock:
            self.out.write(self._dim(msg) + "\n")
            if self._sticky_active:
                self._draw_sticky_locked()
            self.out.flush()

    def warn(self, msg: str) -> None:
        self._spinner.stop()
        with self._lock:
            self.out.write(self._yellow(f"! {msg}") + "\n")
            if self._sticky_active:
                self._draw_sticky_locked()
            self.out.flush()

    def error(self, msg: str) -> None:
        self._spinner.stop()
        with self._lock:
            self.err.write(self._red(f"error: {msg}") + "\n")
            self.err.flush()

    def signal_waiting(self) -> None:
        pass

    def close(self) -> None:
        """Stop spinner and reset terminal scroll region if sticky bar was enabled."""
        self._spinner.stop()
        with self._lock:
            if self._sticky_active:
                rows = max(2, self._sticky_rows or self._term_size()[1])
                self.out.write(f"\033[r\033[{rows};1H\033[K")
                self.out.flush()
                self._sticky_active = False
            self._restore_winch()


class NonInteractiveUI:
    """Headless UI for scripting and `qa/campaign.py` (`+STRATA_WAITING` on stderr)."""

    def __init__(self, *, out=None, err=None, emit_waiting: bool = True):
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr
        self.emit_waiting = emit_waiting
        self._wrote_content = False

    def banner(self, cfg: AgentConfig, *, model_label: str, skills_count: int, mcp_tools: int) -> None:
        pass

    def begin_assistant(self) -> None:
        self._wrote_content = False

    def stream_reasoning(self, chunk: str) -> None:
        pass

    def stream_content(self, chunk: str) -> None:
        if chunk:
            self._wrote_content = True
            self.out.write(chunk)
            self.out.flush()

    def end_assistant(self) -> None:
        if self._wrote_content:
            self.out.write("\n")
            self.out.flush()

    def show_tool_call(self, label: str, *, diff: str = "") -> None:
        self.err.write(f"[tool] {label}\n")
        self.err.flush()

    def show_tool_result(self, name: str, outcome: ToolOutcome, *, show_diff: bool = False) -> None:
        state = "ok" if outcome.ok else "err"
        self.err.write(f"[tool:{name}] {state} ({outcome.summary}, {outcome.ms}ms)\n")
        self.err.flush()

    def confirm_action(self, label: str) -> str:
        return "yes"

    def show_status(self, stats: TurnStats, session: Session, cfg: AgentConfig) -> None:
        pass

    def info(self, msg: str) -> None:
        self.err.write(f"[info] {msg}\n")
        self.err.flush()

    def warn(self, msg: str) -> None:
        self.err.write(f"[warn] {msg}\n")
        self.err.flush()

    def error(self, msg: str) -> None:
        self.err.write(f"[error] {msg}\n")
        self.err.flush()

    def signal_waiting(self) -> None:
        if self.emit_waiting:
            self.err.write(WAITING_MARKER + "\n")
            self.err.flush()

    def close(self) -> None:
        pass
