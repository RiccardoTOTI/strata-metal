"""Tests for MinimalUI formatting, markdown streaming, spinner, and sticky status bar."""

from __future__ import annotations

import io
import re
import time
from unittest import mock

from strata_agent.config import AgentConfig
from strata_agent.loop import TurnStats
from strata_agent.session import Session
from strata_agent.tools import ToolOutcome
from strata_agent.ui import MarkdownStream, MinimalUI, render_inline_markdown


_ANSI_RE = re.compile(r"\033\[[0-9;?]*[A-Za-z]|\033[78]")


def _strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_minimal_ui_plain_mode_has_no_ansi(tmp_path):
    out, err = io.StringIO(), io.StringIO()
    ui = MinimalUI(no_color=True, out=out, err=err)
    cfg = AgentConfig(url="http://127.0.0.1:8080", cwd=tmp_path, think="on", loop_passes=2)

    ui.banner(cfg, model_label="qwen4", skills_count=2, mcp_tools=3)
    ui.begin_assistant()
    ui.stream_reasoning("checking")
    ui.stream_content("**All** `good`.")
    ui.end_assistant()
    ui.show_tool_call("edit app.py", diff="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x=1\n+x=2")
    ui.show_tool_result("edit", ToolOutcome(ok=True, text="edited", summary="edited", ms=5))
    ui.show_status(
        TurnStats(prompt_tokens=2048, completion_tokens=42, tok_per_s=71.2, tool_calls=1, cached_tokens=1024),
        Session(),
        cfg,
    )
    ui.close()

    text = out.getvalue()
    assert "\033[" not in text
    assert "\r" not in text
    assert "strata-agent" in text
    assert "qwen4" in text
    assert "thinking" in text
    assert "**All** `good`." in text
    assert "+x=2" in text
    assert "edited · 5 ms" in text
    assert "71.2 tok/s" in text
    assert "loop:2" in text


def test_markdown_inline_formatting_and_edge_cases():
    rendered = render_inline_markdown("Use **bold**, *italic*, `x*y*z`, [docs](https://example.com), a*b*c")
    assert "\033[1mbold\033[0m" in rendered
    assert "\033[3mitalic\033[0m" in rendered
    assert "\033[36mx*y*z\033[0m" in rendered
    assert "\033[4;36mdocs\033[0m" in rendered
    assert "(https://example.com)" in rendered
    assert "a*b*c" in _strip_ansi(rendered)
    # Intraword asterisks must not become italic.
    assert "\033[3mb\033[0m" not in rendered

    plain = render_inline_markdown("Use **bold** and `code`", color=False)
    assert plain == "Use **bold** and `code`"


def test_markdown_stream_handles_split_chunks_and_code_fences():
    md = MarkdownStream(color=True, width=60)
    chunks = [
        "## ",
        "Summary\n",
        "Fixed ",
        "**calc",
        ".py** using `add`.\n",
        "- item one\n",
        "1. step one\n",
        "> note\n",
        "---\n",
        "```python\n",
        "def sq(x): return x ** 2\n",
        "```",
    ]
    out = "".join(md.feed(c) for c in chunks) + md.flush()
    assert "\033[1;36mSummary\033[0m" in out
    assert "\033[1mcalc.py\033[0m" in out
    assert "\033[36madd\033[0m" in out
    assert "\033[36m• \033[0mitem one" in out
    assert "\033[36m1. \033[0mstep one" in out
    assert "╭ python" in _strip_ansi(out)
    assert "│ def sq(x): return x ** 2" in _strip_ansi(out)
    # Fenced code must not apply bold formatting to ** inside code.
    assert "\033[1m" not in out.split("╭ python")[1]
    assert "╰" in out


def test_minimal_ui_sticky_bar_spinner_and_markdown_on_tty(tmp_path, monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    out, err = _FakeTTY(), _FakeTTY()
    cfg = AgentConfig(url="http://127.0.0.1:8080", cwd=tmp_path, think="on", loop_passes=1)

    with mock.patch("shutil.get_terminal_size", return_value=os_size(80, 24)):
        ui = MinimalUI(no_color=False, out=out, err=err, spinner=True, markdown=True, sticky_status=True)
        ui.banner(cfg, model_label="Qwen4-IQ3", skills_count=2, mcp_tools=1)
        banner_out = out.getvalue()
        assert "\033[1;23r" in banner_out
        assert "\033[24;1H" in banner_out
        assert "Qwen4-IQ3" in _strip_ansi(banner_out)

        ui.begin_assistant()
        time.sleep(0.12)
        assert ui._spinner.is_running()
        ui.stream_content("Done **ok** with `calc.py`.\n")
        assert not ui._spinner.is_running()
        ui.end_assistant()

        ui.show_tool_call("edit calc.py", diff="--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-a\n+b")
        ui.show_tool_result("edit", ToolOutcome(ok=True, text="edited", summary="edited", ms=3))

        before_status = out.getvalue()
        ui.show_status(
            TurnStats(prompt_tokens=3900, completion_tokens=120, tok_per_s=82.5, tool_calls=1, cached_tokens=2000),
            Session(),
            cfg,
        )
        status_delta = out.getvalue()[len(before_status):]
        # Sticky mode updates the bottom bar in place instead of appending a scrollback line.
        assert "\033[24;1H" in status_delta
        assert "82.5 tok/s" in _strip_ansi(status_delta)
        assert "ctx 3.9k/32.8k" in _strip_ansi(status_delta)
        assert not status_delta.endswith("\n")

        ui.close()
        all_out = out.getvalue()
        assert "\033[r" in all_out
        assert "\033[1mok\033[0m" in all_out
        assert "\033[36mcalc.py\033[0m" in all_out


def test_minimal_ui_tty_with_sticky_disabled_prints_scrollback_status(tmp_path, monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    out, err = _FakeTTY(), _FakeTTY()
    cfg = AgentConfig(url="http://127.0.0.1:8080", cwd=tmp_path, think="off")

    with mock.patch("shutil.get_terminal_size", return_value=os_size(80, 24)):
        ui = MinimalUI(no_color=False, out=out, err=err, spinner=False, markdown=True, sticky_status=False)
        ui.banner(cfg, model_label="qwen4", skills_count=0, mcp_tools=0)
        ui.show_status(
            TurnStats(prompt_tokens=1000, completion_tokens=20, tok_per_s=65.0),
            Session(),
            cfg,
        )
        ui.close()

    text = out.getvalue()
    assert "\033[1;23r" not in text
    assert "\033[r" not in text
    assert "65.0 tok/s" in _strip_ansi(text)


def test_sticky_bar_drops_low_priority_segments_before_clipping(tmp_path):
    cfg = AgentConfig(url="http://127.0.0.1:8080", cwd=tmp_path, think="on", loop_passes=1, approve="ask")
    ui = MinimalUI(no_color=True, out=io.StringIO(), err=io.StringIO())
    ui._model_label = "Qwen4-IQ3_XXS"
    ui._activity = "ready"
    ui._last_cfg = cfg
    ui._last_stats = TurnStats(
        prompt_tokens=3900,
        completion_tokens=201,
        tok_per_s=77.1,
        tool_calls=4,
        cached_tokens=2900,
    )
    bar_96 = _strip_ansi(ui._format_sticky_bar(96))
    assert len(bar_96) == 96
    assert "…" not in bar_96
    assert "Qwen4-IQ3_XXS" in bar_96
    assert "ctx 3.9k/32.8k" in bar_96
    assert "77.1 tok/s" in bar_96
    assert "ready" in bar_96

    bar_80 = _strip_ansi(ui._format_sticky_bar(80))
    assert len(bar_80) == 80
    assert "…" not in bar_80
    assert "Qwen4-IQ3_XXS" in bar_80
    assert "77.1 tok/s" in bar_80
    assert "ready" in bar_80


def os_size(columns: int, lines: int):
    import os

    return os.terminal_size((columns, lines))
