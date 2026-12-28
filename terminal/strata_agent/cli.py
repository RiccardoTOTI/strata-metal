"""CLI entry point and slash-command controller for `strata agent`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import threading

from strata_agent.client import ClientError
from strata_agent.config import APPROVAL_MODES, THINK_MODES, AgentConfig
from strata_agent.loop import Agent
from strata_agent.mcp_bridge import McpBridge
from strata_agent.session import Session, SessionStore
from strata_agent.ui import MinimalUI, NonInteractiveUI


HELP_TEXT = """\
Commands:
  /help                         Show this command list
  /new                          Start a fresh conversation
  /compact [focus]              Compact older turns (preserves tool_call/tool pairs)
  /save [name]                  Save session (+ KV slot checkpoint if enabled on server)
  /list                         List saved sessions
  /switch <id|name>             Restore a saved session (+ KV slot checkpoint if present)
  /del <id|name>                Delete a saved session
  /strip [n]                    Drop the last n user turns (default 1)
  /history [n]                  Show recent transcript lines (default 20)
  /think [default|on|off|low|medium|high]
  /loop [1|2|3|default]         Set Looped v4 passes per request
  /temp [value|default]         Set sampling temperature
  /tokens <n>                   Set max_tokens per assistant response
  /seed [n|default]             Set sampling seed
  /approve [ask|auto|read-only] Set tool approval mode
  /skills                       List discovered SKILL.md skills
  /mcp                          List connected MCP servers and tools
  /status                       Query server /status and show session stats
  /quit, /exit                  Exit cleanly"""


def configure_parser(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--url", default="http://127.0.0.1:8080", help="Strata server base URL")
    p.add_argument("--api-key", default=None, help="Bearer token (or STRATA_API_KEY / OPENAI_API_KEY)")
    p.add_argument("--model", default=None, help="Model ID to send in requests")
    p.add_argument("--cwd", default=".", help="Workspace directory (default: current directory)")
    p.add_argument("--ctx", type=int, default=32768, help="Context budget in tokens (default: 32768)")
    p.add_argument("--tokens", type=int, default=8192, help="Max output tokens per round (default: 8192)")
    p.add_argument("--temp", type=float, default=None, help="Sampling temperature")
    p.add_argument("--top-p", type=float, default=None, help="Top-p sampling")
    p.add_argument("--seed", type=int, default=None, help="Sampling seed")
    p.add_argument("--think", choices=THINK_MODES, default="default", help="Thinking mode")
    p.add_argument("--loop-passes", type=int, default=None, help="Looped v4 passes (1..3)")
    p.add_argument("--approve", choices=APPROVAL_MODES, default="ask", help="Tool approval mode")
    p.add_argument("--allow-outside-cwd", action="store_true", help="Allow writes outside --cwd")
    p.add_argument("--max-rounds", type=int, default=40, help="Max tool rounds per turn")
    p.add_argument("--compact-ratio", type=float, default=0.80, help="Auto-compact threshold fraction")
    p.add_argument("--mcp-config", default=None, help="Path to MCP servers JSON file")
    p.add_argument("--run-config", default=None, help="Path to Strata run config JSON (for mcp_servers)")
    p.add_argument("--skill-dir", action="append", default=[], help="Extra SKILL.md search directory")
    p.add_argument("--sessions-dir", default=None, help="Directory for saved sessions")
    p.add_argument("--session", default=None, help="Resume a saved session by id/name on start")
    p.add_argument("--trace", default=None, help="Write structured JSONL trace events to this path")
    p.add_argument("--prompt", default=None, help="Run a single prompt and exit")
    p.add_argument("--non-interactive", action="store_true", help="Line-by-line stdin protocol for QA/scripts")
    p.add_argument("--json", action="store_true", help="Print JSON summary in --prompt mode")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    p.add_argument("--no-thinking", action="store_true", help="Hide streamed thinking blocks")
    p.add_argument("--no-sticky-bar", action="store_true", help="Disable sticky bottom status bar in TTY mode")
    p.add_argument("--no-project-instructions", action="store_true", help="Skip loading AGENTS.md")
    return p


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="strata-agent", description="Minimal coding harness for Strata")
    return configure_parser(p)


def add_parser(subparsers) -> argparse.ArgumentParser:
    p = subparsers.add_parser("agent", help="run the minimal coding agent against a Strata server")
    return configure_parser(p)


def _config_from_args(a: argparse.Namespace) -> AgentConfig:
    kw: dict = {
        "url": a.url,
        "api_key": a.api_key,
        "model": a.model,
        "cwd": Path(a.cwd),
        "ctx_tokens": a.ctx,
        "max_tokens": a.tokens,
        "temperature": a.temp,
        "top_p": a.top_p,
        "seed": a.seed,
        "think": a.think,
        "loop_passes": a.loop_passes,
        "approve": a.approve,
        "allow_outside_cwd": bool(a.allow_outside_cwd),
        "max_tool_rounds": a.max_rounds,
        "compact_ratio": a.compact_ratio,
        "non_interactive": bool(a.non_interactive or a.prompt is not None),
        "json_output": bool(a.json),
        "no_color": bool(a.no_color),
        "trace_path": Path(a.trace) if a.trace else None,
        "mcp_config": Path(a.mcp_config) if a.mcp_config else None,
        "run_config": Path(a.run_config) if a.run_config else None,
        "skill_dirs": [Path(p) for p in (a.skill_dir or [])],
        "load_project_instructions": not bool(a.no_project_instructions),
    }
    if a.sessions_dir:
        kw["sessions_dir"] = Path(a.sessions_dir)
    return AgentConfig(**kw)


def handle_slash(line: str, agent: Agent, store: SessionStore, ui) -> str | None:
    """Execute a slash command. Returns 'quit' to exit, else None."""
    raw = line.strip()
    cmd, _, arg = raw.partition(" ")
    cmd = cmd.lower()
    arg = arg.strip()

    if cmd in ("/quit", "/exit"):
        return "quit"
    if cmd == "/help":
        ui.info(HELP_TEXT)
        return None
    if cmd == "/new":
        agent.session = Session()
        ui.info("started new session")
        return None
    if cmd == "/compact":
        before, after = agent.compact(focus=arg, use_llm=True)
        if before == after:
            ui.info("nothing further to compact")
        return None
    if cmd == "/save":
        slot_name = None
        if agent.session.session_id or arg:
            candidate = f"strata-agent-{arg or agent.session.session_id}.kv"
            try:
                agent.client.save_slot(candidate)
                slot_name = candidate
            except ClientError:
                slot_name = None
        sid, path = store.save(agent.session, key=arg or None, slot_file=slot_name)
        kv_note = f" + kv:{slot_name}" if slot_name else ""
        ui.info(f"saved session {sid}{kv_note} ({path})")
        return None
    if cmd == "/list":
        rows = store.list()
        if not rows:
            ui.info("no saved sessions")
            return None
        lines = [
            f"{r['id']:<16} {r['messages']:3d} msg  {r['tokens']:6d} tok  {r['updated_at']}  {r['title']}"
            for r in rows[:30]
        ]
        ui.info("\n".join(lines))
        return None
    if cmd == "/switch":
        if not arg:
            ui.warn("usage: /switch <id|name>")
            return None
        try:
            sess = store.load(arg)
        except FileNotFoundError:
            ui.error(f"session {arg!r} not found")
            return None
        agent.session = sess
        kv_note = ""
        if sess.slot_file:
            try:
                agent.client.restore_slot(sess.slot_file)
                kv_note = f" (restored kv:{sess.slot_file})"
            except ClientError:
                kv_note = " (kv restore skipped)"
        ui.info(f"switched to session {sess.session_id} ({len(sess.messages)} messages){kv_note}")
        return None
    if cmd == "/del":
        if not arg:
            ui.warn("usage: /del <id|name>")
            return None
        if store.delete(arg):
            ui.info(f"deleted session {arg}")
        else:
            ui.error(f"session {arg!r} not found")
        return None
    if cmd == "/strip":
        count = 1
        if arg:
            try:
                count = max(1, int(arg))
            except ValueError:
                ui.warn("usage: /strip [n]")
                return None
        removed = agent.session.strip_turns(count)
        ui.info(f"removed {removed} turn{'s' if removed != 1 else ''} ({len(agent.session.messages)} messages left)")
        return None
    if cmd == "/history":
        limit = 20
        if arg:
            try:
                limit = max(1, int(arg))
            except ValueError:
                ui.warn("usage: /history [n]")
                return None
        lines = agent.session.history_lines(limit=limit)
        ui.info("\n".join(lines) if lines else "(empty history)")
        return None
    if cmd == "/think":
        if not arg:
            ui.info(f"think: {agent.cfg.think}")
            return None
        if arg not in THINK_MODES:
            ui.warn(f"expected one of: {', '.join(THINK_MODES)}")
            return None
        agent.cfg.think = arg
        ui.info(f"think set to {arg}")
        return None
    if cmd == "/loop":
        if not arg:
            ui.info(f"loop_passes: {agent.cfg.loop_passes if agent.cfg.loop_passes is not None else 'default'}")
            return None
        if arg == "default":
            agent.cfg.loop_passes = None
            ui.info("loop_passes reset to server default")
            return None
        try:
            val = int(arg)
            if val < 1 or val > 8:
                raise ValueError
            agent.cfg.loop_passes = val
            ui.info(f"loop_passes set to {val}")
        except ValueError:
            ui.warn("usage: /loop [1..8|default]")
        return None
    if cmd == "/temp":
        if not arg:
            ui.info(f"temperature: {agent.cfg.temperature if agent.cfg.temperature is not None else 'default'}")
            return None
        if arg == "default":
            agent.cfg.temperature = None
            ui.info("temperature reset to default")
            return None
        try:
            agent.cfg.temperature = float(arg)
            ui.info(f"temperature set to {agent.cfg.temperature}")
        except ValueError:
            ui.warn("usage: /temp [value|default]")
        return None
    if cmd == "/tokens":
        try:
            val = int(arg)
            if val < 1:
                raise ValueError
            agent.cfg.max_tokens = val
            ui.info(f"max_tokens set to {val}")
        except ValueError:
            ui.warn("usage: /tokens <n>")
        return None
    if cmd == "/seed":
        if not arg:
            ui.info(f"seed: {agent.cfg.seed if agent.cfg.seed is not None else 'default'}")
            return None
        if arg == "default":
            agent.cfg.seed = None
            ui.info("seed reset to default")
            return None
        try:
            agent.cfg.seed = int(arg)
            ui.info(f"seed set to {agent.cfg.seed}")
        except ValueError:
            ui.warn("usage: /seed [n|default]")
        return None
    if cmd == "/approve":
        if not arg:
            ui.info(f"approve: {agent.cfg.approve}")
            return None
        if arg not in APPROVAL_MODES:
            ui.warn(f"expected one of: {', '.join(APPROVAL_MODES)}")
            return None
        agent.cfg.approve = arg
        ui.info(f"approve set to {arg}")
        return None
    if cmd == "/skills":
        names = agent.skills.names()
        if not names:
            ui.info("no skills discovered")
            return None
        lines = [f"{n}: {agent.skills.skills[n].description}" for n in names]
        ui.info("\n".join(lines))
        return None
    if cmd == "/mcp":
        status = agent.mcp.status()
        if not status.get("servers"):
            ui.info("no MCP servers configured")
            return None
        lines = [f"{s['name']} ({s['transport']}): {s['status']} · {len(s['tools'])} tools" for s in status["servers"]]
        ui.info("\n".join(lines))
        return None
    if cmd == "/status":
        try:
            srv = agent.client.server_status()
            ui.info(
                f"server: {srv.get('status', 'ok')} · model: {srv.get('model') or agent.cfg.model or '?'} · "
                f"messages: {len(agent.session.messages)} · last prompt: {agent.session.last_prompt_tokens} tok · "
                f"compactions: {agent.session.compactions}"
            )
        except ClientError as exc:
            ui.warn(f"server unreachable ({exc}); messages: {len(agent.session.messages)}")
        return None
    ui.warn(f"unknown command {cmd!r}; try /help")
    return None


def _detect_model_label(agent: Agent) -> str:
    if agent.cfg.model:
        return agent.cfg.model
    try:
        models = agent.client.list_models()
        if models:
            return models[0]
    except ClientError:
        pass
    return "strata"


def run_args(a: argparse.Namespace) -> int:
    try:
        cfg = _config_from_args(a)
    except ValueError as exc:
        sys.stderr.write(f"strata-agent: {exc}\n")
        return 2

    mcp = McpBridge(None)
    if cfg.mcp_config or cfg.run_config:
        try:
            mcp = McpBridge.from_paths(run_config=cfg.run_config, mcp_config=cfg.mcp_config)
        except ValueError as exc:
            sys.stderr.write(f"strata-agent: {exc}\n")
            return 2

    store = SessionStore(cfg.sessions_dir)
    session = Session()
    if a.session:
        try:
            session = store.load(a.session)
        except FileNotFoundError:
            sys.stderr.write(f"strata-agent: session {a.session!r} not found\n")
            mcp.close()
            return 2

    if a.non_interactive:
        ui = NonInteractiveUI(emit_waiting=True)
    elif a.prompt is not None:
        ui = NonInteractiveUI(emit_waiting=False)
    else:
        ui = MinimalUI(
            no_color=cfg.no_color,
            show_thinking=not bool(a.no_thinking),
            sticky_status=not bool(getattr(a, "no_sticky_bar", False)),
        )

    agent = Agent(cfg, mcp=mcp, session=session, ui=ui)
    active_cancel = threading.Event()
    in_turn = threading.Event()

    def _on_sigint(_signum, _frame):
        if in_turn.is_set():
            active_cancel.set()
            return
        raise KeyboardInterrupt

    prev_handler = signal.signal(signal.SIGINT, _on_sigint)
    try:
        if a.prompt is not None:
            in_turn.set()
            stats = agent.run_turn(a.prompt, cancel=active_cancel)
            in_turn.clear()
            if cfg.json_output:
                sys.stdout.write(json.dumps({
                    "ok": stats.error is None and not stats.cancelled,
                    "text": stats.last_text,
                    "rounds": stats.rounds,
                    "tool_calls": stats.tool_calls,
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "tok_per_s": round(stats.tok_per_s, 2),
                    "finish_reason": stats.finish_reason,
                    "truncated": stats.truncated,
                    "error": stats.error,
                }, ensure_ascii=False) + "\n")
            return 0 if stats.error is None and not stats.cancelled else 1

        if a.non_interactive:
            ui.signal_waiting()
            for raw in sys.stdin:
                line = raw.rstrip("\r\n")
                if not line.strip():
                    ui.signal_waiting()
                    continue
                if line.startswith("/"):
                    action = handle_slash(line, agent, store, ui)
                    if action == "quit":
                        return 0
                    ui.signal_waiting()
                    continue
                active_cancel = threading.Event()
                in_turn.set()
                try:
                    agent.run_turn(line, cancel=active_cancel)
                finally:
                    in_turn.clear()
                ui.signal_waiting()
            return 0

        # Interactive minimal TUI
        model_label = _detect_model_label(agent)
        mcp_count = int(mcp.status().get("tools") or 0)
        ui.banner(cfg, model_label=model_label, skills_count=len(agent.skills.skills), mcp_tools=mcp_count)
        while True:
            try:
                line = ui.read_input()
            except KeyboardInterrupt:
                ui.info("\n(use /quit or Ctrl+D to exit)")
                continue
            if line is None:
                break
            text = line.strip()
            if not text:
                continue
            if text.startswith("/"):
                action = handle_slash(text, agent, store, ui)
                if action == "quit":
                    break
                update_state = getattr(ui, "update_state", None)
                if update_state is not None:
                    update_state(cfg=agent.cfg, session=agent.session)
                continue
            active_cancel = threading.Event()
            in_turn.set()
            try:
                agent.run_turn(text, cancel=active_cancel)
            finally:
                in_turn.clear()
        return 0
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        close_ui = getattr(ui, "close", None)
        if close_ui is not None:
            close_ui()
        agent.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    return run_args(parser.parse_args(argv))
