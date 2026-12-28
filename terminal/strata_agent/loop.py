"""Core agent loop: streaming turn, tool execution, approval gate, compaction, tracing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time

from strata_agent.client import ClientCancelled, ClientError, StrataClient, StreamResult
from strata_agent.compact import compact_messages, estimate_tokens
from strata_agent.config import AgentConfig, build_system_prompt
from strata_agent.mcp_bridge import McpBridge
from strata_agent.session import Session
from strata_agent.skills import SkillRegistry
from strata_agent.tools import ToolOutcome, ToolRunner, tool_schemas


@dataclass
class TurnStats:
    rounds: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    tok_per_s: float = 0.0
    elapsed_s: float = 0.0
    finish_reason: str = "stop"
    truncated: bool = False
    cancelled: bool = False
    compacted: int = 0
    error: str | None = None
    last_text: str = ""


class TraceWriter:
    """Optional JSONL event log matching ds4-agent's post-mortem trace style."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields) -> None:
        if self.path is None:
            return
        record = {"ts": round(time.time(), 3), "event": event, **fields}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)


class Agent:
    """Drives multi-round tool-calling turns against a Strata HTTP server."""

    def __init__(
        self,
        cfg: AgentConfig,
        *,
        client: StrataClient | None = None,
        tools: ToolRunner | None = None,
        skills: SkillRegistry | None = None,
        mcp: McpBridge | None = None,
        session: Session | None = None,
        ui=None,
    ):
        self.cfg = cfg
        self.client = client or StrataClient(cfg.url, api_key=cfg.api_key, timeout_s=cfg.request_timeout_s)
        self.tools = tools or ToolRunner(
            cfg.cwd,
            max_output_chars=cfg.max_tool_chars,
            bash_timeout_s=cfg.bash_timeout_s,
            allow_outside_cwd=cfg.allow_outside_cwd,
        )
        self.skills = skills or SkillRegistry(
            dirs=cfg.skill_dirs or None,
            cwd=cfg.cwd,
        )
        self.mcp = mcp or McpBridge(None)
        self.session = session or Session()
        self.ui = ui
        self.trace = TraceWriter(cfg.trace_path)
        self._system_prompt = build_system_prompt(cfg, self.skills.index_prompt())

    def all_tool_schemas(self) -> list[dict]:
        schemas = tool_schemas()
        seen = {t["function"]["name"] for t in schemas}
        skill_tool = self.skills.tool_schema()
        if skill_tool is not None and skill_tool["function"]["name"] not in seen:
            schemas.append(skill_tool)
            seen.add(skill_tool["function"]["name"])
        schemas.extend(self.mcp.tool_schemas(exclude=seen))
        return schemas

    def _messages_for_api(self) -> list[dict]:
        return [{"role": "system", "content": self._system_prompt}] + self.session.messages

    def _summarize(self, prompt: str) -> str:
        payload = self.client.build_chat_payload(
            messages=[
                {"role": "system", "content": "You summarize coding sessions concisely and accurately."},
                {"role": "user", "content": prompt},
            ],
            model=self.cfg.model,
            max_tokens=min(2048, self.cfg.max_tokens),
            temperature=0.0,
            think="off",
            stream=True,
        )
        res = self.client.chat_stream(payload)
        return res.content.strip()

    def compact(self, focus: str = "", *, use_llm: bool = True) -> tuple[int, int]:
        summarizer = self._summarize if use_llm else None
        new_msgs, before, after = compact_messages(
            self.session.messages,
            keep_recent_exchanges=self.cfg.keep_recent_exchanges,
            summarizer=summarizer,
            focus=focus,
        )
        self.session.messages = new_msgs
        self.session.compactions += 1
        self.session.last_prompt_tokens = after
        self.trace.emit("compacted", before_tokens=before, after_tokens=after, focus=focus)
        if self.ui is not None:
            self.ui.info(f"compacted context: ~{before:,} -> ~{after:,} tokens")
        return before, after

    def _maybe_auto_compact(self) -> bool:
        threshold = int(self.cfg.ctx_tokens * self.cfg.compact_ratio)
        est = max(
            self.session.last_prompt_tokens,
            estimate_tokens(self._messages_for_api()),
        )
        if threshold > 0 and est >= threshold and len(self.session.messages) > 2:
            self.compact(use_llm=True)
            return True
        return False

    def run_turn(self, user_text: str, cancel: threading.Event | None = None) -> TurnStats:
        t0 = time.monotonic()
        stats = TurnStats()
        self.session.messages.append({"role": "user", "content": user_text})
        self.session.touch()
        self.trace.emit("user", chars=len(user_text))

        tools = self.all_tool_schemas()
        try:
            for round_idx in range(self.cfg.max_tool_rounds):
                if cancel is not None and cancel.is_set():
                    stats.cancelled = True
                    break
                if self._maybe_auto_compact():
                    stats.compacted += 1

                stats.rounds += 1
                payload = self.client.build_chat_payload(
                    messages=self._messages_for_api(),
                    tools=tools,
                    model=self.cfg.model,
                    max_tokens=self.cfg.max_tokens,
                    temperature=self.cfg.temperature,
                    top_p=self.cfg.top_p,
                    seed=self.cfg.seed,
                    think=self.cfg.think,
                    loop_passes=self.cfg.loop_passes,
                    stream=True,
                )
                if self.ui is not None:
                    self.ui.begin_assistant()
                res: StreamResult = self.client.chat_stream(
                    payload,
                    on_content=(self.ui.stream_content if self.ui is not None else None),
                    on_reasoning=(self.ui.stream_reasoning if self.ui is not None else None),
                    cancel=cancel,
                )
                if self.ui is not None:
                    self.ui.end_assistant()

                stats.finish_reason = res.finish_reason
                if res.content:
                    stats.last_text = res.content
                self._record_usage(res, stats)

                if res.finish_reason == "length":
                    stats.truncated = True
                    msg = f"[truncated: reached max_tokens={self.cfg.max_tokens}]"
                    if self.ui is not None:
                        self.ui.warn(msg)
                    self.trace.emit("truncated", round=round_idx, max_tokens=self.cfg.max_tokens)

                # Save assistant turn without inflating future context with reasoning traces on tool turns.
                assistant_msg = res.to_message()
                if res.tool_calls:
                    assistant_msg.pop("reasoning_content", None)
                self.session.messages.append(assistant_msg)
                self.trace.emit(
                    "assistant",
                    round=round_idx,
                    finish_reason=res.finish_reason,
                    chars=len(res.content),
                    reasoning_chars=len(res.reasoning),
                    tool_calls=len(res.tool_calls),
                    prompt_tokens=stats.prompt_tokens,
                    completion_tokens=stats.completion_tokens,
                )

                if not res.tool_calls:
                    break

                for tc in res.tool_calls:
                    if cancel is not None and cancel.is_set():
                        stats.cancelled = True
                        self.session.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id") or "call_0",
                            "name": (tc.get("function") or {}).get("name") or "tool",
                            "content": "error: [Tool call interrupted before execution.]",
                        })
                        continue
                    stats.tool_calls += 1
                    outcome = self._execute_tool_call(tc, cancel=cancel)
                    self.session.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id") or "call_0",
                        "name": (tc.get("function") or {}).get("name") or "tool",
                        "content": outcome.text,
                    })
                if stats.cancelled:
                    break
            else:
                stats.error = f"reached max tool rounds ({self.cfg.max_tool_rounds})"
                if self.ui is not None:
                    self.ui.warn(stats.error)
        except ClientCancelled:
            stats.cancelled = True
            if self.ui is not None:
                self.ui.end_assistant()
                self.ui.warn("interrupted by user")
            self.trace.emit("cancelled")
        except ClientError as exc:
            stats.error = str(exc)
            if self.ui is not None:
                self.ui.end_assistant()
                self.ui.error(str(exc))
            self.trace.emit("error", message=str(exc))

        stats.elapsed_s = time.monotonic() - t0
        if stats.tok_per_s <= 0 and stats.completion_tokens > 0 and stats.elapsed_s > 0:
            stats.tok_per_s = stats.completion_tokens / stats.elapsed_s
        if self.ui is not None:
            self.ui.show_status(stats, self.session, self.cfg)
        return stats

    def _record_usage(self, res: StreamResult, stats: TurnStats) -> None:
        usage = res.usage or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0)
        if pt > 0:
            stats.prompt_tokens = pt
            self.session.last_prompt_tokens = pt
        if cached > 0:
            stats.cached_tokens = cached
        if ct > 0:
            stats.completion_tokens += ct
            self.session.total_completion_tokens += ct
        timings = res.timings or {}
        tps = timings.get("predicted_per_second")
        if isinstance(tps, (int, float)) and tps > 0:
            stats.tok_per_s = float(tps)

    def _execute_tool_call(self, tc: dict, cancel: threading.Event | None = None) -> ToolOutcome:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            out = ToolOutcome(ok=False, text=f"error: invalid JSON arguments for {name}: {exc}", summary="bad JSON")
            if self.ui is not None:
                self.ui.show_tool_result(name, out)
            return out

        is_mcp = self.mcp.has_tool(name)
        is_skill = name == "load_skill"
        mutating = (not is_skill) and (is_mcp or self.tools.is_mutating(name))

        label, diff = (f"load_skill {args.get('name', '')}", "") if is_skill else (
            (f"mcp {name}", "") if is_mcp else self.tools.preview_action(name, args)
        )
        if self.ui is not None:
            self.ui.show_tool_call(label, diff=diff)

        if mutating:
            if self.cfg.approve == "read-only":
                out = ToolOutcome(ok=False, text=f"error: tool {name!r} blocked in read-only mode", summary="blocked")
                if self.ui is not None:
                    self.ui.show_tool_result(name, out)
                return out
            if self.cfg.approve == "ask" and not self.cfg.non_interactive and self.ui is not None:
                decision = self.ui.confirm_action(label)
                if decision == "always":
                    self.cfg.approve = "auto"
                elif decision != "yes":
                    out = ToolOutcome(ok=False, text=f"error: user denied {name!r}", summary="denied")
                    self.ui.show_tool_result(name, out)
                    return out

        if is_skill:
            ok, text = self.skills.load(str(args.get("name") or ""), max_chars=self.cfg.max_tool_chars)
            out = ToolOutcome(ok=ok, text=text, summary="loaded" if ok else "not found")
        elif is_mcp:
            ok, text, meta = self.mcp.call(name, args, cancel=cancel)
            out = ToolOutcome(
                ok=ok,
                text=text,
                summary="ok" if ok else "mcp error",
                ms=int(meta.get("ms") or 0),
                truncated=bool(meta.get("truncated")),
            )
        else:
            out = self.tools.run(name, args, cancel=cancel)

        self.trace.emit("tool", name=name, ok=out.ok, ms=out.ms, chars=len(out.text), truncated=out.truncated)
        if self.ui is not None:
            self.ui.show_tool_result(name, out, show_diff=(not diff and bool(out.diff)))
        return out

    def close(self) -> None:
        self.tools.close()
        self.mcp.close()
