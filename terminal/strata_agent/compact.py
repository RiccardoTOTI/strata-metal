"""Tool-call-pair-safe conversation compaction inspired by antirez/ds4."""

from __future__ import annotations

import json


def estimate_chars(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif c is not None:
            total += len(json.dumps(c, ensure_ascii=False))
        rc = m.get("reasoning_content")
        if isinstance(rc, str):
            total += len(rc)
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
        total += 24
    return total


def estimate_tokens(messages: list[dict]) -> int:
    """Fast ~4 chars/token heuristic when the server has not yet reported exact usage."""
    return (estimate_chars(messages) + 3) // 4


def group_exchanges(messages: list[dict]) -> list[list[dict]]:
    """Group messages into atomic units that never split `tool_calls` from their `tool` replies."""
    groups: list[list[dict]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            call_ids = {str(tc.get("id")) for tc in msg["tool_calls"] if tc.get("id")}
            group = [msg]
            i += 1
            while i < n and messages[i].get("role") == "tool":
                tmsg = messages[i]
                tid = str(tmsg.get("tool_call_id") or "")
                group.append(tmsg)
                i += 1
                if call_ids and tid in call_ids:
                    call_ids.discard(tid)
            groups.append(group)
        else:
            groups.append([msg])
            i += 1
    return groups


def clip_oversized_tool_results(messages: list[dict], max_chars: int = 8000) -> int:
    """Shrink huge individual tool outputs while keeping valid role/tool_call_id metadata."""
    clipped = 0
    for m in messages:
        if m.get("role") != "tool":
            continue
        content = m.get("content")
        if isinstance(content, str) and len(content) > max_chars:
            keep_head = max_chars // 2
            keep_tail = max_chars // 4
            dropped = len(content) - keep_head - keep_tail
            m["content"] = (
                content[:keep_head]
                + f"\n\n[... compacted: dropped {dropped:,} chars ...]\n\n"
                + content[-keep_tail:]
            )
            clipped += 1
    return clipped


def _format_for_summary(messages: list[dict], max_chars: int = 40000) -> str:
    parts: list[str] = []
    total = 0
    for m in messages:
        role = m.get("role", "?")
        if role == "assistant" and m.get("tool_calls"):
            names = ", ".join(tc.get("function", {}).get("name", "?") for tc in m["tool_calls"])
            body = f"[assistant tool_calls: {names}] {(m.get('content') or '').strip()}"
        elif role == "tool":
            txt = str(m.get("content") or "")
            if len(txt) > 1200:
                txt = txt[:900] + " ... " + txt[-250:]
            body = f"[tool:{m.get('name', 'tool')}] {txt}"
        else:
            body = f"[{role}] {str(m.get('content') or '').strip()}"
        if total + len(body) > max_chars:
            parts.append("[... earlier lines omitted ...]")
            break
        parts.append(body)
        total += len(body) + 1
    return "\n".join(parts)


def fallback_summary(messages: list[dict]) -> str:
    """Deterministic summary when an LLM summarizer call is unavailable or fails."""
    user_goals: list[str] = []
    touched: list[str] = []
    for m in messages:
        if m.get("role") == "user":
            txt = str(m.get("content") or "").strip()
            if txt and not txt.startswith("[Compacted context"):
                user_goals.append(txt[:220])
        elif m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") in ("edit", "write"):
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                        path = args.get("path")
                        if path and path not in touched:
                            touched.append(str(path))
                    except ValueError:
                        pass
    lines = ["Summary of earlier conversation (automatic fallback):"]
    if user_goals:
        lines.append("User requests:")
        for g in user_goals[-6:]:
            lines.append(f"- {g}")
    if touched:
        lines.append("Files edited/written: " + ", ".join(touched[:20]))
    return "\n".join(lines)


def compact_messages(
    messages: list[dict],
    *,
    keep_recent_exchanges: int = 4,
    summarizer=None,
    focus: str = "",
) -> tuple[list[dict], int, int]:
    """Compact older exchanges into one summary message without breaking tool_call/tool pairs.

    Returns `(new_messages, before_tokens, after_tokens)`.
    """
    before = estimate_tokens(messages)
    groups = group_exchanges(messages)
    if len(groups) <= max(1, keep_recent_exchanges):
        # Still try clipping huge tool results inside the kept window.
        copied = [dict(m) for m in messages]
        clip_oversized_tool_results(copied, max_chars=8000)
        return copied, before, estimate_tokens(copied)

    split = max(1, len(groups) - max(1, keep_recent_exchanges))
    head = [dict(m) for g in groups[:split] for m in g]
    tail = [dict(m) for g in groups[split:] for m in g]

    # Strip old reasoning traces from compacted/retained messages to save context.
    for m in tail:
        m.pop("reasoning_content", None)
    clip_oversized_tool_results(tail, max_chars=12000)

    summary_text = ""
    if summarizer is not None:
        prompt = (
            "Summarize this coding session so another turn can continue accurately.\n"
            "Preserve exact user requirements, release phrases/call signs, file paths, API decisions, "
            "completed edits, test results, and open issues. Do NOT invent details.\n"
        )
        if focus:
            prompt += f"Extra focus: {focus}\n"
        prompt += "\nConversation excerpt:\n" + _format_for_summary(head)
        try:
            summary_text = str(summarizer(prompt) or "").strip()
        except Exception:  # noqa: BLE001 - fall back cleanly instead of blocking the session
            summary_text = ""
    if not summary_text:
        summary_text = fallback_summary(head)

    summary_msg = {
        "role": "user",
        "content": f"[Compacted context from {len(head)} earlier messages]\n\n{summary_text}",
    }
    compacted = [summary_msg] + tail
    return compacted, before, estimate_tokens(compacted)
