"""Tests for tool-call-pair-safe compaction."""

from __future__ import annotations

from strata_agent.compact import compact_messages, group_exchanges


def _sample_messages():
    return [
        {"role": "user", "content": "remember call sign amber kettle"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}},
                {"id": "c2", "type": "function", "function": {"name": "read", "arguments": '{"path":"b.py"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "A" * 100},
        {"role": "tool", "tool_call_id": "c2", "name": "read", "content": "B" * 100},
        {"role": "assistant", "content": "Both files look fine."},
        {"role": "user", "content": "edit a.py"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "edit", "arguments": '{"path":"a.py","old":"1","new":"2"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "name": "edit", "content": "edited a.py"},
        {"role": "assistant", "content": "Done editing a.py."},
    ]


def test_group_exchanges_keeps_tool_pairs_atomic():
    groups = group_exchanges(_sample_messages())
    assert len(groups) == 6
    # Group 1 holds assistant(tool_calls) + both tool results
    assert [m["role"] for m in groups[1]] == ["assistant", "tool", "tool"]
    assert [m["role"] for m in groups[4]] == ["assistant", "tool"]


def test_compact_preserves_recent_tool_pairs_and_uses_summarizer():
    msgs = _sample_messages()
    seen_prompt = []

    def fake_sum(prompt: str) -> str:
        seen_prompt.append(prompt)
        return "Key note: call sign amber kettle; inspected a.py and b.py."

    compacted, before, after = compact_messages(msgs, keep_recent_exchanges=2, summarizer=fake_sum)
    assert seen_prompt
    assert "amber kettle" in seen_prompt[0]
    assert compacted[0]["role"] == "user"
    assert "amber kettle" in compacted[0]["content"]
    # Kept exchanges must start with a valid assistant(tool_calls) paired with its tool reply
    assert compacted[1]["role"] == "assistant" and compacted[1].get("tool_calls")
    assert compacted[2]["role"] == "tool" and compacted[2]["tool_call_id"] == "c3"
    assert compacted[3]["role"] == "assistant"
    assert before > 0 and after > 0


def test_compact_fallback_when_summarizer_fails():
    msgs = _sample_messages()

    def boom(_prompt: str) -> str:
        raise RuntimeError("server busy")

    compacted, _, _ = compact_messages(msgs, keep_recent_exchanges=2, summarizer=boom)
    assert compacted[0]["role"] == "user"
    assert "automatic fallback" in compacted[0]["content"]
    assert "amber kettle" in compacted[0]["content"]


def test_compact_clips_oversized_tool_result_even_without_splitting():
    msgs = [
        {"role": "user", "content": "read huge"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "X" * 20000},
    ]
    compacted, before, after = compact_messages(msgs, keep_recent_exchanges=4)
    assert len(compacted) == 3
    assert "compacted: dropped" in compacted[2]["content"]
    assert after < before
