"""Tests for Session and SessionStore."""

from __future__ import annotations

import pytest

from strata_agent.session import Session, SessionStore


def test_session_save_list_load_delete_and_strip(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    s = Session(
        messages=[
            {"role": "user", "content": "first task\nmore detail"},
            {"role": "assistant", "content": "done 1"},
            {"role": "user", "content": "second task"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "hi"},
            {"role": "assistant", "content": "done 2"},
        ],
        last_prompt_tokens=512,
        total_completion_tokens=128,
    )
    sid, path = store.save(s, key="demo-session", slot_file="slot0.kv")
    assert sid == "demo-session"
    assert path.is_file()

    rows = store.list()
    assert len(rows) == 1
    assert rows[0]["id"] == "demo-session"
    assert rows[0]["title"] == "first task"
    assert rows[0]["slot_file"] == "slot0.kv"

    loaded = store.load("demo-session")
    assert loaded.messages == s.messages
    assert loaded.last_prompt_tokens == 512
    assert loaded.slot_file == "slot0.kv"

    hist = loaded.history_lines()
    assert any("read" in line for line in hist)

    removed = loaded.strip_turns(1)
    assert removed == 1
    assert len(loaded.messages) == 2

    assert store.delete("demo-session") is True
    assert store.delete("demo-session") is False
    with pytest.raises(FileNotFoundError):
        store.load("demo-session")
