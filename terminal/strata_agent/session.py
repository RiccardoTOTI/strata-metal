"""Session persistence (`/save`, `/list`, `/switch`, `/del`, `/strip`, `/history`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import time


_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _slug(name: str) -> str:
    cleaned = _SAFE_ID_RE.sub("-", name.strip()).strip("-.")
    return cleaned[:48] or "session"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


@dataclass
class Session:
    """In-memory conversation state plus optional metadata and KV slot key."""

    messages: list[dict] = field(default_factory=list)
    session_id: str = ""
    title: str = ""
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    slot_file: str | None = None
    last_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    compactions: int = 0

    def touch(self) -> None:
        self.updated_at = _now_iso()
        if not self.title:
            for msg in self.messages:
                if msg.get("role") == "user":
                    text = msg.get("content")
                    if isinstance(text, str) and text.strip():
                        self.title = text.strip().splitlines()[0][:64]
                        break

    def strip_turns(self, count: int = 1) -> int:
        """Remove the last `count` user-initiated turns (user + subsequent assistant/tool)."""
        if count <= 0:
            return 0
        removed_turns = 0
        while removed_turns < count:
            idx = None
            for i in range(len(self.messages) - 1, -1, -1):
                if self.messages[i].get("role") == "user":
                    idx = i
                    break
            if idx is None:
                break
            self.messages = self.messages[:idx]
            removed_turns += 1
        self.touch()
        return removed_turns

    def history_lines(self, limit: int = 20) -> list[str]:
        """Compact one-line-per-message summary for `/history`."""
        out: list[str] = []
        items = self.messages[-limit:] if limit > 0 else self.messages
        offset = len(self.messages) - len(items)
        for i, msg in enumerate(items, start=offset + 1):
            role = str(msg.get("role") or "?")
            if role == "assistant" and msg.get("tool_calls"):
                calls = ", ".join(tc.get("function", {}).get("name", "?") for tc in msg["tool_calls"])
                text = (msg.get("content") or "").strip().replace("\n", " ")[:60]
                out.append(f"{i:3d}. assistant -> [{calls}] {text}".rstrip())
            elif role == "tool":
                name = msg.get("name") or "tool"
                text = str(msg.get("content") or "").strip().replace("\n", " ")[:70]
                out.append(f"{i:3d}. tool({name}): {text}")
            else:
                text = str(msg.get("content") or "").strip().replace("\n", " ")[:90]
                out.append(f"{i:3d}. {role}: {text}")
        return out


class SessionStore:
    """Stores sessions atomically as JSON files inside `directory`."""

    def __init__(self, directory: Path):
        self.directory = Path(directory).expanduser().resolve()

    def _path(self, key: str) -> Path:
        safe = _slug(key)
        p = (self.directory / f"{safe}.json").resolve()
        if p.parent != self.directory:
            raise ValueError(f"invalid session id {key!r}")
        return p

    def save(self, session: Session, key: str | None = None, *, slot_file: str | None = None) -> tuple[str, Path]:
        self.directory.mkdir(parents=True, exist_ok=True)
        session.touch()
        if key:
            sid = _slug(key)
        elif session.session_id:
            sid = _slug(session.session_id)
        else:
            digest = hashlib.sha256(
                json.dumps(session.messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
                + str(time.time_ns()).encode("ascii")
            ).hexdigest()[:8]
            sid = digest
        session.session_id = sid
        if slot_file is not None:
            session.slot_file = slot_file
        payload = {
            "id": sid,
            "title": session.title,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "slot_file": session.slot_file,
            "last_prompt_tokens": session.last_prompt_tokens,
            "total_completion_tokens": session.total_completion_tokens,
            "compactions": session.compactions,
            "messages": session.messages,
        }
        target = self._path(sid)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return sid, target

    def list(self) -> list[dict]:
        if not self.directory.is_dir():
            return []
        entries: list[dict] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            entries.append({
                "id": data.get("id") or path.stem,
                "title": data.get("title") or "",
                "updated_at": data.get("updated_at") or "",
                "messages": len(data.get("messages") or []),
                "tokens": int(data.get("last_prompt_tokens") or 0),
                "slot_file": data.get("slot_file"),
                "path": path,
            })
        entries.sort(key=lambda e: e["updated_at"], reverse=True)
        return entries

    def load(self, key: str) -> Session:
        target = self._path(key)
        if not target.is_file():
            raise FileNotFoundError(f"session {key!r} not found")
        data = json.loads(target.read_text(encoding="utf-8"))
        return Session(
            messages=list(data.get("messages") or []),
            session_id=str(data.get("id") or target.stem),
            title=str(data.get("title") or ""),
            created_at=str(data.get("created_at") or _now_iso()),
            updated_at=str(data.get("updated_at") or _now_iso()),
            slot_file=data.get("slot_file"),
            last_prompt_tokens=int(data.get("last_prompt_tokens") or 0),
            total_completion_tokens=int(data.get("total_completion_tokens") or 0),
            compactions=int(data.get("compactions") or 0),
        )

    def delete(self, key: str) -> bool:
        target = self._path(key)
        if not target.is_file():
            return False
        target.unlink()
        return True
