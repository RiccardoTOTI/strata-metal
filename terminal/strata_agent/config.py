"""Configuration, defaults, and project instruction loading (AGENTS.md)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path


APPROVAL_MODES = ("ask", "auto", "read-only")
THINK_MODES = ("default", "on", "off", "low", "medium", "high")

DEFAULT_SYSTEM_PROMPT = """\
You are strata-agent, a concise local coding agent running inside the user's workspace.

Working rules:
- Inspect files before editing them. Prefer `search`, `list`, and `read` over guessing.
- Make minimal, accurate changes with `edit` (exact unique match) or `write`.
- Keep changes scoped to the user's request. Run relevant tests or commands with `bash` to verify your work.
- If a tool result is truncated, use `more` or read a narrower line range.
- If a background bash job starts, check it with `bash_status` or stop it with `bash_stop`.
- Never claim a command or test passed unless you ran it and saw it succeed.
- Keep final answers short, concrete, and honest about any unchecked parts.
"""


@dataclass
class AgentConfig:
    """Runtime settings shared by the loop, tools, client, and terminal UI."""

    url: str = "http://127.0.0.1:8080"
    api_key: str | None = None
    model: str | None = None
    cwd: Path = field(default_factory=Path.cwd)
    sessions_dir: Path = field(default_factory=lambda: Path.home() / ".strata" / "agent" / "sessions")
    ctx_tokens: int = 32768
    max_tokens: int = 8192
    compact_ratio: float = 0.80
    keep_recent_exchanges: int = 4
    max_tool_chars: int = 24000
    max_tool_rounds: int = 40
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    think: str = "default"
    loop_passes: int | None = None
    approve: str = "ask"
    allow_outside_cwd: bool = False
    request_timeout_s: float = 600.0
    bash_timeout_s: float = 60.0
    non_interactive: bool = False
    json_output: bool = False
    no_color: bool = False
    trace_path: Path | None = None
    mcp_config: Path | None = None
    run_config: Path | None = None
    skill_dirs: list[Path] = field(default_factory=list)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    load_project_instructions: bool = True

    def __post_init__(self) -> None:
        self.cwd = Path(self.cwd).resolve()
        self.sessions_dir = Path(self.sessions_dir).expanduser().resolve()
        self.url = self.url.rstrip("/")
        if self.approve not in APPROVAL_MODES:
            raise ValueError(f"invalid approve mode {self.approve!r}; expected one of {APPROVAL_MODES}")
        if self.think not in THINK_MODES:
            raise ValueError(f"invalid think mode {self.think!r}; expected one of {THINK_MODES}")
        if self.trace_path is not None:
            self.trace_path = Path(self.trace_path).expanduser().resolve()
        if self.mcp_config is not None:
            self.mcp_config = Path(self.mcp_config).expanduser().resolve()
        if self.run_config is not None:
            self.run_config = Path(self.run_config).expanduser().resolve()
        self.skill_dirs = [Path(p).expanduser().resolve() for p in self.skill_dirs]
        if not self.api_key:
            self.api_key = os.environ.get("STRATA_API_KEY") or os.environ.get("OPENAI_API_KEY") or None


def load_project_instructions(cwd: Path, max_chars: int = 12000) -> str:
    """Read AGENTS.md / .strata/AGENTS.md walking up to git root (or cwd only)."""
    cwd = Path(cwd).resolve()
    candidates: list[Path] = []
    cur = cwd
    for _ in range(8):
        for rel in ("AGENTS.md", ".strata/AGENTS.md"):
            p = cur / rel
            if p.is_file() and p not in candidates:
                candidates.append(p)
        if (cur / ".git").exists() or cur.parent == cur:
            break
        cur = cur.parent
    if not candidates:
        return ""
    parts: list[str] = []
    total = 0
    for p in reversed(candidates):
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        remaining = max_chars - total
        if remaining <= 200:
            break
        if len(text) > remaining:
            text = text[:remaining] + "\n[... truncated ...]"
        parts.append(f"## Project instructions ({p.name})\n\n{text}")
        total += len(text)
    return "\n\n".join(parts)


def build_system_prompt(cfg: AgentConfig, skills_index: str = "") -> str:
    """Assemble base system prompt with optional workspace instructions and skill index."""
    sections = [cfg.system_prompt.strip(), f"Workspace root: {cfg.cwd}"]
    if cfg.load_project_instructions:
        proj = load_project_instructions(cfg.cwd)
        if proj:
            sections.append(proj)
    if skills_index:
        sections.append(skills_index)
    return "\n\n".join(s for s in sections if s)
