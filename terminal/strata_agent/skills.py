"""On-demand SKILL.md discovery and loading using standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class SkillEntry:
    name: str
    description: str
    path: Path


_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse flat YAML frontmatter (`key: value` with optional quotes) without PyYAML."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or ":" not in raw:
            continue
        key, _, val = raw.partition(":")
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        meta[key.strip().lower()] = val
    return meta, text[match.end():]


def default_skill_dirs(cwd: Path, extra: list[Path] | None = None) -> list[Path]:
    """Standard workspace and user skill folders in precedence order."""
    dirs: list[Path] = []
    if extra:
        dirs.extend(Path(p).expanduser().resolve() for p in extra)
    cwd = Path(cwd).resolve()
    dirs.extend([
        cwd / ".strata" / "skills",
        cwd / ".agents" / "skills",
        Path.home() / ".strata" / "skills",
        Path.home() / ".agents" / "skills",
    ])
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


class SkillRegistry:
    """Discovers `*/SKILL.md` entries and serves full contents on demand."""

    def __init__(self, dirs: list[Path] | None = None, cwd: Path | None = None):
        self.dirs = dirs if dirs is not None else default_skill_dirs(cwd or Path.cwd())
        self.skills: dict[str, SkillEntry] = {}
        self.refresh()

    def refresh(self) -> None:
        found: dict[str, SkillEntry] = {}
        for base in self.dirs:
            if not base.is_dir():
                continue
            try:
                children = sorted(base.iterdir())
            except OSError:
                continue
            for child in children:
                skill_file = child / "SKILL.md" if child.is_dir() else None
                if skill_file is None or not skill_file.is_file():
                    continue
                try:
                    text = skill_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                meta, body = _parse_frontmatter(text)
                name = meta.get("name") or child.name
                desc = meta.get("description") or _first_line(body)
                if name not in found:
                    found[name] = SkillEntry(name=name, description=desc[:240], path=skill_file.resolve())
        self.skills = found

    def names(self) -> list[str]:
        return sorted(self.skills)

    def index_prompt(self, max_items: int = 40) -> str:
        if not self.skills:
            return ""
        lines = [
            "## Available skills",
            "Call `load_skill` with a skill name before starting a matching task.",
        ]
        for name in sorted(self.skills)[:max_items]:
            entry = self.skills[name]
            desc = f": {entry.description}" if entry.description else ""
            lines.append(f"- `{name}`{desc}")
        if len(self.skills) > max_items:
            lines.append(f"- ... ({len(self.skills) - max_items} more skills)")
        return "\n".join(lines)

    def load(self, name: str, max_chars: int = 24000) -> tuple[bool, str]:
        entry = self.skills.get(name)
        if entry is None:
            known = ", ".join(self.names()[:20]) or "none"
            return False, f"error: unknown skill {name!r} (available: {known})"
        try:
            text = entry.path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return False, f"error: could not read skill {name!r}: {exc}"
        _, body = _parse_frontmatter(text)
        body = body.strip()
        if len(body) > max_chars:
            body = body[:max_chars] + f"\n\n[... truncated at {max_chars:,} chars ...]"
        return True, f"# Skill: {entry.name}\nSource: {entry.path}\n\n{body}"

    def tool_schema(self) -> dict | None:
        if not self.skills:
            return None
        return {
            "type": "function",
            "function": {
                "name": "load_skill",
                "description": "Load the full instructions of an available SKILL.md on demand.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Exact skill name from the Available skills list.",
                        }
                    },
                    "required": ["name"],
                },
            },
        }


def _first_line(body: str) -> str:
    for line in body.splitlines():
        s = line.strip().lstrip("#").strip()
        if s:
            return s
    return ""
