"""Tests for SKILL.md discovery/loading, AGENTS.md loading, and serve.mcp bridge."""

from __future__ import annotations

from pathlib import Path
import sys

from strata_agent.config import AgentConfig, build_system_prompt, load_project_instructions
from strata_agent.mcp_bridge import McpBridge
from strata_agent.skills import SkillRegistry


def test_skills_discovery_and_on_demand_load(tmp_path):
    sdir = tmp_path / "skills"
    alpha = sdir / "alpha-skill"
    alpha.mkdir(parents=True)
    (alpha / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: \"Handle alpha tasks\"\n---\n\n# Alpha\nStep 1: run checks.\n",
        encoding="utf-8",
    )
    reg = SkillRegistry(dirs=[sdir])
    assert reg.names() == ["alpha"]
    idx = reg.index_prompt()
    assert "`alpha`: Handle alpha tasks" in idx
    schema = reg.tool_schema()
    assert schema is not None and schema["function"]["name"] == "load_skill"

    ok, text = reg.load("alpha")
    assert ok and "Step 1: run checks." in text
    bad, err = reg.load("missing")
    assert not bad and "unknown skill" in err


def test_project_instructions_loaded_from_cwd(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("Always run pytest before finishing.\n", encoding="utf-8")
    sub = tmp_path / "pkg"
    sub.mkdir()
    text = load_project_instructions(sub)
    assert "Always run pytest" in text

    cfg = AgentConfig(cwd=sub)
    prompt = build_system_prompt(cfg, "## Available skills\n- `alpha`")
    assert "Always run pytest" in prompt
    assert "## Available skills" in prompt


def test_mcp_bridge_with_fake_server(tmp_path):
    fake_server = Path(__file__).resolve().parents[2] / "serve" / "mcp_fake_server.py"
    assert fake_server.is_file()
    mcp_cfg = tmp_path / "mcp.json"
    mcp_cfg.write_text(
        '{"mcpServers": {"fake": {"command": %s, "args": [%s]}}}'
        % (
            __import__("json").dumps(sys.executable),
            __import__("json").dumps(str(fake_server)),
        ),
        encoding="utf-8",
    )
    bridge = McpBridge.from_paths(mcp_config=mcp_cfg, start=True, wait_timeout_s=10.0)
    try:
        assert bridge.active
        schemas = bridge.tool_schemas()
        names = [s["function"]["name"] for s in schemas]
        assert any(n.startswith("fake__") for n in names), names
        echo_name = next((n for n in names if "echo" in n), names[0])
        assert bridge.has_tool(echo_name)
        ok, text, meta = bridge.call(echo_name, {"text": "ping"})
        assert ok and isinstance(text, str) and meta["server"] == "fake"
        status = bridge.status()
        assert status["tools"] == len(schemas)
    finally:
        bridge.close()
