"""End-to-end tests for Agent loop, SSE client, slash commands, and non-interactive protocol."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import subprocess
import sys
import threading

from strata_agent.cli import handle_slash
from strata_agent.config import AgentConfig
from strata_agent.loop import Agent
from strata_agent.session import SessionStore
from strata_agent.ui import NonInteractiveUI


def _sse_chunk(delta: dict, finish_reason=None, usage=None, model="mock-qwen4") -> bytes:
    payload: dict = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


class _MockServer:
    def __init__(self, handler_fn):
        self.handler_fn = handler_fn
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "mock-qwen4"}]}).encode()
                elif self.path == "/status":
                    body = json.dumps({"status": "ok", "model": "mock-qwen4"}).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path.startswith("/slots/"):
                    body = json.dumps({"ok": True, "filename": data.get("filename")}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                outer.requests.append(data)
                chunks = outer.handler_fn(len(outer.requests), data)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ch in chunks:
                    self.wfile.write(ch)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()


def test_agent_tool_call_streaming_and_trace(tmp_path):
    (tmp_path / "hello.txt").write_text("value=1\n", encoding="utf-8")

    def responder(call_num, req):
        if call_num == 1:
            return [
                _sse_chunk({"reasoning_content": "Let me read the file."}),
                _sse_chunk({
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path":"hello.'},
                    }]
                }),
                _sse_chunk({
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": 'txt"}'},
                    }]
                }, finish_reason="tool_calls", usage={"prompt_tokens": 120, "completion_tokens": 25}),
            ]
        return [
            _sse_chunk({"content": "The file says "}),
            _sse_chunk(
                {"content": "value=1."},
                finish_reason="stop",
                usage={"prompt_tokens": 160, "completion_tokens": 10},
            ),
        ]

    with _MockServer(responder) as srv:
        out, err = io.StringIO(), io.StringIO()
        trace = tmp_path / "trace.jsonl"
        cfg = AgentConfig(url=srv.url, cwd=tmp_path, approve="auto", trace_path=trace, think="on", loop_passes=2)
        ui = NonInteractiveUI(out=out, err=err, emit_waiting=False)
        agent = Agent(cfg, ui=ui)
        try:
            stats = agent.run_turn("What is in hello.txt?")
        finally:
            agent.close()

        assert stats.error is None
        assert stats.rounds == 2
        assert stats.tool_calls == 1
        assert stats.prompt_tokens == 160
        assert stats.completion_tokens == 35
        assert out.getvalue().strip() == "The file says value=1."
        assert srv.requests[0]["chat_template_kwargs"] == {"enable_thinking": True}
        assert srv.requests[0]["loop_passes"] == 2
        assert any(m.get("role") == "tool" and "value=1" in m.get("content", "") for m in srv.requests[1]["messages"])
        events = [json.loads(ln)["event"] for ln in trace.read_text().splitlines()]
        assert events == ["user", "assistant", "tool", "assistant"]


def test_agent_reports_length_truncation_and_read_only_blocks_write(tmp_path):
    def responder(call_num, req):
        if call_num == 1:
            return [
                _sse_chunk({
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_w",
                        "type": "function",
                        "function": {"name": "write", "arguments": '{"path":"blocked.txt","content":"x"}'},
                    }]
                }, finish_reason="tool_calls"),
            ]
        return [_sse_chunk({"content": "partial"}, finish_reason="length")]

    with _MockServer(responder) as srv:
        out, err = io.StringIO(), io.StringIO()
        cfg = AgentConfig(url=srv.url, cwd=tmp_path, approve="read-only", max_tokens=16)
        agent = Agent(cfg, ui=NonInteractiveUI(out=out, err=err, emit_waiting=False))
        try:
            stats = agent.run_turn("write file")
        finally:
            agent.close()
        assert stats.truncated is True
        assert not (tmp_path / "blocked.txt").exists()
        assert "max_tokens=16" in err.getvalue()


def test_slash_commands_and_non_interactive_handshake(tmp_path):
    def responder(_call_num, _req):
        return [_sse_chunk({"content": "ACK"}, finish_reason="stop", usage={"prompt_tokens": 20, "completion_tokens": 2})]

    with _MockServer(responder) as srv:
        out, err = io.StringIO(), io.StringIO()
        cfg = AgentConfig(url=srv.url, cwd=tmp_path, sessions_dir=tmp_path / "sessions")
        store = SessionStore(cfg.sessions_dir)
        ui = NonInteractiveUI(out=out, err=err, emit_waiting=True)
        agent = Agent(cfg, ui=ui)
        try:
            assert handle_slash("/think off", agent, store, ui) is None
            assert agent.cfg.think == "off"
            assert handle_slash("/loop 3", agent, store, ui) is None
            assert agent.cfg.loop_passes == 3
            assert handle_slash("/save s1", agent, store, ui) is None
            assert handle_slash("/new", agent, store, ui) is None
            assert handle_slash("/switch s1", agent, store, ui) is None
            assert handle_slash("/status", agent, store, ui) is None
            assert handle_slash("/quit", agent, store, ui) == "quit"
        finally:
            agent.close()
        assert "saved session s1 + kv:" in err.getvalue()

        # Real subprocess check of --non-interactive + +STRATA_WAITING protocol
        terminal_dir = str(__import__("pathlib").Path(__file__).resolve().parents[2])
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "strata_agent",
                "--url",
                srv.url,
                "--cwd",
                str(tmp_path),
                "--non-interactive",
                "--approve",
                "auto",
            ],
            input="hello\n/quit\n",
            text=True,
            capture_output=True,
            env={"PYTHONPATH": terminal_dir, "PATH": __import__("os").environ.get("PATH", "")},
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr
        assert "ACK" in proc.stdout
        assert proc.stderr.count("+STRATA_WAITING") >= 2
