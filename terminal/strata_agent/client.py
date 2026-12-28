"""Stdlib HTTP/SSE client for Strata's OpenAI-compatible server API."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import threading
import urllib.error
import urllib.parse
import urllib.request


class ClientError(RuntimeError):
    """HTTP, network, or malformed-stream error from the Strata server."""


class ClientCancelled(ClientError):
    """The user interrupted the active request."""


@dataclass
class StreamResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    model: str = ""

    def to_message(self) -> dict:
        msg: dict = {"role": "assistant", "content": self.content or (None if self.tool_calls else "")}
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg


def _is_valid_json_obj(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


class StrataClient:
    """Minimal dependency-free client targeting a running Strata server."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout_s: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self, *, accept: str = "application/json", content_type: str | None = None) -> dict[str, str]:
        h = {"Accept": accept, "User-Agent": "strata-agent/0.1"}
        if content_type:
            h["Content-Type"] = content_type
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _get_json(self, path: str, timeout_s: float = 10.0) -> dict:
        req = urllib.request.Request(self.base_url + path, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", "replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", "replace")
            raise ClientError(f"GET {path}: HTTP {exc.code} {exc.reason}: {body[:240]}") from None
        except (OSError, ValueError) as exc:
            raise ClientError(f"GET {path}: {exc}") from None

    def _post_json(self, path: str, payload: dict, timeout_s: float = 30.0) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=self._headers(content_type="application/json"),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", "replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", "replace")
            raise ClientError(f"POST {path}: HTTP {exc.code} {exc.reason}: {body[:240]}") from None
        except (OSError, ValueError) as exc:
            raise ClientError(f"POST {path}: {exc}") from None

    def list_models(self) -> list[str]:
        data = self._get_json("/v1/models", timeout_s=8.0)
        models = data.get("data") or []
        return [str(m["id"]) for m in models if isinstance(m, dict) and m.get("id")]

    def server_status(self) -> dict:
        return self._get_json("/status", timeout_s=8.0)

    def save_slot(self, filename: str, slot_id: int = 0) -> dict:
        qs = urllib.parse.urlencode({"action": "save"})
        return self._post_json(f"/slots/{slot_id}?{qs}", {"filename": filename}, timeout_s=120.0)

    def restore_slot(self, filename: str, slot_id: int = 0) -> dict:
        qs = urllib.parse.urlencode({"action": "restore"})
        return self._post_json(f"/slots/{slot_id}?{qs}", {"filename": filename}, timeout_s=120.0)

    def build_chat_payload(
        self,
        *,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        max_tokens: int = 8192,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        think: str = "default",
        loop_passes: int | None = None,
        stream: bool = True,
    ) -> dict:
        payload: dict = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": bool(stream),
        }
        if model:
            payload["model"] = model
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if seed is not None:
            payload["seed"] = int(seed)
        if loop_passes is not None:
            payload["loop_passes"] = int(loop_passes)
        if think == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif think == "on":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        elif think in ("low", "medium", "high"):
            payload["reasoning_effort"] = think
            payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": think}
        return payload

    def chat_stream(
        self,
        payload: dict,
        *,
        on_content=None,
        on_reasoning=None,
        cancel: threading.Event | None = None,
    ) -> StreamResult:
        """Stream `/v1/chat/completions` SSE chunks into a `StreamResult`."""
        body = json.dumps({**payload, "stream": True}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=body,
            headers=self._headers(accept="text/event-stream, application/json", content_type="application/json"),
            method="POST",
        )
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_by_idx: dict[int, dict] = {}
        result = StreamResult()
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout_s)
        except urllib.error.HTTPError as exc:
            err_body = exc.read(4096).decode("utf-8", "replace")
            raise ClientError(f"HTTP {exc.code} {exc.reason}: {err_body[:300]}") from None
        except OSError as exc:
            raise ClientError(f"could not reach {self.base_url}: {exc}") from None

        try:
            with resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" not in ctype:
                    raw = resp.read().decode("utf-8", "replace")
                    data = json.loads(raw) if raw.strip() else {}
                    return self._parse_complete(data, on_content=on_content, on_reasoning=on_reasoning)

                data_lines: list[str] = []
                while True:
                    if cancel is not None and cancel.is_set():
                        raise ClientCancelled("interrupted")
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
                        continue
                    if line == "" and data_lines:
                        chunk_text = "\n".join(data_lines)
                        data_lines.clear()
                        if chunk_text.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(chunk_text)
                        except ValueError:
                            continue
                        self._apply_chunk(
                            chunk,
                            result,
                            content_parts,
                            reasoning_parts,
                            tool_by_idx,
                            on_content=on_content,
                            on_reasoning=on_reasoning,
                        )
                if data_lines:
                    chunk_text = "\n".join(data_lines)
                    if chunk_text.strip() != "[DONE]":
                        try:
                            chunk = json.loads(chunk_text)
                            self._apply_chunk(
                                chunk,
                                result,
                                content_parts,
                                reasoning_parts,
                                tool_by_idx,
                                on_content=on_content,
                                on_reasoning=on_reasoning,
                            )
                        except ValueError:
                            pass
        except (ClientCancelled, ClientError):
            raise
        except (OSError, ValueError) as exc:
            if cancel is not None and cancel.is_set():
                raise ClientCancelled("interrupted") from None
            raise ClientError(f"stream error: {exc}") from None

        result.content = "".join(content_parts)
        result.reasoning = "".join(reasoning_parts)
        calls = [tool_by_idx[i] for i in sorted(tool_by_idx)]
        if result.finish_reason != "tool_calls":
            calls = [c for c in calls if _is_valid_json_obj(c["function"]["arguments"])]
        result.tool_calls = calls
        return result

    @staticmethod
    def _apply_chunk(
        chunk: dict,
        result: StreamResult,
        content_parts: list[str],
        reasoning_parts: list[str],
        tool_by_idx: dict[int, dict],
        *,
        on_content=None,
        on_reasoning=None,
    ) -> None:
        if chunk.get("model") and not result.model:
            result.model = str(chunk["model"])
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            result.usage = chunk["usage"]
        if isinstance(chunk.get("timings"), dict) and chunk["timings"]:
            result.timings = chunk["timings"]
        if isinstance(chunk.get("error"), dict):
            err = chunk["error"]
            raise ClientError(str(err.get("message") or err))
        choices = chunk.get("choices") or []
        if not choices:
            return
        choice = choices[0]
        if choice.get("finish_reason"):
            result.finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or {}
        rc = delta.get("reasoning_content")
        if rc:
            reasoning_parts.append(rc)
            if on_reasoning is not None:
                on_reasoning(rc)
        ct = delta.get("content")
        if ct:
            content_parts.append(ct)
            if on_content is not None:
                on_content(ct)
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", len(tool_by_idx)))
            cur = tool_by_idx.setdefault(
                idx,
                {"id": f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                cur["id"] = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                cur["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                cur["function"]["arguments"] += str(fn["arguments"])

    @staticmethod
    def _parse_complete(data: dict, *, on_content=None, on_reasoning=None) -> StreamResult:
        if isinstance(data.get("error"), dict):
            err = data["error"]
            raise ClientError(str(err.get("message") or err))
        choices = data.get("choices") or []
        if not choices:
            raise ClientError("server response contained no choices")
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        if reasoning and on_reasoning is not None:
            on_reasoning(reasoning)
        if content and on_content is not None:
            on_content(content)
        return StreamResult(
            content=content,
            reasoning=reasoning,
            tool_calls=list(msg.get("tool_calls") or []),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=dict(data.get("usage") or {}),
            timings=dict(data.get("timings") or {}),
            model=str(data.get("model") or ""),
        )
