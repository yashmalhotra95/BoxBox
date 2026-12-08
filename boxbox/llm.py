"""Thin wrapper over the LLM so the agent never depends on one vendor's SDK.

`HFChat` calls an open model through Hugging Face Inference Providers.
`ScriptedLLM` replays canned responses, so the agent loop can be tested
offline and deterministically.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

from . import config


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMError(Exception):
    pass


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            return json.loads(m.group(0))
        raise


_INLINE_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _inline_tool_calls(text: str) -> list[ToolCall]:
    """Some open models write tool calls into the text instead of the tool_calls
    field. Recover them so the agent still works."""
    calls = []
    for m in _INLINE_CALL.finditer(text or ""):
        try:
            obj = json.loads(m.group(1))
            calls.append(ToolCall(f"call_{uuid.uuid4().hex[:8]}", obj["name"],
                                  _parse_args(obj.get("arguments", {}))))
        except (json.JSONDecodeError, KeyError):
            continue
    return calls


class HFChat:
    def __init__(self, model: str = config.LLM_MODEL, token: str | None = config.HF_TOKEN,
                 provider: str = config.LLM_PROVIDER):
        if not token:
            raise LLMError("HF_TOKEN is not set. Add a Hugging Face token as a secret.")
        from huggingface_hub import InferenceClient
        self.model = model
        self.client = InferenceClient(provider=provider, api_key=token, timeout=config.LLM_TIMEOUT_S)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int = 900) -> LLMReply:
        kwargs = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                  "temperature": 0.1}
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        try:
            out = self.client.chat_completion(**kwargs)
        except Exception as e:
            raise LLMError(f"LLM request failed: {e}") from e
        msg = out.choices[0].message
        calls = [ToolCall(tc.id or f"call_{uuid.uuid4().hex[:8]}", tc.function.name,
                          _parse_args(tc.function.arguments)) for tc in (msg.tool_calls or [])]
        content = msg.content or ""
        if not calls and tools:
            calls = _inline_tool_calls(content)
            if calls:
                content = _INLINE_CALL.sub("", content).strip()
        usage = getattr(out, "usage", None)
        return LLMReply(content, calls,
                        getattr(usage, "prompt_tokens", 0) or 0,
                        getattr(usage, "completion_tokens", 0) or 0)


class OpenAICompatChat:
    """Any provider with an OpenAI-style /chat/completions endpoint (Groq, Gemini,
    OpenRouter, a local server...). Uses only the standard library."""

    def __init__(self, base_url: str = config.LLM_BASE_URL, api_key: str | None = config.LLM_API_KEY,
                 model: str = config.LLM_MODEL):
        if not base_url or not api_key:
            raise LLMError("Set LLM_BASE_URL and LLM_API_KEY to use an OpenAI-compatible provider.")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model = api_key, model

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int = 900) -> LLMReply:
        import urllib.error
        import urllib.request
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": 0.1}
        if tools:
            body.update(tools=tools, tool_choice="auto")
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                     "User-Agent": "boxbox/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT_S) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            raise LLMError(f"LLM request failed: {e.code} {detail}") from e
        except Exception as e:
            raise LLMError(f"LLM request failed: {e}") from e
        msg = out["choices"][0]["message"]
        calls = [ToolCall(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}", tc["function"]["name"],
                          _parse_args(tc["function"].get("arguments")))
                 for tc in (msg.get("tool_calls") or [])]
        content = msg.get("content") or ""
        if not calls and tools:
            calls = _inline_tool_calls(content)
            if calls:
                content = _INLINE_CALL.sub("", content).strip()
        usage = out.get("usage") or {}
        return LLMReply(content, calls, usage.get("prompt_tokens", 0) or 0,
                        usage.get("completion_tokens", 0) or 0)


def make_llm():
    """OpenAI-compatible provider if LLM_BASE_URL is set, otherwise Hugging Face."""
    return OpenAICompatChat() if config.LLM_BASE_URL else HFChat()


class ScriptedLLM:
    """Returns pre-written replies in order. Used by tests and the offline demo."""

    def __init__(self, replies: list[LLMReply]):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []
        self.model = "scripted"

    def chat(self, messages, tools=None, max_tokens=900) -> LLMReply:
        self.seen.append(messages)
        if not self.replies:
            return LLMReply("I couldn't finish that.")
        return self.replies.pop(0)
