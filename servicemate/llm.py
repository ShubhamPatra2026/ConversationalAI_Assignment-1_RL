"""LLM client layer.

Two back-ends behind one interface `LLMClient.chat(...)`:

1. OpenAICompatClient - any server that speaks the OpenAI Chat Completions
   API: Groq (default, free tier), OpenAI, Google Gemini's OpenAI endpoint,
   OpenRouter, a local Ollama (`http://localhost:11434/v1`) or LM Studio.
   Uses plain `requests` so there is no SDK version lock-in.

2. MockLLM ("mock-rule-llm") - a deterministic, offline stand-in that
   produces the SAME structured outputs (NLU JSON, ReAct steps, replies) using
   rule-based components. It lets the whole app, tests and the demo run with
   no API key or internet (e.g. on a locked-down VDI). It is NOT a language
   model; results reported as "LLM" results must come from a real provider.

Every call is logged (purpose, model, prompt/completion tokens, latency,
temperature, cost, success) - these log lines are the source for all report
numbers.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Callable

import requests

from .config import PRICES_PER_M, Settings
from .logger import JsonlLogger
from .tokens import count_messages, count_tokens


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str
    ok: bool = True
    error: str | None = None
    usage_source: str = "provider"   # provider | estimated

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def cost_usd(model: str, p: int, c: int) -> float:
    pin, pout = PRICES_PER_M.get(model, (0.0, 0.0))
    return round(p / 1e6 * pin + c / 1e6 * pout, 8)


class LLMClient:
    model: str = "base"

    def __init__(self, settings: Settings, logger: JsonlLogger | None = None):
        self.s = settings
        self.logger = logger
        self.mock_handlers: dict[str, Callable[[dict], str]] = {}
        self.calls: list[dict] = []   # in-process usage record (for per-turn lifecycle tokens)

    # subclasses implement _complete
    def _complete(self, messages, temperature, max_tokens, json_mode, meta) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError

    def chat(self, messages: list[dict], purpose: str, temperature: float = 0.0, max_tokens: int = 256,
             json_mode: bool = False, meta: dict | None = None) -> LLMResponse:
        resp = self._complete(messages, temperature, max_tokens, json_mode, meta or {})
        self.calls.append({"purpose": purpose, "prompt_tokens": resp.prompt_tokens,
                           "completion_tokens": resp.completion_tokens, "latency_ms": resp.latency_ms, "ok": resp.ok})
        if self.logger:
            self.logger.log(
                "llm_call", purpose=purpose, model=resp.model, provider=self.s.provider,
                prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens, usage_source=resp.usage_source,
                latency_ms=resp.latency_ms, temperature=temperature, max_tokens=max_tokens,
                json_mode=json_mode, ok=resp.ok, error=resp.error,
                cost_usd=cost_usd(resp.model, resp.prompt_tokens, resp.completion_tokens),
                prompt_version=self.s.system_prompt_version, nlu_strategy=self.s.nlu_strategy,
                output_preview=re.sub(r'("value"\s*:\s*)"[^"]*"', r'\1"<MEM>"', (resp.text or "")[:300]),
            )
        return resp


class OpenAICompatClient(LLMClient):
    def __init__(self, settings: Settings, logger=None):
        super().__init__(settings, logger)
        self.model = settings.model
        self.url = settings.base_url.rstrip("/") + "/chat/completions"
        self._json_supported = True

    def _complete(self, messages, temperature, max_tokens, json_mode, meta) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.s.api_key:
            headers["Authorization"] = f"Bearer {self.s.api_key}"
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode and self._json_supported:
            body["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        last_err = None
        for attempt in range(5):  # transport-level retry with back-off (429 / 5xx / timeouts)
            try:
                r = requests.post(self.url, headers=headers, json=body, timeout=self.s.request_timeout_s)
                if r.status_code == 400 and "response_format" in body:
                    # some servers do not support JSON mode - retry without it
                    self._json_supported = False
                    body.pop("response_format")
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}"
                    try:  # free tiers send Retry-After on rate limits
                        wait = float(r.headers.get("retry-after", 0))
                    except ValueError:
                        wait = 0
                    time.sleep(min(30.0, max(wait, 2.0 * (attempt + 1))))
                    continue
                r.raise_for_status()
                data = r.json()
                text = data["choices"][0]["message"].get("content") or ""
                usage = data.get("usage") or {}
                p = usage.get("prompt_tokens")
                c = usage.get("completion_tokens")
                src = "provider"
                if p is None or c is None:
                    p, c, src = count_messages(messages), count_tokens(text), "estimated"
                return LLMResponse(text, p, c, round((time.perf_counter() - t0) * 1000, 1), self.model, usage_source=src)
            except requests.RequestException as e:
                last_err = str(e)[:200]
                time.sleep(1.0 * (attempt + 1))
        return LLMResponse("", count_messages(messages), 0, round((time.perf_counter() - t0) * 1000, 1),
                           self.model, ok=False, error=last_err or "unknown", usage_source="estimated")


class MockLLM(LLMClient):
    """Deterministic offline stand-in. Handlers are registered by the modules
    that own the logic (nlu.rule_based_nlu, react.scripted_policy, …) and get
    the structured `meta` dict instead of parsing the prompt."""

    model = "mock-rule-llm"

    def _complete(self, messages, temperature, max_tokens, json_mode, meta) -> LLMResponse:
        t0 = time.perf_counter()
        kind = meta.get("kind", "")
        handler = self.mock_handlers.get(kind)
        try:
            text = handler(meta) if handler else ""
            ok, err = True, None
        except Exception as e:  # pragma: no cover
            text, ok, err = "", False, str(e)
        return LLMResponse(text, count_messages(messages), count_tokens(text),
                           round((time.perf_counter() - t0) * 1000, 2), self.model, ok=ok, error=err,
                           usage_source="estimated")


def make_client(settings: Settings, logger: JsonlLogger | None = None) -> LLMClient:
    if settings.provider == "mock":
        return MockLLM(settings, logger)
    if settings.provider in ("openai_compat", "groq", "openai", "ollama", "gemini"):
        return OpenAICompatClient(settings, logger)
    raise ValueError(f"Unknown provider {settings.provider}")


def extract_json(text: str):
    """Best-effort JSON extraction used by the repair step (Task 2c)."""
    if not text:
        raise ValueError("empty output")
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON object found")
    depth, end, in_str, esc = 0, -1, False, False
    opener = t[start]
    closer = "}" if opener == "{" else "]"
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                end = i
                break
    frag = t[start:end + 1] if end > 0 else t[start:]
    try:
        return json.loads(frag)
    except json.JSONDecodeError:
        import re
        fixed = re.sub(r",\s*([}\]])", r"\1", frag)          # trailing commas
        fixed = re.sub(r"(?<![\w\"])'([^']*)'", r'"\1"', fixed)  # single quotes
        fixed = fixed.replace("None", "null").replace("True", "true").replace("False", "false")
        if end < 0:
            fixed += closer * max(1, depth)
        return json.loads(fixed)
