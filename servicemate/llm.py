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
    reasoning_tokens: int = 0        # part of completion_tokens spent on hidden reasoning (gpt-oss)
    finish_reason: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def cost_usd(model: str, p: int, c: int) -> float:
    pin, pout = PRICES_PER_M.get(model, (0.0, 0.0))
    return round(p / 1e6 * pin + c / 1e6 * pout, 8)


_THOUGHT = re.compile(r"<(thought|think|thinking)>.*?</\1>\s*", re.S | re.I)


def strip_thoughts(text: str) -> tuple[str, str]:
    """Gemma 4 (Gemini API) and some local reasoning models put their thinking into the reply as
    <thought>...</thought> (or <think>...</think>) before the answer. Only the answer is used; a reply
    that is ALL thinking (cut off by max_tokens) becomes empty, which the caller reports as a failure."""
    if not text or "<" not in text:
        return text, ""
    thoughts = "".join(m.group(0) for m in _THOUGHT.finditer(text))
    out = _THOUGHT.sub("", text)
    m = re.match(r"\s*<(thought|think|thinking)>", out, re.I)
    if m:                                  # opened but never closed: the answer never came
        return "", out
    return out.strip(), thoughts


def _recover_failed_generation(r) -> str | None:
    """Text of a generation the API rejected as an undeclared tool call (see OpenAICompatClient)."""
    try:
        fg = (r.json().get("error") or {}).get("failed_generation")
        if not fg:
            return None
        obj = json.loads(fg) if isinstance(fg, str) else fg
        args = obj.get("arguments", obj.get("parameters")) if isinstance(obj, dict) else None
        if isinstance(args, str):
            args = json.loads(args)
        if isinstance(args, dict) and args:
            return json.dumps(args, ensure_ascii=False)
    except (ValueError, AttributeError, TypeError):
        pass
    return None


class DailyLimitReached(RuntimeError):
    """The provider's DAILY quota (tokens or requests per day) is used up. Waiting a few seconds
    will not help, and going on would turn the rest of a run into rule-based fallback results,
    so evaluation runs stop instead (eval/run_tests.py)."""


# Health-check results are cached per (endpoint, model, key) for the whole process,
# so a test run with many sessions pings the provider only once.
_HEALTH_CACHE: dict[tuple, dict] = {}


class LLMClient:
    model: str = "base"

    def __init__(self, settings: Settings, logger: JsonlLogger | None = None):
        self.s = settings
        self.logger = logger
        self.mock_handlers: dict[str, Callable[[dict], str]] = {}
        self.calls: list[dict] = []   # in-process usage record (for per-turn lifecycle tokens)
        self.status: dict = {"ok": True, "checked": False, "error": None}   # last known endpoint health
        self.error_count = 0
        self.tool_call_retries = 0        # spurious native tool calls that were retried (gpt-oss), logged per call
        self._fault_p = settings.faults().get("llm", 0.0)
        import random as _r
        self._fault_rng = _r.Random(settings.random_seed)

    # subclasses implement _complete
    def _complete(self, messages, temperature, max_tokens, json_mode, meta) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError

    def health_check(self) -> dict:
        """Base: nothing to check (mock). Subclasses ping the endpoint."""
        self.status = {"ok": True, "checked": True, "error": None}
        return self.status

    def chat(self, messages: list[dict], purpose: str, temperature: float = 0.0, max_tokens: int = 256,
             json_mode: bool = False, meta: dict | None = None) -> LLMResponse:
        resp_tool_retries = 0
        if self._fault_p and self._fault_rng.random() < self._fault_p:
            # fault injection (Task 3d): simulate the model endpoint being down / key rejected
            resp = LLMResponse("", count_messages(messages), 0, 0.0, self.model, ok=False,
                               error="SIMULATED_LLM_FAILURE (fault injection llm)", usage_source="estimated")
        else:
            before = self.tool_call_retries
            resp = self._complete(messages, temperature, max_tokens, json_mode, meta or {})
            resp_tool_retries = self.tool_call_retries - before
        if not resp.ok:
            self.error_count += 1
            self.status = {"ok": False, "checked": True, "error": resp.error}
        self.calls.append({"purpose": purpose, "prompt_tokens": resp.prompt_tokens,
                           "completion_tokens": resp.completion_tokens, "latency_ms": resp.latency_ms, "ok": resp.ok,
                           "error": resp.error})
        if self.logger:
            self.logger.log(
                "llm_call", purpose=purpose, model=resp.model, provider=self.s.provider,
                prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                total_tokens=resp.total_tokens, usage_source=resp.usage_source,
                reasoning_tokens=resp.reasoning_tokens, finish_reason=resp.finish_reason,
                tool_call_retries=resp_tool_retries,
                latency_ms=resp.latency_ms, temperature=temperature, max_tokens=max_tokens,
                json_mode=json_mode, ok=resp.ok, error=resp.error,
                cost_usd=cost_usd(resp.model, resp.prompt_tokens, resp.completion_tokens),
                prompt_version=self.s.system_prompt_version, nlu_strategy=self.s.nlu_strategy,
                output_preview=re.sub(r'("value"\s*:\s*)"[^"]*"', r'\1"<MEM>"', (resp.text or "")[:300]),
            )
        return resp


# 4xx errors that will not go away by retrying (bad key, bad model id, bad request)
_PERMANENT_4XX = {400, 401, 403, 404, 422}


class OpenAICompatClient(LLMClient):
    def __init__(self, settings: Settings, logger=None):
        super().__init__(settings, logger)
        self.model = settings.model
        self.url = settings.base_url.rstrip("/") + "/chat/completions"
        self._json_supported = True

    @staticmethod
    def _err_text(r) -> str:
        """Short, key-free description of an HTTP error (shown in UI and log)."""
        msg = ""
        try:
            j = r.json()
            e = j.get("error", j) if isinstance(j, dict) else j
            if isinstance(e, list) and e:
                e = e[0].get("error", e[0]) if isinstance(e[0], dict) else e[0]
            msg = e.get("message", "") if isinstance(e, dict) else str(e)
        except Exception:
            msg = (r.text or "")[:200]
        msg = re.sub(r"(sk|gsk|AIza)[A-Za-z0-9_\-]{8,}", "<KEY>", str(msg))   # never echo a key
        return f"HTTP {r.status_code}: {msg[:180]}".strip()

    def health_check(self) -> dict:
        """One tiny request at session start, cached per process. A failure is shown
        in the UI / CLI and makes eval/run_tests.py stop, instead of silently running
        every turn on the rule-based fallback."""
        key = (self.url, self.model, hash(self.s.api_key))
        if key in _HEALTH_CACHE:
            self.status = dict(_HEALTH_CACHE[key])
            return self.status
        if not self.s.api_key and "localhost" not in self.url and "127.0.0.1" not in self.url:
            st = {"ok": False, "checked": True, "error": "No API key set (SM_API_KEY in .env or the sidebar field)."}
        else:
            # 64 tokens: a reasoning model (gpt-oss) spends some tokens on reasoning before the "OK"
            r = self._complete([{"role": "user", "content": "Reply with the word OK."}], 0.0, 64, False, {})
            reached = r.ok or (r.error or "").startswith("EMPTY_REPLY")      # the endpoint answered
            st = {"ok": reached, "checked": True, "error": None if reached else r.error, "latency_ms": r.latency_ms}
        _HEALTH_CACHE[key] = st
        self.status = dict(st)
        if self.logger:
            self.logger.log("llm_health", model=self.model, provider=self.s.provider, **st)
        return self.status

    def _complete(self, messages, temperature, max_tokens, json_mode, meta) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.s.api_key:
            headers["Authorization"] = f"Bearer {self.s.api_key}"
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode and self._json_supported:
            body["response_format"] = {"type": "json_object"}
        if self.s.reasoning_effort and "gpt-oss" in self.model:
            body["reasoning_effort"] = self.s.reasoning_effort
        t0 = time.perf_counter()
        last_err = None
        tool_retries = 0

        def fail(err):
            return LLMResponse("", count_messages(messages), 0, round((time.perf_counter() - t0) * 1000, 1),
                               self.model, ok=False, error=err, usage_source="estimated")

        for attempt in range(max(1, self.s.max_retries)):  # transport retry with back-off (429 / 5xx / timeouts only)
            try:
                r = requests.post(self.url, headers=headers, json=body, timeout=self.s.request_timeout_s)
                if r.status_code == 400 and re.search(r"model called a tool|tool_use_failed|Tool choice is none", r.text or "", re.I):
                    # gpt-oss sometimes wraps its answer to a prompt that LISTS tools in a native function call,
                    # which the API rejects because no tools are declared. The rejected generation is returned
                    # in `failed_generation`; its "arguments" are exactly the JSON step the prompt asked for, so
                    # that text is used as the model's reply (usage is then estimated; marked in the log).
                    self.tool_call_retries += 1
                    rec = _recover_failed_generation(r)
                    if rec is not None:
                        return LLMResponse(rec, count_messages(messages), count_tokens(rec),
                                           round((time.perf_counter() - t0) * 1000, 1), self.model,
                                           usage_source="estimated", finish_reason="recovered_tool_call")
                    if tool_retries < 2:                       # nothing usable: ask again, without tools
                        tool_retries += 1
                        body["messages"] = list(messages) + [{"role": "system", "content":
                            "Function calling is NOT available. Do not call any function or tool. "
                            "Write your answer as plain text in exactly the format requested above."}]
                        last_err = self._err_text(r)
                        continue
                    return fail(self._err_text(r))
                if r.status_code == 400 and "response_format" in body:
                    err = self._err_text(r)
                    # only switch JSON mode off when the server actually complains about it -
                    # a 400 caused by a bad key or model id must NOT disable it for the session
                    if re.search(r"response_format|json", err, re.I):
                        self._json_supported = False
                        body.pop("response_format")
                        continue
                    return fail(err)
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = self._err_text(r)
                    if r.status_code == 429 and re.search(r"per day|\(TPD\)|\(RPD\)", last_err, re.I):
                        if self.s.stop_on_daily_limit:
                            raise DailyLimitReached(last_err)
                        return fail("DAILY_LIMIT " + last_err)      # waiting will not help
                    try:  # free tiers send Retry-After on rate limits (tokens per minute)
                        wait = float(r.headers.get("retry-after", 0))
                    except ValueError:
                        wait = 0
                    # back-off grows to 60 s: with SM_MAX_RETRIES=20 a busy endpoint gets ~10 min to recover
                    time.sleep(min(65.0, max(wait + 0.5, 3.0 * (attempt + 1) if r.status_code >= 500 else 2.0 * (attempt + 1))))
                    continue
                if r.status_code in _PERMANENT_4XX or 400 <= r.status_code < 500:
                    return fail(self._err_text(r))          # no point retrying a bad key / model id
                r.raise_for_status()
                data = r.json()
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                usage = data.get("usage") or {}
                rt = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
                text, thought = strip_thoughts(text)
                if not rt and usage.get("total_tokens") and usage.get("prompt_tokens") is not None \
                        and usage.get("completion_tokens") is not None:
                    # Gemini / Gemma: hidden thinking is the part of total_tokens not in prompt + completion
                    rt = max(0, usage["total_tokens"] - usage["prompt_tokens"] - usage["completion_tokens"])
                p = usage.get("prompt_tokens")
                c = usage.get("completion_tokens")
                src = "provider"
                if p is None or c is None:
                    p, c, src = count_messages(messages), count_tokens(text), "estimated"
                fin = choice.get("finish_reason")
                if not text.strip() and (fin == "length" or thought):
                    # a reasoning model spent the whole max_tokens on reasoning: say so instead of an empty "success"
                    return LLMResponse("", p, c, round((time.perf_counter() - t0) * 1000, 1), self.model, ok=False,
                                       error=f"EMPTY_REPLY: max_tokens={max_tokens} used up ({rt} reasoning tokens)",
                                       usage_source=src, reasoning_tokens=rt, finish_reason=fin)
                return LLMResponse(text, p, c, round((time.perf_counter() - t0) * 1000, 1), self.model, usage_source=src,
                                   reasoning_tokens=rt, finish_reason=fin)
            except (requests.RequestException, ValueError, KeyError, IndexError) as e:
                last_err = f"{type(e).__name__}: {str(e)[:160]}"
                time.sleep(min(30.0, 2.0 * (attempt + 1)))
        return fail(last_err or "unknown")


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
