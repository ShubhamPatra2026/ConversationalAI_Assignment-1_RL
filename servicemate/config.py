"""Central configuration for ServiceMate (V20 - Library Services, Changing Rules).

All values can be overridden with environment variables (see .env.example).
Keeping every tunable in one place makes experiments reproducible: the
values used for a run are written to the log at start-up (see logger.py).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("SM_DATA_DIR", ROOT / "data"))
LOG_DIR = Path(os.getenv("SM_LOG_DIR", ROOT / "logs"))
PROMPT_DIR = ROOT / "servicemate" / "prompts"
RESULTS_DIR = Path(os.getenv("SM_RESULTS_DIR", ROOT / "results"))

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


# ---------------------------------------------------------------------------
# Price table (USD per 1M tokens). Used ONLY for cost estimation in Task 5.
# Check provider pricing pages before submitting and update if changed.
# Local / mock models are free (cost = 0) but still report tokens.
# ---------------------------------------------------------------------------
PRICES_PER_M = {
    # model id                      (input, output)
    # Final runs: Gemini API free tier (aistudio.google.com key, no card). Gemma 4 is free only (no paid
    # tier on the Gemini API), so its logged cost is 0; Task 5c prices the measured tokens at the paid
    # Flash-Lite rate instead (ai.google.dev pricing, checked 2026-12-08).
    "gemma-4-26b-a4b-it": (0.0, 0.0),            # Gemini API free tier (model A)
    "gemma-4-31b-it": (0.0, 0.0),                # Gemini API free tier
    "gemini-3.5-flash-lite": (0.30, 2.50),       # Gemini API paid tier price; free tier used for model B
    # Llama models below are no longer available to the project's Groq key; gpt-oss kept for reference.
    # gpt-oss prices: Groq model pages, console.groq.com/docs/model/openai/gpt-oss-{20b,120b}, checked 2026-12-07
    "openai/gpt-oss-20b": (0.17, 0.36),          # Groq (reasoning model; reasoning tokens are billed as output)
    "openai/gpt-oss-120b": (0.33, 0.71),         # Groq
    "llama-3.1-8b-instant": (0.05, 0.08),        # Groq
    "llama-3.3-70b-versatile": (0.59, 0.79),     # Groq
    "gpt-4o-mini": (0.15, 0.60),                 # OpenAI
    "gemini-2.0-flash": (0.10, 0.40),            # Google (OpenAI-compatible endpoint)
    "mock-rule-llm": (0.0, 0.0),                 # offline deterministic stub
}


@dataclass
class Settings:
    # ---- LLM -------------------------------------------------------------
    provider: str = _env("SM_PROVIDER", "mock")          # mock | openai_compat
    base_url: str = _env("SM_BASE_URL", "https://api.groq.com/openai/v1")
    api_key: str = _env("SM_API_KEY", "")
    model: str = _env("SM_MODEL", "mock-rule-llm")
    request_timeout_s: int = int(_env("SM_TIMEOUT", "60"))

    # Generation settings per kind of turn (Task 2d)
    temp_nlu: float = float(_env("SM_TEMP_NLU", "0.0"))
    temp_react: float = float(_env("SM_TEMP_REACT", "0.0"))
    temp_respond: float = float(_env("SM_TEMP_RESPOND", "0.3"))
    max_tokens_nlu: int = int(_env("SM_MAXTOK_NLU", "300"))
    max_tokens_react: int = int(_env("SM_MAXTOK_REACT", "250"))
    max_tokens_respond: int = int(_env("SM_MAXTOK_RESPOND", "220"))
    # short-term-memory summary; 0 = same as max_tokens_respond (a thinking model needs room to think first)
    max_tokens_summarize: int = int(_env("SM_MAXTOK_SUMMARIZE", "0"))
    # transport retries for 429 (per minute) / 5xx / timeouts; free endpoints can stay "busy" for minutes
    max_retries: int = int(_env("SM_MAX_RETRIES", "10"))
    # reasoning models only (gpt-oss): "" = provider default (medium) | low | medium | high
    reasoning_effort: str = _env("SM_REASONING_EFFORT", "")

    # ---- Prompting ---------------------------------------------------------
    system_prompt_version: str = _env("SM_PROMPT_VERSION", "v2")   # v1 | v2
    nlu_strategy: str = _env("SM_NLU_STRATEGY", "few_shot")        # zero_shot | few_shot

    # ---- ReAct ----------------------------------------------------------------
    react_max_steps: int = int(_env("SM_REACT_MAX_STEPS", "6"))
    agent_mode: str = _env("SM_AGENT_MODE", "react")               # react | baseline

    # ---- Memory ---------------------------------------------------------------
    stm_strategy: str = _env("SM_STM_STRATEGY", "summary_buffer")  # window | summary_buffer
    stm_window_turns: int = int(_env("SM_STM_WINDOW", "4"))        # user+assistant pairs
    ltm_ranking: str = _env("SM_LTM_RANKING", "hybrid")            # hybrid | recency
    ltm_top_k: int = int(_env("SM_LTM_TOPK", "5"))

    # ---- Token budget (Task 4e) ------------------------------------------------
    context_budget: int = int(_env("SM_CONTEXT_BUDGET", "3000"))
    reply_reserve: int = int(_env("SM_REPLY_RESERVE", "300"))
    budget_strategy: str = _env("SM_BUDGET_STRATEGY", "priority")  # priority | fifo

    # ---- Optimisation (Task 5b) ------------------------------------------------
    use_fast_path: bool = _env("SM_FAST_PATH", "1") == "1"   # deterministic router for trivial turns

    # ---- Own improvement (Task 6): grounded-claim guard ------------------------
    # 1 = replace replies that fail the guard (default); 0 = ablation run: the guard
    # still CHECKS every reply and logs what it would have replaced, but lets it through.
    use_guard: bool = _env("SM_GUARD", "1") == "1"

    # ---- Reliability: check the model endpoint at session start -----------------
    llm_health_check: bool = _env("SM_LLM_HEALTH_CHECK", "1") == "1"
    # evaluation runs stop when the provider's DAILY quota is used up (instead of continuing on
    # fallbacks); the interactive app keeps the old behaviour (failed call -> template / rule fallback)
    stop_on_daily_limit: bool = _env("SM_STOP_ON_DAILY_LIMIT", "0") == "1"

    # ---- Fault injection for failure tests (Task 3d) ---------------------------
    # e.g. "check_availability:1.0,reserve_book:0.0" = probability of failure
    # "llm:1.0" simulates the model endpoint failing (API down / bad key)
    fault_injection: str = _env("SM_FAULTS", "")
    random_seed: int = int(_env("SM_SEED", "42"))

    # ---- Paths -------------------------------------------------------------------
    db_path: str = str(DATA_DIR / _env("SM_DB_NAME", "library.db"))
    state_dir: str = str(DATA_DIR / "state")
    log_path: str = str(LOG_DIR / _env("SM_LOG_NAME", "servicemate_log.jsonl"))

    def public_dict(self) -> dict:
        d = asdict(self)
        d.pop("api_key", None)  # never log secrets
        return d

    def faults(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for part in filter(None, (p.strip() for p in self.fault_injection.split(","))):
            if ":" in part:
                k, v = part.split(":", 1)
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    pass
        return out


def get_settings(**overrides) -> Settings:
    s = Settings()
    for k, v in overrides.items():
        if v is not None and hasattr(s, k):
            setattr(s, k, v)
    Path(s.state_dir).mkdir(parents=True, exist_ok=True)
    return s
