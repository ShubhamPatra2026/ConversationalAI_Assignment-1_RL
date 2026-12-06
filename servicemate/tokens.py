"""Token counting.

If `tiktoken` is installed we use the cl100k_base encoding (close to Llama-3 /
GPT-4 tokenisers for English). Otherwise we fall back to a calibrated
heuristic (~4 characters per token, words+punctuation aware). When a real
API is used, the *provider-reported* usage numbers are logged instead and
these estimates are only used for budgeting before the call.
"""
from __future__ import annotations

import re

try:  # optional dependency
    import tiktoken  # type: ignore

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover
    _ENC = None

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

TOKENIZER_NAME = "tiktoken/cl100k_base" if _ENC else "heuristic(words+punct, long words split per 4 chars)"


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    n = 0
    for tok in _TOKEN_RE.findall(text):
        n += max(1, (len(tok) + 3) // 4) if tok.isalnum() and len(tok) > 6 else 1
    return n


def count_messages(messages: list[dict]) -> int:
    # ~4 tokens of overhead per chat message (role, separators)
    return sum(count_tokens(m.get("content", "")) + 4 for m in messages) + 2


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(" ".join(words[:mid])) <= max_tokens - 1:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo]) + " …"
