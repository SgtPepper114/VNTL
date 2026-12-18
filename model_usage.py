"""Counters contain no model input, API keys or returned dialogue."""
from __future__ import annotations

from dataclasses import dataclass
import logging

logger = logging.getLogger("translator")


@dataclass
class Usage:
    calls: int = 0
    prompt: int = 0
    completion: int = 0
    hit: int = 0
    miss: int = 0
    measured: int = 0
    cached_reports: int = 0
    truncated: int = 0


def record(totals, role, provider, response, reason):
    usage = getattr(response, "usage", None)

    def count(obj, key):
        value = getattr(obj, key, None)
        return value if type(value) is int and value >= 0 else None

    hit = count(usage, "prompt_cache_hit_tokens")
    miss = count(usage, "prompt_cache_miss_tokens")
    if provider == "anthropic":
        prompt = count(usage, "input_tokens")
        completion = count(usage, "output_tokens")
        hit = count(usage, "cache_read_input_tokens")
        if prompt is not None:
            prompt += (hit or 0) + (count(usage, "cache_creation_input_tokens") or 0)
    else:
        prompt = count(usage, "prompt_tokens")
        completion = count(usage, "completion_tokens")
        if hit is None:
            hit = count(getattr(usage, "prompt_tokens_details", None), "cached_tokens")
    if hit is not None and miss is None and prompt is not None:
        miss = max(0, prompt - hit)
    row = totals.setdefault((provider, role), Usage())
    row.calls += 1
    if prompt is not None and completion is not None:
        row.measured += 1
        row.prompt += prompt
        row.completion += completion
    if hit is not None and miss is not None:
        row.cached_reports += 1
        row.hit += hit
        row.miss += miss
    limited = reason in ("length", "max_tokens", "model_context_window_exceeded")
    row.truncated += limited
    logger.info(
        "Model usage role=%s provider=%s prompt=%s completion=%s cache_hit=%s cache_miss=%s finish=%s",
        role, provider, prompt, completion, hit, miss, reason,
    )
    return limited
