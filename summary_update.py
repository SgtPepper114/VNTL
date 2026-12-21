"""Incremental updates for the default, four-section story memory.

Only the model response uses a patch format. Saved memories remain ordinary
Markdown, readable by earlier releases and all existing translation paths.
"""
from __future__ import annotations

import json
import re
import unicodedata

_TITLES = ("人物", "当前情境", "已读剧情", "术语与译法")
_HEADER = re.compile(
    r"(?m)^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}([1-4])[.、．][ \t]*\*{0,2}"
    r"(人物|当前情境|已读剧情|术语与译法)\*{0,2}(?:[ \t]*[：:])?[ \t]*\r?$"
)
_HEADING_FRAGMENT = re.compile(
    r"(?m)^[ \t]*(?:#{1,6}\s|\*{0,2}[1-4][.、．][ \t*]*(?:人物|当前情境|已读剧情|术语与译法|$))"
)
_UNSAFE = re.compile(r'```|[\x00\ud800-\udfff]|(?m:^[ \t]*(?:\{|\[\s*["{\[\]]))')
_PLACEHOLDERS = {"同上", "沿用", "不变", "略", "null", "最新情境", "新增事件"}


class InvalidSummaryUpdate(ValueError):
    """A response that must not consume any source records."""


_NUMBERED = re.compile(
    r"(?<![0-9])(?:第\s*)?([0-9]{1,8})\s*"
    r"(?:([卷章集册])?\s*(?:[~〜–—-]|至|到|から)\s*(?:第\s*)?([0-9]{1,8})\s*)?([卷章集册])")
_UNITS = str.maketrans("巻冊", "卷册")


def _intervals(text):
    for start, unit, end, suffix in _NUMBERED.findall(unicodedata.normalize("NFKC", text).translate(_UNITS)):
        if not unit or unit == suffix:
            yield suffix, int(start), int(end or start)


def check_numbered_ranges(snapshot, summary: str) -> None:
    """Reject merged volume/chapter ranges that bridge an observed gap.

    Only compare explicit numbered units, never arbitrary dates or IDs.
    Validate against the frozen prefix, not the as-yet unread protected tail.
    Use endpoint arithmetic even for large numbers supplied by game text.
    """
    proposed = [(unit, lo, hi) for unit, lo, hi in _intervals(summary) if lo < hi]
    if not proposed:
        return
    known = list(_intervals(snapshot.base_summary or ""))
    for line in snapshot.prefix:
        known.extend(_intervals(line.jp or line.scene_description or ""))
    known.sort()
    for unit, lo, hi in proposed:
        # The text may use a different numbering system, or only refer to
        # a range in prose. Do not infer a missing number from silence.
        end = None
        for kind, start, stop in known:
            if kind != unit or stop < lo or start > hi:
                continue
            if end is not None and start > end + 1:
                raise InvalidSummaryUpdate("Numbered range spans a gap")
            end = max(end or 0, stop)
            if end >= hi:
                break


def sections(summary: str | None) -> dict[str, str] | None:
    """Accept only complete, ordered headings with no unassigned preamble."""
    if not summary:
        return None
    matches = list(_HEADER.finditer(summary))
    if len(matches) != 4 or summary[:matches[0].start()].strip():
        return None
    result = {}
    for i, (title, header) in enumerate(zip(_TITLES, matches)):
        if header.groups() != (str(i + 1), title):
            return None
        end = matches[i + 1].start() if i + 1 < len(matches) else len(summary)
        body = summary[header.end():end].strip()
        if not body:
            return None
        result[title] = body
    return result


def _conflicting_terms(body: str) -> bool:
    """Only compare explicit whole-line mappings. Never infer a correction."""
    seen = {}
    for line in body.splitlines():
        pair = re.split(r"→|=>", line.strip().lstrip("*•- "), maxsplit=1)
        if len(pair) == 2:
            jp, zh = (s.strip(" *。") for s in pair)
            if jp and zh and seen.setdefault(jp, zh) != zh:
                return True
    return False


def update_base(summary: str | None, target: int) -> dict[str, str] | None:
    """Consolidate oversized/legacy memories in full, never by truncating them."""
    if not summary or len(summary) > min(target, 1600):
        return None
    base = sections(summary)
    if not base or _conflicting_terms(base["术语与译法"]):
        return None
    # Old summaries sometimes promoted a prior machine transliteration to
    # a glossary rule. Ask for a fresh review instead of copying it forward.
    for name in re.findall(r"(?m)^[ \t*•-]*([ァ-ヿー・]{2,24})[ \t*]*[：:]", base["人物"]):
        if re.search(r"(?<![ァ-ヿー・])" + re.escape(name) + r"[ \t*]*(?:→|=>)", summary):
            return None
    return base


def _check_body(body: str) -> None:
    if (not isinstance(body, str) or not body.strip() or body.strip().rstrip("。") in _PLACEHOLDERS
            or _UNSAFE.search(body) or _HEADING_FRAGMENT.search(body)):
        raise InvalidSummaryUpdate("Invalid section body")


def validate_full(response: str, previous: str | None) -> None:
    """Catch incomplete default responses even if the provider reports 'stop'."""
    data = sections(response)
    if data:
        for body in data.values():
            _check_body(body)
        if _conflicting_terms(data["术语与译法"]):
            raise InvalidSummaryUpdate("Conflicting glossary")
    elif sections(previous) or response.lstrip().startswith("["):
        raise InvalidSummaryUpdate("Missing expected sections")
    else:
        # Some backends have historically returned a complete prose summary.
        # Accept prose, never a patch, a partial outline or a stray code fence.
        _check_body(response)


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise InvalidSummaryUpdate("Duplicate field")
    return obj


def _append(previous: str, addition: str) -> str:
    # Never fold numbered events together, strip negation or guess whether
    # similarly worded facts refer to the same event.
    lines = [] if previous in {"无", "无。", "暂无", "暂无。"} else previous.splitlines()
    known = {line.strip() for line in lines}
    for line in addition.splitlines():
        if line.strip() and line.strip() not in known:
            lines.append(line)
            known.add(line.strip())
    return "\n".join(lines)


def merge_update(base: dict[str, str], response: str) -> str:
    """Apply all four operations atomically, rejecting missing or ambiguous data."""
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", response, re.I | re.S)
    try:
        patch = json.loads(fence[1] if fence else response, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise InvalidSummaryUpdate("Invalid JSON") from exc
    if not isinstance(patch, dict) or set(patch) != set(_TITLES):
        raise InvalidSummaryUpdate("Incomplete or unexpected sections")

    result = []
    for i, title in enumerate(_TITLES, 1):
        op = patch[title]
        if title == "当前情境":
            body = op  # Always refresh visible evidence, uncertainty and current goals.
        elif op is None:
            body = base[title]
        elif isinstance(op, dict) and len(op) == 1 and ("补充" in op or "修订" in op):
            body = next(iter(op.values()))
        else:
            raise InvalidSummaryUpdate("Unexpected operation")
        _check_body(body)
        if isinstance(op, dict) and "补充" in op:
            body = _append(base[title], body)
        if title == "术语与译法" and _conflicting_terms(body):
            raise InvalidSummaryUpdate("Conflicting glossary additions")
        result.append(f"### {i}. {title}\n{body.strip()}")
    return "\n\n".join(result)
