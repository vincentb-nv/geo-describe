"""Turn the model's raw reply into a validated, plain-text description.

Models wrap JSON in reasoning blocks and code fences, and drift into markdown even
when told not to. This module absorbs that, so the stored text is always clean enough
to embed: one paragraph, no markup.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

MIN_DESCRIPTION_WORDS = 20
MAX_DESCRIPTION_WORDS = 300
MAX_SUMMARY_CHARS = 300

_REASONING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_LINE_MARKER = re.compile(r"^\s*(?:#+|>|[-+•]|\d+[.)])\s+")
_INLINE_MARKUP = re.compile(r"[*`|]")


class ReplyError(ValueError):
    """The model's reply could not be turned into a usable description."""


@dataclass(frozen=True)
class Description:
    """The two text fields the model contributes to the record."""

    description: str
    summary: str


def to_plain_text(text: str) -> str:
    """Strip markdown and collapse the text into a single line of prose."""
    lines = (_LINE_MARKER.sub("", line) for line in _LINK.sub(r"\1", text).splitlines())
    return " ".join(_INLINE_MARKUP.sub("", " ".join(lines)).split())


def _extract_object(raw: str) -> dict:
    """Parse the JSON object in ``raw``, ignoring reasoning blocks and surrounding text."""
    text = _REASONING.sub("", raw)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ReplyError("the reply contains no JSON object")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ReplyError(f"the reply is not valid JSON ({exc.msg})") from exc
    if not isinstance(parsed, dict):
        raise ReplyError("the reply is not a JSON object")
    return parsed


def _text_field(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ReplyError(f'"{key}" is missing or not a string')
    cleaned = to_plain_text(value)
    if not cleaned:
        raise ReplyError(f'"{key}" is empty')
    return cleaned


def parse_reply(raw: str) -> Description:
    """Validate a raw model reply into a :class:`Description`.

    Raises:
        ReplyError: If the reply is not the expected JSON, or a field is empty or
            outside its length limits.
    """
    data = _extract_object(raw)
    description = _text_field(data, "description")
    summary = _text_field(data, "summary")

    words = len(description.split())
    if not MIN_DESCRIPTION_WORDS <= words <= MAX_DESCRIPTION_WORDS:
        raise ReplyError(
            f'"description" has {words} words; it must have '
            f"{MIN_DESCRIPTION_WORDS} to {MAX_DESCRIPTION_WORDS}"
        )
    if len(summary) > MAX_SUMMARY_CHARS:
        raise ReplyError(f'"summary" is {len(summary)} characters; the limit is {MAX_SUMMARY_CHARS}')
    return Description(description=description, summary=summary)
