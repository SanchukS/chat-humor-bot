"""Offline callbacks on an already retrieved, past episode of a single chat.

generate() accepts a textual query and a card with id,text. Optional cue is a
short, pre-extracted quote which must occur in the episode. Explainability is
limited to the chosen source quote. Templates do not establish humor quality.
Run the labeled synthetic diagnostic with: uv run python generation.py
"""

from __future__ import annotations

import json
import re
from collections import Counter

VARIANTS = ("quote", "callback", "situation")
_DIRECTIVE = re.compile(
    r"\b(?:без шуток|не до шуток|не шути(?:те)?|без приколов)\b", re.IGNORECASE
)
_SENSITIVE = re.compile(
    r"\b(?:похорон\w*|соболезну\w*|умер(?:ла|ли)?|реанимаци\w*|скорую)\b", re.IGNORECASE
)
_WORD = re.compile(r"[\w-]+", re.UNICODE)
_LAUGH = re.compile(r"(?:[хаеыah]+|лол|кек|lol|lmao|ахах\w*)", re.IGNORECASE)
_BOILERPLATE = {"ага", "да", "нет", "угу", "ладно", "спасибо", "понятно", "ок", "окей"}
_PLAN = re.compile(r"\b(?:план\w*|собира\w*|провер\w*|бер[её]м|взять)\b", re.IGNORECASE)
_REPRISE = re.compile(r"\b(?:снова|опять|ещ[её] раз|повтор\w*)\b", re.IGNORECASE)


def _usable(phrase: str) -> bool:
    words = _WORD.findall(phrase.casefold())
    return (
        3 <= len(phrase) <= 100
        and 1 <= len(words) <= 14
        and any(
            any(letter.isalpha() for letter in w)
            and w not in _BOILERPLATE
            and not _LAUGH.fullmatch(w)
            for w in words
        )
        and not re.search(r"https?://|@[\w_]+|участник\s*N?\d+", phrase, re.IGNORECASE)
    )


def _cue(card: dict) -> str | None:
    text = card.get("text", "")
    preferred = card.get("cue")
    if isinstance(preferred, str) and preferred in text and _usable(preferred):
        return preferred
    # Prefer authored quotations. For raw memory use a bounded source span.
    quoted = re.findall(r'«([^«»\n]+)»|"([^"\n]+)"', text)
    options = [a or b for a, b in quoted]
    for part in reversed(re.split(r"[\n]+|(?<=[.!?])\s+", text)):
        part = re.sub(r"^\s*участник\s*N?\d+\s*:\s*", "", part, flags=re.IGNORECASE)
        # detect() appends bracketed media types. These are metadata, not utterances.
        part = re.sub(r"\s*\[[^\[\]\n]+\]\s*$", "", part)
        options.append(part.strip())
    return next((p for p in options if _usable(p)), None)


def generate(query: str, card: dict | None, variant: str = "situation") -> dict:
    """Return {action,reason,text,episode_id,cue}; only send for action=reply."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    result = {
        "action": "skip",
        "reason": "no_memory",
        "text": None,
        "episode_id": None,
        "cue": None,
    }
    if not card or not query.strip():
        return result
    # The current/last utterance is the best available turn-level tone signal.
    latest = next((s for s in reversed(query.splitlines()) if s.strip()), "")
    if _DIRECTIVE.search(latest) or _SENSITIVE.search(latest):
        return {**result, "reason": "tone_guard"}
    cue = _cue(card)
    if not cue:
        return {**result, "reason": "no_short_source_phrase"}
    if cue.casefold().strip(".!? ") in query.casefold():
        return {**result, "reason": "already_in_context"}
    quoted = f"«{cue.rstrip('.!? ')}»"
    if variant == "quote":
        reply = cue
    elif variant == "situation" and _PLAN.search(latest):
        reply = f"Добавим в план пункт {quoted}?"
    elif variant == "situation" and _REPRISE.search(latest):
        reply = f"Второй сезон {quoted}?"
    else:
        reply = f"Кажется, снова {quoted}."
    return {
        "action": "reply",
        "reason": variant,
        "text": reply,
        "episode_id": card["id"],
        "cue": cue,
    }


def diagnostic() -> dict:
    """Authored oracle-memory cases, including known ambiguity and failure cases."""
    card = {"id": 1, "text": "Всё проверили?\nУ нас всегда есть «запасная ложка»."}
    cases = [
        ("plan", "Что берём в поход?", card, True),
        ("reprise", "Опять забыли вёсла?", card, True),
        ("plain", "Чем грести будем?", card, True),
        ("no_memory", "Пойдём обедать?", None, False),
        ("stop", "Можно без шуток?", card, False),
        ("emergency", "Позовите скорую", card, False),
        ("repeat", "Ну что, запасная ложка?", card, False),
        ("empty_evidence", "Что берём?", {"id": 2, "text": "ахах\n😂"}, False),
        ("ambiguous_tone", "Мы умерли от смеха, что ещё вспомните?", card, True),
        ("missed_tone", "Мне сейчас очень тяжело, можно поговорить?", card, False),
    ]
    report = {}
    for variant in VARIANTS:
        tally = Counter()
        errors = []
        replies = set()
        for case, query, episode, expected in cases:
            result = generate(query, episode, variant)
            replied = result["action"] == "reply"
            tally["total"] += 1
            tally["correct_action"] += int(replied == expected)
            tally["replies"] += int(replied)
            if replied:
                replies.add(result["text"])
                tally["traceable_cues"] += int(result["cue"] in episode["text"])
            if replied != expected:
                errors.append(case)
        report[variant] = {**tally, "distinct_replies": len(replies), "errors": errors}
    return report


if __name__ == "__main__":
    print(json.dumps(diagnostic(), ensure_ascii=False, indent=2))
