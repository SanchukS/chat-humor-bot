"""Offline CPU baselines for a single pseudonymized chronological chat.

detect returns candidate episodes with inclusive indices and closure times. For
replay, require available_at before the query; export reaction totals may have
arrived later and are an offline signal only. families returns lexical recurrence
hypotheses, not judgments that a reference originated inside the chat.
"""

import itertools
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta

_LAUGH = re.compile(
    r"(?<!\w)(?:[аa]?[хxh][аa](?:[хxh][аa]?)+[хахa]*|"
    r"(?:хе){2,}|(?:хи){2,}|(?:ha){2,}|(?:lol|лол|кек)+|оруу*|ржу+)(?!\w)"
    r"|[😂🤣]|\){3,}",
    re.IGNORECASE,
)
_REACTIONS = {"🤣", "😂", "😁", "😆"}
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_PSEUDONYM = re.compile(r"участник\s*№?\s*[nн]?\s*\d+", re.IGNORECASE)
_STOP = {
    "и",
    "в",
    "а",
    "о",
    "с",
    "к",
    "на",
    "у",
    "не",
    "по",
    "из",
    "за",
    "как",
    "это",
    "что",
    "я",
    "ты",
    "он",
    "мы",
    "вы",
    "они",
    "тут",
    "там",
    "мне",
    "меня",
    "его",
    "этот",
    "для",
    "уже",
    "так",
    "то",
    "ну",
    "да",
    "нет",
    "ага",
    "ахаха",
    "лол",
    "кек",
    "https",
    "http",
    "the",
    "a",
    "an",
    "is",
    "it",
    "of",
    "in",
    "to",
    "and",
    "ok",
}
_MODES = {"text", "reaction", "combined", "both"}


def _words(text):
    return {
        w
        for w in _WORD.findall(_PSEUDONYM.sub(" ", text.casefold()))
        if len(w) >= 3 and w not in _STOP
    }


def _anchor(message, mode, min_reactions, words=(), reactions=_REACTIONS):
    content = message.get("text") or ""
    text = bool(_LAUGH.search(content)) or bool(
        words and not words.isdisjoint(_words(content))
    )
    counts = message.get("reactions") or {}
    reaction = any(
        count >= min_reactions
        for symbol, count in counts.items()
        if symbol.replace("\ufe0f", "") in reactions
    )
    match = {
        "text": text,
        "reaction": reaction,
        "combined": text or reaction,
        "both": text and reaction,
    }[mode]
    if not match:
        return ""
    return "both" if text and reaction else ("text" if text else "reaction")


def learn_markers(training, *, min_support=3, min_rate=2 / 3, min_lift=1.5):
    """Find candidate words/reactions corroborated by the *other* signal in training.

    A word is corroborated by a seed reaction; a new emoji is corroborated by
    seed laughter text. The proxy uses this turn and its immediately adjacent
    turns within five minutes. Rates compare to background across all turns.
    Fit on an early split only. Exported reaction totals have unknown arrival
    times. Returned lexicons are private and may include topical false positives.
    """
    if min_support < 1 or not 0 <= min_rate <= 1 or min_lift <= 0:
        raise ValueError("invalid marker learning thresholds")
    times = [datetime.fromisoformat(m["time"]) for m in training]
    paired_signals = [
        (bool(_anchor(m, "reaction", 1)), bool(_anchor(m, "text", 1))) for m in training
    ]
    totals = [Counter(), Counter()]
    hits = [Counter(), Counter()]
    active = [0, 0]
    for i, message in enumerate(training):
        neighbors = [
            j
            for j in range(max(0, i - 1), min(len(training), i + 2))
            if abs(times[i] - times[j]) <= timedelta(minutes=5)
        ]
        words = _words(message.get("text") or "")
        symbols = {
            symbol.replace("\ufe0f", "")
            for symbol, count in (message.get("reactions") or {}).items()
            if count > 0
        }
        for channel, markers in enumerate((words, symbols)):
            totals[channel].update(markers)
            if any(paired_signals[j][channel] for j in neighbors):
                active[channel] += 1
                hits[channel].update(markers)
    selected = {}
    for channel, name in enumerate(("words", "reactions")):
        background = active[channel] / max(1, len(training))
        selected[name] = sorted(
            marker
            for marker, count in totals[channel].items()
            if count >= min_support
            and hits[channel][marker] / count >= max(min_rate, background * min_lift)
        )
    return selected


def _phrases(text):
    """Keep contiguous phrases in one message; never join tokens across turns."""
    for clause in re.split(r"[.!?,:;\n]+", _PSEUDONYM.sub(" ", text.casefold())):
        words = _WORD.findall(clause.replace("ё", "е"))
        for size in (2, 3, 4):
            for start in range(len(words) - size + 1):
                group = words[start : start + size]
                if group[0] in _STOP or group[-1] in _STOP:
                    continue
                if any(_LAUGH.fullmatch(word) for word in group):
                    continue
                if sum(len(w) >= 3 and w not in _STOP for w in set(group)) >= 2:
                    yield " ".join(group)


def detect(
    messages,
    mode="combined",
    *,
    radius=10,
    min_reactions=1,
    idle_minutes=30,
    cause_radius=2,
    markers=None,
):
    """Modes: text laughter, reaction counts, their union (combined) or intersection (both).

    Threshold applies to one reaction type on one message. Overlapping windows
    merge within a session. Signatures use text at and immediately around anchors
    to reduce matches based only on the rest of a long evidence window. Media
    types alone are never treated as proof of the same picture. Missing times
    are rejected to avoid accidentally merging unrelated days.
    """
    if mode not in _MODES:
        raise ValueError(f"unknown episode detection mode: {mode}")
    if min(radius, cause_radius) < 0 or idle_minutes <= 0 or min_reactions < 1:
        raise ValueError("invalid window or threshold")
    marker_words = frozenset((markers or {}).get("words", ()))
    marker_reactions = _REACTIONS.union((markers or {}).get("reactions", ()))
    times = [datetime.fromisoformat(m["time"]) for m in messages]
    idle = timedelta(minutes=idle_minutes)
    segments = [0]
    for i in range(1, len(times)):
        if times[i] < times[i - 1]:
            raise ValueError("messages must be ordered by time")
        if times[i] - times[i - 1] >= idle:
            segments.append(i)
    segments.append(len(messages))
    result = []
    for lo, hi in itertools.pairwise(segments):
        spans = []
        for i in range(lo, hi):
            reason = _anchor(
                messages[i], mode, min_reactions, marker_words, marker_reactions
            )
            if not reason:
                continue
            start, end = max(lo, i - radius), min(hi - 1, i + radius)
            if spans and start <= spans[-1][1]:
                spans[-1][1] = end
                spans[-1][2].append((i, reason))
            else:
                spans.append([start, end, [(i, reason)]])
        for start, end, evidence in spans:
            # A new anchor can still merge if its left radius touches this end.
            # At the tail of a session the idle timer supplies the closure event.
            last_overlap = evidence[-1][0] + 2 * radius
            available_at = (
                times[last_overlap] if last_overlap < hi else times[hi - 1] + idle
            )
            cause_indices = set()
            for i, _ in evidence:
                cause_indices.update(
                    range(max(start, i - cause_radius), min(end, i + cause_radius) + 1)
                )
            phrases = set()
            for i in cause_indices:
                phrases.update(_phrases(messages[i].get("text") or ""))
            lines = []
            for m in messages[start : end + 1]:
                value = m.get("text") or ""
                media = m.get("media")
                if media:
                    value = f"{value} [{media}]".strip()
                if value:
                    lines.append(value)
            result.append(
                {
                    "id": messages[start]["id"],
                    "start": start,
                    "end": end,
                    "start_time": messages[start]["time"],
                    "end_time": messages[end]["time"],
                    "available_at": available_at.isoformat(),
                    "text": "\n".join(lines),
                    "anchors": [i for i, _ in evidence],
                    "signals": dict(Counter(reason for _, reason in evidence)),
                    "phrases": sorted(phrases),
                }
            )
    return result


def families(episodes, min_uses=2, *, separation_minutes=30):
    """Group episodes sharing an exact normalized 2–4 word phrase.

    Each returned dict contains phrase, uses, episode_ids and available_at (closure
    of the threshold-crossing episode). Equivalent participant sets get their
    longest phrase; overlapping but distinct groups can coexist. Only uses in
    disjoint episodes separated by the required quiet interval count. Use a
    chronological prefix for online evaluation, not this retrospective grouping
    on an entire dataset. Each call accepts a single chat.
    """
    if min_uses < 2 or separation_minutes < 0:
        raise ValueError("min_uses must be at least 2 and separation nonnegative")
    gap = timedelta(minutes=separation_minutes)
    evidence = defaultdict(list)
    last_end = {}
    for ep in sorted(episodes, key=lambda e: e["start"]):
        start_time = datetime.fromisoformat(ep["start_time"])
        end_time = datetime.fromisoformat(ep["end_time"])
        for phrase in ep["phrases"]:
            previous = last_end.get(phrase)
            last_end[phrase] = ep["end"], end_time
            if previous and (
                ep["start"] <= previous[0] or start_time - previous[1] < gap
            ):
                continue
            evidence[phrase].append((ep["id"], ep.get("available_at", ep["end_time"])))
    groups = {}
    for phrase, occurrences in evidence.items():
        if len(occurrences) < min_uses:
            continue
        ids = tuple(eid for eid, _ in occurrences)
        if (
            ids in groups
            and (len(phrase.split()), len(phrase), phrase) <= groups[ids][0]
        ):
            continue
        groups[ids] = (
            (len(phrase.split()), len(phrase), phrase),
            {
                "phrase": phrase,
                "uses": len(ids),
                "episode_ids": list(ids),
                "available_at": occurrences[min_uses - 1][1],
            },
        )
    return sorted(
        (entry for _, entry in groups.values()), key=lambda e: (-e["uses"], e["phrase"])
    )


def trace_callbacks(messages, episodes, *, separation_minutes=30):
    """Scan later messages for literal callbacks, including ones without laughter.

    Earliest completed episode seeds each phrase. A returned row is a weak
    recurrence candidate, never a verified local joke. All phrases matching
    the same seed in one message produce a single row. Multiple nearby mentions
    of that seed extend the same burst and count only once.
    """
    if separation_minutes < 0:
        raise ValueError("separation must be nonnegative")
    gap = timedelta(minutes=separation_minutes)
    closed = defaultdict(list)
    for ep in episodes:
        closed[ep["end"]].append(ep)
    seeds = {}
    last_seen = {}
    available = {}
    rows = []
    for i, message in enumerate(messages):
        time = datetime.fromisoformat(message["time"])
        matched = defaultdict(list)
        if seeds:
            for phrase in set(_phrases(message.get("text") or "")):
                if phrase in seeds:
                    matched[seeds[phrase]].append(phrase)
        for seed, phrases in sorted(matched.items()):
            if time < available[seed]:
                continue
            if time - last_seen[seed] >= gap:
                longest = max(phrases, key=lambda p: (len(p.split()), len(p), p))
                rows.append(
                    {
                        "episode_id": seed,
                        "message_id": message["id"],
                        "index": i,
                        "time": message["time"],
                        "phrase": longest,
                    }
                )
            last_seen[seed] = time
        for ep in closed[i]:
            for phrase in ep["phrases"]:
                seeds.setdefault(phrase, ep["id"])
            last_seen.setdefault(ep["id"], time)
            available[ep["id"]] = datetime.fromisoformat(
                ep.get("available_at", ep["end_time"])
            )
    return rows
