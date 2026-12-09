"""Run a reproducible, text-only offline rehearsal on a fictional single chat.

uv run python demo.py --min-uses 2
uv run python demo.py --min-uses 3 --window 1 --step 1

The same suggest() entry point backs POST /suggest (see service.py). Only the
synthetic rows defined below are used by the CLI. No messages are transmitted.
The recurrence test here requires distinct, laughing episodes. A recurring
stock phrase can pass it; a paraphrase or a quiet recurrence might not.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timedelta

from episodes import detect, families
from service import suggest


def fictional_chat():
    turns = [
        (0, "Вёсла остались дома. Наш девиз — «запасная ложка»!", "source"),
        (1, "Ахаха", "laughter"),
        (50, "Проверили вёсла?", "only_one"),
        (1440, "На причале тот же девиз: «запасная ложка»!", "source"),
        (1441, "Ахаха", "laughter"),
        (1444, "Сегодня вёсла точно взяли?", "not_closed"),
        (1490, "Проверили вёсла перед сплавом?", "after_two"),
        (1491, "А вёсла в машине?", "overlap"),
        (1540, "Кто полил кактус?", "unrelated"),
        (2880, "Ну всё, наш девиз помним: «запасная ложка»!", "source"),
        (2881, "Ахаха", "laughter"),
        (2930, "Проверили вёсла перед стартом?", "after_three"),
        (2990, "Вёсла потеряли. Можно без шуток?", "tone"),
    ]
    epoch = datetime(2026, 1, 1, 12)
    return [
        {
            "id": i + 1,
            "time": (epoch + timedelta(minutes=offset)).isoformat(),
            "author": f"участник N{1 + i % 4}",
            "text": text,
            "reactions": {},
            "media": "",
            "case": case,
        }
        for i, (offset, text, case) in enumerate(turns)
    ]


def _eligible(episodes, win_start, query_time, min_uses):
    # The complete transcript is used only to locate text episodes. detect()
    # records the last possible merge time, and every family is rebuilt on just
    # the closed historical prefix. Future increases in use_count cannot leak.
    past = [
        ep
        for ep in episodes
        if ep["end"] < win_start
        and datetime.fromisoformat(ep["available_at"]) < query_time
    ]
    by_id = {ep["id"]: ep for ep in past}
    cards = {}
    groups = {}
    for family in families(past, min_uses):
        first_id = family["episode_ids"][0]
        if first_id in cards:
            continue
        episode = by_id[first_id]
        cue = re.search(re.escape(family["phrase"]), episode["text"], re.IGNORECASE)
        cards[first_id] = {**episode, "cue": cue.group() if cue else None}
        groups[first_id] = family
    return list(cards.values()), groups


def replay(
    messages, *, min_uses=2, window=2, step=1, threshold=0.0, variant="situation"
):
    """Suggest after every step in one chronological chat, with an in-memory cooldown."""
    if min_uses < 2 or window < 1 or step < 1:
        raise ValueError("min_uses >= 2, window >= 1 and step >= 1 required")
    unique = {}
    for msg in messages:
        if msg["id"] in unique and unique[msg["id"]] != msg:
            raise ValueError("conflicting payload for repeated message id")
        unique[msg["id"]] = msg
    messages = list(unique.values())
    episodes = detect(messages, mode="text")
    times = [datetime.fromisoformat(msg["time"]) for msg in messages]
    rows = []
    last_sent = {}
    for end in range(step - 1, len(messages), step):
        start = max(0, end + 1 - window)
        # Exclude old conversations from a new window following a long pause.
        start = next(
            (
                i
                for i in range(end, start, -1)
                if times[i] - times[i - 1] >= timedelta(minutes=30)
            ),
            start,
        )
        query = "\n".join(m["text"] for m in messages[start : end + 1] if m.get("text"))
        if not query.strip():
            result = {"action": "skip", "reason": "empty_context"}
            groups = {}
        else:
            cards, groups = _eligible(episodes, start, times[start], min_uses)
            result = suggest(
                {
                    "query": query,
                    "episodes": cards,
                    "method": "bm25",
                    "threshold": threshold,
                    "variant": variant,
                }
            )
            if result["action"] == "reply":
                eid = result["episode_id"]
                if start <= last_sent.get(eid, -1):
                    result = {
                        **result,
                        "action": "skip",
                        "reason": "overlap_cooldown",
                        "text": None,
                    }
                else:
                    last_sent[eid] = end
        selected = groups.get(result.get("episode_id"), {})
        rows.append(
            {
                "message_id": messages[end]["id"],
                "case": messages[end].get("case"),
                "eligible_sources": len(groups),
                "uses": selected.get("uses"),
                **result,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-uses", type=int, choices=(2, 3), default=2)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    rows = replay(
        fictional_chat(), min_uses=args.min_uses, window=args.window, step=args.step
    )
    print(
        json.dumps(
            {
                "fictional": True,
                "min_uses": args.min_uses,
                "actions": dict(Counter(r["action"] for r in rows)),
                "events": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
