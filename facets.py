"""Exploratory interpretable linguistic cues for Russian pairs. CPU only."""

import itertools
import math
import re
from collections import Counter, defaultdict

WEIGHTS = {
    "person": 0.05,
    "place_hint": 0.12,
    "specific_word": 0.18,
    "action_frame": 0.30,
    "expression": 0.35,
}
FRAMES = {
    "forget": r"забы[лтв]\w*|забыть|забыва\w*",
    "lose": r"потер\w*|теря\w*|пропал\w*",
    "late": r"опозд\w*|опазд\w*|задерж\w*",
    "fail": r"слом\w*|лома\w*|отказал\w*|накрыл\w*",
    "search": r"ища\w*|ищ[уе]\w*|искать|наш[её]л\w*|найти",
    "repeat": r"опять|снова|повтор\w*",
    "check": r"провери\w*|проверя\w*|свери\w*",
    "mix_up": r"перепут\w*|спутал\w*|попутал\w*",
}
_EVENT = {k: re.compile(r"\b(?:" + v + r")\b") for k, v in FRAMES.items()}
_PERSON = re.compile(r"\bучастник\s*n\d+\b", re.IGNORECASE)
_STOP = {
    "так",
    "что",
    "как",
    "это",
    "тут",
    "или",
    "уже",
    "ещё",
    "еще",
    "даже",
    "только",
    "тоже",
    "если",
    "там",
    "вот",
    "есть",
    "тебя",
    "меня",
    "вообще",
    "участник",
    "контакт",
}


def _features(text):
    s = text.lower().replace("ё", "е")
    people = set(_PERSON.findall(s))
    s = _PERSON.sub(" ", s)
    tokens = re.findall(r"[^\W\d_]+", s)
    words = {w for w in tokens if len(w) >= 4 and w not in _STOP}
    pairs = {
        f"{a} {b}" for a, b in itertools.pairwise(tokens) if a in words and b in words
    }
    places = {
        b[:6]
        for a, b in itertools.pairwise(tokens)
        if a in {"в", "на", "из", "около"} and b in words
    }
    return {
        "person": people,
        "place_hint": places,
        "specific_word": words,
        "action_frame": {k for k, p in _EVENT.items() if p.search(s)},
        "expression": pairs,
    }


class FacetIndex:
    def __init__(self, episodes):
        self.postings = defaultdict(list)
        self.n = len(episodes)
        for i, e in enumerate(episodes):
            for facet, values in _features(e["text"]).items():
                for value in values:
                    self.postings[facet, value].append(i)

    def scores(self, query):
        scores = Counter()
        for facet, values in _features(query).items():
            matches = set()
            for v in values:
                docs = self.postings.get((facet, v), ())
                if facet == "specific_word" and len(docs) > max(
                    1, math.ceil(0.1 * self.n)
                ):
                    continue
                matches.update(docs)
            for i in matches:
                scores[i] += WEIGHTS[facet]
        # A participant alone is a poor trigger in a four-person group.
        return {i: score for i, score in scores.items() if score > WEIGHTS["person"]}
