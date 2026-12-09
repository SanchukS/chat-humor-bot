"""Local retrieval of a past episode, with optional abstention.

rank(query, episodes, method) takes a string and a list of {id, text, ...}.
Positive-score hits only; ties preserve input order. For repeated queries on the
same memory snapshot, construct EpisodeIndex once. For live use, select only
finished episodes from the current chat (end < window start) before indexing.
Run `uv run python retrieval.py` for the deterministic, synthetic pilot.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from statistics import mean

from facets import FacetIndex

METHODS = ("overlap", "bm25", "char", "hybrid", "facets")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_ANONYMOUS = re.compile(r"\bучастник\s*№?\s*[nн]?\s*\d+\b", re.IGNORECASE)
_STOP = frozenset(
    [
        "и",
        "в",
        "во",
        "на",
        "у",
        "а",
        "о",
        "от",
        "со",
        "с",
        "это",
        "тут",
        "еще",
        "я",
        "мы",
        "вы",
        "вот",
        "по",
        "он",
        "она",
        "они",
        "его",
        "ее",
        "да",
        "нет",
        "но",
        "или",
        "из",
        "к",
        "как",
        "что",
        "кто",
        "чем",
        "для",
        "про",
        "за",
        "же",
        "уже",
        "бы",
        "там",
        "так",
        "то",
        "участник",
        "участники",
    ]
)


def _words(text):
    normalized = _ANONYMOUS.sub(" ", text.casefold().replace("ё", "е"))
    return [w for w in _WORD.findall(normalized) if len(w) > 1 and w not in _STOP]


def _trigrams(words):
    counts = Counter()
    for word in words:
        padded = " " + word + " "
        counts.update(padded[i : i + 3] for i in range(len(padded) - 2))
    return counts


class EpisodeIndex:
    """In-memory word/character postings. Build on a single past-only snapshot."""

    def __init__(self, episodes):
        self.ids = [e["id"] for e in episodes]
        self._episodes = episodes
        self._facets = None
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("duplicate episode ids in memory snapshot")
        self.lengths = []
        self.words = defaultdict(list)
        self.chars = defaultdict(list)
        for i, episode in enumerate(episodes):
            words = _words(episode["text"])
            self.lengths.append(len(words))
            for token, count in Counter(words).items():
                self.words[token].append((i, count))
            for gram, count in _trigrams(words).items():
                self.chars[gram].append((i, count))
        self.avg_length = (mean(self.lengths) if self.lengths else 0) or 1
        self.char_norm = [0.0] * len(self.ids)
        for postings in self.chars.values():
            idf = self._idf(len(postings))
            for i, count in postings:
                self.char_norm[i] += ((1 + math.log(count)) * idf) ** 2
        self.char_norm = [math.sqrt(x) for x in self.char_norm]

    def _idf(self, frequency):
        return math.log1p((len(self.ids) - frequency + 0.5) / (frequency + 0.5))

    def _word_scores(self, tokens, method):
        scores = Counter()
        query_mass = 0.0
        for word in sorted(set(tokens)):
            postings = self.words.get(word, ())
            weight = self._idf(len(postings)) if method == "bm25" else 1.0
            query_mass += weight
            for i, count in postings:
                if method == "bm25":
                    norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg_length)
                    scores[i] += weight * count / (count + norm)
                else:
                    scores[i] += 1
        return {i: score / query_mass for i, score in scores.items()}

    def _char_scores(self, tokens):
        dots = Counter()
        norm = 0.0
        for gram, count in _trigrams(tokens).items():
            postings = self.chars.get(gram, ())
            idf = self._idf(len(postings))
            query_value = (1 + math.log(count)) * idf
            norm += query_value**2
            for i, doc_count in postings:
                dots[i] += query_value * (1 + math.log(doc_count)) * idf
        return {
            i: min(1.0, dot / (math.sqrt(norm) * self.char_norm[i]))
            for i, dot in dots.items()
        }

    def rank(self, query, method="bm25"):
        if method not in METHODS:
            raise ValueError(f"unknown retrieval method: {method}")
        tokens = _words(query)
        if method == "facets":
            if self._facets is None:
                self._facets = FacetIndex(self._episodes)
            scores = self._facets.scores(query)
        elif method == "hybrid":
            exact = self._word_scores(tokens, "bm25")
            partial = self._char_scores(tokens)
            scores = {
                i: (exact.get(i, 0) + partial.get(i, 0)) / 2
                for i in exact.keys() | partial.keys()
            }
        elif method == "char":
            scores = self._char_scores(tokens)
        else:
            scores = self._word_scores(tokens, method)
        order = sorted(scores, key=lambda i: (-scores[i], i))
        return [(self.ids[i], scores[i]) for i in order]


def rank(query: str, episodes: list[dict], method: str = "bm25") -> list[tuple]:
    """Rank one caller-filtered memory snapshot. Scores lie in [0, 1]."""
    return EpisodeIndex(episodes).rank(query, method)


def select(ranking, threshold: float):
    """Select top id at or above threshold. Empty ranking always abstains."""
    return ranking[0][0] if ranking and ranking[0][1] >= threshold else None


def metrics(rows, threshold):
    """rows is [(ranking, gold_ids, category)]; an empty gold set means abstain."""
    counts = Counter(
        dict.fromkeys(
            (
                "queries",
                "positives",
                "negatives",
                "hard_negatives",
                "top1_hit",
                "top3_hit",
                "emitted",
                "correct_emits",
                "false_on_negative",
                "false_on_hard_negative",
                "missed_or_wrong_positive",
            ),
            0,
        )
    )
    for ranking, gold, category in rows:
        counts["queries"] += 1
        answer = select(ranking, threshold)
        counts["emitted"] += answer is not None
        if gold:
            counts["positives"] += 1
            counts["top1_hit"] += bool(ranking and ranking[0][0] in gold)
            counts["top3_hit"] += any(key in gold for key, _ in ranking[:3])
            counts["correct_emits"] += answer in gold
            counts["missed_or_wrong_positive"] += answer not in gold
        else:
            counts["negatives"] += 1
            counts["false_on_negative"] += answer is not None
            if category == "hard":
                counts["hard_negatives"] += 1
                counts["false_on_hard_negative"] += answer is not None
    counts = dict(counts)
    denominator = counts["positives"] + counts["emitted"]
    counts["selective_f1"] = (
        2 * counts["correct_emits"] / denominator if denominator else 0.0
    )
    return counts


def evaluate(episodes, cases):
    """Tune on earlier validation cases; report once on later test cases.

    Every episode has comparable numeric end and every query has at, query, gold
    (iterable of ids), split (validation/test), and optional category ('hard'
    for near-miss negatives). All records must come from the same chat.
    """
    val = [c for c in cases if c["split"] == "validation"]
    test = [c for c in cases if c["split"] == "test"]
    if not val or not test or max(c["at"] for c in val) >= min(c["at"] for c in test):
        raise ValueError("expected nonempty validation strictly before test")
    rows = {m: {"validation": [], "test": []} for m in METHODS}
    memory = sorted(episodes, key=lambda e: e["end"])
    snapshot_size, index = -1, None
    for case in sorted(val + test, key=lambda c: c["at"]):
        size = sum(e["end"] < case["at"] for e in memory)
        if size != snapshot_size:
            index = EpisodeIndex(memory[:size])
            snapshot_size = size
        gold = set(case["gold"])
        if not gold.issubset(index.ids):
            raise ValueError("expected gold ids to be in the earlier memory")
        for method in METHODS:
            rows[method][case["split"]].append(
                (
                    index.rank(case["query"], method),
                    gold,
                    case.get("category", ""),
                )
            )
    report = {}
    for method, splits in rows.items():
        validation = splits["validation"]
        thresholds = [i / 100 for i in range(101)]
        options = [(metrics(validation, t), t) for t in thresholds]
        # Maximize validation F1; break ties by fewer interruptions, then
        # lower threshold within an identical validation decision plateau.
        score, threshold = max(
            options,
            key=lambda p: (
                p[0]["selective_f1"],
                -p[0]["false_on_negative"],
                -p[1],
            ),
        )
        report[method] = {
            "threshold": threshold,
            "validation": score,
            "test": metrics(splits["test"], threshold),
        }
    return report


def recurrence_probe(
    messages,
    episodes,
    groups,
    history_fraction=0.6,
    window=10,
    min_prior=1,
    max_queries=300,
):
    """Rank past episodes at later **weakly detected** recurrences.

    Freeze memory at the chronological cut. Full-stream family assignments
    supply weak gold ids only. Exclude overlapping memory from the query window.
    Compare recognition (the later detected episode itself) and opportunity
    (messages strictly before it). Neither recognition nor preceding context
    establishes that a human would welcome a bot interruption. Family labels
    based on repeated strings favor lexical methods, particularly recognition.
    Returns only aggregate numbers; no texts or participant identifiers.
    """
    if not 0 < history_fraction < 1 or min(window, min_prior, max_queries) < 1:
        raise ValueError("invalid probe configuration")
    cutoff = int(len(messages) * history_fraction)
    memory = [e for e in episodes if e["end"] < cutoff]
    known_ids = {e["id"] for e in memory}
    gold_by_id = defaultdict(set)
    for group in groups:
        earlier = known_ids.intersection(group["episode_ids"])
        if len(earlier) >= min_prior:
            for key in group["episode_ids"]:
                if key not in known_ids:
                    gold_by_id[key].update(earlier)
    targets = sorted(
        (
            e
            for e in episodes
            if e["start"] >= cutoff + window and e["id"] in gold_by_id
        ),
        key=lambda e: e["start"],
    )
    index = EpisodeIndex(memory)
    stride = max(1, math.ceil(len(targets) / max_queries))
    selected = targets[::stride]
    result = {
        "cutoff_index": cutoff,
        "memory_episodes": len(memory),
        "eligible_recurrences": len(targets),
        "evaluated": len(selected),
        "min_prior": min_prior,
        "window": window,
        "stride": stride,
        "methods": {},
    }
    for method in METHODS:
        scores = {}
        for task in ("recognition", "opportunity"):
            first = three = 0
            for episode in selected:
                pos = episode["start"]
                query = (
                    episode["text"]
                    if task == "recognition"
                    else " ".join(m["text"] for m in messages[pos - window : pos])
                )
                gold = gold_by_id[episode["id"]]
                ranked = index.rank(query, method)
                first += bool(ranked and ranked[0][0] in gold)
                three += any(key in gold for key, _ in ranked[:3])
            scores[task] = {"top1": first, "top3": three}
        result["methods"][method] = scores
    return result


def synthetic_fixture():
    """Authored toy situations, no chat-derived text or reported human judgements."""
    # Each tuple contains past evidence, a later appropriate callback context,
    # and a context with misleading lexical overlap. The desired behavior in
    # these examples is stipulated by the author, not inferred from reactions.
    motifs = [
        (
            "Будильник прозвенел внутри холодильника. Ночью туда положили телефон.",
            "Опять телефон ночует в холодильнике до будильника.",
            "В холодильнике хранится лекарство, проверьте температуру.",
        ),
        (
            "Заказали такси для торта, а торт остался дома.",
            "Машина приехала за тортом. Коробку точно взяли?",
            "Заказали такси в больницу, водитель уже ждёт.",
        ),
        (
            "Выдали кактусу пропуск в офис, потому что он на всех совещаниях.",
            "У нас новый кактус. Кто оформляет пропуск в офис?",
            "Нужен пропуск в офис для инженера по пожарной безопасности.",
        ),
        (
            "На презентации вместо графика показали рецепт блинов.",
            "Перед презентацией проверьте, остались ли блины в слайдах.",
            "Рецепт блинов нужен для школьного сборника.",
        ),
        (
            "Ключи от дачи провели отпуск в кармане зимнего пальто.",
            "Перед поездкой на дачу проверим все зимние пальто.",
            "Нужны ключи от дачи для аварийной службы.",
        ),
        (
            "Назвали принтер бароном, потому что ему скармливали только плотную бумагу.",
            "Барон снова отказывается брать обычную бумагу из лотка.",
            "Плотную бумагу заказали для печати удостоверений.",
        ),
        (
            "В походе забыли палатку, зато взяли кофемолку.",
            "Опять в рюкзаке кофемолка, а где спать?",
            "Кофемолку оставьте дома, у меня аллергия на кофе.",
        ),
        (
            "Забронировали переговорку на четверг прошлого года.",
            "Бронь на четверг есть, на этот раз какой год?",
            "Переговорку забронировали для собеседования в четверг.",
        ),
    ]
    episodes = [
        {"id": i + 1, "start": i * 10, "end": i * 10 + 3, "text": m[0]}
        for i, m in enumerate(motifs)
    ]
    cases = []
    for i, (_, positive, hard) in enumerate(motifs):
        split = "validation" if i < 4 else "test"
        # All memory was observed by the first query. Held-out topics never
        # serve as labelled threshold-tuning examples.
        for query, gold, category in (
            (positive, [i + 1], "positive"),
            (hard, [], "hard"),
        ):
            cases.append(
                {
                    "at": 100 + len(cases),
                    "split": split,
                    "query": query,
                    "gold": gold,
                    "category": category,
                }
            )
    for at, split, query in (
        (107.5, "validation", "Когда начинается регистрация участников?"),
        (107.6, "validation", "Завтра ожидается тихая облачная погода."),
        (120, "test", "Оставьте показания электросчётчика."),
        (121, "test", "Какие страницы входят в домашнее задание?"),
    ):
        cases.append(
            {
                "at": at,
                "split": split,
                "query": query,
                "gold": [],
                "category": "unrelated",
            }
        )
    return episodes, cases


if __name__ == "__main__":
    print(json.dumps(evaluate(*synthetic_fixture()), indent=2, ensure_ascii=False))
