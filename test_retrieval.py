import pytest

from retrieval import (
    METHODS,
    EpisodeIndex,
    evaluate,
    metrics,
    rank,
    recurrence_probe,
    select,
    synthetic_fixture,
)


@pytest.mark.parametrize("method", METHODS)
def test_empty_and_anonymous_marker(method):
    episodes = [{"id": 0, "text": "участник N1"}, {"id": 1, "text": ""}]
    assert rank("участник N1", episodes, method) == []
    assert rank("кофемолка", [], method) == []
    assert rank("", episodes, method) == []


@pytest.mark.parametrize("method", METHODS)
def test_match_and_stable_tie(method):
    episodes = [{"id": key, "text": "кофемолка в походе"} for key in ["b", "a"]]
    hits = rank("кофемолка в походе", episodes, method)
    assert [key for key, _ in hits] == ["b", "a"]
    assert all(0 < score <= 1 for _, score in hits)
    assert select(hits, hits[0][1]) == "b"
    assert select([], 0) is None


def test_character_method_handles_inflection():
    episodes = [{"id": 1, "text": "кофемолка"}]
    assert not rank("кофемолкой", episodes, "overlap")
    assert rank("кофемолкой", episodes, "char")[0][0] == 1


def test_future_memory_and_overlap_never_allowed():
    episodes, cases = synthetic_fixture()
    episodes[0]["end"] = cases[0]["at"]
    with pytest.raises(ValueError, match="earlier memory"):
        evaluate(episodes, cases)
    with pytest.raises(ValueError, match="strictly before"):
        evaluate(
            [],
            [
                {"split": "test", "at": 1},
                {"split": "validation", "at": 1},
            ],
        )


def test_threshold_does_not_depend_on_test_targets():
    episodes, cases = synthetic_fixture()
    before = evaluate(episodes, cases)
    after = evaluate(
        episodes, [{**c, "gold": []} if c["split"] == "test" else c for c in cases]
    )
    for method in METHODS:
        assert before[method]["threshold"] == after[method]["threshold"]
        assert before[method]["test"]["queries"] == 10
        assert before[method]["test"]["positives"] == 4
        assert before[method]["test"]["hard_negatives"] == 4


def test_wrong_positive_retrieval_is_error_and_not_correct_emit():
    rows = [([(5, 0.9)], {2}, ""), ([(2, 0.9)], set(), "hard")]
    counts = metrics(rows, 0.2)
    assert counts["emitted"] == 2
    assert counts["correct_emits"] == 0
    assert counts["false_on_hard_negative"] == 1
    assert counts["missed_or_wrong_positive"] == 1


def test_index_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate"):
        EpisodeIndex([{"id": 1, "text": ""}] * 2)


def test_recurrence_probe_separates_seen_anchor_from_opportunity():
    messages = [{"text": ""} for _ in range(25)]
    episodes = [
        {"id": 1, "start": 2, "end": 2, "text": "йогуртовый барон"},
        {"id": 2, "start": 3, "end": 3, "text": "концерт"},
        {"id": 3, "start": 22, "end": 22, "text": "йогуртовый барон"},
    ]
    report = recurrence_probe(messages, episodes, [{"episode_ids": [1, 3]}], window=2)
    assert report["evaluated"] == 1
    assert report["methods"]["bm25"]["recognition"]["top1"] == 1
    assert report["methods"]["bm25"]["opportunity"]["top1"] == 0
    assert not recurrence_probe(
        messages, episodes, [{"episode_ids": [1, 3]}], window=2, min_prior=2
    )["evaluated"]
