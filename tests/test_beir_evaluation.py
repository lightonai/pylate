from __future__ import annotations

import pytest

from pylate.evaluation.beir import add_duplicates, evaluate


def test_interleaved_duplicate_queries():
    first = [{"id": "a", "score": 1.0}]
    second = [{"id": "b", "score": 1.0}]
    third = [{"id": "c", "score": 1.0}]
    queries = ["q1", "q1", "q2", "q1", "q3", "q2"]
    scores = [first, second, third]

    assert add_duplicates(queries, scores) == [
        first,
        first,
        second,
        first,
        third,
        second,
    ]


@pytest.mark.parametrize("count", [1, 4])
def test_ambiguous_query_score_counts(count):
    with pytest.raises(ValueError, match="distinct queries"):
        evaluate(
            queries=["q1", "q1", "q2"],
            scores=[[{"id": "a", "score": 1.0}]] * count,
            qrels={"q1": {"a": 1}, "q2": {"b": 1}},
        )
