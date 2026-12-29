"""Neural Cherche evaluation module for BEIR datasets."""

from __future__ import annotations

import random


def add_duplicates(queries: list[str], scores: list[list[dict]]) -> list:
    """Add back duplicates scores to the set of candidates.

    Parameters
    ----------
    queries
        List of queries.
    scores
        Scores for distinct queries in order of first occurrence.

    """
    # The compact result list follows the first occurrence of each query.
    unique_queries = list(dict.fromkeys(queries))
    if len(scores) != len(unique_queries):
        raise ValueError(
            f"Received {len(scores)} score lists for {len(queries)} queries "
            f"({len(unique_queries)} distinct queries). Expected one list per "
            "query or one per distinct query."
        )
    query_to_result = dict(zip(unique_queries, scores))
    return [query_to_result[query] for query in queries]


def load_beir(dataset_name: str, split: str = "test") -> tuple[list, list, dict]:
    """Load BEIR dataset.

    Parameters
    ----------
    dataset_name
        Name of the beir dataset.
    split
        Split to load.

    Examples
    --------
    >>> from pylate import evaluation

    >>> documents, queries, qrels = evaluation.load_beir(
    ...     "scifact",
    ...     split="test",
    ... )

    >>> len(documents)
    5183

    >>> len(queries)
    300

    >>> len(qrels)
    300

    """
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    data_path = util.download_and_unzip(
        url=f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip",
        out_dir="./evaluation_datasets/",
    )

    documents, queries, qrels = GenericDataLoader(data_folder=data_path).load(
        split=split
    )

    documents = [
        {
            "id": document_id,
            "text": f"{document['title']} {document['text']}".strip()
            if "title" in document
            else document["text"].strip(),
        }
        for document_id, document in documents.items()
    ]

    return documents, queries, qrels


def get_beir_triples(
    documents: list,
    queries: list[str],
    qrels: dict,
) -> list:
    """Build BEIR triples.

    Parameters
    ----------
    documents
        Documents.
    queries
        Queries.
    qrels:
        Dict with relevant documents for each query.

    Examples
    --------
    >>> from pylate import evaluation

    >>> documents, queries, qrels = evaluation.load_beir(
    ...     "scifact",
    ...     split="test",
    ... )

    >>> triples = evaluation.get_beir_triples(
    ...     documents=documents,
    ...     queries=queries,
    ...     qrels=qrels
    ... )

    >>> len(triples)
    339

    """

    mapping_documents = {document["id"]: document["text"] for document in documents}

    X = []
    for query, query_documents in zip(queries, qrels.values()):
        for query_document in list(query_documents.keys()):
            # Building triples, query, positive document, random negative document
            X.append(
                (
                    query,
                    mapping_documents[query_document],
                    random.choice(seq=list(mapping_documents.values())),
                )
            )
    return X


def evaluate(
    scores: list[list[dict]],
    qrels: dict,
    queries: list[str],
    metrics: list | None = None,
) -> dict[str, float]:
    """Evaluate candidates matches.

    Parameters
    ----------
    scores
        One result list per query, or one per distinct query in order of
        first occurrence when the same query is repeated.
    qrels
        Qrels.
    queries
        index of queries of qrels.
    metrics
        Metrics to compute.

    Examples
    --------
    >>> from pylate import evaluation

    >>> scores = [
    ...     [{"id": "1", "score": 0.9}, {"id": "2", "score": 0.8}],
    ...     [{"id": "3", "score": 0.7}, {"id": "4", "score": 0.6}],
    ... ]

    >>> qrels = {
    ...     "query1": {"1": True, "2": True},
    ...     "query2": {"3": True, "4": True},
    ... }

    >>> queries = ["query1", "query2"]

    >>> results = evaluation.evaluate(
    ...     scores=scores,
    ...     qrels=qrels,
    ...     queries=queries,
    ...     metrics=["ndcg@10", "hits@1"],
    ... )

    """
    if len(queries) != len(scores):
        scores = add_duplicates(queries=queries, scores=scores)

    from ranx import Qrels, Run, evaluate

    qrels = Qrels(qrels=qrels)

    run_dict = {
        query: {
            match["id"]: match["score"]
            for rank, match in enumerate(iterable=query_matches)
        }
        for query, query_matches in zip(queries, scores)
    }

    run = Run(run=run_dict)

    if not metrics:
        metrics = ["ndcg@10"] + [f"hits@{k}" for k in [1, 2, 3, 4, 5, 10]]

    return evaluate(
        qrels=qrels,
        run=run,
        metrics=metrics,
        make_comparable=True,
    )
