from __future__ import annotations

import numpy as np
import pytest
import torch

from pylate import retrieve


class TokenIndex:
    """Two single-token documents with orthogonal embeddings."""

    is_end_to_end_index = False
    documents = {"a": torch.tensor([[1.0, 0.0]]), "b": torch.tensor([[0.0, 1.0]])}

    def __call__(self, queries_embeddings, k):
        return {
            "documents_ids": [
                [["a", "b"] for _ in query] for query in queries_embeddings
            ],
            "distances": [query.tolist() for query in queries_embeddings],
        }

    def get_documents_embeddings(self, documents_ids):
        return [[self.documents[doc] for doc in row] for row in documents_ids]


@pytest.mark.parametrize("retriever", [retrieve.ColBERT, retrieve.XTR])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_batched_queries_infer_device(retriever, as_tensor):
    queries = np.array(
        [[[1, 0], [2, 0]], [[0, 4], [0, 2]], [[3, 0], [1, 0]]], dtype=np.float32
    )
    if as_tensor:
        queries = torch.from_numpy(queries)

    search = retriever(index=TokenIndex())
    expected = [
        [{"id": "a", "score": 3.0}],
        [{"id": "b", "score": 6.0}],
        [{"id": "a", "score": 4.0}],
    ]
    assert search.retrieve(queries, k=1, batch_size=2) == expected
    assert search.retrieve(queries[0], k=1) == expected[:1]
    assert search.retrieve(list(queries), k=1) == expected
    assert search.retrieve(queries[:0], k=1) == []
