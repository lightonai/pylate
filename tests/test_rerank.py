from __future__ import annotations

import pytest
import torch

from pylate.rank import rerank


@pytest.mark.parametrize("groups", [[[], ["d"]], [["d"], []], [[], []]])
def test_rerank_preserves_empty_candidate_groups(groups):
    query = torch.tensor([[1.0, 0.0]])
    ranked = rerank(
        documents_ids=groups,
        queries_embeddings=[query, query],
        documents_embeddings=[[query for _ in ids] for ids in groups],
        device="cpu",
    )

    assert ranked == [
        [{"id": doc_id, "score": 1.0} for doc_id in ids] for ids in groups
    ]
