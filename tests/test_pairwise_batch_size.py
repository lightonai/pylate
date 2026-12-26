"""Pairwise scores cannot silently ignore unmatched query or document rows."""

import pytest
import torch

from pylate.scores import colbert_scores_pairwise


@pytest.mark.parametrize("backend", ["auto", "torch"])
@pytest.mark.parametrize(
    "n_query,n_document", [(1, 2), (2, 1), (3, 5), (5, 3), (0, 2), (2, 0)]
)
@pytest.mark.parametrize("kind", ["tensor", "list", "numpy"])
def test_pairwise_requires_matching_batches(backend, n_query, n_document, kind):
    queries = torch.ones(n_query, 2, 3)
    documents = torch.ones(n_document, 4, 3)
    if kind == "list":
        queries, documents = list(queries), list(documents)
    elif kind == "numpy":
        queries, documents = queries.numpy(), documents.numpy()
    with pytest.raises(
        ValueError, match="same number of query and document embeddings"
    ):
        colbert_scores_pairwise(queries, documents, backend=backend)


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_pairwise_equal_ragged_batches(backend):
    g = torch.Generator().manual_seed(42)
    for _ in range(30):
        queries = [torch.randn(i % 3 + 1, 4, generator=g) for i in range(5)]
        documents = [torch.randn(i % 5 + 1, 4, generator=g) for i in range(5)]
        expected = torch.tensor(
            [
                sum(max(float((x * y).sum()) for y in document) for x in query)
                for query, document in zip(queries, documents)
            ]
        )
        actual = colbert_scores_pairwise(queries, documents, backend=backend)
        torch.testing.assert_close(actual, expected)


def test_pairwise_matching_tensors_gradients():
    q = torch.randn(4, 3, 6, requires_grad=True)
    d = torch.randn(4, 2, 6, requires_grad=True)
    expected = (q @ d.transpose(-2, -1)).max(dim=-1).values.sum(dim=-1)
    actual = colbert_scores_pairwise(q, d, backend="torch")
    torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(expected.sum(), (q, d), retain_graph=True)
    actual_grads = torch.autograd.grad(actual.sum(), (q, d))
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b)
