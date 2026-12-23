from __future__ import annotations

import random

import pytest
import torch

from pylate.scores import XTRKDScores, XTRScores


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16]
)
@pytest.mark.parametrize("chunk", [None, 1, 2])
@pytest.mark.parametrize("k", [2, 8, 256])
def test_topk_exhausted_with_padding(dtype, chunk, k):
    # One valid token, three pad tokens and a completely masked document.
    q = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=dtype, requires_grad=True)
    d = torch.tensor(
        [[[[0.5, 0.0], [0.9, 0.0]], [[2.0, 0.0], [3.0, 0.0]]]],
        dtype=dtype,
        requires_grad=True,
    )
    mask = torch.tensor([[[True, False], [False, False]]])
    result = XTRScores(k=k, document_chunk_size=chunk)(q, d, documents_mask=mask)
    torch.testing.assert_close(result, torch.tensor([[0.5, 0.0]], dtype=torch.float32))
    result.sum().backward()
    assert q.grad.isfinite().all() and d.grad.isfinite().all()
    assert (d.grad[~mask] == 0).all()
    kd = XTRKDScores(k=k, document_chunk_size=chunk)(q, d, documents_mask=mask)
    torch.testing.assert_close(kd, result)


def test_default_topk_small_unmasked_pool():
    q = torch.tensor([[[1.0, 0.0]]])
    d = torch.tensor([[[[0.5, 0.0], [0.0, 0.0]], [[0.2, 0.0], [0.0, 0.0]]]])
    result = XTRScores()(q, d)
    torch.testing.assert_close(result, torch.tensor([[0.5, 0.2]]))


def test_reference_seeded_small_pool():
    rng = random.Random(20261223)
    generator = torch.Generator().manual_seed(20261223)
    for _ in range(96):
        n_queries, n_docs, ql, dl, h = (
            rng.randint(1, 4),
            rng.randint(1, 3),
            rng.randint(1, 4),
            rng.randint(1, 6),
            rng.randint(1, 6),
        )
        q = (
            torch.rand((n_queries, ql, h), generator=generator, dtype=torch.float64)
            + 0.01
        )
        d = (
            torch.rand(
                (n_queries, n_docs, dl, h), generator=generator, dtype=torch.float64
            )
            + 0.01
        )
        qmask = torch.rand((n_queries, ql), generator=generator) > 0.25
        dmask = torch.rand((n_queries, n_docs, dl), generator=generator) > 0.5
        k = rng.choice([1, 3, 256, n_queries * n_docs * dl])
        expected = torch.zeros((n_queries, n_queries * n_docs), dtype=torch.float32)
        for qi in range(n_queries):
            contributions = [[] for _ in range(n_queries * n_docs)]
            for qt in range(ql):
                if not qmask[qi, qt]:
                    continue
                scores = []
                for di, doc in enumerate(d.reshape(-1, dl, h)):
                    for dt, token in enumerate(doc):
                        if dmask.reshape(-1, dl)[di, dt]:
                            scores.append((float(q[qi, qt].dot(token)), di))
                by_doc = {}
                for score, di in sorted(scores, reverse=True)[:k]:
                    by_doc[di] = max(by_doc.get(di, 0), score)
                for di, score in by_doc.items():
                    contributions[di].append(score)
            for di, scores in enumerate(contributions):
                if scores:
                    expected[qi, di] = sum(scores) / len(scores)
        for chunk in (None, 1, 3):
            out = XTRScores(k=k, document_chunk_size=chunk)(
                q, d, queries_mask=qmask, documents_mask=dmask
            )
            torch.testing.assert_close(out, expected)
            kd = XTRKDScores(k=k, document_chunk_size=chunk)(
                q, d, queries_mask=qmask, documents_mask=dmask
            )
            assert kd.shape == (n_queries, n_docs)
            torch.testing.assert_close(
                kd,
                torch.stack(
                    [
                        expected[qi, qi * n_docs : (qi + 1) * n_docs]
                        for qi in range(n_queries)
                    ]
                ),
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("k", [1, 256])
def test_all_documents_masked(dtype, k):
    q = torch.ones((2, 3, 3), dtype=dtype, requires_grad=True)
    d = torch.ones((2, 1, 1, 3), dtype=dtype, requires_grad=True)
    mask = torch.zeros((2, 1, 1), dtype=torch.bool)
    out = XTRScores(k=k, document_chunk_size=1)(q, d, documents_mask=mask)
    torch.testing.assert_close(out, torch.zeros((2, 2)))
    out.sum().backward()
    torch.testing.assert_close(q.grad, torch.zeros_like(q))
    torch.testing.assert_close(d.grad, torch.zeros_like(d))


def test_zero_k_remains_zero():
    q = torch.ones((1, 1, 2))
    d = torch.ones((1, 1, 1, 2))
    torch.testing.assert_close(XTRScores(k=0)(q, d), torch.zeros((1, 1)))


@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("k", [1, 4])
def test_existing_signed_score_semantics_unchanged(with_mask, k):
    generator = torch.Generator().manual_seed(53)
    for _ in range(8):
        q = torch.randn((2, 3, 4), generator=generator, dtype=torch.float64)
        d = torch.randn((2, 2, 3, 4), generator=generator, dtype=torch.float64)
        mask = (
            torch.tensor(
                [
                    [[True, True, False], [True, False, True]],
                    [[True, True, True], [True, True, False]],
                ]
            )
            if with_mask
            else None
        )
        # Existing semantics: select highest k global scores, zero the other slots,
        # then normalize by the number of positive per-document maxima. Here there
        # are always at least k real tokens, so no padding sentinel is selected.
        raw = torch.einsum("qth,dmsh->qtdms", q, d).reshape(2, 3, 12)
        if mask is not None:
            raw = raw.masked_fill(~mask.reshape(1, 1, 12), torch.finfo(raw.dtype).min)
        idx = raw.topk(k, dim=-1, sorted=False).indices
        selected = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, idx, True)
        maxima = (raw * selected).reshape(2, 3, 4, 3).amax(-1)
        expected = (maxima.sum(1) / maxima.gt(0).float().sum(1).clamp(min=1e-3)).float()
        actual = XTRScores(k=k)(q, d, documents_mask=mask)
        torch.testing.assert_close(actual, expected)
