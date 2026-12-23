"""CachedContrastive under a caller-managed autocast context."""

from __future__ import annotations

import torch
from torch import nn

from pylate.losses import CachedContrastive


class _TinyColBERT(nn.Module):
    """Minimal stand-in for a ColBERT model: embedding followed by a linear layer."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(32, 16)
        self.projection = nn.Linear(16, 16)
        self.skiplist: list[int] = []
        self.do_query_expansion = False

    def forward(self, sentence_feature):
        embeddings = self.projection(self.embedding(sentence_feature["input_ids"]))
        return {"token_embeddings": embeddings}


def _sentence_features():
    return [
        {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
        }
        for _ in range(3)
    ]


def test_cached_contrastive_backward_replays_forward_autocast() -> None:
    """Backward recomputes embeddings in the forward pass's autocast precision."""
    torch.manual_seed(0)
    model = _TinyColBERT()
    loss_fn = CachedContrastive(model=model, mini_batch_size=1)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = loss_fn(sentence_features=_sentence_features())
    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
