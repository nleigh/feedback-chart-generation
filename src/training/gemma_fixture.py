from __future__ import annotations

from typing import Any

import torch
from torch import nn


class DummyGemmaModel(nn.Module):
    """Dummy model with all 7 Gemma projection targets for local CPU/GPU verification."""

    def __init__(self, vocab_size: int = 1000, hidden_dim: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.up_proj = nn.Linear(hidden_dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor | None]:
        x = self.embedding(input_ids)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn = torch.matmul(q, k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
        context = torch.matmul(torch.softmax(attn, dim=-1), v)
        attn_out = self.o_proj(context)

        mlp_gate = nn.functional.silu(self.gate_proj(attn_out))
        mlp_up = self.up_proj(attn_out)
        mlp_out = self.down_proj(mlp_gate * mlp_up)

        logits = self.lm_head(attn_out + mlp_out)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

        return {"logits": logits, "loss": loss}
