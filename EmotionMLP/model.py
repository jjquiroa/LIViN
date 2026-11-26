"""MLP architectures A (baseline), B (two branches), and C (B + FiLM)."""
from __future__ import annotations

import torch
from torch import nn


class DenseBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.activation(self.norm(self.linear(x))))


class IntentMLP(nn.Module):
    """65-label classifier. Inputs are passed as separate, named tensors.

    Shapes:
      current_embedding: [batch, 768]
      history_embedding: [batch, 768]
      domain_scores:     [batch, 4] in DOMAIN_COLUMNS order
      history_present:   [batch] or [batch, 1], values 0/1
      output:             [batch, 65] logits (no sigmoid)
    """

    def __init__(
        self,
        architecture: str = "B",
        num_labels: int = 65,
        embedding_dim: int = 768,
        domain_dim: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        architecture = architecture.upper()
        if architecture not in {"A", "B", "C"}:
            raise ValueError(f"architecture must be A, B, or C; got {architecture!r}")
        self.architecture = architecture
        self.num_labels = num_labels
        self.embedding_dim = embedding_dim
        self.domain_dim = domain_dim
        self.dropout_rate = dropout

        if architecture == "A":
            self.network = nn.Sequential(
                DenseBlock(embedding_dim * 2 + domain_dim + 1, 1024, dropout),
                DenseBlock(1024, 512, dropout),
                DenseBlock(512, 256, dropout),
                nn.Linear(256, num_labels),
            )
        else:
            self.current_branch = DenseBlock(embedding_dim, 512, dropout)
            self.history_branch = DenseBlock(embedding_dim, 512, dropout)
            self.fusion_1 = DenseBlock(512 * 2 + domain_dim + 1, 512, dropout)
            if architecture == "C":
                self.film = nn.Sequential(
                    nn.Linear(domain_dim, 64),
                    nn.GELU(),
                    nn.Linear(64, 1024),  # 512 gamma + 512 beta
                )
                # Start FiLM as an exact identity transform: gamma=0, beta=0.
                nn.init.zeros_(self.film[-1].weight)
                nn.init.zeros_(self.film[-1].bias)
            else:
                self.film = None
            self.fusion_2 = DenseBlock(512, 256, dropout)
            self.output = nn.Linear(256, num_labels)

    def forward(
        self,
        current_embedding: torch.Tensor,
        history_embedding: torch.Tensor,
        domain_scores: torch.Tensor,
        history_present: torch.Tensor,
    ) -> torch.Tensor:
        if history_present.ndim == 1:
            history_present = history_present.unsqueeze(1)
        history_present = history_present.to(dtype=current_embedding.dtype)

        if self.architecture == "A":
            combined = torch.cat(
                [current_embedding, history_embedding, domain_scores, history_present], dim=1
            )
            return self.network(combined)

        current_features = self.current_branch(current_embedding)
        history_features = self.history_branch(history_embedding)
        fused_input = torch.cat(
            [current_features, history_features, domain_scores, history_present], dim=1
        )
        hidden = self.fusion_1(fused_input)

        if self.architecture == "C":
            film_values = self.film(domain_scores)
            gamma, beta = film_values.chunk(2, dim=1)
            hidden = (1.0 + gamma) * hidden + beta

        hidden = self.fusion_2(hidden)
        return self.output(hidden)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
