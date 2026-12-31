import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """MLP that maps a frozen Qwen3-8B embedding to the shared CLM space.

    Reference layer ordering (default dimensions):
        Linear(4096 -> 1536) -> GELU
        -> Linear(1536 -> 1536) -> LayerNorm -> GELU
        -> Linear(1536 -> 512) -> L2 normalize
    """

    def __init__(
        self,
        input_dim: int = 4096,
        hidden_dim: int = 1536,
        output_dim: int = 512,
        num_hidden_layers: int = 1,
    ):
        super().__init__()
        # First projection from the encoder dimension to the hidden width.
        self.inp = nn.Linear(input_dim, hidden_dim)
        # Hidden-to-hidden layers, each followed by LayerNorm then GELU.
        self.hidden = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden_layers)
        )
        self.norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(num_hidden_layers)
        )
        # Final projection to the shared embedding dimension.
        self.out = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.GELU()

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Project embeddings of shape [..., input_dim] to [..., output_dim].

        Works for both [B, 4096] and [B, K, 4096] inputs, because every
        layer acts on the last dimension only.
        """
        hidden_states = self.activation(self.inp(embeddings))  # [..., hidden_dim]
        for linear_layer, layer_norm in zip(self.hidden, self.norms):
            hidden_states = self.activation(layer_norm(linear_layer(hidden_states)))
        projected = self.out(hidden_states)  # [..., output_dim]
        # L2-normalize so that dot products equal cosine similarities.
        return F.normalize(projected, dim=-1)


class CLM(nn.Module):
    """Contrastive model with separate state and action projection heads.

    Similarity = exp(logit_scale).clamp(max=100) * (state · action),
    where state and action are unit-length projections.
    """

    def __init__(
        self,
        input_dim: int = 4096,
        hidden_dim: int = 1536,
        output_dim: int = 512,
        num_hidden_layers: int = 1,
        initial_temperature: float = 0.07,
        max_similarity_scale: float = 100.0,
    ):
        super().__init__()
        # Model configuration, saved with checkpoints (specs/02-model.md).
        self.config = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
            "num_hidden_layers": num_hidden_layers,
            "initial_temperature": initial_temperature,
            "max_similarity_scale": max_similarity_scale,
        }
        self.max_similarity_scale = max_similarity_scale

        # Two independent heads: no parameters are shared.
        # Weights use PyTorch default initialization; the caller seeds
        # torch before constructing the model for reproducibility.
        self.state_head = ProjectionHead(input_dim, hidden_dim, output_dim, num_hidden_layers)
        self.action_head = ProjectionHead(input_dim, hidden_dim, output_dim, num_hidden_layers)

        # Learnable log of the similarity scale (inverse temperature).
        # Initial value log(1 / 0.07) ≈ 2.659, i.e. scale ≈ 14.29.
        # exp() keeps the scale positive.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / initial_temperature)))

    def similarity_scale(self) -> torch.Tensor:
        """Return the positive similarity scale, capped at max_similarity_scale."""
        # Clamp in log space before exp() so exp() never sees a large input.
        # Equivalent to exp(logit_scale).clamp(max=max_similarity_scale).
        max_logit_scale = math.log(self.max_similarity_scale)
        return self.logit_scale.clamp(max=max_logit_scale).exp()

    def encode_states(self, state_embeddings: torch.Tensor) -> torch.Tensor:
        """Project state (question) embeddings: [B, 4096] -> [B, 512]."""
        return self.state_head(state_embeddings)

    def encode_actions(self, action_embeddings: torch.Tensor) -> torch.Tensor:
        """Project action (answer) embeddings: [B, 4096] -> [B, 512].

        Also accepts hard negatives: [B, K, 4096] -> [B, K, 512].
        """
        return self.action_head(action_embeddings)

    def forward(
        self, state_embeddings: torch.Tensor, action_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Compute the scaled pairwise similarity matrix.

        Args:
            state_embeddings: [B, 4096] precomputed question embeddings.
            action_embeddings: [B, 4096] precomputed answer embeddings.

        Returns:
            [B, B] matrix where entry (i, j) scores state i against action j.
            Diagonal entries are the positive pairs.
        """
        projected_states = self.encode_states(state_embeddings)  # [B, 512]
        projected_actions = self.encode_actions(action_embeddings)  # [B, 512]
        # Cosine similarities of unit vectors, scaled by the learned scale.
        return self.similarity_scale() * (projected_states @ projected_actions.t())  # [B, B]
