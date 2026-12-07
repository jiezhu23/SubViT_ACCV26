import math

import torch
from torch import nn


class DepthwiseResidualBlock(nn.Module):
    """3x3 depthwise conv + 1x1 pointwise conv (BatchNorm, GELU) with a residual connection."""

    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.block(x))


class AttentionPredictor(nn.Module):
    """
    Lightweight attention network R (the single-map router of Stage 2).

    It predicts one importance score per base patch directly from the base patch embeddings z (B, N, D):
    LayerNorm -> Linear (D -> hidden_dim) -> reshape to the sqrt(N) x sqrt(N) grid -> `depth` depthwise
    residual blocks, rescaled by a global channel gate (MLP + sigmoid on the mean-pooled tokens)
    -> 1x1 conv producing the score map. No attention map or extra backbone pass is needed at inference.
    """

    def __init__(self, input_dim=768, hidden_dim=96, depth=2, output_heads=1):
        super().__init__()
        self.output_heads = output_heads
        self.input_norm = nn.LayerNorm(input_dim)
        self.token_projection = nn.Linear(input_dim, hidden_dim)
        self.local_blocks = nn.Sequential(
            *[DepthwiseResidualBlock(hidden_dim) for _ in range(depth)]
        )
        self.global_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.score_head = nn.Conv2d(hidden_dim, output_heads, kernel_size=1)

    def forward(self, tokens):
        """
        Args:
            tokens (torch.Tensor): base patch embeddings of shape (B, N, D), N must be a square number.

        Returns:
            torch.Tensor: scores of shape (B, N) if output_heads == 1, else (B, output_heads, N).
        """
        if tokens.ndim != 3:
            raise ValueError(f"Expected [B, N, D] tokens, got shape {tuple(tokens.shape)}")

        batch_size, num_tokens, _ = tokens.shape
        grid_size = math.isqrt(num_tokens)
        if grid_size * grid_size != num_tokens:
            raise ValueError(f"AttentionPredictor requires a square token grid, got N={num_tokens}")

        features = self.token_projection(self.input_norm(tokens))
        global_gate = self.global_gate(features.mean(dim=1)).unsqueeze(-1).unsqueeze(-1)
        features = features.transpose(1, 2).reshape(batch_size, -1, grid_size, grid_size)
        features = self.local_blocks(features) * global_gate
        scores = self.score_head(features).flatten(2)
        return scores[:, 0] if self.output_heads == 1 else scores
