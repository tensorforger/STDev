"""Small class-conditional flow transformer shared by every frozen VAE."""

import math

import torch
from torch import nn
from torch.nn import functional

WIDTH = 384
HEADS = 6
DEPTH = 8
FREQUENCIES = 128
CLASSES = 10


def positional_embedding(side: int = 8) -> torch.Tensor:
    """Fixed sinusoidal spatial code [1,side²,384] in [-1,1]."""
    coordinate = torch.arange(side, dtype=torch.float32)
    y, x = torch.meshgrid(coordinate, coordinate, indexing="ij")
    rates = torch.exp(-math.log(10000) * torch.arange(WIDTH // 4) / (WIDTH // 4))
    angles = torch.stack([y, x], dim=-1).reshape(1, side * side, 2, 1) * rates
    return torch.cat([angles.cos(), angles.sin()], dim=-1).flatten(2)


class Block(nn.Module):
    """DiT block with adaLN-Zero, QK RMS normalization and dense spatial attention."""

    def __init__(self) -> None:
        super().__init__()
        self.modulation = nn.Linear(WIDTH, 6 * WIDTH)
        self.norm_attention = nn.LayerNorm(WIDTH, elementwise_affine=False, eps=1e-6)
        self.norm_mlp = nn.LayerNorm(WIDTH, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(
            nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(approximate="tanh"), nn.Linear(4 * WIDTH, WIDTH)
        )

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Hidden tokens [B,L,384] and time plus class [B,384] to updated [B,L,384]."""
        batch, length, width = tokens.shape
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = (
            self.modulation(condition).unsqueeze(1).chunk(6, dim=-1)
        )
        features = self.norm_attention(tokens).to(tokens.dtype) * (1 + scale) + shift
        query, key, value = (
            self.qkv(features)
            .reshape(batch, length, 3, HEADS, width // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attended = functional.scaled_dot_product_attention(
            functional.rms_norm(query, (64,)), functional.rms_norm(key, (64,)), value
        )
        tokens = tokens + gate * self.project(
            attended.transpose(1, 2).reshape(batch, length, width)
        )
        features = self.norm_mlp(tokens).to(tokens.dtype) * (1 + mlp_scale) + mlp_shift
        return tokens + mlp_gate * self.mlp(features)


class DiT(nn.Module):
    """Predict the rectified-flow velocity from 2×2 patches, sigma and one class ID."""

    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Linear(128, WIDTH)
        self.register_buffer("position", positional_embedding())
        frequencies = torch.exp(-math.log(10000) * torch.arange(FREQUENCIES) / FREQUENCIES)
        self.register_buffer("frequencies", 1000 * frequencies)
        self.time = nn.Sequential(
            nn.Linear(2 * FREQUENCIES, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH)
        )
        self.classes = nn.Embedding(CLASSES + 1, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.modulation = nn.Linear(WIDTH, 2 * WIDTH)
        self.norm = nn.LayerNorm(WIDTH, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(WIDTH, 128)
        self.initialize()

    def initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for block in self.blocks:
            nn.init.zeros_(block.modulation.weight)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.modulation.weight)
        nn.init.normal_(self.classes.weight, std=0.02)
        for layer in (self.time[0], self.time[2]):
            nn.init.normal_(layer.weight, std=0.02)

    def forward(
        self, state: torch.Tensor, sigma: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Noisy [B,L,C], noise fraction [B] in [0,1], and class [B] in 0..10 to velocity [B,L,C]."""
        angles = sigma[:, None].float() * self.frequencies
        time = self.time(torch.cat([angles.cos(), angles.sin()], dim=1))
        embedded = time + self.classes(labels).to(time.dtype)
        condition = functional.silu(functional.rms_norm(embedded, (WIDTH,)).to(time.dtype))
        tokens = self.patch(state)
        tokens = tokens + self.position.to(tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens, condition)
        shift, scale = self.modulation(condition).unsqueeze(1).chunk(2, dim=-1)
        normalized = self.norm(tokens).to(tokens.dtype)
        return self.output(normalized * (1 + scale) + shift).float()
