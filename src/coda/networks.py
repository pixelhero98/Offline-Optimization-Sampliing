"""Scalar utility surrogate and deterministic 64-bin policy, adapted from GenODE."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DENSITY_BINS = 64
DENSITY_MIXTURE = 1e-8


def guarded_mass(mass: Tensor) -> Tensor:
    if (
        mass.shape[-1] != DENSITY_BINS
        or not bool(torch.isfinite(mass).all())
        or bool((mass < 0).any())
    ):
        raise ValueError("Density must contain 64 finite nonnegative masses.")
    if not bool(torch.allclose(mass.sum(-1), torch.ones_like(mass.sum(-1)), atol=1e-6, rtol=1e-6)):
        raise ValueError("Density masses must sum to one.")
    return (1 - DENSITY_MIXTURE) * mass.double() + DENSITY_MIXTURE / DENSITY_BINS


@dataclass(frozen=True)
class ModelConfig:
    condition_dim: int
    width: int = 128
    layers: int = 2
    heads: int = 4
    feedforward: int = 256
    dropout: float = 0.01

    def __post_init__(self) -> None:
        if self.width != 128 or (self.layers, self.heads, self.feedforward) != (2, 4, 256):
            raise ValueError(
                "Expected a two-layer, four-head Transformer of width 128 with feedforward width 256."
            )
        if type(self.condition_dim) is not int or self.condition_dim < 1:
            raise ValueError("Condition width must be a positive integer.")
        if not 0 <= self.dropout <= 0.1:
            raise ValueError("Dropout must be between zero and 0.1.")


def density_rope(x: Tensor) -> Tensor:
    """Rotate queries and keys at the density bin centers."""
    centers = (torch.arange(x.shape[-2], device=x.device, dtype=x.dtype) + 0.5) / x.shape[-2]
    frequencies = torch.arange(1, x.shape[-1] // 2 + 1, device=x.device, dtype=x.dtype)
    angles = centers[:, None] * frequencies[None] * math.pi
    cosine, sine = angles.cos().repeat_interleave(2, -1), angles.sin().repeat_interleave(2, -1)
    rotated = torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2)
    return x * cosine + rotated * sine


class _TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.norm1 = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.attention_output = nn.Linear(config.width, config.width)
        self.norm2 = nn.LayerNorm(config.width)
        self.ff = nn.Sequential(
            nn.Linear(config.width, config.feedforward),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward, config.width),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, length, width = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).reshape(
            batch, length, 3, self.heads, width // self.heads
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            density_rope(q), density_rope(k), v, dropout_p=self.dropout.p if self.training else 0.0
        )
        tokens = tokens + self.dropout(
            self.attention_output(attended.transpose(1, 2).reshape(batch, length, width))
        )
        return tokens + self.dropout(self.ff(self.norm2(tokens)))


def _projection(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width))


class _Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.condition = _projection(config.condition_dim, config.width)
        self.blocks = nn.ModuleList([_TransformerBlock(config) for _ in range(config.layers)])
        self.norm = nn.LayerNorm(config.width)

    def encode(self, condition: Tensor, tokens: Tensor, repeats: int = 1) -> Tensor:
        if condition.ndim != 2 or condition.shape[-1] != self.config.condition_dim:
            raise ValueError("Condition tensor has the wrong width.")
        if condition.shape[0] * repeats != tokens.shape[0] or not bool(
            torch.isfinite(condition).all()
        ):
            raise ValueError("Conditions must be finite and match the density batch.")
        # Encode a group's native latent once, then share its projection across references.
        projected = self.condition(condition)
        if repeats > 1:
            projected = projected.repeat_interleave(repeats, 0)
        tokens = tokens + projected[:, None]
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


def _geometry() -> Tensor:
    return torch.stack(
        (
            (torch.arange(DENSITY_BINS) + 0.5) / DENSITY_BINS,
            torch.full((DENSITY_BINS,), 1 / DENSITY_BINS),
        ),
        dim=-1,
    )


class UtilitySurrogate(_Transformer):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.register_buffer("geometry", _geometry(), persistent=False)
        self.input = _projection(3, config.width)
        self.output = nn.Linear(config.width, 1)

    def forward(self, condition: Tensor, mass: Tensor) -> Tensor:
        # Policies need the utility surrogate's density gradient during refinement.
        repeats = mass.size(1) if mass.ndim == 3 else 1
        if mass.ndim == 3:
            mass = mass.flatten(0, 1)
        log_mass = guarded_mass(mass).log().to(condition.dtype)
        features = torch.cat(
            (log_mass[..., None], self.geometry[None].expand(len(mass), -1, -1)), dim=-1
        )
        tokens = self.encode(condition, self.input(features), repeats)
        return self.output(tokens.mean(dim=1)).reshape(len(condition), repeats)


class DeterministicPolicy(_Transformer):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.register_buffer("geometry", _geometry(), persistent=False)
        self.input = _projection(2, config.width)
        self.output = nn.Linear(config.width, 1)

    def forward(self, condition: Tensor) -> Tensor:
        queries = self.input(self.geometry)[None].expand(len(condition), -1, -1)
        return self.output(self.encode(condition, queries)).squeeze(-1).double().softmax(-1)


def density_kl(target: Tensor, prediction: Tensor) -> Tensor:
    return F.kl_div(guarded_mass(prediction).log(), guarded_mass(target), reduction="none").sum(-1)
