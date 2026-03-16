from __future__ import annotations

import torch
from torch import Tensor


def linear(in_features: Tensor, weight: Tensor) -> Tensor:
    # weight: (d_out, d_in)
    # in_features: (..., d_in)
    return in_features @ weight.transpose(-1, -2)


def embedding(token_ids: Tensor, weight: Tensor) -> Tensor:
    # weight: (vocab_size, d_model)
    # token_ids: (...)
    return weight[token_ids]


def sigmoid(x: Tensor) -> Tensor:
    return 1.0 / (1.0 + torch.exp(-x))


def silu(x: Tensor) -> Tensor:
    return x * sigmoid(x)


def softmax(x: Tensor, dim: int) -> Tensor:
    x_max = torch.max(x, dim=dim, keepdim=True).values
    x_shifted = x - x_max
    exp_x = torch.exp(x_shifted)
    return exp_x / torch.sum(exp_x, dim=dim, keepdim=True)


def cross_entropy(inputs: Tensor, targets: Tensor) -> Tensor:
    # inputs: (batch_size, vocab_size)
    # targets: (batch_size,)
    x_max = torch.max(inputs, dim=-1, keepdim=True).values
    x_shifted = inputs - x_max
    exp_x = torch.exp(x_shifted)
    logsumexp = torch.log(torch.sum(exp_x, dim=-1)) + x_max.squeeze(-1)

    batch_indices = torch.arange(inputs.shape[0], device=inputs.device)
    target_logits = inputs[batch_indices, targets]
    return torch.mean(logsumexp - target_logits)


class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


def rmsnorm(in_features: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    rms = torch.sqrt(torch.mean(in_features * in_features, dim=-1, keepdim=True) + eps)
    return (in_features / rms) * weight


class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.empty(d_ff, d_model))
        self.w2 = torch.nn.Parameter(torch.empty(d_model, d_ff))
        self.w3 = torch.nn.Parameter(torch.empty(d_ff, d_model))

    def forward(self, x: Tensor) -> Tensor:
        x1 = linear(x, self.w1)
        x3 = linear(x, self.w3)
        hidden = silu(x1) * x3
        return linear(hidden, self.w2)


def swiglu(in_features: Tensor, w1_weight: Tensor, w2_weight: Tensor, w3_weight: Tensor) -> Tensor:
    x1 = linear(in_features, w1_weight)
    x3 = linear(in_features, w3_weight)
    hidden = silu(x1) * x3
    return linear(hidden, w2_weight)