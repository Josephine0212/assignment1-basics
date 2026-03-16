from __future__ import annotations

import math
import torch
from torch import Tensor

from .nn import linear, softmax


def rotate_half(x: Tensor) -> Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]

    out = torch.empty_like(x)
    out[..., ::2] = -x_odd
    out[..., 1::2] = x_even
    return out


def rope(in_query_or_key: Tensor, theta: float, token_positions: Tensor) -> Tensor:
    d_k = in_query_or_key.shape[-1]
    assert d_k % 2 == 0

    device = in_query_or_key.device
    dtype = in_query_or_key.dtype

    half_dim = d_k // 2
    idx = torch.arange(half_dim, device=device, dtype=dtype)
    inv_freq = 1.0 / (theta ** (2 * idx / d_k))

    pos = token_positions.to(dtype)
    angles = pos[..., None] * inv_freq

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    cos_full = torch.empty(*cos.shape[:-1], d_k, device=device, dtype=dtype)
    sin_full = torch.empty(*sin.shape[:-1], d_k, device=device, dtype=dtype)

    cos_full[..., ::2] = cos
    cos_full[..., 1::2] = cos
    sin_full[..., ::2] = sin
    sin_full[..., 1::2] = sin

    return in_query_or_key * cos_full + rotate_half(in_query_or_key) * sin_full


def scaled_dot_product_attention(Q: Tensor, K: Tensor, V: Tensor, mask: Tensor | None = None) -> Tensor:
    d_k = Q.shape[-1]
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    probs = softmax(scores, dim=-1)
    return torch.matmul(probs, V)


def causal_mask(seq_len: int, device) -> Tensor:
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def multihead_self_attention(
    in_features: Tensor,
    q_proj_weight: Tensor,
    k_proj_weight: Tensor,
    v_proj_weight: Tensor,
    o_proj_weight: Tensor,
    num_heads: int,
    use_rope: bool = False,
    theta: float | None = None,
    token_positions: Tensor | None = None,
) -> Tensor:
    batch_size, seq_len, d_model = in_features.shape
    head_dim = d_model // num_heads

    Q = linear(in_features, q_proj_weight)
    K = linear(in_features, k_proj_weight)
    V = linear(in_features, v_proj_weight)

    Q = Q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    K = K.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
    V = V.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

    if use_rope:
        assert theta is not None
        assert token_positions is not None
        if token_positions.dim() == 1:
            token_positions = token_positions.unsqueeze(0)

        Q = rope(Q, theta=theta, token_positions=token_positions[:, None, :])
        K = rope(K, theta=theta, token_positions=token_positions[:, None, :])

    mask = causal_mask(seq_len, in_features.device).unsqueeze(0).unsqueeze(0)
    attn_out = scaled_dot_product_attention(Q, K, V, mask=mask)

    attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
    return linear(attn_out, o_proj_weight)