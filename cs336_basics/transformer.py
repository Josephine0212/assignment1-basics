from __future__ import annotations

import torch
from torch import Tensor

from .nn import embedding, linear, rmsnorm, swiglu
from .attention import multihead_self_attention


def transformer_block(
    in_features: Tensor,
    weights: dict[str, Tensor],
    num_heads: int,
    d_ff: int,
    theta: float,
) -> Tensor:
    x = in_features

    x_norm = rmsnorm(x, weights["ln1.weight"], eps=1e-5)
    attn_out = multihead_self_attention(
        in_features=x_norm,
        q_proj_weight=weights["attn.q_proj.weight"],
        k_proj_weight=weights["attn.k_proj.weight"],
        v_proj_weight=weights["attn.v_proj.weight"],
        o_proj_weight=weights["attn.output_proj.weight"],
        num_heads=num_heads,
        use_rope=True,
        theta=theta,
        token_positions=torch.arange(x.shape[1], device=x.device).unsqueeze(0),
    )
    x = x + attn_out

    x_norm = rmsnorm(x, weights["ln2.weight"], eps=1e-5)
    ffn_out = swiglu(
        in_features=x_norm,
        w1_weight=weights["ffn.w1.weight"],
        w2_weight=weights["ffn.w2.weight"],
        w3_weight=weights["ffn.w3.weight"],
    )
    x = x + ffn_out

    return x


def transformer_lm(
    in_indices: Tensor,
    weights: dict[str, Tensor],
    vocab_size: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
) -> Tensor:
    x = embedding(in_indices, weights["token_embeddings.weight"])

    for layer_idx in range(num_layers):
        block_weights = {
            k.replace(f"layers.{layer_idx}.", ""): v
            for k, v in weights.items()
            if k.startswith(f"layers.{layer_idx}.")
        }
        x = transformer_block(
            in_features=x,
            weights=block_weights,
            num_heads=num_heads,
            d_ff=d_ff,
            theta=rope_theta,
        )

    x = rmsnorm(x, weights["ln_final.weight"], eps=1e-5)
    logits = linear(x, weights["lm_head.weight"])
    return logits