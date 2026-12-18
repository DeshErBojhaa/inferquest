import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

def attention(q: Tensor, k: Tensor, v: Tensor, causal: bool = False) -> Tensor:
    """q, k, v: (batch, heads, seq, head_dim) float32 tensors.
    Return attention output, same shape. No torch.nn.functional.scaled_dot_product_attention,
    no einops attention helpers — build it from matmul + softmax."""
    S, L = q.size(-2), k.size(-2)
    wei: Tensor = (q @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
    if causal:
        tril = torch.tril(torch.ones((S, L), device=q.device))
        wei = torch.masked_fill(wei, tril == 0, float("-inf"))
    wei = F.softmax(wei, dim=-1)
    out = wei @ v
    return out
