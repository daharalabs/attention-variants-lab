"""Independent per-head, per-query reference for mixers that read a chosen subset of keys.

Plain Python loops over heads and queries, using none of ``build_mask`` or
``softmax_attention``. Used by the restricted-read mixer tests (Sparse Transformer, top-k):
each states which causal keys a query reads as a function written out from its definition,
and this helper does the attention over exactly those keys.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from attnlab.attention.mha import MHA

# (head, query position, scores over keys 0..query position) -> the key positions to read.
Selector = Callable[[int, int, torch.Tensor], list[int]]


def naive_selected_attention(mixer: MHA, x: torch.Tensor, select: Selector) -> torch.Tensor:
    """Full forward pass of ``mixer`` (no cache), reading only the keys ``select`` returns.

    ``select`` sees the scaled dot-product scores of every causal key (``j <= i``) so a
    content-dependent rule such as top-k can choose from them; a fixed pattern ignores them.
    A query that selects no key outputs zeros, like the mixer does.
    """
    B, T, _ = x.shape
    H, d = mixer.cfg.n_heads, mixer.cfg.head_dim
    group = H // mixer.n_kv_heads
    positions = torch.arange(T)
    q = mixer.W_q(x).view(B, T, H, d).transpose(1, 2)
    k = mixer.W_k(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2)
    v = mixer.W_v(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2)
    q, k = mixer.pos.rotate(q, positions), mixer.pos.rotate(k, positions)
    out = torch.zeros(B, H, T, d, dtype=x.dtype)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                scores = torch.stack(
                    [(q[b, h, i] * k[b, h // group, j]).sum() / d**0.5 for j in range(i + 1)]
                )
                chosen = select(h, i, scores)
                if not chosen:
                    continue
                weights = torch.softmax(scores[chosen], dim=0)
                for a, j in zip(weights, chosen, strict=True):
                    out[b, h, i] += a * v[b, h // group, j]
    return mixer.W_o(out.transpose(1, 2).reshape(B, T, -1))
