"""Shared kernels for fixed-size-state attention: gated linear and delta-rule, two ways each.

Problem answered. Softmax attention keeps every past key and value, so its cache grows with
the sequence. Linear attention folds the past into one matrix state ``S`` of shape
``[d_k, d_v]`` and reads it with the query, ``o_t = S_t^T q_t``, so decode memory is constant.
Two refinements make that state useful: a *decay* (forget old content, per head or per key
channel; GLA) and the *delta rule* (before writing ``v_t`` under key ``k_t``, subtract what
the state already predicts for ``k_t``, so a repeated key overwrites instead of piling up;
DeltaNet, Gated DeltaNet, Kimi Delta Attention).

Cost introduced. A recurrence is exact but sequential: one tiny matrix update per token,
which uses tensor cores badly. The chunked forms below split the sequence into blocks of
``chunk_size`` tokens, handle everything inside a block with dense matrix products, and carry
only the ``[d_k, d_v]`` state from block to block. They compute exactly the same numbers as
the recurrences (up to float rounding); the price is code that is harder to read, a
``[C, C, d_k]`` intermediate when the decay is per key channel, and (delta rule only) a small
triangular solve per block. The recurrent forms are the readable specification and what
decode uses; the chunked forms are what training uses.

Conventions (all tensors ``[B, H, T, d]``):

- ``q, k``: ``[B, H, T, d_k]``; ``v``: ``[B, H, T, d_v]``; ``beta`` (delta rule write
  strength): ``[B, H, T]``.
- ``log_decay`` is ``None`` (no decay), ``[B, H, T]`` (one scalar per head and step) or
  ``[B, H, T, d_k]`` (one per key channel). It holds ``log alpha_t <= 0``; the state is
  multiplied by ``exp(log_decay_t)`` before token ``t`` is written.
- State ``S`` is ``[B, H, d_k, d_v]``; ``initial_state=None`` means zeros. The output at step
  ``t`` reads the state *after* writing token ``t``.
- The kernels do not scale ``q``; a mixer passes ``q * d_k ** -0.5`` where the reference
  implementation does.
- Everything is computed in ``torch.promote_types(q.dtype, torch.float32)`` (float32 for
  bf16, fp16 and fp32 inputs; float64 stays float64). The output is cast back to ``q.dtype``;
  the returned state stays in the compute dtype so a cache never accumulates rounding.

Chunked intra-block terms are built in log space: the weight between positions ``i >= j`` is
``exp(G_i - G_j)`` with ``G`` the cumulative log-decay, whose exponent is never positive.
Dividing by the cumulative product instead would overflow for strong decay (GLA note).

Notes: ``knowledge_base/notes/linear-attention.md``, ``gla.md``, ``delta-rule-fwp.md``,
``deltanet.md``, ``gated-deltanet.md``, ``kimi-linear.md``. Sources: Katharopoulos et al.
(linear attention, arXiv:2006.16236), Schlag et al. (delta rule as fast weights,
arXiv:2102.11174), Yang et al. (GLA, arXiv:2312.06635; DeltaNet, arXiv:2406.06484; Gated
DeltaNet, arXiv:2412.06464) and the Kimi Team (Kimi Linear, arXiv:2510.26692).
"""

from __future__ import annotations

import torch
from torch import Tensor


def _compute_dtype(q: Tensor) -> torch.dtype:
    return torch.promote_types(q.dtype, torch.float32)


def _channel_log_decay(log_decay: Tensor | None, like: Tensor, cdt: torch.dtype) -> Tensor:
    """Log-decay as ``[B, H, T, 1]`` (shared across key channels) or ``[B, H, T, d_k]``."""
    if log_decay is None:
        return torch.zeros(*like.shape[:3], 1, dtype=cdt, device=like.device)
    if log_decay.ndim == 3:
        return log_decay.to(cdt)[..., None]
    return log_decay.to(cdt)


def _start_state(initial_state: Tensor | None, q: Tensor, v: Tensor, cdt: torch.dtype) -> Tensor:
    if initial_state is None:
        return torch.zeros(*q.shape[:2], q.shape[-1], v.shape[-1], dtype=cdt, device=q.device)
    return initial_state.to(cdt)


def _decayed_scores(a: Tensor, b: Tensor, G: Tensor) -> Tensor:
    """``out[i, j] = sum_c a[i, c] b[j, c] exp(G[i, c] - G[j, c])`` for ``i >= j``, else 0.

    ``a, b: [B, H, C, d_k]``; ``G: [B, H, C, 1 or d_k]`` (inclusive cumulative log-decay).
    The upper triangle is masked to ``-inf`` *before* the exponential so every exponent that
    is evaluated is ``<= 0``.
    """
    C = a.shape[-2]
    upper = torch.ones(C, C, dtype=torch.bool, device=a.device).triu(1)
    if G.shape[-1] == 1:  # one decay per step: it factors out of the sum over channels
        diff = (G - G.transpose(-1, -2)).masked_fill(upper, float("-inf"))  # [B, H, C, C]
        return (a @ b.transpose(-1, -2)) * torch.exp(diff)
    diff = (G[..., :, None, :] - G[..., None, :, :]).masked_fill(upper[..., None], float("-inf"))
    return torch.einsum("bhic,bhjc,bhijc->bhij", a, b, torch.exp(diff))


def _pad_to_chunks(chunk_size: int, T: int, *tensors: Tensor) -> list[Tensor]:
    """Zero-pad the time axis (dim 2) of each tensor up to a multiple of ``chunk_size``.

    Zeros are the identity step for both families: ``k = v = q = 0`` writes and reads
    nothing, ``beta = 0`` disables the delta write, ``log_decay = 0`` means no decay.
    """
    pad = (-T) % chunk_size
    if pad == 0:
        return list(tensors)
    out = []
    for t in tensors:
        zeros = t.new_zeros(*t.shape[:2], pad, *t.shape[3:])
        out.append(torch.cat([t, zeros], dim=2))
    return out


def _check_chunk_size(chunk_size: int) -> None:
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")


def gated_linear_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor | None = None,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Token-by-token form of gated linear attention.

    ``S_t = diag(exp(log_decay_t)) S_{t-1} + k_t v_t^T`` and ``o_t = S_t^T q_t``. Returns
    ``(o [B, H, T, d_v] in q.dtype, final state [B, H, d_k, d_v] in the compute dtype)``.
    """
    cdt = _compute_dtype(q)
    qc, kc, vc = q.to(cdt), k.to(cdt), v.to(cdt)
    g = _channel_log_decay(log_decay, q, cdt)
    S = _start_state(initial_state, q, v, cdt)
    outs = []
    for t in range(q.shape[2]):
        S = torch.exp(g[:, :, t])[..., None] * S + kc[:, :, t, :, None] * vc[:, :, t, None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", qc[:, :, t], S))
    if not outs:
        return q.new_zeros(*q.shape[:3], v.shape[-1]), S
    return torch.stack(outs, dim=2).to(q.dtype), S


def gated_linear_chunked(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor | None = None,
    initial_state: Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Chunked form of :func:`gated_linear_recurrent`; same outputs and final state.

    Per chunk with ``G`` the inclusive cumulative log-decay inside the chunk and ``S`` the
    state entering it::

        o   = (q * exp(G)) @ S  +  A @ v        # inter-chunk read + intra-chunk causal term
        A_ij = sum_c q_ic k_jc exp(G_ic - G_jc)  # i >= j, computed in log space
        S'  = exp(G_last) * S  +  (k * exp(G_last - G))^T @ v
    """
    _check_chunk_size(chunk_size)
    cdt = _compute_dtype(q)
    T = q.shape[2]
    qc, kc, vc = q.to(cdt), k.to(cdt), v.to(cdt)
    g = _channel_log_decay(log_decay, q, cdt)
    S = _start_state(initial_state, q, v, cdt)
    qc, kc, vc, g = _pad_to_chunks(chunk_size, T, qc, kc, vc, g)
    if T == 0:
        return q.new_zeros(*q.shape[:3], v.shape[-1]), S
    outs = []
    for start in range(0, qc.shape[2], chunk_size):
        sl = slice(start, start + chunk_size)
        qi, ki, vi = qc[:, :, sl], kc[:, :, sl], vc[:, :, sl]
        G = g[:, :, sl].cumsum(dim=2)
        A = _decayed_scores(qi, ki, G)
        outs.append((qi * torch.exp(G)) @ S + A @ vi)
        G_last = G[:, :, -1:]  # [B, H, 1, 1 or d_k]
        S = (
            torch.exp(G_last).transpose(-1, -2) * S
            + (ki * torch.exp(G_last - G)).transpose(-1, -2) @ vi
        )
    return torch.cat(outs, dim=2)[:, :, :T].to(q.dtype), S


def delta_rule_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    log_decay: Tensor | None = None,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Token-by-token delta rule with optional decay.

    ``S' = diag(exp(log_decay_t)) S_{t-1}``; ``S_t = S' + beta_t k_t (v_t - S'^T k_t)^T``;
    ``o_t = S_t^T q_t``. With ``log_decay=None`` this is DeltaNet, with a scalar log-decay it
    is Gated DeltaNet, with a per-channel one it is Kimi Delta Attention.
    """
    cdt = _compute_dtype(q)
    qc, kc, vc, bc = q.to(cdt), k.to(cdt), v.to(cdt), beta.to(cdt)
    g = _channel_log_decay(log_decay, q, cdt)
    S = _start_state(initial_state, q, v, cdt)
    outs = []
    for t in range(q.shape[2]):
        S = torch.exp(g[:, :, t])[..., None] * S
        kt = kc[:, :, t]
        predicted = torch.einsum("bhk,bhkv->bhv", kt, S)
        error = vc[:, :, t] - predicted
        S = S + bc[:, :, t, None, None] * kt[..., :, None] * error[..., None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", qc[:, :, t], S))
    if not outs:
        return q.new_zeros(*q.shape[:3], v.shape[-1]), S
    return torch.stack(outs, dim=2).to(q.dtype), S


def delta_rule_chunked(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    log_decay: Tensor | None = None,
    initial_state: Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Chunked form of :func:`delta_rule_recurrent` (WY / UT transform with decay).

    The delta write inside a chunk is a chain ``S_t = (I - beta_t k_t k_t^T) S_{t-1} + ...``
    whose product of Householder-like factors has a compact representation. Unrolling the
    chain gives a unit lower-triangular system ``(I + A) U = beta v`` that is solved once per
    chunk (DeltaNet eq. 8-11, Gated DeltaNet sec. 3.3, Kimi Linear eq. 3-9). Per chunk, with
    ``G`` the inclusive cumulative log-decay and ``S`` the state entering it::

        A     = tril(beta_i * sum_c k_ic k_jc exp(G_ic - G_jc), -1)
        Tm    = (I + A)^-1
        U     = Tm @ (beta * v);  W = Tm @ (beta * k * exp(G))
        V_new = U - W @ S                          # what each token writes after correction
        QK_ij = sum_c q_ic k_jc exp(G_ic - G_jc)   # i >= j, diagonal included
        o     = (q * exp(G)) @ S + QK @ V_new
        S'    = exp(G_last) * S + (k * exp(G_last - G))^T @ V_new

    Padding the tail of the sequence with zeros (and ``beta = 0``) leaves state and outputs
    of the real tokens unchanged.
    """
    _check_chunk_size(chunk_size)
    cdt = _compute_dtype(q)
    T = q.shape[2]
    qc, kc, vc, bc = q.to(cdt), k.to(cdt), v.to(cdt), beta.to(cdt)
    g = _channel_log_decay(log_decay, q, cdt)
    S = _start_state(initial_state, q, v, cdt)
    qc, kc, vc, bc, g = _pad_to_chunks(chunk_size, T, qc, kc, vc, bc, g)
    if T == 0:
        return q.new_zeros(*q.shape[:3], v.shape[-1]), S
    eye = torch.eye(chunk_size, dtype=cdt, device=q.device)
    outs = []
    for start in range(0, qc.shape[2], chunk_size):
        sl = slice(start, start + chunk_size)
        qi, ki, vi, bi = qc[:, :, sl], kc[:, :, sl], vc[:, :, sl], bc[:, :, sl, None]
        G = g[:, :, sl].cumsum(dim=2)
        eG = torch.exp(G)
        A = (bi * _decayed_scores(ki, ki, G)).tril(-1)
        Tm = torch.linalg.solve_triangular(
            eye + A, eye.expand_as(A), upper=False, unitriangular=True
        )
        U = Tm @ (bi * vi)
        W = Tm @ (bi * ki * eG)
        V_new = U - W @ S
        QK = _decayed_scores(qi, ki, G)
        outs.append((qi * eG) @ S + QK @ V_new)
        G_last = G[:, :, -1:]
        S = (
            torch.exp(G_last).transpose(-1, -2) * S
            + (ki * torch.exp(G_last - G)).transpose(-1, -2) @ V_new
        )
    return torch.cat(outs, dim=2)[:, :, :T].to(q.dtype), S
