"""Tests for DeepSeek sparse attention (lightning indexer, top-k selection, KL indexer loss)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from _naive import naive_selected_attention
from attnlab.attention.base import Mixer
from attnlab.attention.dsa import DSA
from attnlab.train.config import RunConfig, load_config
from attnlab.train.loop import train

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]
ROOT = Path(__file__).resolve().parents[3]


def _dsa(mixer: Mixer) -> DSA:
    assert isinstance(mixer, DSA)
    return mixer


def _forward(mixer: Mixer, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(x.shape[1]))
    return y


def _naive_index_scores(mixer: DSA, x: torch.Tensor) -> torch.Tensor:
    """Eq. 1 written as plain loops: ``I[b, t, s] = sum_j w[b, t, j] relu(q_j(t) . k(s))``."""
    B, T, _ = x.shape
    H_I, d_I = mixer.indexer_heads, mixer.indexer_dim
    positions = torch.arange(T)
    with torch.no_grad():
        q = mixer.pos.rotate(mixer.W_qI(x).view(B, T, H_I, d_I).transpose(1, 2), positions)
        k = mixer.pos.rotate(mixer.W_kI(x)[:, None], positions)[:, 0]
        w = mixer.W_w(x)
    out = torch.zeros(B, T, T, dtype=x.dtype)
    for b in range(B):
        for t in range(T):
            for s in range(T):
                for j in range(H_I):
                    out[b, t, s] += w[b, t, j] * torch.relu((q[b, j, t] * k[b, s]).sum())
    return out


def _naive_selection(index_row: torch.Tensor, k: int) -> list[int]:
    """The ``k`` best keys of one query by index score; ties go to the earlier key."""
    ranked = sorted(range(index_row.shape[0]), key=lambda s: (-float(index_row[s]), s))
    return ranked[:k]


def _naive_attention_rows(mixer: DSA, x: torch.Tensor, b: int, t: int, keys: list[int]):
    """Per-head softmax weights of query ``t`` over ``keys`` (plain loops, no shared helpers)."""
    H, d = mixer.cfg.n_heads, mixer.cfg.head_dim
    group = H // mixer.n_kv_heads
    positions = torch.arange(x.shape[1])
    with torch.no_grad():
        q = mixer.pos.rotate(mixer.W_q(x).view(*x.shape[:2], H, d).transpose(1, 2), positions)
        kk = mixer.pos.rotate(
            mixer.W_k(x).view(*x.shape[:2], mixer.n_kv_heads, d).transpose(1, 2), positions
        )
    rows = []
    for h in range(H):
        scores = torch.stack(
            [mixer.logit_scale * (q[b, h, t] * kk[b, h // group, s]).sum() / d**0.5 for s in keys]
        )
        if mixer.sink_logit is not None:  # exp(sink) joins the denominator and carries no value
            weights = torch.softmax(torch.cat([scores, mixer.sink_logit[h : h + 1].detach()]), 0)
            rows.append(weights[:-1])
        else:
            rows.append(torch.softmax(scores, dim=0))
    return torch.stack(rows)  # [H, len(keys)]


def _naive_kl_loss(mixer: DSA, x: torch.Tensor, *, dense: bool) -> torch.Tensor:
    """Eq. 3 (dense) or eq. 4 (restricted to the selected set), mean over batch and tokens."""
    B, T, _ = x.shape
    index = _naive_index_scores(mixer, x)
    total = torch.zeros((), dtype=x.dtype)
    for b in range(B):
        for t in range(T):
            keys = list(range(t + 1))
            if not dense:
                keys = sorted(_naive_selection(index[b, t, : t + 1], mixer.top_k))
            p = _naive_attention_rows(mixer, x, b, t, keys).sum(dim=0)
            p = p / p.sum()
            log_q = torch.log_softmax(index[b, t, keys], dim=0)
            total = total + (p * (p.log() - log_q)).sum()
    return mixer.indexer_loss_weight * total / (B * T)


def test_index_score_matches_eq1(make_mixer: MakeMixer):
    mixer = _dsa(make_mixer("dsa")).double()
    x = torch.randn(2, 7, 32, dtype=torch.float64)
    with torch.no_grad():
        got = mixer.index_scores(x, torch.arange(7))
    torch.testing.assert_close(got, _naive_index_scores(mixer, x), atol=1e-12, rtol=0)
    assert bool((got >= 0).any()) and bool((got == 0).any())  # the ReLU is active both ways


def test_selection_matches_independent_topk(make_mixer: MakeMixer):
    """Keys read = the ``top_k`` best by eq. 1 (ties to the earlier key), per query."""
    mixer = _dsa(make_mixer("dsa", top_k=3)).double()
    x = torch.randn(1, 11, 32, dtype=torch.float64)
    index = _naive_index_scores(mixer, x)

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        return _naive_selection(index[0, i, : i + 1], 3)

    expected = naive_selected_attention(mixer, x, select)
    torch.testing.assert_close(_forward(mixer, x), expected, atol=1e-10, rtol=0)


def test_fixed_selection_equals_dense_masked(make_mixer: MakeMixer):
    mixer = _dsa(make_mixer("dsa")).double()
    T = 11
    rows = torch.arange(T)[:, None]
    cols = torch.arange(T)[None, :]
    chosen = ((rows - cols) % 3 == 0) | (cols == 0)  # a fixed pattern, not the indexer's
    mixer.selection_override = chosen & (cols <= rows)
    x = torch.randn(2, T, 32, dtype=torch.float64)

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        return [j for j in range(i + 1) if bool(chosen[i, j])]

    expected = naive_selected_attention(mixer, x, select)
    torch.testing.assert_close(_forward(mixer, x), expected, atol=1e-10, rtol=0)


def test_dsa_odd_length_matches_dense(make_mixer: MakeMixer):
    """T = 13 is not a multiple of the block of 4 the fixed selection is built from."""
    mixer = _dsa(make_mixer("dsa")).double()
    T = 13
    rows = torch.arange(T)[:, None]
    cols = torch.arange(T)[None, :]
    chosen = (cols // 4 == rows // 4) & (cols <= rows)  # the query's own (partial) block
    mixer.selection_override = chosen
    x = torch.randn(2, T, 32, dtype=torch.float64)

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        return [j for j in range(i + 1) if bool(chosen[i, j])]

    expected = naive_selected_attention(mixer, x, select)
    torch.testing.assert_close(_forward(mixer, x), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("top_k", [13, 64])
def test_topk_ge_T_equals_dense_causal(make_mixer: MakeMixer, top_k: int):
    mixer = _dsa(make_mixer("dsa", top_k=top_k))
    full = make_mixer("gqa")
    full.load_state_dict(mixer.state_dict(), strict=False)  # the indexer has no counterpart
    x = torch.randn(2, 13, 32)
    torch.testing.assert_close(_forward(mixer, x), _forward(full, x), atol=1e-6, rtol=1e-6)


def test_selection_actually_restricts(make_mixer: MakeMixer):
    mixer = _dsa(make_mixer("dsa", top_k=2))
    full = make_mixer("gqa")
    full.load_state_dict(mixer.state_dict(), strict=False)
    x = torch.randn(1, 13, 32)
    assert not torch.allclose(_forward(mixer, x), _forward(full, x), atol=1e-4)


def test_indexer_gets_grad_only_from_aux_loss(make_mixer: MakeMixer):
    mixer = _dsa(make_mixer("dsa"))
    x = torch.randn(2, 13, 32, requires_grad=True)
    indexer = {n: p for n, p in mixer.named_parameters() if n.split(".")[0] in INDEXER_PARAMS}
    main = {n: p for n, p in mixer.named_parameters() if n not in indexer}
    assert set(indexer) == {f"{n}.weight" for n in INDEXER_PARAMS}

    y, _ = mixer(x, torch.arange(13))
    assert mixer.aux_loss is not None
    y.sum().backward(retain_graph=True)  # the language-modelling path
    assert all(p.grad is None for p in indexer.values())
    assert all(p.grad is not None for p in main.values())

    for p in main.values():
        p.grad = None
    x.grad = None
    mixer.aux_loss.backward()  # the indexer loss
    assert all(p.grad is not None and bool((p.grad != 0).any()) for p in indexer.values())
    assert all(p.grad is None for p in main.values())
    assert x.grad is None  # the indexer reads x.detach()


INDEXER_PARAMS = ("W_qI", "W_kI", "W_w")


@pytest.mark.parametrize("logit_scale", [1.0, 2.5])
@pytest.mark.parametrize("dense", [True, False])
def test_dense_warmup_kl_matches_formula(make_mixer: MakeMixer, dense: bool, logit_scale: float):
    """Eq. 3 over all causal keys in warm-up, eq. 4 over the selected set afterwards.

    The target ``p_t`` is the distribution the layer softmaxes, so it follows ``logit_scale``.
    """
    mixer = _dsa(
        make_mixer("dsa", top_k=3, indexer_loss_weight=0.5, logit_scale=logit_scale)
    ).double()
    mixer.set_dense_warmup(dense)
    x = torch.randn(2, 9, 32, dtype=torch.float64)
    mixer(x, torch.arange(9))
    assert mixer.aux_loss is not None
    expected = _naive_kl_loss(mixer, x, dense=dense)
    torch.testing.assert_close(mixer.aux_loss, expected, atol=1e-10, rtol=0)
    assert float(expected) > 0


@pytest.mark.parametrize("dense", [True, False])
def test_kl_target_includes_the_sink(make_mixer: MakeMixer, dense: bool):
    """With a sink logit the layer's weights over the keys sum to less than one per head, so
    ``p_t`` (head-summed, then L1-normalised) must be built from the sink-aware softmax."""
    mixer = _dsa(make_mixer("dsa", top_k=3, sink_logit=True)).double()
    assert mixer.sink_logit is not None
    with torch.no_grad():
        mixer.sink_logit.copy_(torch.linspace(-3.0, 3.0, mixer.cfg.n_heads))
    mixer.set_dense_warmup(dense)
    x = torch.randn(2, 9, 32, dtype=torch.float64)
    mixer(x, torch.arange(9))
    assert mixer.aux_loss is not None
    with_sink = mixer.aux_loss.detach()
    torch.testing.assert_close(with_sink, _naive_kl_loss(mixer, x, dense=dense), atol=1e-10, rtol=0)
    with torch.no_grad():
        mixer.sink_logit.zero_()
    mixer(x, torch.arange(9))
    assert mixer.aux_loss is not None
    assert abs(float(with_sink - mixer.aux_loss.detach())) > 1e-4  # the sink moves the target


def test_dense_warmup_attends_densely(make_mixer: MakeMixer):
    mixer = _dsa(make_mixer("dsa", top_k=2))
    full = make_mixer("gqa")
    full.load_state_dict(mixer.state_dict(), strict=False)
    mixer.set_dense_warmup(True)
    x = torch.randn(1, 13, 32)
    torch.testing.assert_close(_forward(mixer, x), _forward(full, x), atol=1e-6, rtol=1e-6)


def test_aux_loss_only_while_training_with_grad(make_mixer: MakeMixer):
    mixer = _dsa(make_mixer("dsa"))
    x = torch.randn(1, 5, 32)
    mixer(x, torch.arange(5))
    assert mixer.aux_loss is not None
    with torch.no_grad():
        mixer(x, torch.arange(5))
    assert mixer.aux_loss is None
    mixer.eval()
    mixer(x, torch.arange(5))
    assert mixer.aux_loss is None


def test_cache_holds_kv_and_index_keys(make_mixer: MakeMixer):
    mixer = _dsa(make_mixer("dsa"))
    cache = mixer.init_cache(2, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        _, cache = mixer(torch.randn(2, 5, 32), torch.arange(5), cache)
    assert cache is not None and cache.length == 5
    kv, index = cache.parts["kv"], cache.parts["index"]
    assert kv.k.shape == (2, 2, 5, 8) and kv.v.shape == (2, 2, 5, 8)
    assert index.k.shape == (2, 5, mixer.indexer_dim) and index.v is None


def test_mha_options_are_forwarded(make_mixer: MakeMixer):
    """A dropped keyword would leave the module without its parameters; the numeric effect of
    ``logit_scale`` is checked for every MHA subclass in ``test_mha_option_contract.py``."""
    mixer = _dsa(make_mixer("dsa", qk_norm=True, sink_logit=True, logit_scale=2.0))
    assert mixer.q_norm is not None and mixer.k_norm is not None
    assert mixer.sink_logit is not None and mixer.sink_logit.shape == (mixer.cfg.n_heads,)
    assert mixer.logit_scale == 2.0
    x = torch.randn(1, 13, 32)
    assert bool(torch.isfinite(_forward(mixer, x)).all())


@pytest.mark.parametrize(
    "kwargs",
    [{"top_k": 0}, {"indexer_heads": 0}, {"indexer_dim": 0}, {"indexer_loss_weight": -1.0}],
)
def test_rejects_bad_arguments(make_mixer: MakeMixer, kwargs: dict[str, Any]):
    with pytest.raises(ValueError):
        make_mixer("dsa", **kwargs)


def _loop_cfg(tmp_path: Path, mixer: str, warmup_steps: int, max_steps: int) -> RunConfig:
    return load_config(
        ROOT / "configs" / "smoke.yaml",
        [
            f"data.data_dir={ROOT / 'tests' / 'fixtures' / 'tiny_corpus'}",
            f"results_dir={tmp_path / 'results'}",
            f"checkpoint_dir={tmp_path / 'checkpoints'}",
            f"model.mixer={mixer}",
            f"train.max_steps={max_steps}",
            f"train.eval_every={max_steps}",
            f"train.indexer_warmup_steps={warmup_steps}",
        ],
    )


def test_train_loop_toggles_dense_warmup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """With ``indexer_warmup_steps=3`` the loop warms up for updates 0-2, then goes sparse."""
    cfg = _loop_cfg(tmp_path, "dsa", warmup_steps=3, max_steps=5)
    cfg.model.mixer_kwargs = {"top_k": 4, "indexer_heads": 2, "indexer_dim": 8}
    calls: list[bool] = []
    original = DSA.set_dense_warmup

    def record(self: DSA, flag: bool) -> None:
        calls.append(flag)
        original(self, flag)

    monkeypatch.setattr(DSA, "set_dense_warmup", record)
    train(cfg)
    n_layers = cfg.model.n_layers
    per_update = [calls[i * n_layers : (i + 1) * n_layers] for i in range(5)]
    assert per_update == [[True] * n_layers] * 3 + [[False] * n_layers] * 2


def test_train_loop_warns_once_when_warmup_has_no_module_to_act_on(tmp_path: Path):
    """``indexer_warmup_steps > 0`` with a mixer that has no ``set_dense_warmup`` does nothing."""
    cfg = _loop_cfg(tmp_path, "mha", warmup_steps=2, max_steps=3)
    with pytest.warns(UserWarning, match="indexer_warmup_steps") as record:
        train(cfg)
    assert len([w for w in record if "indexer_warmup_steps" in str(w.message)]) == 1


def test_train_loop_does_not_warn_when_a_module_takes_the_warmup(tmp_path: Path):
    cfg = _loop_cfg(tmp_path, "dsa", warmup_steps=1, max_steps=2)
    cfg.model.mixer_kwargs = {"top_k": 4, "indexer_heads": 2, "indexer_dim": 8}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*indexer_warmup_steps.*")
        train(cfg)
