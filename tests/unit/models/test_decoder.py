"""Tests for ModelConfig and the DecoderLM."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import Tensor

from attnlab.attention import registry
from attnlab.attention.base import Mixer
from attnlab.attention.cache import Cache
from attnlab.attention.mha import GQA, MQA, StandardMHA
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.base import NoPE, PositionalScheme
from attnlab.positional.learned import LearnedAbsolute
from attnlab.positional.rope import RoPE
from attnlab.positional.shaw import ShawRelative
from attnlab.positional.t5_bias import T5RelativeBias

pytestmark = pytest.mark.unit


def _tiny(**overrides: object) -> ModelConfig:
    base: dict[str, object] = {
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "head_dim": 8,
        "max_seq_len": 64,
    }
    return ModelConfig(**{**base, **overrides})  # type: ignore[arg-type]


def test_no_bias_parameters() -> None:
    model = DecoderLM(_tiny())
    assert [n for n, _ in model.named_parameters() if n.endswith("bias")] == []


def test_embeddings_are_tied() -> None:
    torch.manual_seed(0)
    cfg = _tiny()
    model = DecoderLM(cfg)
    # no parameter other than the embedding has the [vocab, d_model] shape of an output head
    head_shaped = [n for n, p in model.named_parameters() if p.shape == (64, 32)]
    assert head_shaped == ["tok_emb.weight"]
    # the logits are the final hidden state times the embedding matrix transposed
    hidden: list[torch.Tensor] = []
    model.final_norm.register_forward_hook(lambda _m, _a, out: hidden.append(out))
    idx = torch.randint(0, 64, (2, 5))
    logits = model(idx).logits
    torch.testing.assert_close(logits, hidden[0] @ model.tok_emb.weight.T, atol=1e-6, rtol=0)
    # and the head stays tied if the weight is replaced in place
    with torch.no_grad():
        model.tok_emb.weight.mul_(2.0)
    hidden.clear()
    torch.testing.assert_close(
        model(idx).logits, hidden[0] @ model.tok_emb.weight.T, atol=1e-6, rtol=0
    )


def test_param_count_base_30m() -> None:
    cfg = ModelConfig()
    d, V, L, hidden = cfg.d_model, cfg.vocab_size, cfg.n_layers, 1024  # 8/3 * 384 = 1024
    attention = 4 * d * d  # W_q, W_k, W_v, W_o with H = H_kv = 6, head_dim = 64
    ffn = 3 * d * hidden
    expected = V * d + L * (attention + ffn + 2 * d) + d  # embedding + blocks + final norm
    model = DecoderLM(cfg)
    assert model.num_params() == expected
    # non-embedding: the blocks and the final norm (RoPE adds no table)
    assert model.num_non_embedding_params() == L * (attention + ffn + 2 * d) + d == 10_621_824
    assert model.num_embedding_params() == V * d


def test_embedding_split_rope() -> None:
    cfg = _tiny(positional="rope")
    model = DecoderLM(cfg)
    assert model.num_embedding_params() == cfg.vocab_size * cfg.d_model
    assert model.num_embedding_params() + model.num_non_embedding_params() == model.num_params()


def test_learned_table_counts_as_embedding() -> None:
    cfg = _tiny(positional="learned")
    model = DecoderLM(cfg)
    expected = cfg.vocab_size * cfg.d_model + cfg.max_seq_len * cfg.d_model
    assert model.num_embedding_params() == expected
    assert model.num_embedding_params() + model.num_non_embedding_params() == model.num_params()


def test_t5_table_counts_as_non_embedding() -> None:
    cfg = _tiny(positional="t5")
    model = DecoderLM(cfg)
    assert model.num_embedding_params() == cfg.vocab_size * cfg.d_model
    assert sum(p.numel() for p in model.positionals.parameters()) > 0  # the table exists
    assert model.num_embedding_params() + model.num_non_embedding_params() == model.num_params()


def test_resolved_sizes() -> None:
    cfg = ModelConfig(d_model=32, n_heads=4)
    assert (cfg.resolved_n_kv_heads(), cfg.resolved_head_dim(), cfg.resolved_ffn_hidden()) == (
        4,
        8,
        128,  # ceil(8/3 * 32) = 86 -> next multiple of 64
    )
    assert ModelConfig(n_kv_heads=2, head_dim=16, ffn_hidden=100).resolved_n_kv_heads() == 2
    assert ModelConfig(ffn_hidden=100).resolved_ffn_hidden() == 100
    with pytest.raises(ValueError, match="head_dim"):
        ModelConfig(d_model=30, n_heads=4).resolved_head_dim()


def test_config_round_trips() -> None:
    cfg = _tiny(layers=["mha", "mqa"], mixer_kwargs={"qk_norm": True}, n_kv_heads=2)
    data = cfg.to_dict()
    assert ModelConfig.from_dict(data) == cfg
    data["mixer_kwargs"]["qk_norm"] = False  # the dict is a copy, not a view
    assert cfg.mixer_kwargs == {"qk_norm": True}


def test_config_defaults_are_not_shared() -> None:
    a, b = ModelConfig(), ModelConfig()
    a.mixer_kwargs["x"] = 1
    assert b.mixer_kwargs == {}


def test_layers_list_overrides_mixer() -> None:
    cfg = _tiny(mixer="gqa", layers=["mha", "mqa"], n_kv_heads=2)
    model = DecoderLM(cfg)
    assert [type(b.mixer) for b in model.block_list] == [StandardMHA, MQA]


def test_layers_length_must_match_n_layers() -> None:
    with pytest.raises(ValueError, match="n_layers"):
        DecoderLM(_tiny(layers=["mha"]))


def test_mixer_kwargs_reach_the_mixer() -> None:
    model = DecoderLM(_tiny(mixer="gqa", n_kv_heads=2, mixer_kwargs={"sink_logit": True}))
    assert all(
        isinstance(b.mixer, GQA) and b.mixer.sink_logit is not None for b in model.block_list
    )
    assert all(b.mixer.n_kv_heads == 2 for b in model.block_list)


def test_cached_logits_match_full_forward() -> None:
    torch.manual_seed(0)
    model = DecoderLM(_tiny())
    idx = torch.randint(0, 64, (2, 11))
    full = model(idx).logits
    caches = model.init_caches(2, idx.device, torch.float32)
    steps = [model(idx[:, t : t + 1], caches=caches).logits for t in range(11)]
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=0)


def test_prefill_then_decode_matches_full_forward() -> None:
    torch.manual_seed(0)
    model = DecoderLM(_tiny())
    idx = torch.randint(0, 64, (2, 11))
    full = model(idx).logits
    caches = model.init_caches(2, idx.device, torch.float32)
    prefill = model(idx[:, :5], caches=caches).logits
    rest = [model(idx[:, t : t + 1], caches=caches).logits for t in range(5, 11)]
    torch.testing.assert_close(torch.cat([prefill, *rest], dim=1), full, atol=1e-5, rtol=0)


def test_generate_matches_uncached_greedy_loop() -> None:
    torch.manual_seed(0)
    model = DecoderLM(_tiny())
    prompt = torch.randint(0, 64, (2, 4))
    expected = prompt
    for _ in range(8):
        nxt = model(expected).logits[:, -1].argmax(dim=-1, keepdim=True)
        expected = torch.cat([expected, nxt], dim=1)
    first = model.generate(prompt, 8)
    assert torch.equal(first, expected)
    assert torch.equal(model.generate(prompt, 8), first)
    assert torch.equal(model.generate(prompt, 0), prompt)


def test_cache_bytes_sums_layers_and_matches_measurement() -> None:
    torch.manual_seed(0)
    model = DecoderLM(_tiny(layers=["mha", "mqa"]))
    idx = torch.randint(0, 64, (1, 9))
    caches = model.init_caches(1, idx.device, torch.float32)
    model(idx, caches=caches)
    assert model.cache_bytes(9, torch.float32) == sum(c.nbytes() for c in caches)
    # MHA: 2 * 4 heads * 8 * 9 * 4 bytes; MQA: 2 * 1 * 8 * 9 * 4 bytes
    assert model.cache_bytes(9, torch.float32) == (2 * 4 * 8 * 9 * 4) + (2 * 1 * 8 * 9 * 4)


def test_replace_positional_rebinds_every_layer() -> None:
    model = DecoderLM(_tiny())
    old = model.block_list[0].mixer.pos
    assert isinstance(old, RoPE)
    new = RoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64, base=500.0)
    model.replace_positional("rope", new)
    assert all(b.mixer.pos is new for b in model.block_list)
    assert model.positionals["rope"] is new
    with pytest.raises(ValueError, match="gone"):
        model.replace_positional("gone", new)


def test_replace_positional_changes_the_output() -> None:
    torch.manual_seed(0)
    model = DecoderLM(_tiny())
    idx = torch.randint(0, 64, (1, 9))
    before = model(idx).logits
    model.replace_positional("rope", NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64))
    assert not torch.allclose(model(idx).logits, before)
    assert "rope" not in model.positionals


class _Additive(PositionalScheme):
    """Test scheme (deliberately unregistered): adds a constant to the embeddings."""

    name = "test_additive"
    kind = "additive"
    embedding_scale = 3.0

    def embed(self, positions: torch.Tensor) -> torch.Tensor:
        return torch.full((positions.shape[0], self.d_model), 0.5)


def test_additive_scheme_scales_and_adds_to_embeddings() -> None:
    torch.manual_seed(0)
    model = DecoderLM(_tiny(positional="nope"))
    model.replace_positional("nope", _Additive(d_model=32, n_heads=4, head_dim=8, max_seq_len=64))
    seen: list[torch.Tensor] = []
    model.block_list[0].register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    idx = torch.randint(0, 64, (2, 6))
    model(idx)
    torch.testing.assert_close(seen[0], model.tok_emb(idx) * 3.0 + 0.5)


def test_explicit_positions_are_used() -> None:
    torch.manual_seed(0)
    model = DecoderLM(_tiny())
    idx = torch.randint(0, 64, (1, 5))
    # RoPE is relative, so only a change in the gaps between positions changes the output
    gapped = model(idx, positions=torch.tensor([0, 1, 2, 10, 11])).logits
    assert not torch.allclose(gapped, model(idx).logits)
    shifted = model(idx, positions=torch.arange(5) + 7).logits
    torch.testing.assert_close(shifted, model(idx).logits, atol=1e-5, rtol=0)


def _report_aux_loss(mixer: Mixer, value: float) -> None:
    """Make ``mixer`` set ``aux_loss = value`` after each forward (as a real mixer would)."""
    original = mixer.forward

    def forward(
        x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        out = original(x, positions, cache)
        mixer.aux_loss = torch.tensor(value)
        return out

    mixer.forward = forward  # type: ignore[method-assign]


def test_aux_loss_sums_non_none_mixer_losses() -> None:
    model = DecoderLM(_tiny())
    idx = torch.randint(0, 64, (1, 4))
    assert model(idx).aux_loss is None
    _report_aux_loss(model.block_list[0].mixer, 1.5)
    aux = model(idx).aux_loss
    assert aux is not None
    assert aux.item() == pytest.approx(1.5)  # the other mixer reports None and is skipped
    _report_aux_loss(model.block_list[1].mixer, 2.0)
    aux = model(idx).aux_loss
    assert aux is not None
    assert aux.item() == pytest.approx(3.5)


def test_init_scales_residual_projections() -> None:
    torch.manual_seed(0)
    cfg = _tiny(d_model=256, n_heads=4, head_dim=64, n_layers=8, ffn_hidden=512, vocab_size=512)
    model = DecoderLM(cfg)
    residual = 0.02 / math.sqrt(2 * 8)
    assert model.tok_emb.weight.std().item() == pytest.approx(0.02, rel=0.05)
    block = model.block_list[0]
    assert block.ffn.W_1.weight.std().item() == pytest.approx(0.02, rel=0.05)
    assert block.ffn.W_2.weight.std().item() == pytest.approx(residual, rel=0.05)
    assert block.mixer.W_o.weight.std().item() == pytest.approx(residual, rel=0.05)  # type: ignore[union-attr,operator]


def test_positional_schemes_keep_their_own_init() -> None:
    # init_std is set far from every scheme's own constant so a re-draw cannot go unnoticed.
    torch.manual_seed(0)
    big: dict[str, object] = {"init_std": 0.5, "max_seq_len": 128}
    t5 = DecoderLM(_tiny(positional="t5", **big))
    t5_scheme = t5.positionals["t5"]
    assert isinstance(t5_scheme, T5RelativeBias)
    assert not t5_scheme.table.weight.any()  # exactly zero: the model starts position-blind

    learned = DecoderLM(_tiny(positional="learned", **big))
    learned_scheme = learned.positionals["learned"]
    assert isinstance(learned_scheme, LearnedAbsolute)
    # the scheme's own N(0, 0.02), not cfg.init_std
    assert learned_scheme.table.weight.std().item() == pytest.approx(0.02, rel=0.1)

    shaw = DecoderLM(_tiny(positional="shaw", **big))
    for block in shaw.block_list:
        assert isinstance(block.mixer.pos, ShawRelative)
        for w in (block.mixer.pos.w_k, block.mixer.pos.w_v):
            assert w.std().item() == pytest.approx(0.02, rel=0.2)

    # Everything that is not a position table still follows init_std and the residual scaling.
    residual = 0.5 / math.sqrt(2 * 2)
    for model in (t5, learned, shaw):
        block = model.block_list[0]
        assert model.tok_emb.weight.std().item() == pytest.approx(0.5, rel=0.1)
        assert block.ffn.W_1.weight.std().item() == pytest.approx(0.5, rel=0.1)
        assert block.ffn.W_2.weight.std().item() == pytest.approx(residual, rel=0.1)
        w_o = block.mixer.W_o
        assert isinstance(w_o, torch.nn.Linear)
        assert w_o.weight.std().item() == pytest.approx(residual, rel=0.1)


def test_mixer_without_w_o_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoOutputProjection(StandardMHA):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            del self.W_o

    monkeypatch.setitem(registry._MIXERS, "no_w_o", NoOutputProjection)
    with pytest.raises(AttributeError, match=r"NoOutputProjection.*W_o"):
        DecoderLM(_tiny(mixer="no_w_o"))
