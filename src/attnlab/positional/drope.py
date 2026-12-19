"""DroPE: pretrain with RoPE, then drop it and recalibrate.

The problem it answered: RoPE helps a model learn quickly but is also what stops it reading
past the length it was trained on, and the rescaling methods (position interpolation, NTK-aware
scaling, YaRN; see ``extend.py``) can only squeeze the rotation, never remove it, and still need
long-context fine-tuning. The authors' argument is that the rotation is a training aid: it gives
attention a positional bias that speeds up early learning, and once the model has learned to use
content it is the part that does not generalise. So they pretrain with RoPE, delete the
rotation from every attention layer and keep training for a short while at the *original*
length, with the original data. The model re-learns to attend by content alone (it becomes a
NoPE model, :class:`~attnlab.positional.base.NoPE`) and then runs on longer sequences without
rescaling the rotation (there is none left; the attention logits still get one temperature, below).

The cost it introduced: a recalibration phase, because the weights were trained to expect rotated
queries and keys and the model must learn to work without them. The paper reports it as a
small fraction of pretraining: under 5B tokens, 0.8% of the original budget, recovers over 95%
of SmolLM-360M's score, and 20B tokens recalibrate SmolLM-1.7B and Llama 2 7B (its own
accounting calls that 0.5% of Llama 2's budget by assuming 4T tokens; Llama 2 saw 2T, so it is
about 1%). With no explicit position, a decoder also loses the built-in recency bias, so how
well it behaves at short range depends on how well recalibration went. Two more pieces of the
recipe live here:

* *QK normalisation.* Recalibrating at a high learning rate for a long budget produced loss
  spikes, so the paper adds QKNorm (Henry et al., 2020; it does not say which normalisation)
  after dropping RoPE; at a lower learning rate it is not needed and did not consistently help
  (Appendix D.3). This reference uses a per-head RMSNorm with a learned gain:
  ``drop_positional(model, qk_norm=True)`` inserts it with unit gains.
* *A logit scale at inference.* When evaluating on longer sequences the paper applies softmax
  temperature scaling: a single scalar that multiplies the attention logits (an inverse
  temperature), tuned on held-out text at the target length by minimising perplexity (Appendix
  C.2). It is fitted per model, not derived: the paper's fits were ``1 + 0.412 ln s`` for its
  from-scratch model and ``1 + 0.103 ln s`` for SmolLM-DroPE, with ``s`` the test length over
  the training length. :func:`set_logit_scale` sets it on every layer.

Both functions edit ``model.cfg`` too, so a checkpoint saved after them rebuilds the same
model: ``cfg.positional`` becomes ``"nope"`` and ``qk_norm`` / ``logit_scale`` are recorded in
``cfg.mixer_kwargs``. Because ``mixer_kwargs`` is shared by every layer, both require that every
layer is a softmax-attention mixer (an :class:`~attnlab.attention.mha.MHA`).

Recalibration recipe pins for the experiments (not run here): continue at the original sequence
length with the original data; in the from-scratch study, 70 warm-up steps and a peak learning
rate of 1e-3 (the pretraining peak was 3e-4). QK normalisation was used for the long SmolLM-360M
recalibrations (Appendix D.3: needed at a learning rate of 1e-3 on that model, not at 3e-4); the
short from-scratch run at 1e-3 did not use it.

Knowledge-base note: ``knowledge_base/notes/drope.md``.
Primary source: Gelberg, Eguchi, Akiba and Cetin, "Extending the Context of Pretrained LLMs by
Dropping Their Positional Embeddings", arXiv:2512.12167.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from attnlab.positional.registry import build_positional

if TYPE_CHECKING:  # a runtime import is circular: the attention modules import this package
    from attnlab.attention.mha import MHA
    from attnlab.models.decoder import DecoderLM


def _softmax_mixers(model: DecoderLM, option: str) -> list[MHA]:
    """Every layer's mixer as an ``MHA``; ``ValueError`` naming ``option`` if one is not."""
    from attnlab.attention.mha import MHA  # imported here: see TYPE_CHECKING above

    mixers = [block.mixer for block in model.block_list]
    others = sorted({type(m).__name__ for m in mixers if not isinstance(m, MHA)})
    if others:
        raise ValueError(
            f"{option} needs a softmax-attention mixer (MHA, GQA, MQA) in every layer, because "
            f"it is recorded in the shared mixer_kwargs; this model also has {others}"
        )
    return [m for m in mixers if isinstance(m, MHA)]


def drop_positional(model: DecoderLM, *, qk_norm: bool = False) -> DecoderLM:
    """Replace every rotary scheme of ``model`` with ``NoPE`` and return the model.

    Args:
        model: a model with at least one rotary layer (RoPE or one of its extensions).
        qk_norm: also add a per-head RMSNorm on queries and keys to every layer (new gains are
            1; a layer that already has one keeps its trained gains). Needs ``MHA`` mixers in
            every layer.

    The weights are untouched, so the model is the RoPE model with its rotation deleted and
    needs recalibration before it is useful. ``model.cfg`` is updated: ``positional`` is
    ``"nope"``, ``positional_kwargs`` is emptied and, with ``qk_norm``,
    ``mixer_kwargs["qk_norm"]`` is ``True``. Raises ``ValueError`` (before changing anything) if
    no layer is rotary or ``qk_norm`` is requested for a layer that is not an ``MHA``.
    """
    rotary = {
        block.mixer.pos.name for block in model.block_list if block.mixer.pos.kind == "rotary"
    }
    if not rotary:
        raise ValueError("drop_positional needs a model with a rotary layer; none found")
    softmax = _softmax_mixers(model, "qk_norm") if qk_norm else []

    cfg = model.cfg
    nope = build_positional(
        "nope",
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        head_dim=cfg.resolved_head_dim(),
        max_seq_len=cfg.max_seq_len,
    )
    for name in sorted(rotary):
        model.replace_positional(name, nope)
    cfg.positional = "nope"
    cfg.positional_kwargs = {}

    if qk_norm:
        for mixer in softmax:
            if mixer.q_norm is None:
                mixer.enable_qk_norm()
        cfg.mixer_kwargs["qk_norm"] = True
    return model


def set_logit_scale(model: DecoderLM, scale: float) -> None:
    """Multiply the attention logits of every layer by ``scale`` (DroPE's inference temperature).

    ``scale`` is on top of the usual ``head_dim ** -0.5``; ``1.0`` changes nothing. It is also
    stored in ``model.cfg.mixer_kwargs["logit_scale"]``, which is how a checkpoint saved
    afterwards rebuilds it (the value is an attribute of the mixers, not a weight). Raises
    ``ValueError`` if ``scale`` is not positive and finite or a layer is not an ``MHA``.
    """
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"logit_scale must be positive and finite, got {scale}")
    mixers = _softmax_mixers(model, "logit_scale")
    for mixer in mixers:
        mixer.logit_scale = float(scale)
    model.cfg.mixer_kwargs["logit_scale"] = float(scale)
