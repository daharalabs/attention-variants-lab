"""Dynamic NTK: pick the NTK-aware base from the length of the sequence in front of the model.

The problem it answered: a fixed scale ``s`` has two failure modes. Below the trained length
``L`` every position is needlessly squeezed, so short prompts get worse, and past ``s * L`` the
model falls off a cliff. Dynamic scaling drops the fixed target: on every forward pass it reads
the current sequence length ``l``, and if ``l <= L`` it uses plain RoPE; otherwise it uses the
NTK-aware base with a scale that grows with ``l``,

    b' = b * (s * l / L - (s - 1)) ** (d / (d - 2)),

which is exactly ``b`` at ``l = L`` and rises smoothly after it. The model degrades gracefully
past ``L`` instead of breaking, with no fine-tune. This is the form in the Hugging Face
implementation; the YaRN paper (Sec. 3.4) states the same idea as ``s = max(1, l / L)``.

The cost it introduced: the frequencies change with ``l``, so the rotation of every earlier token
changes too. A correct cached decode would store keys *before* rotation and re-rotate them each
step (the YaRN paper's remark, p. 6), which costs extra work per step. Most of this lab's KV
caches store keys rotated at write time, so cached decode takes the fast but slightly
inconsistent route: a key written at length ``l_w`` keeps the base of ``l_w`` while the current
query uses the base of the current length. ``StreamingSink`` is the exception (it caches keys
un-rotated and rotates them at read time, as the paper recommends) and still differs from the
full forward, because the base follows the length of each call: a step-by-step decode and a
whole-sequence forward use different bases. Cached decode therefore differs from the full
forward by design on every mixer, so ``exact_cached_decode`` is ``False``, the positional
contract's decode-equals-full check is skipped for this scheme, and the inconsistency has its
own test.
Exact evaluation uses full-sequence forwards (for example ``loss_by_position``), where every
position in a call shares one length. ``l`` is read from the positions of the call
(``max(positions) + 1``), so during decode it is the length so far.

Knowledge-base note: ``knowledge_base/notes/dynamic-ntk-rope.md``.
Primary sources: emozilla, "Dynamically Scaled RoPE further increases performance of long context
LLaMA with zero fine-tuning", r/LocalLLaMA post 14mrgpr; Peng, Quesnelle, Fan and Shippole,
"YaRN: Efficient Context Window Extension of Large Language Models", arXiv:2309.00071 (Sec. 3.4,
p. 6).
"""

from __future__ import annotations

from torch import Tensor

from attnlab.positional._scaled import ScaledRoPE
from attnlab.positional.ntk_aware import ntk_base
from attnlab.positional.registry import register_positional
from attnlab.positional.rope import RoPE


@register_positional("rope_dynamic_ntk")
class DynamicNTK(ScaledRoPE):
    """RoPE whose base is recomputed from the sequence length of every call.

    ``inv_freq`` keeps the plain-RoPE frequencies (the schedule at or below ``original_len``);
    :meth:`effective_base` gives the length-dependent base and :meth:`rotate` uses it.
    """

    name = "rope_dynamic_ntk"
    exact_cached_decode = False

    def effective_base(self, length: int, dim: int) -> float:
        """The base for a sequence of ``length`` tokens and rotary width ``dim``."""
        if length <= self.original_len:
            return self.base
        grown = self.scale * length / self.original_len - (self.scale - 1.0)
        return ntk_base(self.base, grown, dim)

    def rotate(self, x: Tensor, positions: Tensor, *, inverse: bool = False) -> Tensor:
        """Rotate like RoPE at the base for ``max(positions) + 1`` tokens."""
        if positions.numel() == 0:
            return x
        length = int(positions.max()) + 1
        plain = RoPE(
            d_model=self.d_model,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            max_seq_len=self.max_seq_len,
            base=self.effective_base(length, x.shape[-1]),
        )
        return plain.rotate(x, positions, inverse=inverse)
