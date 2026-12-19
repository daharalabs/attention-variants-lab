"""Synthetic tasks that test what an attention mechanism can retrieve.

Perplexity on web text averages over many kinds of dependency and hides whether a mixer can
do the one thing attention was invented for: look up a specific earlier token. Two probes
isolate it.

* :func:`make_mqar`, multi-query associative recall in the style of Zoology (Arora et al.,
  arXiv 2312.04927). The context binds ``n_kv_pairs`` random keys to random values; later
  the keys are asked again and the model must emit the bound value. A fixed-size recurrent
  state can only answer correctly while the number of pairs fits in its memory, so accuracy
  against ``n_kv_pairs`` is a direct read-out of state capacity.
* :func:`make_passkey`, a needle-in-a-haystack prompt adapted from the Landmark Attention
  passkey task (arXiv 2305.16300; see ``knowledge_base/notes/landmark-attention.md``) with
  its instruction preamble omitted: only the filler, the needle (a short passkey sentence
  buried in the filler at a chosen depth) and the question are used. It probes
  retrieval over a long context, and length-extension work reuses it.

:class:`MQARBatches` wraps :func:`make_mqar` as a training and validation batch source, so
the training loop can learn MQAR directly (Zoology-style recall training).

Neither generator touches the network. The passkey builder takes the tokenizer as an
argument (pass :func:`attnlab.data.tokenizer.gpt2_encoder` for real runs).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import torch
from torch import Tensor

IGNORE_INDEX = -100
"""Label value that cross-entropy skips: every position except the answer positions."""

FILLER_SENTENCES = (
    "The grass is green. ",
    "The sky is blue. ",
    "The sun is yellow. ",
    "Here we go. ",
    "There and back again. ",
)
"""The filler paragraph ('The grass is green. ... There and back again. ') by sentence."""

NEEDLE_TEMPLATE = "The pass key is {passkey}. Remember it. {passkey} is the pass key. "
QUESTION = "What is the pass key? The pass key is"


def make_mqar(
    n_examples: int, seq_len: int, n_kv_pairs: int, vocab_size: int, seed: int
) -> tuple[Tensor, Tensor]:
    """Build ``(inputs, targets)``, both ``int64`` of shape ``[n_examples, seq_len]``.

    Layout of one row (``n`` is ``n_kv_pairs``)::

        positions 0 .. 2n-1   k1 v1 k2 v2 ... kn vn       the bindings
        positions 2n ..       0 .. key_i value_i .. 0     each key asked once, at a pair slot

    Keys come from ``[1, vocab_size // 2)`` and are distinct within a row; values come from
    ``[vocab_size // 2, vocab_size)`` (they may repeat). Query ``i`` sits at position
    ``p = 2n + 2j`` with ``j`` drawn without replacement from
    ``[0, (seq_len - 2n) // 2)``, so query pairs ``(p, p + 1)`` never overlap and there are
    exactly ``n`` labels per row. ``inputs[p]`` is the key and ``inputs[p + 1]`` its value;
    every other position is 0. ``targets[p]`` is that value (the next-token prediction made
    at the key) and every other position is ``-100``.
    """
    half = vocab_size // 2
    if n_kv_pairs < 1:
        raise ValueError(f"n_kv_pairs must be at least 1, got {n_kv_pairs}")
    if n_kv_pairs > half - 1:
        raise ValueError(
            f"n_kv_pairs={n_kv_pairs} needs that many distinct keys, "
            f"but vocab_size={vocab_size} leaves only {half - 1}"
        )
    if seq_len < 4 * n_kv_pairs:
        raise ValueError(
            f"seq_len={seq_len} is too short for n_kv_pairs={n_kv_pairs}: "
            f"need seq_len >= {4 * n_kv_pairs} (a context block and a query block of equal size)"
        )

    gen = torch.Generator().manual_seed(seed)
    n_slots = (seq_len - 2 * n_kv_pairs) // 2
    inputs = torch.zeros(n_examples, seq_len, dtype=torch.int64)
    targets = torch.full((n_examples, seq_len), IGNORE_INDEX, dtype=torch.int64)
    for row in range(n_examples):
        keys = 1 + torch.randperm(half - 1, generator=gen)[:n_kv_pairs]
        values = half + torch.randint(vocab_size - half, (n_kv_pairs,), generator=gen)
        slots = torch.randperm(n_slots, generator=gen)[:n_kv_pairs]
        inputs[row, 0 : 2 * n_kv_pairs : 2] = keys
        inputs[row, 1 : 2 * n_kv_pairs : 2] = values
        query_pos = 2 * n_kv_pairs + 2 * slots
        inputs[row, query_pos] = keys
        inputs[row, query_pos + 1] = values
        targets[row, query_pos] = values
    return inputs, targets


def make_passkey(
    encode: Callable[[str], list[int]], n_tokens: int, depth: float, passkey: int
) -> tuple[list[int], str]:
    """Build one passkey-retrieval prompt; returns ``(token_ids, expected_answer)``.

    The prompt is filler sentences, with the needle
    ``"The pass key is {passkey}. Remember it. {passkey} is the pass key. "`` inserted at a
    filler sentence boundary, then the suffix ``"What is the pass key? The pass key is"``.
    The expected answer is ``f" {passkey}"`` (leading space included, as the model would
    continue after "is").

    ``depth`` in ``[0, 1]`` is the needle's start position as a fraction of the whole
    prompt; the boundary nearest that fraction is used. Filler is added until the next
    sentence would overshoot, so the length lies in ``(n_tokens - s, n_tokens]`` with ``s``
    the longest filler sentence. Each piece is encoded separately so the needle's position
    in tokens is exact. Nothing is sampled, so there is no seed.
    """
    if not 0.0 <= depth <= 1.0:
        raise ValueError(f"depth must be in [0, 1], got {depth}")
    sentences = [encode(s) for s in FILLER_SENTENCES]
    needle = encode(NEEDLE_TEMPLATE.format(passkey=passkey))
    question = encode(QUESTION)
    budget = n_tokens - len(needle) - len(question)
    if budget < max(len(s) for s in sentences):
        raise ValueError(
            f"n_tokens={n_tokens} is too small: the needle and question take "
            f"{len(needle) + len(question)} tokens and leave no room for filler"
        )

    filler: list[list[int]] = []
    used = 0
    while used + len(sentences[len(filler) % len(sentences)]) <= budget:
        sentence = sentences[len(filler) % len(sentences)]
        filler.append(sentence)
        used += len(sentence)

    # Boundary b puts the needle after b filler sentences; its start is the tokens before it.
    total = used + len(needle) + len(question)
    starts = [0]
    for sentence in filler:
        starts.append(starts[-1] + len(sentence))
    best = min(range(len(starts)), key=lambda b: abs(starts[b] / total - depth))

    ids = [t for s in filler[:best] for t in s] + needle
    ids += [t for s in filler[best:] for t in s] + question
    return ids, f" {passkey}"


_TRAIN, _VAL = 0, 1


def _stream_seed(seed: int, domain: int, index: int) -> int:
    """A 64-bit generator seed for example batch ``index`` of stream ``domain`` (0 train, 1 val).

    The low 63 bits are a hash of ``(seed, domain, index)`` (so neighbouring indices are
    unrelated); the top bit is ``domain``. Training seeds are therefore all below ``2**63`` and
    validation seeds all at or above it: the two streams can never share a seed, whatever the
    run seed and however many steps. Within a stream, distinct indices collide only by chance
    at the 63-bit level.
    """
    if domain not in (_TRAIN, _VAL):
        raise ValueError(f"domain must be 0 (train) or 1 (val), got {domain}")
    state = np.random.SeedSequence([seed, domain, index]).generate_state(2, dtype=np.uint32)
    low63 = (int(state[0]) << 31) | (int(state[1]) >> 1)
    return (domain << 63) | low63


class MQARBatches:
    """Training and validation batches of synthetic MQAR, as the training loop consumes them.

    It has the same two methods as :class:`~attnlab.data.loader.TokenShardLoader`, so the loop
    does not care which one it is given. Every batch is a pure function of ``(seed, step)``:
    batch ``step`` of training is ``make_mqar(..., seed=_stream_seed(seed, 0, step))``, so a run
    resumed at step 700 sees the batch it would have seen without the interruption, and runs
    that differ only in the mechanism see identical examples. Validation batch ``i`` uses
    ``_stream_seed(seed, 1, i)``, a stream whose seeds can never equal training's (the stream
    is the seed's top bit, see :func:`_stream_seed`), and is the same on every call. Examples
    are random, so the validation set is a fixed sample of the same task, not held-out text.

    Args:
        batch_size: Examples per batch.
        seq_len: Tokens per example (the model sees all of them as input).
        n_kv_pairs: Key-value pairs per example; see :func:`make_mqar` for the layout.
        vocab_size: Size of the model's vocabulary (keys and values are drawn from it).
        seed: Seed of both streams.

    Raises:
        ValueError: ``batch_size`` is below 1, or ``seq_len``, ``n_kv_pairs`` and
            ``vocab_size`` do not fit together (see :func:`make_mqar`). Checked here, by
            building one example, so a bad configuration fails before any training.
    """

    def __init__(
        self, batch_size: int, seq_len: int, n_kv_pairs: int, vocab_size: int, seed: int
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        make_mqar(1, seq_len, n_kv_pairs, vocab_size, seed=0)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.n_kv_pairs = n_kv_pairs
        self.vocab_size = vocab_size
        self.seed = seed

    def batch(self, step: int) -> tuple[Tensor, Tensor]:
        """Training batch ``step``: ``(inputs, targets)``, int64 ``[batch_size, seq_len]``.

        ``targets`` is ``-100`` except at the answer positions (the next token the model must
        predict at each queried key).
        """
        return make_mqar(
            self.batch_size,
            self.seq_len,
            self.n_kv_pairs,
            self.vocab_size,
            seed=_stream_seed(self.seed, 0, step),
        )

    def val_batches(self, max_batches: int | None) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield ``max_batches`` fixed validation batches (the stream is endless, so a bound
        is required).

        Raises:
            ValueError: ``max_batches`` is ``None``.
        """
        if max_batches is None:
            raise ValueError("max_batches is required: the MQAR validation stream is unbounded")
        for i in range(max_batches):
            yield make_mqar(
                self.batch_size,
                self.seq_len,
                self.n_kv_pairs,
                self.vocab_size,
                seed=_stream_seed(self.seed, 1, i),
            )
