"""Tests for the synthetic MQAR and passkey task generators."""

from __future__ import annotations

import pytest
import torch

from attnlab.data.synthetic import (
    FILLER_SENTENCES,
    MQARBatches,
    _stream_seed,
    make_mqar,
    make_passkey,
)

pytestmark = pytest.mark.unit

VOCAB = 64
FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
)
SUFFIX = "What is the pass key? The pass key is"


def _encode(text: str) -> list[int]:
    """Fake character-level encoder: no network, and ids decode back with ``chr``."""
    return [ord(c) for c in text]


def _decode(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


def test_mqar_shapes_and_label_mask():
    n_kv = 5
    inputs, targets = make_mqar(n_examples=7, seq_len=40, n_kv_pairs=n_kv, vocab_size=VOCAB, seed=0)
    assert inputs.shape == targets.shape == (7, 40)
    assert inputs.dtype == targets.dtype == torch.int64
    labelled = targets != -100
    assert (labelled.sum(dim=1) == n_kv).all()
    # Keys live in [1, V/2), values in [V/2, V): the context block alternates them.
    context = inputs[:, : 2 * n_kv]
    assert ((context[:, 0::2] >= 1) & (context[:, 0::2] < VOCAB // 2)).all()
    assert ((context[:, 1::2] >= VOCAB // 2) & (context[:, 1::2] < VOCAB)).all()
    # Keys are distinct within an example.
    for row in context[:, 0::2]:
        assert row.unique().numel() == n_kv


def test_mqar_label_is_bound_value():
    n_kv = 6
    inputs, targets = make_mqar(
        n_examples=20, seq_len=48, n_kv_pairs=n_kv, vocab_size=VOCAB, seed=3
    )
    for row_in, row_tg in zip(inputs, targets, strict=True):
        bound = {int(row_in[2 * i]): int(row_in[2 * i + 1]) for i in range(n_kv)}
        positions = (row_tg != -100).nonzero().flatten().tolist()
        assert len(positions) == n_kv
        for p in positions:
            assert int(row_tg[p]) == bound[int(row_in[p])]
            # The query is followed by its answer in the inputs, so the model is trained
            # on the same sequence it would see if it had answered correctly.
            assert int(row_in[p + 1]) == int(row_tg[p])
        # Every key is queried exactly once.
        assert sorted(int(row_in[p]) for p in positions) == sorted(bound)
        # Everything outside the context block and the query pairs is padding (0).
        used = set(range(2 * n_kv)) | {q for p in positions for q in (p, p + 1)}
        assert all(int(row_in[i]) == 0 for i in range(row_in.numel()) if i not in used)


def test_mqar_deterministic_by_seed():
    a = make_mqar(4, 32, 4, VOCAB, seed=11)
    b = make_mqar(4, 32, 4, VOCAB, seed=11)
    c = make_mqar(4, 32, 4, VOCAB, seed=12)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], c[0])


def test_mqar_query_pairs_do_not_overlap():
    n_kv = 8
    for seed in range(25):
        _, targets = make_mqar(10, 4 * n_kv, n_kv, VOCAB, seed=seed)
        for row in targets:
            ps = (row != -100).nonzero().flatten().tolist()
            covered = [q for p in ps for q in (p, p + 1)]
            assert len(set(covered)) == 2 * n_kv  # all distinct: pairs never share a position
            assert min(covered) >= 2 * n_kv  # and all sit outside the context block
            assert max(covered) < 4 * n_kv


def test_mqar_rejects_too_short():
    with pytest.raises(ValueError, match="seq_len"):
        make_mqar(2, 4 * 5 - 1, 5, VOCAB, seed=0)
    with pytest.raises(ValueError, match="n_kv_pairs"):
        make_mqar(2, 4 * 40, VOCAB // 2, VOCAB, seed=0)
    # The boundary values are accepted.
    make_mqar(2, 4 * (VOCAB // 2 - 1), VOCAB // 2 - 1, VOCAB, seed=0)


@pytest.mark.parametrize("depth", [0.0, 0.1, 0.5, 0.9])
def test_passkey_contains_needle_at_depth(depth: float):
    ids, answer = make_passkey(_encode, n_tokens=3000, depth=depth, passkey=48213)
    text = _decode(ids)
    needle = "The pass key is 48213. Remember it. 48213 is the pass key. "
    start = text.find(needle)
    assert start >= 0
    assert text.count(needle) == 1
    assert abs(start / len(ids) - depth) <= 0.05
    # The needle starts at a filler sentence boundary.
    assert start == 0 or text[:start].endswith(". ")
    assert text.endswith(SUFFIX)
    assert answer == " 48213"


def test_passkey_filler_is_the_pinned_paragraph():
    assert "".join(FILLER_SENTENCES) == FILLER


def test_passkey_length_close_to_target():
    longest_sentence = max(len(s) + 1 for s in FILLER.split(". ") if s)
    for n in (500, 1234, 4096):
        ids, _ = make_passkey(_encode, n_tokens=n, depth=0.5, passkey=7)
        assert n - longest_sentence < len(ids) <= n
    # Deterministic: nothing is sampled.
    assert make_passkey(_encode, 800, 0.3, 7) == make_passkey(_encode, 800, 0.3, 7)


def test_passkey_rejects_bad_arguments():
    with pytest.raises(ValueError, match="depth"):
        make_passkey(_encode, 500, 1.5, 1)
    with pytest.raises(ValueError, match="n_tokens"):
        make_passkey(_encode, 50, 0.5, 1)


def _source(seed: int = 5) -> MQARBatches:
    return MQARBatches(batch_size=4, seq_len=32, n_kv_pairs=4, vocab_size=VOCAB, seed=seed)


def test_mqar_batches_are_a_pure_function_of_seed_and_step():
    a, b = _source(), _source()
    x1, y1 = a.batch(7)
    x2, y2 = b.batch(7)
    assert x1.shape == y1.shape == (4, 32)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    # Asking for other steps in between changes nothing: no hidden state.
    a.batch(0)
    a.batch(8)
    assert torch.equal(a.batch(7)[0], x1)
    assert not torch.equal(a.batch(8)[0], x1)  # another step
    assert not torch.equal(_source(seed=6).batch(7)[0], x1)  # another seed


def test_mqar_val_differs_from_train_and_is_fixed():
    src = _source()
    first = list(src.val_batches(2))
    second = list(src.val_batches(2))
    assert len(first) == len(second) == 2
    for (x1, y1), (x2, y2) in zip(first, second, strict=True):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert not torch.equal(first[0][0], first[1][0])
    assert not torch.equal(first[0][0], src.batch(0)[0])  # val batch 0 is not train batch 0
    assert next(iter(src.val_batches(1)))[0].equal(first[0][0])  # a prefix of the same walk


def test_mqar_val_needs_a_bound():
    with pytest.raises(ValueError, match="max_batches"):
        list(_source().val_batches(None))


def test_mqar_batches_validate_their_arguments_at_construction():
    with pytest.raises(ValueError, match="seq_len"):
        MQARBatches(batch_size=2, seq_len=8, n_kv_pairs=4, vocab_size=VOCAB, seed=0)
    with pytest.raises(ValueError, match="batch_size"):
        MQARBatches(batch_size=0, seq_len=32, n_kv_pairs=4, vocab_size=VOCAB, seed=0)


def test_train_and_val_seed_streams_cannot_coincide():
    for seed in (0, 1, 2**31, 2**40 + 7):
        train = [_stream_seed(seed, 0, i) for i in range(500)]
        val = [_stream_seed(seed, 1, i) for i in range(500)]
        assert max(train) < 2**63 <= min(val)  # the domain is the top bit: no overlap, ever
        assert max(val) < 2**64
        assert len(set(train)) == len(set(val)) == 500
    assert _stream_seed(3, 0, 9) == _stream_seed(3, 0, 9)  # deterministic
    with pytest.raises(ValueError, match="domain"):
        _stream_seed(3, 2, 0)
    # make_mqar accepts the full 64-bit range (torch.Generator.manual_seed does)
    make_mqar(1, 16, 2, VOCAB, seed=_stream_seed(0, 1, 0))
