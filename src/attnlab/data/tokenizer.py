"""GPT-2 byte-pair tokenizer wrapper.

The lab trains every variant on the same GPT-2 vocabulary so that losses are comparable and
the embedding table (tied with the output head) has the same size in every run. Token ids
fit in ``uint16`` (the vocabulary has 50,257 entries), which halves the size of the shards
on disk compared with ``int32``.

``tiktoken`` downloads the BPE merge files on first use and caches them (set
``TIKTOKEN_CACHE_DIR`` to choose where), so :func:`gpt2_encoder` is the only function in
this package that may touch the network.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import numpy as np

EOT_ID = 50256
"""``<|endoftext|>``: appended after every document so the model sees where one ends."""

VOCAB_SIZE = 50257


def gpt2_encoder() -> Callable[[str], list[int]]:
    """Return a function mapping text to GPT-2 token ids.

    Uses ``encode_ordinary``, which treats special-token strings such as ``<|endoftext|>`` in
    the text as ordinary characters instead of raising or emitting :data:`EOT_ID`. Document
    boundaries are added explicitly by :func:`encode_documents`.
    """
    import tiktoken

    return tiktoken.get_encoding("gpt2").encode_ordinary


def encode_documents(
    docs: Iterable[str], encode: Callable[[str], list[int]]
) -> Iterator[np.ndarray]:
    """Yield one ``uint16`` array per document: its token ids followed by :data:`EOT_ID`."""
    for doc in docs:
        yield np.array([*encode(doc), EOT_ID], dtype=np.uint16)
