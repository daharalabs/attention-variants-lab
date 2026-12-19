"""Attention mechanisms: 21 token mixers, each registered under a name a config can use.

Each variant lives in its own module and is an ``nn.Module`` with the shared forward signature
of :class:`~attnlab.attention.base.Mixer`, so the decoder in :mod:`attnlab.models` can swap
them freely. A variant is only added together with a reference implementation, an equivalence
test and a primary-source citation (see CONTRIBUTING.md). Importing this package imports every
mixer module, which registers it.

Softmax attention and its key/value-sharing variants (:mod:`~attnlab.attention.mha`):
``mha``, ``gqa``, ``mqa``. Latent compression: ``mla`` (:mod:`~attnlab.attention.mla`).

Restricted reads, fixed patterns: ``sliding_window``, ``sliding_window_sink``
(:mod:`~attnlab.attention.sliding_window`), ``streaming_sink``
(:mod:`~attnlab.attention.streaming_sink`), ``sparse_strided``, ``sparse_fixed``
(:mod:`~attnlab.attention.sparse_transformer`).

Restricted reads, content-chosen: ``topk`` (:mod:`~attnlab.attention.topk`), ``moba``
(:mod:`~attnlab.attention.moba`), ``dsa`` (:mod:`~attnlab.attention.dsa`), ``nsa``
(:mod:`~attnlab.attention.nsa`), ``csa`` (:mod:`~attnlab.attention.csa`).

Softmax with a changed output or score: ``gated_attention``
(:mod:`~attnlab.attention.gated_attention`), ``diff`` (:mod:`~attnlab.attention.differential`).

Fixed-size state (linear attention and delta rule): ``linear`` (:mod:`~attnlab.attention.linear`),
``gla`` (:mod:`~attnlab.attention.gla`), ``deltanet`` (:mod:`~attnlab.attention.deltanet`),
``gated_deltanet`` (:mod:`~attnlab.attention.gated_deltanet`), ``kda``
(:mod:`~attnlab.attention.kda`).
"""

from attnlab.attention import (  # noqa: F401
    base,
    cache,
    core,
    csa,
    deltanet,
    differential,
    dsa,
    gated_attention,
    gated_deltanet,
    gla,
    kda,
    linear,
    mha,
    mla,
    moba,
    nsa,
    registry,
    sliding_window,
    sparse_transformer,
    streaming_sink,
    topk,
)
