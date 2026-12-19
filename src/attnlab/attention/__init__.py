"""Attention mechanisms.

Each variant lives in its own module and exposes a ``torch.nn.Module`` with a shared
forward signature, so the GPT harness in :mod:`attnlab.models` can swap them freely.
A variant is only added together with a reference implementation, an equivalence test
and a primary-source citation (see CONTRIBUTING.md).

Importing this package imports every mixer module, which registers it; mixer modules are
added to the list below as they land.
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
