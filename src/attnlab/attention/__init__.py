"""Attention mechanisms.

Each variant lives in its own module and exposes a ``torch.nn.Module`` with a shared
forward signature, so the GPT harness in :mod:`attnlab.models` can swap them freely.
A variant is only added together with a reference implementation, an equivalence test
and a primary-source citation (see CONTRIBUTING.md).
"""
