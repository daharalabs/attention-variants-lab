"""Positional schemes: NoPE, RoPE, sinusoidal, learned, ALiBi, T5 relative bias and Shaw.

Schemes are kept separate from the attention modules so any pairing can be tested and
compared in isolation.

Importing this package imports every scheme module, which registers it.
"""

from attnlab.positional import (  # noqa: F401
    alibi,
    base,
    learned,
    registry,
    rope,
    shaw,
    sinusoidal,
    t5_bias,
)
