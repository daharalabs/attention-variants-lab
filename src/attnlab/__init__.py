"""attnlab: from-scratch PyTorch implementations of attention mechanisms.

The package is organised by concern:

- ``attnlab.attention``: attention mechanisms (MHA, MQA, GQA, MLA, sparse, linear, DeltaNet, ...).
- ``attnlab.positional``: positional schemes (learned, sinusoidal, RoPE, ALiBi, NTK, YaRN, DroPE).
- ``attnlab.models``: a small GPT-style language model that accepts any attention module.
- ``attnlab.data``: tokenisation and dataset loading for the experiments.
- ``attnlab.train``: the training loop, optimiser setup and checkpointing.
- ``attnlab.eval``: perplexity, long-context and retrieval evaluations.
- ``attnlab.bench``: speed and memory benchmarks.
- ``attnlab.utils``: shared helpers such as seeding.
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
