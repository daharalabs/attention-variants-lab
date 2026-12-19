"""The one test that needs the network: tiktoken downloads the GPT-2 BPE files on first use.

CI caches them (``TIKTOKEN_CACHE_DIR``), so the download happens at most once per cache key.
"""

from __future__ import annotations

import pytest

from attnlab.data.tokenizer import gpt2_encoder

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_gpt2_known_ids() -> None:
    assert gpt2_encoder()("hello world") == [31373, 995]
