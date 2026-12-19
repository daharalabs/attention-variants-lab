"""Integration: the real knowledge-base registry validates cleanly (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from attnlab.kb.registry import load_registry

REGISTRY_DIR = Path(__file__).resolve().parents[2] / "knowledge_base" / "registry"


@pytest.mark.integration
@pytest.mark.skipif(not REGISTRY_DIR.is_dir(), reason="knowledge_base/registry is absent")
def test_real_registry_has_no_validation_errors() -> None:
    entries = load_registry(REGISTRY_DIR)
    assert entries, "registry is empty"
    assert len({e.slug for e in entries}) == len(entries)
