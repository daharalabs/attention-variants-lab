"""Import smoke tests: every subpackage imports and the version is exposed."""

from __future__ import annotations

import importlib
import re

import pytest

import attnlab

SUBPACKAGES = ["attention", "positional", "models", "data", "train", "eval", "bench", "utils"]


@pytest.mark.unit
def test_version_is_semver() -> None:
    assert attnlab.__version__ == "0.1.0"
    assert re.fullmatch(r"\d+\.\d+\.\d+", attnlab.__version__)


@pytest.mark.unit
@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports_and_is_documented(name: str) -> None:
    module = importlib.import_module(f"attnlab.{name}")
    assert module.__doc__, f"attnlab.{name} needs a module docstring"
