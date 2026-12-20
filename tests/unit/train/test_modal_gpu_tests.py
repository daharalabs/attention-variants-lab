"""Tests for the pass check in ``scripts/modal_gpu_tests.py``, with ``modal`` replaced by a mock.

Only :func:`junit_problem` is tested: it decides whether a pytest run on the GPU counts as a
pass. An all-skipped run exits 0 in pytest, so it must not count.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "modal_gpu_tests.py"


@pytest.fixture
def gpu_tests_script(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, "modal", mock.MagicMock())
    spec = importlib.util.spec_from_file_location("modal_gpu_tests", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(tests: int, skipped: int, failures: int = 0) -> str:
    suite = f'<testsuite name="pytest" tests="{tests}" skipped="{skipped}" failures="{failures}"/>'
    return f"<testsuites>{suite}</testsuites>"


def test_all_ran_and_passed_is_a_pass(gpu_tests_script: types.ModuleType) -> None:
    assert gpu_tests_script.junit_problem(_report(tests=9, skipped=0)) is None


def test_any_skipped_is_not_a_pass(gpu_tests_script: types.ModuleType) -> None:
    problem = gpu_tests_script.junit_problem(_report(tests=9, skipped=9))
    assert problem == "9 of 9 tests were skipped, so they did not run"


def test_nothing_collected_is_not_a_pass(gpu_tests_script: types.ModuleType) -> None:
    assert gpu_tests_script.junit_problem(_report(tests=0, skipped=0)) == "no test was collected"


def test_a_bare_testsuite_root_is_read(gpu_tests_script: types.ModuleType) -> None:
    bare = '<testsuite name="pytest" tests="2" skipped="1"/>'
    assert gpu_tests_script.junit_problem(bare) == "1 of 2 tests were skipped, so they did not run"
