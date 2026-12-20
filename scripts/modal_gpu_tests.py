"""Run the ``gpu``-marked tests on one Modal GPU (issue #29: the flash-linear-attention checks).

CI and the development Mac have no CUDA device, so ``tests/unit/attention/test_fla_equivalence.py``
is skipped everywhere else. This script builds an image with the ``gpu`` extra
(``flash-linear-attention``, pinned in ``uv.lock``) and the dev group (pytest), copies the test
tree and ``pyproject.toml`` (for the markers and pytest options), and runs pytest on that file
on one H100. The full pytest output comes back and is printed; the launcher exits non-zero
unless every collected test ran and passed.

Why only that file by default: a few other test modules load files from ``scripts/`` when they
are imported, and those are not copied, so collecting all of ``tests/`` would fail before any
GPU test ran. ``tests/conftest.py`` is still loaded, because it sits above the file.

A pass must mean the tests ran. ``tests/conftest.py`` skips every ``gpu`` test when CUDA is not
visible, and pytest exits 0 when everything is skipped. So the remote function first requires
``torch.cuda.is_available()``, then reads pytest's JUnit report and fails the run if no test was
collected or any test was skipped.

Cost: one attempt, never retried, at most ``TIMEOUT_S`` of H100 time (15 min x 0.001192 USD/s,
about 1.07 USD). That bound leaves out building the image (a CPU step that downloads the CUDA
build of torch), container start-up and Modal's CPU and memory charges. Triton compiles each
kernel on first use: the first run (2026-12-20) took 8 minutes of pytest time. Like every
paid run, it waits for the owner's approval.

From the repository root::

    uv run --extra modal modal run scripts/modal_gpu_tests.py
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import modal

GPU = "H100"
TIMEOUT_S = 15 * 60
REPO = "/root/repo"
FLA_TESTS = "tests/unit/attention/test_fla_equivalence.py"
JUNIT = "/tmp/gpu-tests.xml"

app = modal.App("attnlab-gpu-tests")

# The locked dependencies with the gpu extra and the dev group, then the package and the tests.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extra_options="--extra gpu")
    .add_local_python_source("attnlab")
    .add_local_file("pyproject.toml", f"{REPO}/pyproject.toml")
    .add_local_dir("tests", f"{REPO}/tests", ignore=["**/__pycache__"])
)


def junit_problem(report_xml: str) -> str | None:
    """Why a JUnit report does not show a real pass (none collected, or any skipped), or None."""
    root = ET.fromstring(report_xml)
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tests = sum(int(s.get("tests", 0)) for s in suites)
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    if tests == 0:
        return "no test was collected"
    if skipped:
        return f"{skipped} of {tests} tests were skipped, so they did not run"
    return None


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_S, retries=0)
def gpu_tests(pytest_args: list[str]) -> tuple[int, str]:
    """Run pytest in the copied repository; return a status (0 only for a real pass) and output."""
    import torch

    if not torch.cuda.is_available():
        return 1, f"CUDA is not available in the container (torch {torch.__version__})\n"
    env = {**os.environ, "PYTHONPATH": "/root"}  # where add_local_python_source puts attnlab
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *pytest_args, f"--junitxml={JUNIT}"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    output = f"torch {torch.__version__}, {torch.cuda.get_device_name()}\n"
    output += proc.stdout + proc.stderr
    if proc.returncode != 0:
        return proc.returncode, output
    try:
        with open(JUNIT, encoding="utf-8") as handle:
            problem = junit_problem(handle.read())
    except (OSError, ET.ParseError) as exc:
        problem = f"could not read the JUnit report: {exc}"
    if problem:
        return 1, output + f"\nnot a pass: {problem}\n"
    return 0, output


@app.local_entrypoint()
def main(target: str = FLA_TESTS, marker: str = "gpu") -> None:
    """Run ``pytest -m <marker> <target>`` remotely; print the output and exit with its status."""
    status, output = gpu_tests.remote(["-m", marker, "-v", "-rs", "-p", "no:cacheprovider", target])
    print(output)
    if status != 0:
        raise SystemExit(status)
