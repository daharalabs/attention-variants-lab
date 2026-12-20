"""Run the ``gpu``-marked tests on one Modal GPU (issue #29: the flash-linear-attention checks).

CI and the development Mac have no CUDA device, so ``tests/unit/attention/test_fla_equivalence.py``
is skipped everywhere else. This script builds an image with the ``gpu`` extra
(``flash-linear-attention``, pinned in ``uv.lock``) and the dev group (pytest), copies the test
tree and ``pyproject.toml`` (for the markers and pytest options), and runs ``pytest -m gpu``
on one H100. The full pytest output comes back and is printed; the launcher exits with pytest's
status.

Cost: one attempt, never retried, at most ``TIMEOUT_S`` (10 min x 0.001192 USD/s, about 0.72 USD).
A healthy run takes a minute or two. Like every paid run, it waits for the owner's approval.

From the repository root::

    uv run --extra modal modal run scripts/modal_gpu_tests.py
"""

import subprocess
import sys

import modal

GPU = "H100"
TIMEOUT_S = 10 * 60
REPO = "/root/repo"

app = modal.App("attnlab-gpu-tests")

# The locked dependencies with the gpu extra and the dev group, then the package and the tests.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extra_options="--extra gpu")
    .add_local_python_source("attnlab")
    .add_local_file("pyproject.toml", f"{REPO}/pyproject.toml")
    .add_local_dir("tests", f"{REPO}/tests")
)


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_S, retries=0)
def gpu_tests(pytest_args: list[str]) -> tuple[int, str]:
    """Run pytest in the copied repository; return its exit status and its full output."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *pytest_args],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


@app.local_entrypoint()
def main(target: str = "tests", marker: str = "gpu") -> None:
    """Run ``pytest -m <marker> <target>`` remotely; print the output and exit with its status."""
    status, output = gpu_tests.remote(["-m", marker, "-v", "-p", "no:cacheprovider", target])
    print(output)
    if status != 0:
        raise SystemExit(status)
