"""Tests for ``scripts/modal_train.py`` against a fake ``modal`` package.

The real ``modal`` is never imported here: a fixture installs a stand-in whose ``.remote(...)``
calls the function in this process, on the CPU, so no test can start a container or spend
money. What is checked is the launcher's own logic: the refusals that cost nothing, the
overrides that put every path on the volume, the arguments that stay identical across a retry,
and the calibration report.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from attnlab.train.loop import DivergedError
from attnlab.train.results import validate_run_result

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "modal_train.py"
SMOKE = str(ROOT / "configs" / "smoke.yaml")
FIXTURE = ROOT / "tests" / "fixtures" / "tiny_corpus"
SMALL_RUN = "train.max_steps=4 train.eval_every=2 train.checkpoint_every=2"


class FakeVolume:
    """Counts ``commit()`` calls, as the real volume persists its writes on each."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1


class FakeImage:
    """Every builder method returns the image and records the call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Callable[..., FakeImage]:
        def method(*args: Any, **kwargs: Any) -> FakeImage:
            self.calls.append((name, args, kwargs))
            return self

        return method


class FakeFunction:
    """What ``@app.function`` returns: ``.remote(...)`` runs the function in this process."""

    def __init__(self, fn: Callable[..., Any], options: dict[str, Any]) -> None:
        self.fn = fn
        self.options = options
        self.remote_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        self.remote_calls.append((args, kwargs))
        return self.fn(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


class FakeApp:
    def __init__(self, name: str) -> None:
        self.name = name
        self.functions: list[FakeFunction] = []

    def function(self, **options: Any) -> Callable[[Callable[..., Any]], FakeFunction]:
        def decorate(fn: Callable[..., Any]) -> FakeFunction:
            wrapped = FakeFunction(fn, options)
            self.functions.append(wrapped)
            return wrapped

        return decorate

    def local_entrypoint(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        return lambda fn: fn


class FakeRetries:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _fake_modal() -> types.ModuleType:
    fake = types.ModuleType("modal")
    fake.App = FakeApp  # type: ignore[attr-defined]
    fake.Retries = FakeRetries  # type: ignore[attr-defined]
    fake.Image = types.SimpleNamespace(debian_slim=lambda **kw: _first_image_call(kw))  # type: ignore[attr-defined]
    fake.Volume = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_name=lambda name, **kw: FakeVolume(name)
    )
    return fake


def _first_image_call(kwargs: dict[str, Any]) -> FakeImage:
    image = FakeImage()
    image.calls.append(("debian_slim", (), kwargs))
    return image


@pytest.fixture
def modal_train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The script, loaded against the fake ``modal``, with its volume mount under ``tmp_path``."""
    monkeypatch.setitem(sys.modules, "modal", _fake_modal())
    spec = importlib.util.spec_from_file_location("modal_train", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "modal_train", module)
    spec.loader.exec_module(module)

    mount = tmp_path / "vol"
    shutil.copytree(FIXTURE, mount / "data" / "tiny_corpus")
    monkeypatch.setattr(module, "MOUNT", str(mount))
    monkeypatch.setattr(module, "REMOTE_DEVICE", "cpu")
    monkeypatch.setattr(module, "git_info", lambda *a, **k: {"commit": "c0ffee", "dirty": False})
    return module


def _launch(module: types.ModuleType, tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "config": SMOKE,
        "data": "tiny_corpus",
        "overrides": SMALL_RUN,
        "results_root": str(tmp_path),
    }
    args.update(kwargs)
    result: dict[str, Any] = module.main(**args)
    return result


def _remote(module: types.ModuleType) -> FakeFunction:
    function: FakeFunction = module.train_remote
    return function


def test_function_asks_for_one_h100_and_the_volume(modal_train: types.ModuleType) -> None:
    options = _remote(modal_train).options
    assert options["gpu"] == "H100"
    (mount, volume) = next(iter(options["volumes"].items()))
    assert mount == "/vol"
    assert isinstance(volume, FakeVolume)
    assert volume is modal_train.volume
    assert volume.name == "attnlab"
    assert modal_train.APP_NAME == "attnlab" and modal_train.GPU == "H100"


def test_training_is_bounded_to_90_minutes_and_two_retries(modal_train: types.ModuleType) -> None:
    options = _remote(modal_train).options
    assert options["timeout"] == 90 * 60
    assert isinstance(options["retries"], FakeRetries)
    assert options["retries"].kwargs == {"max_retries": 2, "initial_delay": 10.0}


def test_calibration_is_its_own_function_with_30_minutes_and_no_retry(
    modal_train: types.ModuleType,
) -> None:
    calibrate = modal_train.calibrate_remote
    assert calibrate is not modal_train.train_remote
    options = calibrate.options
    assert options["timeout"] == 30 * 60
    assert options["retries"] == 0
    assert options["gpu"] == "H100"
    assert options["volumes"] == {"/vol": modal_train.volume}


def test_worst_case_cost_of_a_launch_is_stated(modal_train: types.ModuleType) -> None:
    train, calibrate = _remote(modal_train).options, modal_train.calibrate_remote.options
    train_usd = modal_train.worst_case_usd(train["timeout"], train["retries"].kwargs["max_retries"])
    calibrate_usd = modal_train.worst_case_usd(calibrate["timeout"], calibrate["retries"])
    assert train_usd == pytest.approx(3 * 5400 * 0.001192)  # 4.5 h, about 19.3 USD
    assert calibrate_usd == pytest.approx(1800 * 0.001192)  # 0.5 h, about 2.1 USD
    assert 19.3 < train_usd < 19.4 and 2.1 < calibrate_usd < 2.2
    for text in ("4.5 h", "19.3 USD", "2.1 USD"):
        assert text in (modal_train.__doc__ or "")


def test_image_installs_the_locked_dependencies_and_the_package(
    modal_train: types.ModuleType,
) -> None:
    calls = _remote(modal_train).options["image"].calls
    assert [name for name, _, _ in calls] == ["debian_slim", "uv_sync", "add_local_python_source"]
    assert calls[0][2] == {"python_version": "3.12"}
    assert calls[2][1] == ("attnlab",)


def test_remote_overrides_put_every_path_on_the_volume(
    modal_train: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(modal_train, "REMOTE_DEVICE", "cuda")  # the fixture swaps in the cpu
    assert modal_train.remote_overrides("x", "/vol") == [
        "data.data_dir=/vol/data/x",
        "results_dir=/vol/results",
        "checkpoint_dir=/vol/checkpoints",
        "resume_from=latest",
        "train.device=cuda",
    ]


def test_end_to_end_on_cpu(modal_train: types.ModuleType, tmp_path: Path) -> None:
    _launch(modal_train, tmp_path)
    written = tmp_path / "results" / "smoke" / "smoke.json"
    obj = json.loads(written.read_text(encoding="utf-8"))
    validate_run_result(obj)
    assert obj["git_commit"] == "c0ffee"
    assert obj["remote_paths"] is True  # config and checkpoint name files on the volume
    assert obj["config"]["resume_from"] == "latest"
    mount = Path(modal_train.MOUNT)
    assert obj["config"]["checkpoint_dir"] == str(mount / "checkpoints")
    assert (mount / "results" / "smoke" / "smoke.json").is_file()
    assert (mount / "checkpoints" / "smoke" / "smoke" / "final.pt").is_file()
    # step_2 checkpoint, final checkpoint, end of the run
    assert modal_train.volume.commits == 3


def test_retry_gets_the_same_arguments_and_resumes_on_one_commit(
    modal_train: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preempted attempt, then the retry Modal makes with the very same arguments."""
    real_train = modal_train.train

    def preempted_after_step_2(cfg: Any, *, on_checkpoint: Callable[[Path], None], git: Any) -> Any:
        def stop(path: Path) -> None:
            on_checkpoint(path)
            if path.name == "step_2.pt":
                raise ConnectionAbortedError("container preempted")

        return real_train(cfg, on_checkpoint=stop, git=git)

    monkeypatch.setattr(modal_train, "train", preempted_after_step_2)
    with pytest.raises(ConnectionAbortedError):
        _launch(modal_train, tmp_path)
    monkeypatch.setattr(modal_train, "train", real_train)
    # the commit is the one handed in; the retry must never read git itself
    monkeypatch.setattr(
        "attnlab.train.loop.git_info", lambda *a, **k: pytest.fail("a retry read git itself")
    )
    remote = _remote(modal_train)
    first_args, _ = remote.remote_calls[0]
    # Modal re-runs the failed call with its original arguments
    obj = remote.remote(*first_args)

    validate_run_result(obj)
    assert obj["git_commit"] == "c0ffee"
    (resume,) = obj["resumes"]
    assert resume["step"] == 2 and resume["git_commit"] == "c0ffee"
    assert obj["metrics"]["tokens_seen"] == 4 * 8 * 64
    # the retry's checkpoint, results and pruning settings are the first attempt's, key for key
    config = obj["config"]
    mount = Path(modal_train.MOUNT)
    assert config["checkpoint_dir"] == str(mount / "checkpoints")
    assert config["results_dir"] == str(mount / "results")
    assert config["train"]["keep_last_checkpoints"] == 0


def test_every_attempt_is_given_the_same_overrides(
    modal_train: types.ModuleType, tmp_path: Path
) -> None:
    _launch(modal_train, tmp_path, overrides=SMALL_RUN + " train.keep_last_checkpoints=1")
    ((args, _),) = _remote(modal_train).remote_calls
    config_yaml, overrides, git = args
    assert "train.keep_last_checkpoints=1" in overrides
    assert overrides[-5:] == modal_train.remote_overrides("tiny_corpus", modal_train.MOUNT)
    assert git == {"commit": "c0ffee", "dirty": False}
    assert "experiment: smoke" in config_yaml


def test_calibrate_reports_throughput_and_cost(
    modal_train: types.ModuleType, tmp_path: Path
) -> None:
    report = _launch(
        modal_train,
        tmp_path,
        overrides="",
        calibrate=True,
        calibrate_steps=8,
        token_budget=1_000_000,
    )
    assert len(modal_train.calibrate_remote.remote_calls) == 1
    assert _remote(modal_train).remote_calls == []  # the calibration is never the training function
    assert report["mixer"] == "mha"
    assert report["tokens_per_s"] > 0
    assert report["projected"]["token_budget"] == 1_000_000
    assert report["projected"]["usd"] == pytest.approx(
        1_000_000 / report["tokens_per_s"] * 0.001192
    )
    assert report["softmax_impls"] == ["reference"]
    assert report["device_name"] is None  # the cpu stand-in
    assert report["excludes"] == [
        "container start-up",
        "evaluation",
        "checkpointing",
        "retries",
        "CPU/memory charges",
    ]
    # a calibration never lands where a table generator reads results/<experiment>/*.json
    written = tmp_path / "results" / "_calibration" / "smoke" / "smoke_calibrate.json"
    assert not (tmp_path / "results" / "smoke").exists()
    mount = Path(modal_train.MOUNT)
    assert (mount / "results" / "_calibration" / "smoke" / "smoke_calibrate.json").is_file()
    obj = json.loads(written.read_text(encoding="utf-8"))
    validate_run_result(obj)
    assert obj["remote_paths"] is True
    assert obj["run"] == "smoke_calibrate"
    assert obj["config"]["train"]["max_steps"] == 8
    assert obj["config"]["train"]["checkpoint_every"] == 0
    assert [h["step"] for h in obj["metrics"]["history"]] == [0, 2, 4, 6, 8]


def test_calibration_budget_defaults_to_the_configs_own(
    modal_train: types.ModuleType, tmp_path: Path
) -> None:
    # smoke.yaml: 40 updates x 1 micro-batch x 8 sequences x 64 tokens, not the shortened run's 8
    report = _launch(modal_train, tmp_path, overrides="", calibrate=True, calibrate_steps=8)
    assert report["projected"]["token_budget"] == 40 * 8 * 64


def test_dirty_tree_is_refused(
    modal_train: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        modal_train, "git_info", lambda *a, **k: {"commit": "c0ffee", "dirty": True}
    )
    with pytest.raises((SystemExit, ValueError), match="uncommitted"):
        _launch(modal_train, tmp_path)
    assert _remote(modal_train).remote_calls == []
    _launch(modal_train, tmp_path, allow_dirty=True)  # the explicit escape hatch
    assert len(_remote(modal_train).remote_calls) == 1


def test_unknown_commit_is_refused(
    modal_train: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        modal_train, "git_info", lambda *a, **k: {"commit": "unknown", "dirty": False}
    )
    with pytest.raises(ValueError, match="git"):
        _launch(modal_train, tmp_path)
    assert _remote(modal_train).remote_calls == []


def test_config_error_raises_before_the_remote_call(
    modal_train: types.ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=r"optim\.learning_rate"):
        _launch(modal_train, tmp_path, overrides="optim.learning_rate=1")
    assert _remote(modal_train).remote_calls == []


@pytest.mark.parametrize("every", [0, 40, 500])
def test_a_run_without_a_periodic_checkpoint_is_refused(
    modal_train: types.ModuleType, tmp_path: Path, every: int
) -> None:
    """With nothing to resume from, a retry would restart at step 0 and be paid for again."""
    with pytest.raises(ValueError, match=r"train\.checkpoint_every"):
        _launch(
            modal_train, tmp_path, overrides=f"train.max_steps=40 train.checkpoint_every={every}"
        )
    assert _remote(modal_train).remote_calls == []
    assert modal_train.calibrate_remote.remote_calls == []


def test_the_calibration_may_skip_periodic_checkpoints(
    modal_train: types.ModuleType, tmp_path: Path
) -> None:
    _launch(modal_train, tmp_path, overrides="", calibrate=True, calibrate_steps=8)
    assert len(modal_train.calibrate_remote.remote_calls) == 1


def test_local_init_from_is_refused(modal_train: types.ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="/vol"):
        _launch(modal_train, tmp_path, overrides="init_from=checkpoints/x.pt")
    with pytest.raises(ValueError, match="/vol"):  # a path that climbs back out of the mount
        _launch(modal_train, tmp_path, overrides=f"init_from={modal_train.MOUNT}/../x.pt")
    assert _remote(modal_train).remote_calls == []
    # a path on the volume passes the local check (the remote run then needs the file to exist)
    ok = f"init_from={modal_train.MOUNT}/checkpoints/x.pt"
    cfg = modal_train.check_launch(SMOKE, [ok, "train.checkpoint_every=10"], str(tmp_path))
    assert cfg.init_from == f"{modal_train.MOUNT}/checkpoints/x.pt"


def test_data_name_must_be_a_plain_directory_name(
    modal_train: types.ModuleType, tmp_path: Path
) -> None:
    for bad in ("../elsewhere", "a/b", ""):
        with pytest.raises(ValueError, match="data"):
            _launch(modal_train, tmp_path, data=bad)
    assert _remote(modal_train).remote_calls == []


def test_existing_local_result_is_not_overwritten(
    modal_train: types.ModuleType, tmp_path: Path
) -> None:
    existing = tmp_path / "results" / "smoke" / "smoke.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("precious", encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"smoke\.json"):
        _launch(modal_train, tmp_path)
    assert existing.read_text(encoding="utf-8") == "precious"
    assert _remote(modal_train).remote_calls == []  # refused before any spend


def _first_attempt_args(module: types.ModuleType) -> tuple[Any, ...]:
    ((args, _), *_) = _remote(module).remote_calls
    return tuple(args)


def test_a_diverged_run_is_returned_not_raised_so_modal_does_not_retry(
    modal_train: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def diverge(cfg: Any, **kwargs: Any) -> Any:
        raise DivergedError("train loss is nan at step 3: the run diverged", 3)

    monkeypatch.setattr(modal_train, "train", diverge)
    with pytest.raises(SystemExit) as info:
        _launch(modal_train, tmp_path)
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert "smoke/smoke failed at update 3" in err and "the run diverged" in err
    assert not (tmp_path / "results").exists()  # nothing saved locally
    # at the function level: a plain return value, so there is no exception for Modal to retry
    failure = _remote(modal_train).remote(*_first_attempt_args(modal_train))
    assert failure["status"] == "failed" and failure["step"] == 3
    assert failure["reason"].startswith("DivergedError:")


@pytest.mark.parametrize("error", [ValueError("config differs"), FileNotFoundError("no shards")])
def test_config_and_data_errors_are_returned_not_raised(
    modal_train: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    def refuse(cfg: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(modal_train, "train", refuse)
    with pytest.raises(SystemExit) as info:
        _launch(modal_train, tmp_path)
    assert info.value.code == 1
    failure = _remote(modal_train).remote(*_first_attempt_args(modal_train))
    assert failure == {
        "status": "failed",
        "reason": f"{type(error).__name__}: {error}",
        "step": None,
    }


def test_a_run_name_already_on_the_volume_is_a_failure_found_before_training(
    modal_train: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _launch(modal_train, tmp_path)  # the volume now holds results/smoke/smoke.json
    monkeypatch.setattr(
        modal_train, "train", lambda *a, **k: pytest.fail("trained over an existing result")
    )
    failure = _remote(modal_train).remote(*_first_attempt_args(modal_train))
    assert failure["status"] == "failed" and failure["step"] is None
    assert "already on the volume" in failure["reason"]
    # the launcher sees it too, when the local copy was moved away
    (tmp_path / "results" / "smoke" / "smoke.json").unlink()
    with pytest.raises(SystemExit) as info:
        _launch(modal_train, tmp_path)
    assert info.value.code == 1


@pytest.mark.parametrize(
    "error",
    [
        ConnectionAbortedError("container preempted"),
        RuntimeError("CUDA out of memory"),  # a RuntimeError, but not a divergence
        OSError("volume unavailable"),
    ],
)
def test_infrastructure_errors_still_propagate_so_modal_retries(
    modal_train: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    def broken(cfg: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(modal_train, "train", broken)
    with pytest.raises(type(error)):
        _launch(modal_train, tmp_path)
