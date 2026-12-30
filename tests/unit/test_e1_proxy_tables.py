"""``scripts/e1_proxy_tables.py``: the E1 proxy summary tables, on small fake result files.

The last two tests read the committed results: every file is a valid run result, and the
committed ``results/e1_proxy/SUMMARY.md`` is what the script makes of them.
"""

from __future__ import annotations

import importlib
import json
import math
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from attnlab.train.results import validate_run_result

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))  # the script imports its neighbour, run_sweep
tables = importlib.import_module("e1_proxy_tables")
run_sweep = importlib.import_module("run_sweep")

# arm -> (family, losses at Proxy-S, one per seed, loss at Proxy-M)
ARMS = {
    "mha": ("softmax", (2.0, 2.2), 1.5),
    "gqa": ("softmax", (2.3, 2.3), 1.4),
    "linear": ("recurrent", (3.0, 3.0), 2.5),
    "kda": ("recurrent", (1.0,), None),
}
GRID = (1e-3, 2e-3)
CHOSEN = {"softmax": 2e-3, "recurrent": 1e-3}
REPRESENTATIVE = {"softmax": "mha", "recurrent": "linear"}
M_FACTOR = 256 / 384


def _result(experiment: str, arm: str, lr: float, seed: int, loss: float) -> dict[str, Any]:
    name = f"{arm}_lr{run_sweep.format_lr(lr)}_seed{seed}"
    step = {"step": 0, "train_loss": 9.0, "train_loss_avg": 9.0, "val_loss": None}
    return {
        "schema_version": 2,
        "experiment": experiment,
        "run": name,
        "seed": seed,
        "git_commit": "0123456789abcdef",
        "git_dirty": False,
        "device": "mps",
        "torch_version": "2.0",
        "numpy_version": "2.0",
        "data_meta_sha256": None,
        "config": {"optim": {"lr": lr}},
        "started_at": "2026-01-02T00:00:00+00:00",
        "finished_at": "2026-01-03T00:00:00+00:00",
        "resumes": [],
        "metrics": {
            "final_train_loss": loss,
            "final_train_loss_avg": loss,
            "final_val_loss": loss,
            "train_tokens_per_s": 1000.0 * (seed + 1),
            "tokens_seen": 1_000_000,
            "num_params": 3_000_000,
            "num_embedding_params": 1_000_000,
            "num_non_embedding_params": 2_000_000,
            "device_name": None,
            "softmax_impls": [],
            "history": [{**step, "lr": lr, "train_seconds": None}],
        },
    }


def _write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _save(results: Path, result: dict[str, Any]) -> None:
    _write(results / result["experiment"] / f"{result['run']}.json", result)


@pytest.fixture
def fake(tmp_path: Path) -> tuple[Path, Path]:
    """A results directory and an arms file for the four arms of ``ARMS``."""
    arms: list[dict[str, Any]] = [
        {"name": name, "family": family, "overrides": []} for name, (family, _, _) in ARMS.items()
    ]
    arms[-1]["seeds"] = [0]  # kda
    arms_file = tmp_path / "arms.yaml"
    arms_file.write_text(
        yaml.safe_dump(
            {
                "arms": arms,
                "lr_grid": {"s": list(GRID)},
                "lr_representative": REPRESENTATIVE,
                "seeds": {"s": [0, 1], "m": [0]},
                "run_last": [],
                "proxy_m_arms": ["mha", "gqa", "linear"],
                "proxy_m_lr_rule": "proxy_s_lr_x_width_ratio",
            }
        ),
        encoding="utf-8",
    )
    results = tmp_path / "results"
    for name, (family, losses, loss_m) in ARMS.items():
        for seed, loss in enumerate(losses):
            _save(results, _result("e1_proxy_s", name, CHOSEN[family], seed, loss))
        if loss_m is not None:
            lr_m = CHOSEN[family] * M_FACTOR
            _save(results, _result("e1_proxy_m", name, lr_m, 0, loss_m))
    # The representatives' other LR (worse), and a better-looking run of another arm at a LR its
    # family did not choose: it must not reach the leaderboard.
    _save(results, _result("e1_proxy_s", "mha", 1e-3, 0, 4.0))
    _save(results, _result("e1_proxy_s", "linear", 2e-3, 0, 4.5))
    _save(results, _result("e1_proxy_s", "gqa", 1e-3, 0, 0.5))
    choice = {f: {"lr": lr, "diverged": []} for f, lr in CHOSEN.items()}
    _write(results / "e1_proxy_s" / "lr_choice.json", choice)
    _write(
        results / "e1_proxy_m" / "lr_choice.json",
        {f: {"lr": lr * M_FACTOR, "proxy_s_lr": lr} for f, lr in CHOSEN.items()},
    )
    return results, arms_file


def _section(text: str, title: str) -> list[list[str]]:
    """The body rows of the table in section ``title``, as lists of cells."""
    body = text.split(f"## {title}\n")[1].split("\n## ")[0]
    rows = [line for line in body.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[2:]]


def _render(fake: tuple[Path, Path]) -> str:
    results, arms_file = fake
    text: str = tables.render(run_sweep.load_plan(arms_file), results)
    return text


def test_leaderboard_ranks_each_arm_at_its_chosen_lr(fake: tuple[Path, Path]) -> None:
    rows = _section(_render(fake), "4M leaderboard")
    # rank, arm, family, mean, half-range, seeds, params, tok/s
    assert [row[:6] for row in rows] == [
        ["1", "`kda`", "recurrent", "1.0000", "n/a", "1"],
        ["2", "`mha`", "softmax", "2.1000", "0.1000", "2"],
        ["3", "`gqa`", "softmax", "2.3000", "0.0000", "2"],  # not the 0.5 at the other LR
        ["4", "`linear`", "recurrent", "3.0000", "0.0000", "2"],
    ]
    assert rows[1][6:] == ["2.00M", "1,500"]


def test_lr_table_marks_the_chosen_lr(fake: tuple[Path, Path]) -> None:
    rows = _section(_render(fake), "LR sweep (4M, seed 0)")
    assert rows == [
        ["softmax", "`mha`", "4.0000", "**2.0000** (chosen)"],
        ["recurrent", "`linear`", "**3.0000** (chosen)", "4.5000"],
    ]


def test_a_choice_that_is_not_the_sweeps_best_is_refused(fake: tuple[Path, Path]) -> None:
    results, _ = fake
    _save(results, _result("e1_proxy_s", "mha", 1e-3, 0, 1.0))
    with pytest.raises(ValueError, match="best LR"):
        _render(fake)


def test_a_missing_seed_is_an_error(fake: tuple[Path, Path]) -> None:
    results, _ = fake
    (results / "e1_proxy_s" / "gqa_lr2e-3_seed1.json").unlink()
    with pytest.raises(ValueError, match="gqa_lr2e-3_seed1"):
        _render(fake)


def _edit(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    change(obj)
    _write(path, obj)


def _set_params(results: Path, arm: str, params: int) -> None:
    for path in results.glob(f"e1_proxy_*/{arm}_lr*.json"):
        _edit(path, lambda r: r["metrics"].update(num_non_embedding_params=params))


def test_size_caveat_names_larger_and_smaller_arms(fake: tuple[Path, Path]) -> None:
    results, _ = fake
    assert "not matched for size" not in _render(fake)
    _set_params(results, "gqa", 2_500_000)  # 25% above mha's 2M
    _set_params(results, "linear", 1_700_000)  # 15% below
    _set_params(results, "kda", 1_850_000)  # 7.5% below: inside the margin
    caveat = next(line for line in _render(fake).splitlines() if "not matched for size" in line)
    assert "more than 10% from those of `mha`" in caveat
    for scale in ("4M", "13M"):
        assert f"at {scale} (`mha` 2.00M), larger `gqa` 2.50M and smaller `linear` 1.70M" in caveat
    assert "kda" not in caveat


def test_lr_table_shows_a_diverged_lr(fake: tuple[Path, Path]) -> None:
    results, _ = fake
    (results / "e1_proxy_s" / "linear_lr2e-3_seed0.json").unlink()
    path = results / "e1_proxy_s" / "lr_choice.json"
    _edit(path, lambda c: c["recurrent"].update(diverged=["2e-3"]))
    rows = _section(_render(fake), "LR sweep (4M, seed 0)")
    assert rows[1] == ["recurrent", "`linear`", "**3.0000** (chosen)", "diverged"]


@pytest.mark.parametrize(
    ("key", "message"),
    [("proxy_s_lr", "disagree on family softmax"), ("lr", "not the Proxy-S choice x 256/384")],
)
def test_disagreeing_lr_choices_are_refused(
    fake: tuple[Path, Path], key: str, message: str
) -> None:
    results, _ = fake
    path = results / "e1_proxy_m" / "lr_choice.json"
    _edit(path, lambda c: c["softmax"].update({key: c["softmax"][key] * 2}))
    with pytest.raises(ValueError, match=message):
        _render(fake)


def test_13m_arms_within_the_4m_threshold_are_reported_as_ties(fake: tuple[Path, Path]) -> None:
    text = _render(fake)  # threshold 2 * sqrt(0.02 / 3) = 0.1633; 13M losses 1.4, 1.5, 2.5
    assert "13M has one seed, so it has no seed spread of its own" in text
    assert "The top 2 arms (1.4000 to 1.5000) lie within it, so their order is unresolved." in text
    assert "Tie groups at 13M, built as at 4M: `gqa`, `mha`; `linear`." in text


def test_13m_table_ranks_both_scales(fake: tuple[Path, Path]) -> None:
    text = _render(fake)
    # arm, 13M loss, 13M rank, 13M seeds, 4M mean, 4M rank among the same arms
    assert _section(text, "13M check") == [
        ["`gqa`", "1.4000", "1", "1", "2.3000", "2"],
        ["`mha`", "1.5000", "2", "1", "2.1000", "1"],
        ["`linear`", "2.5000", "3", "1", "3.0000", "3"],
    ]
    assert "Spearman rho between the 4M and 13M ranks: **0.500**." in text


@pytest.mark.parametrize(
    ("x", "y", "rho"),
    [
        ([1, 2, 3, 4], [10, 20, 30, 40], 1.0),
        ([1, 2, 3, 4], [4, 3, 2, 1], -1.0),
        ([1, 2, 3, 4], [1, 3, 2, 4], 0.8),  # 1 - 6 * 2 / (4 * 15)
        ([1, 1, 2], [1, 2, 3], math.sqrt(3) / 2),  # a tie shares the mean rank
    ],
)
def test_spearman(x: list[float], y: list[float], rho: float) -> None:
    assert tables.spearman(x, y) == pytest.approx(rho)


# Example 1 of the Wikipedia article on Welch's t-test: t = -2.46, df = 25.0, p = 0.021 for
# the first sample against the second.
WELCH_A = (
    27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7, 21.4,
)  # fmt: skip
WELCH_B = (
    27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 22.1, 22.9, 20.5, 24.4,
)  # fmt: skip


def test_welch_textbook_case() -> None:
    test = tables.welch(WELCH_B, WELCH_A)
    assert test.difference == pytest.approx(statistics.fmean(WELCH_A) - statistics.fmean(WELCH_B))
    assert test.t == pytest.approx(-2.46, abs=0.005)
    assert test.df == pytest.approx(25.0, abs=0.05)
    assert test.p == pytest.approx(0.021, abs=0.0005)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0, 4.0, 12.0, -3.0])
def test_t_p_matches_the_closed_forms_at_one_and_two_degrees_of_freedom(t: float) -> None:
    assert tables.t_two_sided_p(t, 1) == pytest.approx(1 - 2 / math.pi * math.atan(abs(t)))
    assert tables.t_two_sided_p(t, 2) == pytest.approx(1 - abs(t) / math.sqrt(2 + t * t))


@pytest.mark.parametrize(("t", "df"), [(2.228139, 10), (2.042272, 30), (3.182446, 3)])
def test_t_p_matches_the_table_of_critical_values(t: float, df: float) -> None:
    assert tables.t_two_sided_p(t, df) == pytest.approx(0.05, abs=1e-6)


def test_welch_without_spread_or_seeds() -> None:
    assert tables.welch((1.0, 1.0), (2.0, 2.0)) is None
    with pytest.raises(ValueError, match="two or more"):
        tables.welch((1.0,), (2.0, 3.0))


def test_post_hoc_section_compares_the_leader_with_its_tie_group(
    fake: tuple[Path, Path],
) -> None:
    results, _ = fake
    assert "post-hoc" not in _render(fake)  # kda leads with one seed
    for seed in (0, 1):
        _save(results, _result("e1_proxy_s", "kda", CHOSEN["recurrent"], seed, 9.0))
    text = _render(fake)  # mha 2.0, 2.2 leads; gqa 2.3, 2.3 is 0.2 behind, past 0.163
    assert "post-hoc" not in text
    _save(results, _result("e1_proxy_s", "gqa", CHOSEN["softmax"], 1, 2.1))
    text = _render(fake)  # gqa 2.3, 2.1: mean 2.2, inside the threshold
    title = "Secondary, post-hoc analysis: Welch's t-test (4M)"
    # arm, seeds, std, difference, t = 0.1 / sqrt(0.01 + 0.01), df, p = 1 - t / sqrt(2 + t^2)
    assert _section(text, title) == [["`gqa`", "2", "0.1414", "0.1000", "0.71", "2.00", "0.553"]]
    assert "Decided after seeing the data. It does not replace the tie rule above" in text


def test_pooled_std_and_tie_threshold(fake: tuple[Path, Path]) -> None:
    def score(name: str, *losses: float) -> Any:
        return tables.ArmScore(name, "softmax", losses, 1, 1, 1.0)

    # variances 0.2^2/2 = 0.02 and 0; the one-seed arm has no part in the pool
    scores = [score("a", 1.0, 1.2), score("b", 2.0, 2.0), score("c", 9.0)]
    assert tables.pooled_std(scores) == pytest.approx(0.1)
    # three seeds weigh by their two degrees of freedom: (2 + 0.02) / (2 + 1)
    scores = [score("a", 1.0, 2.0, 3.0), score("b", 1.0, 1.2), score("c", 9.0)]
    assert tables.pooled_std(scores) == pytest.approx(math.sqrt(2.02 / 3))
    with pytest.raises(ValueError, match="no arm has two seeds"):
        tables.pooled_std([score("c", 9.0)])

    # the fake arms: seed differences 0.2, 0, 0, so sqrt(0.02 / 3)
    text = _render(fake)
    std = math.sqrt(0.02 / 3)
    assert f"Pooled seed standard deviation: **{std:.4f}**" in text
    assert f"Tie threshold: **{2 * std:.4f}**" in text


def test_tie_groups_hold_only_tied_pairs_and_count_the_rest() -> None:
    ranked = [
        tables.ArmScore(name, "softmax", (loss,), 1, 1, 1.0)
        for name, loss in (("a", 1.0), ("b", 1.09), ("c", 1.15), ("d", 1.5))
    ]
    groups = tables.tie_groups(ranked, 0.1)
    assert [[s.name for s in g] for g in groups] == [["a", "b"], ["c"], ["d"]]
    assert tables.cross_group_ties(groups, 0.1) == 1  # b and c


def _add_third_seed(arms_file: Path, *names: str) -> None:
    raw = yaml.safe_load(arms_file.read_text(encoding="utf-8"))
    for arm in raw["arms"]:
        if arm["name"] in names:
            arm["seeds"] = {"s": [0, 1, 2]}
    arms_file.write_text(yaml.safe_dump(raw), encoding="utf-8")


def test_a_planned_third_seed_without_a_result_only_adds_a_caveat(
    fake: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    before = _render(fake)
    assert capsys.readouterr().err == ""
    _add_third_seed(fake[1], "mha", "gqa")
    pending = "`mha_lr2e-3_seed2`, `gqa_lr2e-3_seed2`."
    caveat = f"- Planned but no result, so not in any number here: {pending}\n"
    assert _render(fake) == before + caveat
    err = capsys.readouterr().err
    assert "left out: mha_lr2e-3_seed2, gqa_lr2e-3_seed2" in err


def test_the_scales_own_seeds_stay_required_beside_a_third(fake: tuple[Path, Path]) -> None:
    results, arms_file = fake
    _add_third_seed(arms_file, "gqa")
    (results / "e1_proxy_s" / "gqa_lr2e-3_seed1.json").unlink()
    with pytest.raises(ValueError, match="gqa_lr2e-3_seed1"):
        _render(fake)


def test_three_seeds_are_all_used(fake: tuple[Path, Path]) -> None:
    results, arms_file = fake
    _add_third_seed(arms_file, "mha", "gqa")
    for name, loss in (("mha", 2.4), ("gqa", 2.3)):
        third = _result("e1_proxy_s", name, CHOSEN["softmax"], 2, loss)
        third["git_commit"] = "fedcba9876543210"
        _save(results, third)
    text = _render(fake)
    rows = _section(text, "4M leaderboard")
    # mha: losses 2.0, 2.2, 2.4 and speeds 1000, 2000, 3000
    assert rows[1][1:6] == ["`mha`", "softmax", "2.2000", "0.2000", "3"]
    assert rows[1][7] == "2,000"
    assert rows[2][1:6] == ["`gqa`", "softmax", "2.3000", "0.0000", "3"]
    # squared deviations 0.08 (mha), 0 (gqa), 0 (linear) over 2 + 2 + 1 degrees of freedom
    std = math.sqrt(0.08 / 5)
    assert f"Pooled seed standard deviation: **{std:.4f}**" in text
    assert f"Tie threshold: **{2 * std:.4f}**" in text
    assert "over the 3 arms with two or more seeds (1 with two, 2 with three)" in text
    assert "Median half-range of the arms with two or more seeds: ±0.0000" in text
    assert "the widest is `mha` at ±0.2000" in text
    assert "Seeds at 4M: three for `mha`, `gqa`; two for `linear`; one for `kda`." in text
    assert "Two seeds per arm" not in text
    assert "The result files record commits `0123456`." in text
    assert "The runs of the seeds added afterwards record `fedcba9`." in text
    assert "13M has one seed" in text
    assert "Planned but no result" not in text
    assert "about 1.5 times as large for three seeds as for two" in text
    assert "A mean ± half-range need not contain every seed." in text
    # on seeds 0 and 1: mha 2.1, gqa 2.3, then linear 3.0 without a third seed
    caveat = next(line for line in text.splitlines() if line.startswith("- Seeds at 4M"))
    assert "planned for the 2 arms with the best means over seeds 0 and 1." in caveat
    assert "against the arms ranked 3 and below (regression to the mean" in caveat
    assert "rank 3 (`linear`) was 0.7000 behind rank 2 (`gqa`)." in caveat


def test_third_seeds_not_picked_from_the_top_are_said_to_be_chosen(
    fake: tuple[Path, Path],
) -> None:
    results, arms_file = fake
    _add_third_seed(arms_file, "linear")
    _save(results, _result("e1_proxy_s", "linear", CHOSEN["recurrent"], 2, 3.0))
    text = _render(fake)
    assert "planned for 1 chosen arms only" in text
    assert "with the best means" not in text


def _fail_record(results: Path, run: str, status: str, reason: str) -> None:
    record = {"run": run, "status": status, "reason": reason}
    _write(results / "e1_proxy_s" / "failed" / f"{run}.json", record)


def test_a_planned_seed_without_a_result_is_named_in_the_caveats(
    fake: tuple[Path, Path],
) -> None:
    results, arms_file = fake
    _add_third_seed(arms_file, "mha", "gqa")
    reason = "DivergedError: loss is nan, see /Users/someone/repo/logs/x.log"
    _fail_record(results, "mha_lr2e-3_seed2", "diverged", reason)
    text = _render(fake)
    line = next(line for line in text.splitlines() if "Planned but no result" in line)
    assert line == (
        "- Planned but no result, so not in any number here: `mha_lr2e-3_seed2` (diverged: "
        "DivergedError: loss is nan, see ~/repo/logs/x.log), `gqa_lr2e-3_seed2`."
    )
    assert "someone" not in text
    assert "regression to the mean" not in text  # no third seed is in yet
    assert "half-range grows" not in text


def test_the_no_failure_record_note_is_qualified_when_one_exists(
    fake: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    results, _ = fake
    monkeypatch.setattr(tables, "KNOWN_COMMITS", {"0123456"})
    assert "No failure record is committed" in _render(fake)
    _fail_record(results, "linear_lr2e-3_seed0", "diverged", "DivergedError: nan")
    text = _render(fake)
    assert "No failure record is committed" not in text
    assert "Failure records are on disk for: `linear_lr2e-3_seed0`." in text
    assert "were run again and finished." in text


def test_the_retried_seed_is_noted_for_the_known_third_seed_commit(
    fake: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    results, arms_file = fake
    _add_third_seed(arms_file, "mha")
    third = _result("e1_proxy_s", "mha", CHOSEN["softmax"], 2, 2.4)
    third["git_commit"] = "fedcba9876543210"
    _save(results, third)
    assert "retried" not in _render(fake)
    monkeypatch.setattr(tables, "KNOWN_ADDED_COMMITS", {"fedcba9"})
    assert "One seed-2 run (`mha_shaw`) was retried after a macOS Metal" in _render(fake)


@pytest.mark.parametrize(
    ("changed", "sentence"),
    [(False, "is unchanged across"), (True, "differs between"), (None, None)],
)
def test_header_says_what_git_found_about_src(
    fake: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    changed: bool | None,
    sentence: str | None,
) -> None:
    monkeypatch.setattr(tables, "src_changed", lambda commits: changed)
    header = _render(fake).split("## 4M leaderboard")[0]
    assert "finished at commit" not in header
    assert "The result files record commits `0123456`." in header
    if sentence is None:
        assert "`src/`" not in header
    else:
        assert f"Training code under `src/` {sentence} the result commits." in header


def test_src_changed_compares_the_commits_with_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        command = ["git", *identity, "-c", "commit.gpgsign=false", *args]
        done = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    def commit(path: str, content: str) -> str:
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(content, encoding="utf-8")
        git("add", path)
        git("commit", "-q", "--no-verify", "-m", path)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    first = commit("src/a.py", "a = 1\n")
    docs = commit("docs/a.md", "a\n")
    code = commit("src/a.py", "a = 2\n")
    monkeypatch.setattr(tables, "ROOT", tmp_path)
    assert tables.src_changed([first, docs]) is False
    assert tables.src_changed([first, docs, code]) is True
    assert tables.src_changed([first, "0" * 40]) is None
    assert tables.src_changed([first]) is None


def test_check_accepts_the_src_sentence_where_git_cannot_check_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tables, "src_changed", lambda commits: None)  # a shallow clone
    assert tables.main(["--check"]) == 0


def test_check_writes_nothing_and_fails_until_the_file_is_current(
    fake: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    results, arms_file = fake
    args = ["--results-dir", str(results), "--arms-file", str(arms_file)]
    out = results / "e1_proxy" / "SUMMARY.md"
    assert tables.main([*args, "--check"]) == 1
    assert not out.exists()
    assert "# E1 proxy results" in capsys.readouterr().out
    assert tables.main(args) == 0
    assert tables.main([*args, "--check"]) == 0
    out.write_text(out.read_text(encoding="utf-8") + "edited\n", encoding="utf-8")
    assert tables.main([*args, "--check"]) == 1


# mha, gqa, linear: 4M means 2.1, 2.3, 3.0
CONFIRM = {"mha": 1.30, "gqa": 1.20, "linear": 1.35}


def _save_confirm(results: Path, arm: str, loss: float, lr: float | None = None) -> None:
    family = ARMS[arm][0]
    result = _result("e1_confirm_30m", arm, lr or CHOSEN[family] * 256 / 512, 0, loss)
    result["git_commit"] = "abcdef0123456789"
    result["metrics"]["device_name"] = "NVIDIA H100"
    _save(results, result)


def test_without_30m_results_there_is_no_30m_section(fake: tuple[Path, Path]) -> None:
    text = _render(fake)
    assert "30M confirmation" not in text
    assert "Nothing here is confirmed at 30M." in text


def test_30m_section_ranks_the_arms_and_states_the_range(fake: tuple[Path, Path]) -> None:
    results, _ = fake
    for arm, loss in CONFIRM.items():
        _save_confirm(results, arm, loss)
    path = results / "e1_confirm_30m" / "gqa_lr1e-3_seed0.json"  # 2e-3 x 256/512
    _edit(path, lambda r: r["metrics"].update(num_non_embedding_params=2_100_000))  # +5%
    text = _render(fake)
    rows = _section(text, "30M confirmation")
    # arm, 30M loss, rank, params, vs mha, 4M mean (seeds), 4M rank, 13M loss, 13M rank, GPU
    assert [row[:10] for row in rows] == [
        ["`gqa`", "1.2000", "1", "2.10M", "+5.0%", "2.3000 (2)", "2", "1.4000", "1", "H100"],
        ["`mha`", "1.3000", "2", "2.00M", "+0.0%", "2.1000 (2)", "1", "1.5000", "2", "H100"],
        ["`linear`", "1.3500", "3", "2.00M", "+0.0%", "3.0000 (2)", "3", "2.5000", "3", "H100"],
    ]
    assert "Spearman rho between the 4M and 30M ranks: **0.500**." in text
    # threshold 2 * sqrt(0.02 / 3) = 0.1633, range 0.15
    assert "The 30M losses span 1.200 to 1.350, a range of 0.150. That is within" in text
    assert "**30M does not establish an order among them**" in text
    assert "differ from `mha` for `gqa` (+5.0%)." in text
    assert "The 30M runs record `abcdef0`." in text
    assert "Nothing here is confirmed at 30M." not in text


def test_30m_section_names_every_arm_not_run_above_the_lowest_run_one(
    fake: tuple[Path, Path],
) -> None:
    results, _ = fake
    # 4M places: kda 1, mha 2, gqa 3, linear 4. Two arms run, and gqa, below the top two, is not.
    _save_confirm(results, "mha", 1.3)
    _save_confirm(results, "linear", 1.35)
    text = _render(fake)
    assert "above are 2 and 4." in text
    assert "though placed above some of them: `kda` (rank 1) and `gqa` (rank 3)." in text


def test_30m_range_wider_than_the_threshold_is_said_so(fake: tuple[Path, Path]) -> None:
    results, _ = fake
    _save_confirm(results, "mha", 1.0)
    _save_confirm(results, "gqa", 1.5)
    text = _render(fake)
    assert "a range of 0.500, more than the 4M tie threshold (0.163)" in text
    assert "does not establish an order among them" not in text


@pytest.mark.parametrize("lr", [CHOSEN["softmax"], CHOSEN["softmax"] * 256 / 384])
def test_a_30m_run_at_another_lr_is_refused(fake: tuple[Path, Path], lr: float) -> None:
    results, _ = fake
    _save_confirm(results, "mha", 1.3, lr)
    with pytest.raises(ValueError, match="4M LR choice x 256/512"):
        _render(fake)


def test_committed_results_are_valid_run_results() -> None:
    files = [
        path
        for experiment in ("e1_proxy_s", "e1_proxy_m", "e1_confirm_30m")
        for path in (ROOT / "results" / experiment).glob("*.json")
        if path.name != "lr_choice.json"
    ]
    assert files
    for path in files:
        validate_run_result(json.loads(path.read_text(encoding="utf-8")))


def test_committed_summary_matches_the_committed_results() -> None:
    assert tables.main(["--check"]) == 0
