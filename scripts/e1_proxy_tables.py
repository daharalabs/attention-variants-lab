"""Write ``results/e1_proxy/SUMMARY.md``: the tables of the E1 proxy sweep.

Reads the result files under ``results/e1_proxy_s/`` and ``results/e1_proxy_m/`` (with their
``lr_choice.json``) and ``configs/e1_arms.yaml``, and nothing else, so the same files always
give the same text. From the repository root::

    uv run python scripts/e1_proxy_tables.py          # write the summary
    uv run python scripts/e1_proxy_tables.py --check  # print it; exit 1 if the file is stale

Only the runs at each family's chosen LR enter the leaderboard and the 13M table; the other LRs
appear in the sweep table alone. Two arms are a tie if their mean losses differ by less than
twice the pooled seed standard deviation: over the arms with two or more seeds, the square root
of the summed squared deviations from each arm's mean divided by the summed ``seeds - 1`` (with
two seeds everywhere, the root-mean-square of ``|a - b| / sqrt(2)``).

The scale's own seeds are required. A seed an arm adds to them (``seeds`` in the arms file) is
used once its result file exists; until then it is left out, with a warning on stderr.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from attnlab.train.results import validate_run_result
from run_sweep import ARMS_FILE, FAMILIES, Arm, SweepPlan, format_lr, load_plan

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = Path("e1_proxy/SUMMARY.md")  # under the results directory
EXPERIMENTS = {"s": "e1_proxy_s", "m": "e1_proxy_m"}
SWEEP_COMMIT = "ec03722"  # where the sweep finished
# The commits this sweep's runs record, and what the result files themselves cannot say about it.
KNOWN_COMMITS = {"a758b1f", "c620333", "ec03722"}
SWEEP_NOTE = (
    " Between these commits only the LR grid, tests and docs changed. No failure record is "
    "committed: the two 13M runs that failed once (`gated_deltanet` and `linear`, a macOS Metal "
    "compiler outage) were run again and finished."
)
SIZE_MARGIN = 0.10  # an arm this much larger or smaller than mha is named in the caveats
M_LR_FACTOR = 256 / 384  # a Proxy-M LR is the Proxy-S choice times d_model S / d_model M


@dataclass(frozen=True)
class ArmScore:
    """One arm at one scale, at its family's chosen LR."""

    name: str
    family: str
    losses: tuple[float, ...]  # final validation loss, one per seed
    params: int  # non-embedding
    tokens: int
    tokens_per_s: float  # mean over seeds

    @property
    def mean(self) -> float:
        return statistics.fmean(self.losses)

    @property
    def half_range(self) -> float | None:
        """Half of ``max - min`` over the seeds; ``None`` with a single seed."""
        if len(self.losses) < 2:
            return None
        return (max(self.losses) - min(self.losses)) / 2


class Results:
    """The result files under one results directory; remembers what it read."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.commits: set[str] = set()  # of the runs of the scales' own seeds
        self.added_commits: set[str] = set()  # of the runs of the seeds arms add to them
        self.absent: list[str] = []  # added seeds' runs that have no result file yet
        self.started: list[str] = []
        self.finished: list[str] = []

    def lr_choice(self, scale: str) -> dict[str, Any]:
        path = self.directory / EXPERIMENTS[scale] / "lr_choice.json"
        choice: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return choice

    def path(self, scale: str, arm: str, lr: float, seed: int) -> Path:
        """Where the result of one run is, named as the sweep runner names it."""
        return self.directory / EXPERIMENTS[scale] / f"{arm}_lr{format_lr(lr)}_seed{seed}.json"

    def run(
        self, scale: str, arm: str, lr: float, seed: int, *, added: bool = False
    ) -> dict[str, Any]:
        """The validated result of one run."""
        path = self.path(scale, arm, lr, seed)
        name = path.stem
        if not path.is_file():
            raise ValueError(f"missing result file {path}")
        result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        validate_run_result(result)
        found = (result["experiment"], result["run"], result["seed"])
        if found != (EXPERIMENTS[scale], name, seed) or not math.isclose(
            result["config"]["optim"]["lr"], lr
        ):
            raise ValueError(f"{path} does not hold the run its name says")
        (self.added_commits if added else self.commits).add(result["git_commit"][:7])
        self.started.append(result["started_at"][:10])
        self.finished.append(result["finished_at"][:10])
        return result

    def score(
        self, scale: str, arm: Arm, seeds: Sequence[int], lr: float, added: Sequence[int] = ()
    ) -> ArmScore:
        """An arm over ``seeds``, all required, and whichever of ``added`` have a result."""
        runs = [self.run(scale, arm.name, lr, seed) for seed in seeds]
        for seed in added:
            path = self.path(scale, arm.name, lr, seed)
            if path.is_file():
                runs.append(self.run(scale, arm.name, lr, seed, added=True))
            else:
                self.absent.append(path.stem)
        metrics = [r["metrics"] for r in runs]
        sizes = {(m["num_non_embedding_params"], m["tokens_seen"]) for m in metrics}
        if len(sizes) != 1:
            raise ValueError(f"{arm.name}: its seeds differ in parameters or tokens")
        ((params, tokens),) = sizes
        return ArmScore(
            arm.name,
            arm.family,
            tuple(float(m["final_val_loss"]) for m in metrics),
            params,
            tokens,
            statistics.fmean(m["train_tokens_per_s"] for m in metrics),
        )


# --- statistics -------------------------------------------------------------------------------


def split_seeds(plan: SweepPlan, arm: Arm, scale: str) -> tuple[list[int], list[int]]:
    """An arm's planned seeds at a scale as ``(required, added)``.

    Required are those in the scale's own list; an arm with none of those needs all of its own.
    """
    planned = list(plan.arm_seeds(arm, scale))
    required = [s for s in planned if s in plan.seeds[scale]] or planned
    return required, [s for s in planned if s not in required]


def pooled_std(scores: Sequence[ArmScore]) -> float:
    """The pooled seed standard deviation of the arms with two or more seeds.

    The squared deviations from each arm's own mean, summed over the arms, divided by the
    degrees of freedom (the sum of ``seeds - 1``), and the square root of that.
    """
    multi = [s for s in scores if len(s.losses) >= 2]
    if not multi:
        raise ValueError("no arm has two seeds, so there is no seed spread to pool")
    squares = math.fsum((loss - s.mean) ** 2 for s in multi for loss in s.losses)
    return math.sqrt(squares / sum(len(s.losses) - 1 for s in multi))


def leaderboard(scores: Sequence[ArmScore]) -> list[ArmScore]:
    """Best (lowest) mean loss first; equal means in name order."""
    return sorted(scores, key=lambda s: (s.mean, s.name))


def tie_groups(ranked: Sequence[ArmScore], threshold: float) -> list[list[ArmScore]]:
    """Cut a leaderboard into groups in which every two arms are a tie.

    A group starts at the best arm not yet in one and takes every following arm less than
    ``threshold`` above it.
    """
    groups: list[list[ArmScore]] = []
    for score in ranked:
        if groups and score.mean - groups[-1][0].mean < threshold:
            groups[-1].append(score)
        else:
            groups.append([score])
    return groups


def cross_group_ties(groups: Sequence[Sequence[ArmScore]], threshold: float) -> int:
    """How many tied pairs the grouping separates (being a tie is not transitive)."""
    count = 0
    for i, group in enumerate(groups):
        later = [s for other in groups[i + 1 :] for s in other]
        count += sum(b.mean - a.mean < threshold for a in group for b in later)
    return count


def _ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks, lowest first; equal values share the mean of their ranks."""
    ordered = sorted(values)
    return [ordered.index(v) + (ordered.count(v) + 1) / 2 for v in values]


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rank correlation: Pearson's correlation of the ranks."""
    if len(x) != len(y):
        raise ValueError("spearman needs two lists of the same length")
    return statistics.correlation(_ranks(x), _ranks(y))


# --- the text ---------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> list[str]:
    """A Markdown table; ``align`` holds one ``l`` or ``r`` per column."""
    rule = ["---:" if a == "r" else "---" for a in align]
    return ["| " + " | ".join(cells) + " |" for cells in (header, rule, *rows)]


_COUNT_WORDS = {1: "one", 2: "two", 3: "three"}


def _count(n: int) -> str:
    return _COUNT_WORDS.get(n, str(n))


def _millions(n: int) -> str:
    return f"{n / 1e6:.2f}M"


def _lr_table(plan: SweepPlan, results: Results, choice: dict[str, Any]) -> list[str]:
    rows = []
    for family in FAMILIES:
        if family not in plan.lr_representative:
            continue
        rep = plan.lr_representative[family]
        chosen = choice[family]["lr"]
        diverged = choice[family]["diverged"]
        losses = {
            lr: float(results.run("s", rep, lr, 0)["metrics"]["final_val_loss"])
            for lr in plan.lr_grid
            if format_lr(lr) not in diverged
        }
        if chosen != min(losses, key=lambda lr: (losses[lr], lr)):
            raise ValueError(f"lr_choice.json: {family} did not take the sweep's best LR")
        cells = []
        for lr in plan.lr_grid:
            if lr not in losses:
                cells.append("diverged")
            elif lr == chosen:
                cells.append(f"**{losses[lr]:.4f}** (chosen)")
            else:
                cells.append(f"{losses[lr]:.4f}")
        rows.append([family, f"`{rep}`", *cells])
    header = ["Family", "Representative", *(format_lr(lr) for lr in plan.lr_grid)]
    return _table(header, rows, "ll" + "r" * len(plan.lr_grid))


def _proxy_m_ties(ranked: Sequence[ArmScore], threshold: float) -> list[str]:
    """What the 13M order can and cannot tell apart, by the 4M tie threshold."""
    groups = tie_groups(ranked, threshold)
    top = groups[0]
    seeds = max(len(s.losses) for s in ranked)
    spread = "one seed, so it has no seed spread of its own" if seeds == 1 else f"{seeds} seeds"
    text = f"13M has {spread}; ties here use the 4M threshold ({threshold:.4f}). "
    if len(top) > 1:
        text += (
            f"The top {len(top)} arms ({top[0].mean:.4f} to {top[-1].mean:.4f}) lie within it, "
            "so their order is unresolved."
        )
    else:
        text += f"`{top[0].name}` leads the next arm by at least that much."
    listed = "; ".join(", ".join(f"`{s.name}`" for s in group) for group in groups)
    return [
        text,
        "",
        f"Tie groups at 13M, built as at 4M: {listed}. Further tied pairs across these groups: "
        f"{cross_group_ties(groups, threshold)}.",
    ]


def _spread_rule(multi: Sequence[ArmScore]) -> tuple[str, str]:
    """How the pooled seed standard deviation was taken, and what to call its arms."""
    counts = [len(s.losses) for s in multi]
    if set(counts) == {2}:
        rule = f"the root-mean-square of |a - b|/√2 over the {len(multi)} arms with two seeds."
        return rule, "two-seed arms"
    split = ", ".join(f"{counts.count(n)} with {_count(n)}" for n in sorted(set(counts)))
    rule = (
        "the square root of the squared deviations of every seed's loss from its arm's mean, "
        f"summed over the {len(multi)} arms with two or more seeds ({split}) and divided by "
        "the sum of their (seeds - 1)."
    )
    return rule, "arms with two or more seeds"


def _seed_caveat(ranked: Sequence[ArmScore]) -> str:
    """How many seeds stand behind the order."""
    counts = {len(s.losses) for s in ranked}
    ask = "This repository asks for at least three seeds before a difference is claimed, so "
    if max(counts) <= 2:
        return (
            f"- Two seeds per arm at 4M (one for `kda`) and one at 13M. {ask}read the order as "
            "provisional."
        )
    parts = []
    for n in sorted(counts, reverse=True):
        names = [f"`{s.name}`" for s in ranked if len(s.losses) == n]
        # Name the arms of the largest count; a long list of the others says less than a number.
        listed = n == max(counts) or len(names) <= 3
        parts.append(f"{_count(n)} for {', '.join(names) if listed else f'{len(names)} arms'}")
    return (
        f"- Seeds at 4M: {'; '.join(parts)}. One at 13M. {ask}a difference that involves an arm "
        "with fewer, and the 13M order, stay provisional."
    )


def _size_differences(scales: Sequence[tuple[str, Sequence[ArmScore], ArmScore]]) -> list[str]:
    """Per scale, the arms far from the ``mha`` arm in size; ``(label, arms, mha)`` each."""
    out = []
    for label, scores, mha in scales:
        sides = []
        for word, sign in (("larger", 1), ("smaller", -1)):
            names = [
                f"`{s.name}` {_millions(s.params)}"
                for s in sorted(scores, key=lambda s: s.name)
                if sign * (s.params / mha.params - 1) > SIZE_MARGIN
            ]
            if names:
                sides.append(f"{word} {', '.join(names)}")
        if sides:
            out.append(f"at {label} (`mha` {_millions(mha.params)}), {' and '.join(sides)}")
    return out


def render(plan: SweepPlan, directory: Path) -> str:
    """The summary of the result files under ``directory``."""
    results = Results(directory)
    choice_s, choice_m = results.lr_choice("s"), results.lr_choice("m")
    scores = []
    for arm in plan.arms:
        required, added = split_seeds(plan, arm, "s")
        scores.append(results.score("s", arm, required, choice_s[arm.family]["lr"], added))
    ranked = leaderboard(scores)
    std = pooled_std(ranked)
    threshold = 2 * std
    groups = tie_groups(ranked, threshold)

    proxy_m = []
    for name in plan.proxy_m_arms:
        arm = plan.arm(name)
        entry = choice_m[arm.family]
        lr_s = choice_s[arm.family]["lr"]
        if not math.isclose(entry["proxy_s_lr"], lr_s):
            raise ValueError(f"the two lr_choice.json files disagree on family {arm.family}")
        if not math.isclose(entry["lr"], lr_s * M_LR_FACTOR):
            raise ValueError(f"{arm.name}: its 13M LR is not the Proxy-S choice x 256/384")
        required, added = split_seeds(plan, arm, "m")
        proxy_m.append(results.score("m", arm, required, entry["lr"], added))
    if results.absent:
        print(
            f"warning: no result yet, so left out: {', '.join(results.absent)}",
            file=sys.stderr,
        )
    proxy_m = leaderboard(proxy_m)
    by_name = {s.name: s for s in scores}
    means_m = [s.mean for s in proxy_m]
    means_s = [by_name[s.name].mean for s in proxy_m]
    rho = spearman(means_s, means_m)
    lr_table = _lr_table(plan, results, choice_s)

    # The nominal size of a scale is that of its mha arm.
    mha_m = next(s for s in proxy_m if s.name == "mha")
    mha_s = by_name["mha"]
    commits = ", ".join(f"`{c}`" for c in sorted(results.commits))
    note = SWEEP_NOTE if results.commits == KNOWN_COMMITS else ""
    if results.added_commits:
        added_commits = ", ".join(f"`{c}`" for c in sorted(results.added_commits))
        note += f" The runs of the seeds added afterwards record {added_commits}."

    lines = [
        "# E1 proxy results (4M and 13M, Mac)",
        "",
        "Generated by `scripts/e1_proxy_tables.py` from the result files in `results/e1_proxy_s/`",
        "and `results/e1_proxy_m/`. Do not edit by hand.",
        "",
        f"Results of the E1 proxy sweep, finished at commit `{SWEEP_COMMIT}` (the result files "
        f"record {commits}).{note} "
        f"Runs from {min(results.started)} to {max(results.finished)} (UTC).",
        "",
        "**Proxy scale, not the 30M base model.** Loss is the final validation loss; lower is "
        f"better. 4M: {mha_s.params / 1e6:.1f}M non-embedding parameters and "
        f"{mha_s.tokens / 1e6:.0f}M tokens. 13M: {mha_m.params / 1e6:.1f}M and "
        f"{mha_m.tokens / 1e6:.0f}M.",
        "",
        "## 4M leaderboard",
        "",
        f"All {len(ranked)} arms, each at its family's chosen LR. ± is the half-range over seeds "
        "(half of the largest loss minus the smallest), not a confidence interval.",
        "",
    ]
    lines += _table(
        [
            "Rank",
            "Arm",
            "Family",
            "Val loss (mean)",
            "± (half-range)",
            "Seeds",
            "Non-embedding params",
            "Train tok/s (Mac MPS, reference kernels)",
        ],
        [
            [
                str(rank),
                f"`{s.name}`",
                s.family,
                f"{s.mean:.4f}",
                "n/a" if s.half_range is None else f"{s.half_range:.4f}",
                str(len(s.losses)),
                _millions(s.params),
                f"{s.tokens_per_s:,.0f}",
            ]
            for rank, s in enumerate(ranked, start=1)
        ],
        "rllrrrrr",
    )

    multi = [s for s in ranked if len(s.losses) >= 2]
    spreads = {s.name: (max(s.losses) - min(s.losses)) / 2 for s in multi}
    rule, spread_arms = _spread_rule(multi)
    widest = max(spreads, key=lambda name: spreads[name])
    lines += [
        "",
        "## Ties",
        "",
        "Rule: arms whose mean losses differ by less than twice the pooled seed standard "
        f"deviation are a tie. The pooled standard deviation is {rule}",
        "",
        f"- Pooled seed standard deviation: **{std:.4f}**",
        f"- Tie threshold: **{threshold:.4f}**",
        f"- Median half-range of the {spread_arms}: ±{statistics.median(spreads.values()):.4f}; "
        f"the widest is `{widest}` at ±{spreads[widest]:.4f}.",
        "",
        "Each group starts at the best arm not yet grouped and takes every arm within the "
        "threshold of it, so any two arms of a group are a tie. Being a tie is not transitive: "
        f"{cross_group_ties(groups, threshold)} further tied pairs sit in different groups, so "
        "a group boundary is not by itself a difference.",
        "",
    ]
    rows = []
    first = 1
    for number, group in enumerate(groups, start=1):
        last = first + len(group) - 1
        span = str(first) if first == last else f"{first} to {last}"
        rows.append([str(number), span, ", ".join(f"`{s.name}`" for s in group)])
        first = last + 1
    lines += _table(["Group", "Ranks", "Arms"], rows, "rll")

    lines += [
        "",
        "## LR sweep (4M, seed 0)",
        "",
        "Validation loss of each family's representative at each grid LR. The whole family then "
        "runs at the chosen LR; 13M uses that LR x 256/384 (the ratio of the two model widths).",
        "",
        *lr_table,
        "",
        "## 13M check",
        "",
        f"{len(proxy_m)} arms repeated at 13M. Ranks are among these {len(proxy_m)} arms only.",
        "",
    ]
    ranks_s = _ranks(means_s)
    lines += _table(
        ["Arm", "13M val loss", "13M rank", "13M seeds", "4M mean", "4M rank"],
        [
            [
                f"`{s.name}`",
                f"{s.mean:.4f}",
                f"{rank_m:g}",
                str(len(s.losses)),
                f"{by_name[s.name].mean:.4f}",
                f"{rank_s:g}",
            ]
            for s, rank_m, rank_s in zip(proxy_m, _ranks(means_m), ranks_s, strict=True)
        ],
        "lrrrrr",
    )
    lines += ["", f"Spearman rho between the 4M and 13M ranks: **{rho:.3f}**."]
    lines += ["", *_proxy_m_ties(proxy_m, threshold)]

    sizes = _size_differences((("4M", ranked, mha_s), ("13M", proxy_m, mha_m)))
    mha_speeds = [
        float(results.run("s", "mha", lr, 0)["metrics"]["train_tokens_per_s"])
        for lr in plan.lr_grid
        if format_lr(lr) not in choice_s["softmax"]["diverged"]
    ]
    reps = ", ".join(
        f"`{plan.lr_representative[f]}`" for f in FAMILIES if f in plan.lr_representative
    )
    lines += [
        "",
        "## Caveats",
        "",
        "- Proxy scale. Nothing here is confirmed at 30M.",
    ]
    if sizes:
        lines.append(
            "- Arms are not matched for size. Non-embedding parameters more than "
            f"{SIZE_MARGIN:.0%} from those of `mha`: {'; '.join(sizes)}."
        )
    lines += [
        f"- LRs were tuned per family on one representative ({reps}), at 4M and on one seed, so "
        "other arms may be off their optimum. The representatives' LRs were picked on the same "
        "validation loss that is reported here, which can favour them.",
        _seed_caveat(ranked),
        "- The recurrent family runs with no positional signal (`nope`); its mixers accept no "
        "other.",
        "- Speeds are Mac MPS with reference kernels, not efficiency claims. They also move with "
        f"machine load: the `mha` runs of the LR sweep ranged from {min(mha_speeds):,.0f} to "
        f"{max(mha_speeds):,.0f} tok/s.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="write nothing: print the summary and exit 1 if the file differs from it",
    )
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--arms-file", type=Path, default=ARMS_FILE)
    args = ap.parse_args(argv)
    text = render(load_plan(args.arms_file), args.results_dir)
    out = args.results_dir / SUMMARY
    if args.check:
        sys.stdout.write(text)
        if not out.is_file() or out.read_text(encoding="utf-8") != text:
            print(f"{out} is stale; run scripts/e1_proxy_tables.py", file=sys.stderr)
            return 1
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
