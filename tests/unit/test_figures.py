"""Unit tests for the README figure generators (scripts/make_figures.py and scripts/figures).

They build every figure at a tiny size and check frame counts, sizes and basic content without
writing any file, so they stay fast. The real GIFs and SVGs are not regenerated in CI; run
``make figures`` for that. The tests are skipped when the ``figures`` dependency group
(matplotlib and pillow) is not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from figures import patterns
from figures.families import (
    FamilyConfig,
    latent_frames,
    softmax_frames,
    sparse_frames,
    state_frames,
    window_frames,
)
from figures.hero import HeroConfig, build_mechanisms, hero_frames, registry_years
from figures.matrix_flow import build_matrix_flow
from figures.style import DARK, LIGHT, THEMES, min_pair_delta_e
from figures.timeline import BANDS, ITEMS, build_timeline, place_labels

pytestmark = pytest.mark.unit

MAX_SVG_BYTES = 300 * 1024
SMALL = FamilyConfig(width=320, height=184)


def test_hero_has_one_hold_and_the_fades_per_mechanism() -> None:
    cfg = HeroConfig(width=240, height=126, fade_frames=2)
    n = len(build_mechanisms(cfg))
    assert n == 10
    frames = hero_frames(LIGHT, cfg)
    assert len(frames) == n * (1 + cfg.fade_frames)
    assert all(f.image.size == (240, 126) for f in frames)
    assert [f.duration_ms for f in frames[:3]] == [cfg.hold_ms, cfg.fade_ms, cfg.fade_ms]


def test_hero_years_come_from_the_registry() -> None:
    years = registry_years()
    mechs = {m.key: m for m in build_mechanisms(HeroConfig())}
    assert mechs["mha"].year_label == str(years["scaled-dot-product-mha"])
    assert mechs["csa"].year_label == str(years["deepseek-v4-csa"])
    assert mechs["moba"].year_label == "2025"


def test_hero_stops_follow_launch_order() -> None:
    mechs = build_mechanisms(HeroConfig())
    dates = [m.launched for m in mechs]
    assert all(d is not None for d in dates)
    assert dates == sorted(dates)  # type: ignore[type-var]
    assert [m.key for m in mechs] == [
        "mha",
        "sparse_strided",
        "topk",
        "state",
        "sliding_window",
        "streaming_sink",
        "nsa",
        "moba",
        "dsa",
        "csa",
    ]


def test_hero_patterns_are_causal_and_sparser_than_full_attention() -> None:
    T = 16
    full = patterns.full_causal(T)
    assert full.reads == full.causal_cells == T * (T + 1) // 2
    for pat in (
        patterns.sliding_window(T, 4),
        patterns.streaming(T, 2, 4),
        patterns.sparse_strided(T, 4),
        patterns.top_k(T, 3),
        patterns.moba(T, 4, 2),
        patterns.dsa(T, 3),
    ):
        assert pat.levels.shape == (T, T)
        assert (pat.levels.triu(1) == 0).all()  # nothing reads the future
        assert (pat.levels.sum(dim=1) > 0).all()  # every query reads something
        assert pat.reads < full.reads


def test_softmax_family_frames() -> None:
    frames = softmax_frames(LIGHT, SMALL, steps=3)
    assert len(frames) == 3
    assert all(f.image.size == (320, 184) for f in frames)
    assert frames[-1].duration_ms == SMALL.final_ms


def test_latent_family_frames() -> None:
    frames = latent_frames(DARK, SMALL, steps=3)
    assert len(frames) == 3
    assert all(f.image.size == (320, 184) for f in frames)


def test_window_family_frames_wrap_the_ring() -> None:
    frames = window_frames(LIGHT, SMALL, steps=6, window=3, n_sink=2)
    assert len(frames) == 6
    assert all(f.image.size == (320, 184) for f in frames)


def test_state_family_frames() -> None:
    frames = state_frames(LIGHT, SMALL)
    assert len(frames) == 6
    assert all(f.image.size == (320, 184) for f in frames)


def test_sparse_family_frames() -> None:
    frames = sparse_frames(DARK, SMALL, T=16)
    assert len(frames) == 4  # queries 7, 10, 13 and the last token
    assert all(f.image.size == (320, 184) for f in frames)


def test_delta_rule_example_numbers_are_the_repos_40_55_95() -> None:
    from figures.decode import state_trace

    trace = state_trace()
    assert trace.additive_read[0].item() == 95.0
    assert trace.delta_read[0].item() == 55.0


def test_timeline_is_a_small_svg_with_every_item() -> None:
    svg = build_timeline(LIGHT)
    assert svg.startswith("<svg")
    assert len(svg.encode()) <= MAX_SVG_BYTES
    assert len(ITEMS) >= 30


def test_timeline_labels_fit_in_their_rows() -> None:
    from figures.canvas import Canvas
    from figures.timeline import ABOVE, FONT, HEIGHT, N_ROWS, WIDTH, _measure, registry_dates, x_of

    dates = registry_dates()
    c = Canvas(WIDTH, HEIGHT, LIGHT, base_width=WIDTH)
    for above in (True, False):
        group = sorted(
            (it for it in ITEMS if (it.slug in ABOVE) == above), key=lambda it: dates[it.slug]
        )
        xs = [x_of(dates[it.slug]) for it in group]
        widths = [_measure(c, it.label, FONT) for it in group]
        place_labels(xs, widths, N_ROWS)  # raises if a side is too crowded
        assert all(x + 4 + w < WIDTH for x, w in zip(xs, widths, strict=True))


def test_timeline_items_and_bands_exist_in_the_registry() -> None:
    from figures.timeline import registry_dates

    dates = registry_dates()
    assert {it.slug for it in ITEMS} <= set(dates)
    for _name, first, last in BANDS:
        assert first in dates
        assert not last or last in dates
        assert not last or dates[first] <= dates[last]


def test_place_labels_never_collides() -> None:
    xs = [10.0, 14.0, 20.0, 90.0, 95.0]
    widths = [60.0, 60.0, 40.0, 30.0, 30.0]
    rows = place_labels(xs, widths, n_rows=4)
    assert len(rows) == len(xs)
    for i in range(len(xs)):
        for j in range(i):
            if rows[i] == rows[j]:  # same row: the earlier label has ended
                assert xs[j] + 4 + widths[j] <= xs[i] - 8
            elif rows[j] < rows[i]:  # lower row: its label must not sit over this leader line
                assert not (xs[j] <= xs[i] <= xs[j] + 4 + widths[j])


def test_place_labels_reports_a_cluster_that_is_too_dense() -> None:
    with pytest.raises(ValueError):
        place_labels([1.0, 2.0, 3.0], [80.0, 80.0, 80.0], n_rows=2)


def test_matrix_flow_is_a_small_svg_with_the_shapes() -> None:
    svg = build_matrix_flow(DARK)
    assert svg.startswith("<svg")
    assert len(svg.encode()) <= MAX_SVG_BYTES


@pytest.mark.parametrize("theme", list(THEMES.values()), ids=list(THEMES))
def test_family_colours_stay_distinguishable_for_colour_blind_viewers(theme) -> None:
    for kind, (distance, _pair) in min_pair_delta_e(theme.family).items():
        assert distance >= 10, f"{theme.name} palette under {kind}"


def test_theme_colours_are_githubs() -> None:
    assert (LIGHT.bg, LIGHT.ink) == ("#ffffff", "#1f2328")
    assert (DARK.bg, DARK.ink) == ("#0d1117", "#e6edf3")
