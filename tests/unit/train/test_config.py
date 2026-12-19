"""Tests for run configuration loading and dotted overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from attnlab.models.decoder import DecoderLM
from attnlab.train.config import RunConfig, load_config

pytestmark = pytest.mark.unit

CONFIGS = Path(__file__).resolve().parents[3] / "configs"

MINIMAL = """\
experiment: exp
run: r0
seed: 3
model: {d_model: 32, n_layers: 1, n_heads: 4}
data: {data_dir: somewhere, seq_len: 16, batch_size: 2}
optim: {lr: 3e-4, betas: [0.8, 0.9]}
train: {max_steps: 10, eval_every: 5, eval_batches: 2}
"""


def _write(tmp_path: Path, text: str = MINIMAL) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_yaml_scientific_notation_without_a_dot_is_a_float(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path))
    assert cfg.optim.lr == 3e-4
    assert isinstance(cfg.optim.lr, float)


def test_betas_list_becomes_tuple(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path))
    assert cfg.optim.betas == (0.8, 0.9)
    assert isinstance(cfg.optim.betas, tuple)


def test_defaults_fill_unset_fields(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path))
    assert cfg.optim.warmup_steps == 100
    assert cfg.train.device == "auto"
    assert cfg.results_dir == "results"
    assert cfg.init_from is None


def test_override_parses_yaml_values(tmp_path: Path) -> None:
    cfg = load_config(
        _write(tmp_path),
        ["optim.lr=3e-5", "train.max_steps=20", "model.layers=[mha, mqa]", "init_from=a/b.pt"],
    )
    assert cfg.optim.lr == 3e-5
    assert isinstance(cfg.optim.lr, float)
    assert cfg.train.max_steps == 20
    assert cfg.model.layers == ["mha", "mqa"]
    assert cfg.init_from == "a/b.pt"


def test_override_can_add_a_free_form_mixer_kwarg(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path), ["model.mixer_kwargs.sink_logit=true"])
    assert cfg.model.mixer_kwargs == {"sink_logit": True}


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ("train.max_stepz=20", "train.max_stepz"),
        ("lr=1", "lr"),
        ("nonsense.key=1", "nonsense"),
        ("optim.lr.deeper=1", "optim.lr"),
    ],
)
def test_unknown_override_key_raises(tmp_path: Path, override: str, named: str) -> None:
    with pytest.raises(ValueError, match=named):
        load_config(_write(tmp_path), [override])


def test_override_without_equals_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="key=value"):
        load_config(_write(tmp_path), ["train.max_steps"])


def test_unknown_key_in_file_raises(tmp_path: Path) -> None:
    text = MINIMAL.replace("lr: 3e-4,", "learning_rate: 3e-4,")
    with pytest.raises(ValueError, match=r"optim\.learning_rate"):
        load_config(_write(tmp_path, text))


def test_missing_required_key_raises(tmp_path: Path) -> None:
    text = MINIMAL.replace("seed: 3\n", "")
    with pytest.raises(ValueError, match="seed"):
        load_config(_write(tmp_path, text))


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ("seed=abc", "seed"),
        ("optim.lr=fast", "optim.lr"),
        ("train.max_steps=2.5", "train.max_steps"),
        ("optim.betas=[0.9]", "optim.betas"),
        ("model.layers=3", "model.layers"),
    ],
)
def test_wrong_type_raises_naming_the_key(tmp_path: Path, override: str, named: str) -> None:
    with pytest.raises(ValueError, match=named):
        load_config(_write(tmp_path), [override])


@pytest.mark.parametrize(
    "override",
    ["train.max_steps=0", "train.eval_every=0", "train.grad_accum=0", "data.batch_size=0"],
)
def test_nonpositive_counts_raise(tmp_path: Path, override: str) -> None:
    with pytest.raises(ValueError, match="must be"):
        load_config(_write(tmp_path), [override])


def test_to_dict_round_trips_through_load(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path))
    assert isinstance(cfg, RunConfig)
    data = cfg.to_dict()
    assert data["optim"]["betas"] == (0.8, 0.9)
    assert data["model"]["d_model"] == 32
    # a plain-dict copy: editing it does not touch the config
    data["model"]["d_model"] = 999
    assert cfg.model.d_model == 32


def test_shipped_smoke_config_loads() -> None:
    cfg = load_config(CONFIGS / "smoke.yaml")
    assert (cfg.data.batch_size, cfg.data.seq_len) == (8, 64)
    assert cfg.train.max_steps == 40
    assert cfg.train.device == "cpu"
    assert cfg.train.precision == "fp32"


def test_base_config_is_about_30m_parameters() -> None:
    cfg = load_config(CONFIGS / "base_30m.yaml")
    assert cfg.model.max_seq_len == 1024
    assert 29.5e6 < DecoderLM(cfg.model).num_params() < 30.5e6


def test_keep_last_checkpoints_defaults_to_keeping_all(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path)).train.keep_last_checkpoints == 0
    loaded = load_config(_write(tmp_path), ["train.keep_last_checkpoints=2"])
    assert loaded.train.keep_last_checkpoints == 2


def test_negative_keep_last_checkpoints_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="keep_last_checkpoints"):
        load_config(_write(tmp_path), ["train.keep_last_checkpoints=-1"])


def test_resume_from_defaults_to_none_and_loads(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path)).resume_from is None
    assert load_config(_write(tmp_path), ["resume_from=latest"]).resume_from == "latest"
    with pytest.raises(ValueError, match="resume_from"):
        load_config(_write(tmp_path), ["resume_from=3"])


def test_data_source_defaults_to_shards_and_needs_a_data_dir(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path))
    assert (cfg.data.source, cfg.data.mqar_kv_pairs) == ("shards", None)
    text = MINIMAL.replace("data_dir: somewhere, ", "")
    with pytest.raises(ValueError, match=r"data\.data_dir"):
        load_config(_write(tmp_path, text))


MQAR = ["data.source=mqar", "data.data_dir=null", "data.mqar_kv_pairs=4", "data.seq_len=16"]


def test_mqar_source_loads_without_a_data_dir(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path), MQAR)
    assert (cfg.data.source, cfg.data.data_dir, cfg.data.mqar_kv_pairs) == ("mqar", None, 4)


@pytest.mark.parametrize(
    ("overrides", "named"),
    [
        (["data.source=text"], r"data\.source"),
        (["data.mqar_kv_pairs=0"], r"data\.mqar_kv_pairs"),  # shards + the pair count is ignored
        ([*MQAR[:2], "data.seq_len=16"], r"data\.mqar_kv_pairs"),  # mqar without pairs
        ([*MQAR[:1], *MQAR[2:]], r"data\.data_dir"),  # mqar with a data_dir
        ([*MQAR[:-1], "data.seq_len=15"], r"data\.seq_len"),  # shorter than 4 * pairs
    ],
)
def test_data_source_validation_names_the_key(
    tmp_path: Path, overrides: list[str], named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        load_config(_write(tmp_path), overrides)


def test_shipped_mqar_smoke_config_loads() -> None:
    cfg = load_config(CONFIGS / "mqar_smoke.yaml")
    assert (cfg.data.source, cfg.data.data_dir, cfg.data.mqar_kv_pairs) == ("mqar", None, 8)
    assert (cfg.model.vocab_size, cfg.data.seq_len, cfg.train.max_steps) == (64, 64, 300)
    assert cfg.train.device == "cpu"
