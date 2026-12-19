"""Run configuration: one YAML file describes one training run.

:class:`RunConfig` nests the model shapes (:class:`~attnlab.models.config.ModelConfig`), the
data source, the optimiser and the training schedule, plus where results and checkpoints go.
:func:`load_config` reads a YAML file and applies ``dotted.key=value`` overrides, so a sweep
is "the same file with one key changed" and the full config of every run lands in its results
JSON.

The loader is strict on purpose: an unknown key, a missing required key or a value of the
wrong type raises ``ValueError`` naming the dotted key, because a typo such as
``optim.learning_rate`` must not silently fall back to a default and run the wrong
experiment. Relative paths (``data_dir``, ``results_dir``, ``checkpoint_dir``) are relative to
the directory the run is started from.
"""

from __future__ import annotations

import dataclasses
import re
import types
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

from attnlab.models.config import ModelConfig


def _positive(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


@dataclass
class DataConfig:
    """Where a run's training batches come from and how a batch is cut.

    ``batch_size`` is the number of sequences per forward pass (the micro-batch when
    ``TrainConfig.grad_accum > 1``).

    ``source`` is ``"shards"`` (the default: token shards in ``data_dir``, see
    :class:`~attnlab.data.loader.TokenShardLoader`) or ``"mqar"`` (synthetic multi-query
    associative recall, see :class:`~attnlab.data.synthetic.MQARBatches`; the run needs no
    ``data_dir`` and ``mqar_kv_pairs`` sets the number of key-value pairs per sequence).
    """

    seq_len: int
    batch_size: int
    data_dir: str | None = None
    source: str = "shards"
    mqar_kv_pairs: int | None = None

    def __post_init__(self) -> None:
        _positive("data.seq_len", self.seq_len)
        _positive("data.batch_size", self.batch_size)
        if self.source not in ("shards", "mqar"):
            raise ValueError(f"data.source must be 'shards' or 'mqar', got {self.source!r}")
        if self.source == "shards":
            if self.data_dir is None:
                raise ValueError("data.data_dir is required when data.source is 'shards'")
            if self.mqar_kv_pairs is not None:
                raise ValueError("data.mqar_kv_pairs applies only when data.source is 'mqar'")
        else:
            if self.data_dir is not None:
                raise ValueError("data.data_dir must not be set when data.source is 'mqar'")
            if self.mqar_kv_pairs is None:
                raise ValueError("data.mqar_kv_pairs is required when data.source is 'mqar'")
            _positive("data.mqar_kv_pairs", self.mqar_kv_pairs)
            if self.seq_len < 4 * self.mqar_kv_pairs:
                raise ValueError(
                    f"data.seq_len={self.seq_len} is too short for "
                    f"data.mqar_kv_pairs={self.mqar_kv_pairs}: need at least "
                    f"{4 * self.mqar_kv_pairs}"
                )


@dataclass
class OptimConfig:
    """AdamW with a linear warmup into a cosine decay (see :func:`attnlab.train.optim.lr_at`).

    ``grad_clip`` is the global gradient-norm limit; ``0`` turns clipping off.

    ``weight_decay`` applies to the weights of linear and convolution projections only (the
    rule is :func:`attnlab.train.optim.decay_parameter_names`). ``decay_token_embedding``
    decides the one contested case, the token embedding, which is also the tied output head:
    ``False`` (the default) leaves it undecayed, ``True`` decays it like a projection. It is a
    config field so every results file states which choice the run made.
    """

    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    decay_token_embedding: bool = False
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0


@dataclass
class TrainConfig:
    """How long to train and how often to evaluate and checkpoint.

    ``max_steps`` counts optimiser updates; each update consumes ``grad_accum`` micro-batches.
    ``checkpoint_every = 0`` writes only the final checkpoint. ``device`` is ``auto``, ``cpu``,
    ``cuda``, ``cuda:N`` or ``mps``; ``precision`` is ``auto``, ``fp32`` or ``bf16``.
    ``keep_last_checkpoints`` keeps only that many ``step_<n>.pt`` files of the run (the newest);
    ``0`` keeps them all, and ``final.pt`` is never deleted. ``indexer_warmup_steps`` is the
    number of first updates during which mixers that define ``set_dense_warmup`` (DeepSeek
    sparse attention) attend densely while their indexer learns.
    """

    max_steps: int
    eval_every: int
    eval_batches: int
    checkpoint_every: int = 0
    device: str = "auto"
    precision: str = "auto"
    grad_accum: int = 1
    indexer_warmup_steps: int = 0
    keep_last_checkpoints: int = 0

    def __post_init__(self) -> None:
        _positive("train.max_steps", self.max_steps)
        _positive("train.eval_every", self.eval_every)
        _positive("train.eval_batches", self.eval_batches)
        _positive("train.grad_accum", self.grad_accum)
        if self.checkpoint_every < 0:
            raise ValueError(f"train.checkpoint_every must be >= 0, got {self.checkpoint_every}")
        if self.keep_last_checkpoints < 0:
            raise ValueError(
                f"train.keep_last_checkpoints must be >= 0, got {self.keep_last_checkpoints}"
            )
        if self.indexer_warmup_steps < 0:
            raise ValueError(
                f"train.indexer_warmup_steps must be >= 0, got {self.indexer_warmup_steps}"
            )


@dataclass
class RunConfig:
    """Everything one run needs; the results JSON stores :meth:`to_dict` of it.

    ``init_from`` is the path of a checkpoint whose model weights start the run (the optimiser
    and step count are not restored). ``transforms`` is a list of model transforms applied
    after those weights are loaded and before the optimiser is built (see
    :func:`attnlab.positional.extend.apply_transforms`), for example
    ``[{"name": "drope", "qk_norm": true}]``; they edit the run's model config, so the saved
    config and checkpoints describe the transformed model.

    ``resume_from`` continues an interrupted run: a checkpoint path, or ``"latest"`` for the
    newest checkpoint in this run's own directory (a fresh start when there is none, which is
    what an automatic retry after a preemption wants). The checkpoint must come from the same
    config, ``resume_from`` aside; see :func:`attnlab.train.loop.train`.

    Two consequences. The check that ``data.seq_len`` fits ``model.max_seq_len`` runs *before*
    the transforms, against the model as configured here, so ``extend_context`` cannot be used
    to train at a length above that (it is for evaluating the extended model). And a saved run
    config must not be fed back as input: it still lists ``transforms`` but its ``model`` is
    already transformed, so applying them again would fail or compound; use the original config
    with ``init_from`` pointing at the checkpoint instead.
    """

    experiment: str
    run: str
    seed: int
    model: ModelConfig
    data: DataConfig
    optim: OptimConfig
    train: TrainConfig
    results_dir: str = "results"
    checkpoint_dir: str = "checkpoints"
    init_from: str | None = None
    resume_from: str | None = None
    transforms: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in ("experiment", "run"):
            value = getattr(self, name)
            if not value or "/" in value or "\\" in value or value in (".", ".."):
                raise ValueError(
                    f"{name} must be a plain non-empty name (it names a file), got {value!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dicts (deep-copied); tuples such as ``betas`` stay tuples."""
        return dataclasses.asdict(self)


class _Loader(yaml.SafeLoader):
    """YAML loader that reads ``3e-4`` as a float.

    PyYAML follows YAML 1.1, where a float needs a dot, so ``lr: 3e-4`` would load as the
    *string* ``"3e-4"``. Experiment configs write learning rates exactly like that.
    """


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
        |\.[0-9_]+(?:[eE][-+][0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _yaml_value(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)


def _coerce(value: Any, hint: Any, key: str) -> Any:
    """Check ``value`` against the type ``hint`` of config key ``key``; return it normalised.

    Ints are accepted where a float is expected; YAML lists become tuples where a tuple is
    expected. Anything else that does not match raises ``ValueError`` naming the key.
    """

    def bad(expected: str) -> ValueError:
        return ValueError(f"config key {key!r} must be {expected}, got {value!r}")

    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        options = [a for a in get_args(hint) if a is not type(None)]
        if value is None and len(options) < len(get_args(hint)):
            return None
        if len(options) != 1:
            raise TypeError(f"unsupported union type for config key {key!r}")
        return _coerce(value, options[0], key)
    if hint is Any:
        return value
    if hint is bool:
        if not isinstance(value, bool):
            raise bad("true or false")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise bad("an integer")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise bad("a number")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise bad("a string")
        return value
    if origin is tuple:
        item_hints = get_args(hint)
        if not isinstance(value, list | tuple) or len(value) != len(item_hints):
            raise bad(f"a list of {len(item_hints)} values")
        return tuple(
            _coerce(v, h, f"{key}[{i}]")
            for i, (v, h) in enumerate(zip(value, item_hints, strict=True))
        )
    if origin is list:
        if not isinstance(value, list):
            raise bad("a list")
        (item_hint,) = get_args(hint)
        return [_coerce(v, item_hint, f"{key}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
            raise bad("a mapping with string keys")
        return dict(value)
    raise TypeError(f"unsupported type {hint!r} for config key {key!r}")


def _build(cls: type, data: Any, prefix: str) -> Any:
    """Construct dataclass ``cls`` from the mapping ``data``, strictly (see module docstring)."""
    if not isinstance(data, dict):
        raise ValueError(f"config section {prefix.rstrip('.') or 'top level'!r} must be a mapping")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for name in data:
        if name not in fields:
            raise ValueError(f"unknown config key {prefix + str(name)!r}")
    for name, f in fields.items():
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        if required and name not in data:
            raise ValueError(f"missing required config key {prefix + name!r}")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        if isinstance(hint, type) and dataclasses.is_dataclass(hint):
            kwargs[name] = _build(hint, value, f"{prefix}{name}.")
        else:
            kwargs[name] = _coerce(value, hint, prefix + name)
    return cls(**kwargs)


def _apply_override(raw: dict[str, Any], item: str) -> None:
    """Set ``dotted.key`` to the YAML value in ``item`` (``"dotted.key=value"``) inside ``raw``."""
    key, equals, text = item.partition("=")
    key = key.strip()
    if not equals or not key:
        raise ValueError(f"override {item!r} must look like key=value")
    parts = key.split(".")
    node = raw
    for depth, part in enumerate(parts[:-1]):
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ValueError(
                f"unknown config key {'.'.join(parts[: depth + 2])!r}: "
                f"{'.'.join(parts[: depth + 1])!r} is not a section"
            )
        node = child
    node[parts[-1]] = _yaml_value(text)


def load_config(path: Path, overrides: Sequence[str] = ()) -> RunConfig:
    """Read the YAML at ``path``, apply ``key=value`` ``overrides``, build a :class:`RunConfig`.

    Override values are parsed as YAML: ``optim.lr=3e-4`` is a float, ``train.max_steps=20`` an
    int, ``model.layers=[mha, mqa]`` a list. Raises ``ValueError`` for an unknown key, a
    missing required key, a value of the wrong type or a malformed override.
    """
    raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    for item in overrides:
        _apply_override(raw, item)
    cfg = _build(RunConfig, raw, "")
    assert isinstance(cfg, RunConfig)
    return cfg
