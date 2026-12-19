"""The training loop: one function, :func:`train`, that runs a :class:`RunConfig` to the end.

Per update it sets the learning rate from the schedule, runs ``grad_accum`` micro-batches
(each: forward under autocast if a precision is set, cross-entropy plus the mixers' auxiliary
loss, backward), clips the gradient norm and steps AdamW. Training batches come from a
:class:`~attnlab.data.loader.BatchSource`: token shards
(:class:`~attnlab.data.loader.TokenShardLoader`, ``data.source: shards``) or synthetic
multi-query associative recall (:class:`~attnlab.data.synthetic.MQARBatches`,
``data.source: mqar``). Either way a batch is a pure function of ``(seed, batch index)``: two
runs that differ only in the mechanism see identical text (or identical recall examples). With
MQAR only the answer positions carry a target (the rest are ``-100`` and skipped by the loss),
so ``train_loss`` and ``val_loss`` are averages over answer positions, and the run ends by
scoring recall: ``metrics.mqar_accuracy``.

What the results JSON records (see :mod:`attnlab.train.results`):

* After the micro-batches of every update and before ``optimizer.step()``, the loop checks that
  the update's mean cross-entropy and the global gradient norm are finite, and raises
  ``RuntimeError`` at the first one that is not, so a diverged run stops at once and neither
  the weights nor the last checkpoint are touched afterwards. The two scalars are read back
  from the device together, one host sync per update, which is negligible next to an update of
  tens of thousands of tokens.
* ``history`` has an entry at ``step`` 0, at every ``eval_every``-th step and at the last
  step. ``step`` counts completed updates, except that the entry at 0 is written *before* the
  first update: its ``train_loss`` is the loss at initialisation on the first batch (about
  ``ln(vocab_size)``) and its ``val_loss`` is ``None``. At a later entry ``train_loss`` is the
  loss of the update that brought the count to ``step`` (measured on that update's batches
  before the weights changed), ``lr`` is that update's learning rate and ``val_loss`` is the
  validation loss after the update. ``train_loss_avg`` is the mean of ``train_loss`` over all
  updates since the previous entry (the entry at step 0 does not start a window, so the first
  window is updates 0 to ``eval_every - 1``; at step 0 it equals ``train_loss``): a steadier
  curve than the single update's loss, which is what ``train_loss`` reports. ``train_seconds``
  is the training time so far (wall clock, excluding validation and checkpointing) when the
  entry was written, ``None`` at step 0; a calibration run takes throughput from two entries.
* Before each update the loop calls ``set_dense_warmup(update < train.indexer_warmup_steps)`` on
  every module that defines it (DeepSeek sparse attention's indexer warm-up), and warns once at
  the start if ``indexer_warmup_steps > 0`` but no module defines it; validation runs in
  whichever mode the last update used.
* ``train_loss`` is the cross-entropy only; the auxiliary loss is optimised but not reported,
  so runs with and without one stay comparable.
* ``train_tokens_per_s`` divides the tokens trained on by the wall time spent training,
  excluding validation and checkpointing; a resumed run adds the training time of every
  session.

Resuming. Every checkpoint carries the loop's own state next to the weights and the optimiser:
the ``history`` so far, the training time so far, the partly filled loss window
(``interval_loss_sum`` and ``interval_updates``) and the earlier ``resumes``. With
``resume_from`` set, :func:`train` restores all of it and continues at the checkpoint's step.
Nothing else needs saving: a batch is a pure function of ``(seed, batch index)``, the schedule
of the update number, and no training operation draws random numbers, so the resumed run's
numbers equal the uninterrupted run's (``tests/integration/test_resume.py`` checks it with a
checkpoint in the middle of an eval window, where the loss window is only half full). The
run's config must equal the checkpoint's; see :func:`train`.
"""

from __future__ import annotations

import copy
import logging
import math
import time
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from attnlab.data.loader import BatchSource, TokenShardLoader
from attnlab.data.shards import meta_sha256, read_meta, verify_shards
from attnlab.data.synthetic import MQARBatches
from attnlab.eval.metrics import validation_loss
from attnlab.eval.recall import mqar_accuracy
from attnlab.models.decoder import DecoderLM
from attnlab.positional.extend import apply_transforms
from attnlab.train.checkpoint import (
    latest_checkpoint,
    load_checkpoint,
    prune_checkpoints,
    restore_training,
    save_checkpoint,
)
from attnlab.train.config import RunConfig
from attnlab.train.device import resolve_device, resolve_precision
from attnlab.train.optim import build_optimizer, lr_at
from attnlab.train.results import git_info, result_path, write_run_result
from attnlab.utils.seed import set_seed

log = logging.getLogger(__name__)


def forward_loss(
    model: DecoderLM, x: Tensor, y: Tensor, *, autocast_dtype: torch.dtype | None
) -> tuple[Tensor, Tensor]:
    """One forward pass: ``(total_loss, cross_entropy)`` for the batch ``(x, y)``.

    ``total_loss`` is what gets back-propagated: the cross-entropy plus the summed auxiliary
    loss of the mixers when any reports one. The loss is computed in float32 even under
    autocast.
    """
    with torch.autocast(
        device_type=x.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None
    ):
        out = model(x)
    ce = F.cross_entropy(out.logits.reshape(-1, out.logits.shape[-1]).float(), y.reshape(-1))
    total = ce if out.aux_loss is None else ce + out.aux_loss.float()
    return total, ce


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sync(device: torch.device) -> None:
    """Wait for queued accelerator work so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class DivergedError(RuntimeError):
    """A training or validation loss, or the gradient norm, became non-finite.

    A ``RuntimeError`` (callers that catch that keep working) that tells a diverged run apart
    from other runtime failures: a launcher must not retry it, because the same config from
    the same checkpoint diverges again. ``step`` is the update at which it happened.
    """

    def __init__(self, message: str, step: int) -> None:
        super().__init__(message)
        self.step = step


def _check_finite(
    name: str,
    value: float,
    step: int,
    last_checkpoint: Path | None = None,
    *,
    before_update: bool = False,
) -> float:
    """Return ``value`` if it is finite; otherwise raise :class:`DivergedError` naming the step.

    The message also names ``last_checkpoint`` (the newest periodic checkpoint this run
    wrote), or says that none exists, so the reader knows where a restart can begin. With
    ``before_update`` (the value was checked before ``optimizer.step()``) it adds that update
    ``step`` was not applied, so the weights are still those after ``step - 1`` updates, and
    what to try.
    """
    if not math.isfinite(value):
        saved = f"last checkpoint: {last_checkpoint}" if last_checkpoint else "no checkpoint saved"
        hint = (
            f"; update {step} was not applied, the weights are those after {step - 1} updates. "
            "Try a lower optim.lr or check optim.grad_clip"
            if before_update
            else ""
        )
        raise DivergedError(
            f"{name} is {value} at step {step}: the run diverged ({saved}){hint}", step
        )
    return value


def _make_sources(cfg: RunConfig) -> tuple[BatchSource, BatchSource]:
    """The ``(train, validation)`` batch sources for ``cfg.data.source``.

    Shards give two loaders over the same directory. MQAR gives one :class:`MQARBatches`
    for both: its training and validation batches come from seed streams that cannot coincide.
    """
    d = cfg.data
    if d.source == "mqar":
        assert d.mqar_kv_pairs is not None  # DataConfig guarantees it for this source
        mqar = MQARBatches(d.batch_size, d.seq_len, d.mqar_kv_pairs, cfg.model.vocab_size, cfg.seed)
        return mqar, mqar
    assert d.data_dir is not None  # DataConfig guarantees it for this source
    data_dir = Path(d.data_dir)
    return (
        TokenShardLoader(data_dir, "train", d.batch_size, d.seq_len, cfg.seed),
        TokenShardLoader(data_dir, "val", d.batch_size, d.seq_len, cfg.seed),
    )


def _data_meta_sha256(cfg: RunConfig) -> str | None:
    """SHA-256 of the shards' ``meta.json``; ``None`` for synthetic data (nothing to pin)."""
    if cfg.data.data_dir is None:
        return None
    return meta_sha256(Path(cfg.data.data_dir))


def _check_compatible(cfg: RunConfig) -> None:
    if cfg.data.seq_len > cfg.model.max_seq_len:
        raise ValueError(
            f"data.seq_len={cfg.data.seq_len} exceeds model.max_seq_len={cfg.model.max_seq_len}"
        )
    if cfg.data.data_dir is None:
        # MQAR: building the source checks that the pairs, length and vocabulary fit together.
        _make_sources(cfg)
        return
    # Content check of every shard (presence, length, SHA-256) and the dtype, before any
    # compute is spent on a truncated, edited or wrongly typed shard.
    verify_shards(Path(cfg.data.data_dir))
    shard_vocab = read_meta(Path(cfg.data.data_dir)).vocab_size
    if shard_vocab != cfg.model.vocab_size:
        raise ValueError(
            f"model.vocab_size={cfg.model.vocab_size} does not match the shards' "
            f"vocab_size={shard_vocab}"
        )


def _first_difference(
    saved: dict[str, Any], current: dict[str, Any], prefix: str = ""
) -> str | None:
    """The dotted key of the first entry where two config dicts differ, or ``None`` if equal.

    Keys are visited in the order of ``saved``, then those only ``current`` has; nested dicts
    are entered, everything else (numbers, strings, lists, tuples) is compared as a whole.
    """
    for key in [*saved, *(k for k in current if k not in saved)]:
        if key not in saved or key not in current:
            return prefix + key
        a, b = saved[key], current[key]
        if isinstance(a, dict) and isinstance(b, dict):
            nested = _first_difference(a, b, f"{prefix}{key}.")
            if nested is not None:
                return nested
        elif a != b:
            return prefix + key
    return None


def _resume_checkpoint(cfg: RunConfig, ckpt_dir: Path) -> Path | None:
    """The checkpoint ``cfg.resume_from`` names, or ``None`` for no resume (see :func:`train`)."""
    if cfg.resume_from is None:
        return None
    if cfg.resume_from == "latest":
        return latest_checkpoint(ckpt_dir)
    path = Path(cfg.resume_from)
    if not path.is_file():
        raise FileNotFoundError(f"resume_from checkpoint {path} does not exist")
    return path


def train(
    cfg: RunConfig,
    *,
    on_checkpoint: Callable[[Path], None] | None = None,
    git: dict[str, Any] | None = None,
) -> Path:
    """Run ``cfg`` to completion and return the path of the results JSON it wrote.

    Checkpoints go to ``<checkpoint_dir>/<experiment>/<run>/step_<n>.pt`` every
    ``checkpoint_every`` updates (never when it is 0) and to ``final.pt`` at the end; the
    results JSON records the final path under ``checkpoint``. With
    ``train.keep_last_checkpoints`` positive only that many periodic files are kept.
    ``on_checkpoint(path)``, if given, is called after every save (periodic and final) and
    after the pruning that follows it: a Modal run commits its volume there, and a test raises
    from it to simulate a preemption.

    ``cfg.resume_from`` continues an interrupted run from a checkpoint (a path, or ``"latest"``
    for the newest file of this run, ``final.pt`` included; no file means a fresh start). The
    checkpoint's config must equal ``cfg`` once ``transforms`` are applied, ``resume_from``
    aside, or it raises before any update. The weights come from the checkpoint, so
    ``init_from`` is not loaded again; ``transforms`` still run (the checkpoint already holds
    the transformed layout). The results JSON lists each restart under ``resumes``, with the git
    commit, dirty flag and data hash of the session that did the resuming (the top-level fields
    describe the last session only).

    ``cfg.transforms`` (for example DroPE) are applied to the model after ``init_from`` is
    loaded; the checkpoints and results JSON then record the transformed model config.

    The git commit and dirty flag are read once, before training starts. ``git`` supplies them
    instead (the shape :func:`~attnlab.train.results.git_info` returns): a remote container has
    no ``.git``, so its launcher reads them locally and passes them in, which also pins one
    commit across the retries of a run.

    Raises:
        FileExistsError: the results JSON of this ``experiment``/``run`` already exists; it is
            checked first, so no compute is spent. Use a different run name.
        FileNotFoundError: ``resume_from`` is a path that is not a file.
        ValueError: ``data.seq_len`` exceeds ``model.max_seq_len``, the model's vocabulary
            differs from the shards', or a shard is missing, truncated, edited (SHA-256) or
            not ``uint16``, or ``resume_from``'s checkpoint was saved from a different config
            (the message names the first differing dotted key). With ``data.source: mqar``,
            ``data.mqar_kv_pairs``, ``data.seq_len`` and ``model.vocab_size`` do not fit
            together (see :func:`~attnlab.data.synthetic.make_mqar`).
        DivergedError: (a ``RuntimeError``) the training loss, the gradient norm or the
            validation loss became non-finite; the message names the step and the last
            checkpoint this run wrote.
    """
    target = result_path(cfg)
    if target.exists():
        raise FileExistsError(
            f"result file {target} already exists and would be overwritten; "
            "choose a different run name (or remove the file if the old run is disposable)"
        )
    ckpt_dir = Path(cfg.checkpoint_dir) / cfg.experiment / cfg.run
    resume_path = _resume_checkpoint(cfg, ckpt_dir)
    started_at = _now()
    git = git_info() if git is None else git
    set_seed(cfg.seed)
    _check_compatible(cfg)
    device = resolve_device(cfg.train.device)
    autocast_dtype = resolve_precision(cfg.train.precision, device)

    if cfg.transforms:
        # A transform edits the model config, which is the run config's own ``model``: work on a
        # copy so the caller's config keeps describing the model it asked for.
        cfg = copy.deepcopy(cfg)
    model = DecoderLM(cfg.model).to(device)
    if cfg.init_from is not None and resume_path is None:  # a checkpoint holds the weights
        load_checkpoint(Path(cfg.init_from), model=model)
    apply_transforms(model, cfg.transforms)  # after loading: the checkpoint has the old layout
    optimizer = build_optimizer(model, cfg.optim)

    train_loader, val_loader = _make_sources(cfg)
    final_path = ckpt_dir / "final.pt"

    t, o = cfg.train, cfg.optim
    history: list[dict[str, Any]] = []
    train_seconds = 0.0
    final_train_loss = float("nan")
    final_val_loss = float("nan")
    final_train_loss_avg = float("nan")
    interval_loss_sum = 0.0  # cross-entropy summed over the updates since the last history entry
    interval_updates = 0
    resumes: list[dict[str, Any]] = []
    start = 0
    last_checkpoint: Path | None = None
    if resume_path is not None:
        current = {k: v for k, v in cfg.to_dict().items() if k != "resume_from"}

        def require_same_config(saved: dict[str, Any]) -> None:
            differs = _first_difference(
                {k: v for k, v in saved.items() if k != "resume_from"}, current
            )
            if differs is not None:
                raise ValueError(
                    f"cannot resume from {resume_path}: config key {differs!r} differs from the "
                    "checkpoint's (a resumed run must use the config it started with)"
                )

        start, _, state = restore_training(
            resume_path, model=model, optimizer=optimizer, check_config=require_same_config
        )
        if not state:
            raise ValueError(
                f"cannot resume from {resume_path}: it carries no loop state (it was saved "
                "without any, so the history and the loss window cannot be restored)"
            )
        history = list(state["history"])
        train_seconds = float(state["train_seconds"])
        interval_loss_sum = float(state["interval_loss_sum"])
        interval_updates = int(state["interval_updates"])
        resumes = [dict(r) for r in state["resumes"]]
        resumes.append(
            {
                "step": start,
                "checkpoint": str(resume_path),
                # this session's provenance: the final result file describes only the last one
                "git_commit": git["commit"],
                "git_dirty": git["dirty"],
                "data_meta_sha256": _data_meta_sha256(cfg),
            }
        )
        last_checkpoint = resume_path
        if history and history[-1]["val_loss"] is not None:
            # the numbers of the last evaluation: all a run resumed from final.pt reports
            final_train_loss = float(history[-1]["train_loss"])
            final_train_loss_avg = float(history[-1]["train_loss_avg"])
            final_val_loss = float(history[-1]["val_loss"])
        log.info("resuming %s/%s from %s at step %d", cfg.experiment, cfg.run, resume_path, start)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if t.indexer_warmup_steps > 0 and not any(
        callable(getattr(m, "set_dense_warmup", None)) for m in model.modules()
    ):
        warnings.warn(
            f"train.indexer_warmup_steps={t.indexer_warmup_steps} has no effect: no module of "
            f"mixer {cfg.model.mixer!r} defines set_dense_warmup (only DeepSeek sparse "
            "attention does)",
            stacklevel=2,
        )

    def loop_state() -> dict[str, Any]:
        return {
            "history": history,
            "train_seconds": train_seconds,
            "interval_loss_sum": interval_loss_sum,
            "interval_updates": interval_updates,
            "resumes": resumes,
        }

    log.info(
        "run %s/%s on %s, %s",
        cfg.experiment,
        cfg.run,
        device,
        "float32" if autocast_dtype is None else f"{autocast_dtype} autocast",
    )
    model.train()
    _sync(device)
    clock = time.perf_counter()
    for update in range(start, t.max_steps):
        lr = lr_at(
            update,
            base_lr=o.lr,
            warmup_steps=o.warmup_steps,
            max_steps=t.max_steps,
            min_lr_ratio=o.min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        for module in model.modules():
            set_dense_warmup = getattr(module, "set_dense_warmup", None)
            if callable(set_dense_warmup):
                set_dense_warmup(update < t.indexer_warmup_steps)

        optimizer.zero_grad(set_to_none=True)
        ce_sum = torch.zeros((), device=device)
        for micro in range(t.grad_accum):
            x, y = train_loader.batch(update * t.grad_accum + micro)
            total, ce = forward_loss(
                model, x.to(device), y.to(device), autocast_dtype=autocast_dtype
            )
            (total / t.grad_accum).backward()
            ce_sum += ce.detach()
        completed = update + 1
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), o.grad_clip if o.grad_clip > 0 else float("inf")
        )
        # One device-to-host transfer for both scalars; the loss is checked first.
        update_loss, norm_value = torch.stack(
            [ce_sum / t.grad_accum, grad_norm.float().to(ce_sum.device)]
        ).tolist()
        _check_finite("train loss", update_loss, completed, last_checkpoint, before_update=True)
        _check_finite("gradient norm", norm_value, completed, last_checkpoint, before_update=True)
        optimizer.step()
        interval_loss_sum += update_loss
        interval_updates += 1

        is_last = completed == t.max_steps
        if update == 0:  # the loss at initialisation, before the first weight change
            history.append(
                {
                    "step": 0,
                    "train_loss": update_loss,
                    "train_loss_avg": update_loss,
                    "val_loss": None,
                    "lr": lr,
                    "train_seconds": None,
                }
            )
        if completed % t.eval_every == 0 or is_last:
            final_train_loss = update_loss
            final_train_loss_avg = interval_loss_sum / interval_updates
            interval_loss_sum, interval_updates = 0.0, 0
            _sync(device)
            train_seconds += time.perf_counter() - clock
            final_val_loss = _check_finite(
                "validation loss",
                validation_loss(
                    model, val_loader.val_batches(t.eval_batches), autocast_dtype=autocast_dtype
                ),
                completed,
                last_checkpoint,
            )
            history.append(
                {
                    "step": completed,
                    "train_loss": final_train_loss,
                    "train_loss_avg": final_train_loss_avg,
                    "val_loss": final_val_loss,
                    "lr": lr,
                    "train_seconds": train_seconds,
                }
            )
            log.info(
                "step %d/%d train %.4f (avg %.4f) val %.4f lr %.2e",
                completed,
                t.max_steps,
                final_train_loss,
                final_train_loss_avg,
                final_val_loss,
                lr,
            )
            clock = time.perf_counter()
        if t.checkpoint_every and completed % t.checkpoint_every == 0 and not is_last:
            _sync(device)
            train_seconds += time.perf_counter() - clock  # the save is not training time
            last_checkpoint = ckpt_dir / f"step_{completed}.pt"
            save_checkpoint(
                last_checkpoint,
                model=model,
                optimizer=optimizer,
                step=completed,
                cfg=cfg,
                loop_state=loop_state(),
            )
            if t.keep_last_checkpoints > 0:
                prune_checkpoints(ckpt_dir, t.keep_last_checkpoints, protect=last_checkpoint)
            if on_checkpoint is not None:
                on_checkpoint(last_checkpoint)
            clock = time.perf_counter()
    _sync(device)
    train_seconds += time.perf_counter() - clock

    save_checkpoint(
        final_path,
        model=model,
        optimizer=optimizer,
        step=t.max_steps,
        cfg=cfg,
        loop_state=loop_state(),
    )
    if on_checkpoint is not None:
        on_checkpoint(final_path)
    tokens_seen = t.max_steps * t.grad_accum * cfg.data.batch_size * cfg.data.seq_len
    metrics: dict[str, Any] = {
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "final_train_loss_avg": final_train_loss_avg,
        "tokens_seen": tokens_seen,
        "train_tokens_per_s": tokens_seen / max(train_seconds, 1e-9),
        "num_params": model.num_params(),
        "num_embedding_params": model.num_embedding_params(),
        "num_non_embedding_params": model.num_non_embedding_params(),
        "softmax_impls": model.softmax_impls(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        ),
        "history": history,
    }
    if cfg.data.source == "mqar":
        metrics["mqar_accuracy"] = mqar_accuracy(
            model,
            val_loader.val_batches(t.eval_batches),
            autocast_dtype=autocast_dtype,
        )
    return write_run_result(
        cfg,
        metrics,
        started_at=started_at,
        finished_at=_now(),
        device=str(device),
        data_meta_sha256=_data_meta_sha256(cfg),
        checkpoint=str(final_path),
        git=git,
        resumes=resumes,
    )
