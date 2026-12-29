"""Diagnostic statistics for autoencoder training and question retrieval.

Everything here is read-only. Training statistics use fixed-size samples drawn
from their own random generator, so they neither consume the training shuffle
nor change any weights. Only aggregate numbers and fixed labels are recorded;
question text, chunk text, file paths, and credentials are never logged.
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from corpusfit.device import as_numpy

LOGGER = logging.getLogger("corpusfit.metrics")
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    LOGGER.addHandler(_handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False

SAMPLE_SEED = 0x5EED
EVAL_SAMPLE_SIZE = 4_096
EPOCH_SAMPLE_SIZE = 128
ACTIVATION_SAMPLE_SIZE = 512
PROJECTION_SAMPLE_SIZE = 2_048
PAIR_SAMPLES = 4_096
NEIGHBOR_QUERIES = 64
NEIGHBOR_TRUTH_K = 10
NEIGHBOR_KS = (10, 100)
NEIGHBOR_POOL_SIZE = 20_000
RETRIEVAL_SAMPLE_SIZE = 20_000

MIN_PCA_RATIO = 0.8
MIN_NEIGHBOR_RECALL_100 = 0.9
BOTTOM_RANK_FRACTION = 0.9
MIN_CANDIDATES_FOR_RANK_WARNING = 20

_BATCH = 1024


def _num(value: Any) -> float | None:
    """JSON-safe float: non-finite values become ``None``."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


def safely(label: str, compute: Callable[[], Any], default: Any = None) -> Any:
    """Run a diagnostic without letting it fail training or retrieval."""
    try:
        with np.errstate(all="ignore"):
            return compute()
    except Exception as exc:  # noqa: BLE001 - diagnostics must never break the caller
        LOGGER.warning("%s statistics unavailable (%s)", label, type(exc).__name__)
        return default


def sample_indices(count: int, limit: int, seed: int = SAMPLE_SEED) -> np.ndarray:
    """Deterministic, evenly spread row sample of at most ``limit`` rows."""
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, count, limit + 1).astype(np.int64)
    widths = np.diff(edges)
    return edges[:-1] + (rng.random(limit) * widths).astype(np.int64)


def _take(matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if indices.shape[0] == matrix.shape[0]:
        return np.asarray(matrix)
    return matrix[indices]


def mean_predictor_mse(data: np.ndarray) -> float:
    """Per-element variance around the column mean."""
    if data.shape[0] == 0:
        return 0.0
    mean = data.mean(axis=0)
    total = 0.0
    for start in range(0, data.shape[0], _BATCH * 4):
        block = data[start : start + _BATCH * 4] - mean
        total += float(np.einsum("ij,ij->", block, block))
    return total / data.size


def variance_explained(mse: float | None, baseline: float | None) -> float | None:
    if mse is None or baseline is None or not baseline > 1e-15:
        return None
    return _num(1.0 - float(mse) / float(baseline))


def _reconstruction_mse(model, data: np.ndarray) -> float:
    """MSE of prepared ``data`` under the model's current weights."""
    previous = model.last_compute_device
    try:
        total = 0.0
        for start in range(0, data.shape[0], _BATCH):
            block = data[start : start + _BATCH]
            activations, _ = model._forward(block)
            recon = model.compute.to_numpy(activations[-1])
            diff = recon - block
            total += float(np.einsum("ij,ij->", diff, diff))
        return total / data.size
    finally:
        model.last_compute_device = previous


class TrainingMonitor:
    """Per-epoch and final reconstruction quality measured on fixed samples."""

    def __init__(self, model, data: np.ndarray) -> None:
        self.model = model
        self.sample = _take(data, sample_indices(data.shape[0], EVAL_SAMPLE_SIZE))
        self.epoch_sample = _take(self.sample, sample_indices(self.sample.shape[0], EPOCH_SAMPLE_SIZE))
        self.baseline = mean_predictor_mse(self.sample)
        self.epoch_baseline = mean_predictor_mse(self.epoch_sample)
        self.epochs: list[dict] = []

    def record_epoch(self, epoch: int, loss: float) -> dict:
        mse = _num(_reconstruction_mse(self.model, self.epoch_sample))
        entry = {
            "epoch": int(epoch),
            "loss": _num(loss),
            "mse": mse,
            "variance_explained": variance_explained(mse, self.epoch_baseline),
        }
        self.epochs.append(entry)
        return entry

    def finish(self) -> dict:
        mse = _num(_reconstruction_mse(self.model, self.sample))
        return {
            "eval_sample_size": int(self.sample.shape[0]),
            "mean_predictor_mse": _num(self.baseline),
            "final_mse": mse,
            "variance_explained": variance_explained(mse, self.baseline),
            "epoch_variance_explained": [e["variance_explained"] for e in self.epochs],
        }


def pca_variance_explained(data: np.ndarray, rank: int) -> float | None:
    """Variance explained by a mean-centered PCA of ``rank`` components."""
    rows = np.asarray(data, dtype=np.float64)
    n, dim = rows.shape
    if n < 2:
        return None
    centered = rows - rows.mean(axis=0)
    gram = centered.T @ centered if n >= dim else centered @ centered.T
    eigvals = np.clip(np.linalg.eigvalsh(gram), 0.0, None)[::-1]
    total = float(eigvals.sum())
    if total <= 1e-15:
        return None
    return _num(min(1.0, float(eigvals[: min(rank, eigvals.shape[0])].sum()) / total))


def snapshot_encoder(model) -> list[np.ndarray]:
    return [as_numpy(model._layer(i)[0]) for i in range(model.bottleneck_index)]


def relative_weight_change(before: Sequence[np.ndarray], model) -> list[dict]:
    changes = []
    dims = model.encoder_dims
    for i, old in enumerate(before):
        new = as_numpy(model._layer(i)[0])
        norm = float(np.linalg.norm(old))
        delta = float(np.linalg.norm(new - old))
        changes.append(
            {
                "layer": f"{dims[i]}->{dims[i + 1]}",
                "relative_change": _num(delta / norm) if norm > 0 else None,
            }
        )
    return changes


def activation_stats(model, data: np.ndarray) -> dict:
    """Dead units and active fraction of each ReLU layer on one sample batch."""
    sample = _take(data, sample_indices(data.shape[0], ACTIVATION_SAMPLE_SIZE))
    previous = model.last_compute_device
    try:
        activations, _ = model._forward(sample)
        layers = []
        for i in range(len(model.weights)):
            if not model._layer_has_relu(i):
                continue
            active = model.compute.to_numpy(activations[i + 1]) > 0
            width_in = int(activations[i].shape[1])
            layers.append(
                {
                    "layer": f"{width_in}->{active.shape[1]}",
                    "part": "encoder" if i < model.bottleneck_index else "decoder",
                    "units": int(active.shape[1]),
                    "dead_units": int(np.count_nonzero(~active.any(axis=0))),
                    "active_fraction": _num(active.mean()),
                }
            )
        bottleneck = model.compute.to_numpy(activations[model.bottleneck_index])
        per_chunk = np.count_nonzero(bottleneck != 0, axis=1)
        return {
            "activation_sample_size": int(sample.shape[0]),
            "relu_layers": layers,
            "bottleneck_active_units_per_chunk": _num(per_chunk.mean()),
            "bottleneck_units": int(bottleneck.shape[1]),
        }
    finally:
        model.last_compute_device = previous


def _normalize(matrix: np.ndarray) -> np.ndarray:
    rows = np.array(matrix, dtype=np.float32, copy=True)
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    inverse = np.where(norms > 1e-12, 1.0 / np.where(norms > 1e-12, norms, 1.0), 0.0)
    rows *= inverse[:, None].astype(np.float32)
    return rows


def anisotropy_stats(projected: np.ndarray) -> dict:
    """Mean random-pair cosine and length of the mean unit vector."""
    count = projected.shape[0]
    if count < 2:
        return {"random_pair_cosine": None, "shared_mean_length": None}
    unit = _normalize(_take(projected, sample_indices(count, PROJECTION_SAMPLE_SIZE)))
    rng = np.random.default_rng(SAMPLE_SEED)
    m = unit.shape[0]
    left = rng.integers(0, m, PAIR_SAMPLES)
    right = (left + rng.integers(1, m, PAIR_SAMPLES)) % m
    cosines = np.einsum("ij,ij->i", unit[left], unit[right])
    return {
        "random_pair_cosine": _num(cosines.mean()),
        "shared_mean_length": _num(np.linalg.norm(unit.mean(axis=0, dtype=np.float64))),
    }


def _top_neighbors(unit: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    scores = unit[queries] @ unit.T
    scores[np.arange(queries.shape[0]), queries] = -np.inf
    if k < scores.shape[1]:
        return np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return np.argsort(-scores, axis=1)


def neighbor_recall(full: np.ndarray, projected: np.ndarray) -> dict:
    """Share of each probe's exact top-10 neighbors found in the projected top K.

    ``full`` and ``projected`` are aligned rows of the search pool.
    """
    pool = full.shape[0]
    result: dict[str, Any] = {
        "neighbor_pool_size": int(pool),
        "neighbor_queries": 0,
        "neighbor_truth_k": 0,
        **{f"neighbor_recall_at_{k}": None for k in NEIGHBOR_KS},
    }
    if pool < 3:
        return result
    others = pool - 1
    truth_k = min(NEIGHBOR_TRUTH_K, others)
    rng = np.random.default_rng(SAMPLE_SEED + 1)
    query_count = min(NEIGHBOR_QUERIES, pool)
    queries = rng.choice(pool, size=query_count, replace=False)
    truth = _top_neighbors(_normalize(full), queries, truth_k)
    projected_unit = _normalize(projected)
    result["neighbor_queries"] = int(query_count)
    result["neighbor_truth_k"] = int(truth_k)
    for k in NEIGHBOR_KS:
        found = _top_neighbors(projected_unit, queries, min(k, others))
        hits = sum(np.isin(t, f).sum() for t, f in zip(truth, found))
        result[f"neighbor_recall_at_{k}"] = _num(hits / (query_count * truth_k))
    return result


def fit_warnings(stats: dict) -> list[str]:
    warnings = []
    ratio = stats.get("pca_ratio")
    if ratio is not None and ratio < MIN_PCA_RATIO:
        warnings.append(
            f"variance explained is {ratio:.0%} of PCA's (below {MIN_PCA_RATIO:.0%})"
        )
    recall = stats.get("neighbor_recall_at_100")
    pool = stats.get("neighbor_pool_size") or 0
    if recall is not None and pool > 101 and recall < MIN_NEIGHBOR_RECALL_100:
        warnings.append(
            f"neighbor recall@100 is {recall:.2f} (below {MIN_NEIGHBOR_RECALL_100:.2f})"
        )
    return warnings


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fmt(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def epoch_suffix(model) -> str:
    epochs = getattr(model, "epoch_stats", None)
    if not epochs:
        return ""
    return f", variance explained {_pct(epochs[-1].get('variance_explained'))}"


class FitMetrics:
    """Collects and reports the statistics for one fit stage."""

    def __init__(
        self,
        model,
        vectors: np.ndarray,
        *,
        corpus_id: int,
        corpus_chunks: int,
        epochs: int,
        lr: float,
        batch_size: int,
        stage: str = "256",
        incremental: bool = False,
        before=None,
        on_progress=None,
    ) -> None:
        self.model = model
        self.vectors = vectors
        self.on_progress = on_progress
        self.stats: dict[str, Any] = {}
        self.suffix = "_32" if stage == "32" else ""
        self.before = before
        self.snapshot: list[np.ndarray] | None = None
        config = {
            "corpus_id": int(corpus_id),
            "stage": stage,
            "incremental": bool(incremental),
            "corpus_chunks": int(corpus_chunks),
            "train_chunks": int(vectors.shape[0]),
            "layer_widths": [int(d) for d in model.encoder_dims],
            "epochs": int(epochs),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "optimizer": "sgd",
            "bottleneck_activation": "relu" if model.bottleneck_relu else "linear",
            "normalize_input": bool(model.normalize_input),
            "device": str(model.device),
        }
        self.stats["config"] = config
        if before is None:
            self.snapshot = safely("weight", lambda: snapshot_encoder(model))
        line = (
            f"Fit config corpus_id={config['corpus_id']} stage={config['stage']} "
            f"mode={'incremental' if incremental else 'full'} "
            f"chunks={config['corpus_chunks']} train_chunks={config['train_chunks']} "
            f"layers={'->'.join(map(str, config['layer_widths']))} "
            f"epochs={config['epochs']} lr={config['lr']:g} batch_size={config['batch_size']} "
            f"optimizer=sgd bottleneck={config['bottleneck_activation']} device={config['device']}"
        )
        LOGGER.info("%s", line)
        if on_progress is not None:
            on_progress(
                {
                    "stage": f"train{self.suffix}",
                    "level": "info",
                    "message": line + ".",
                    "stats": {"config": dict(config)},
                }
            )
        self._train_started = time.perf_counter()
        self._project_started: float | None = None

    def log_epoch(self, epoch: int, total: int, loss: float) -> None:
        config = self.stats["config"]
        LOGGER.info(
            "corpus_id=%s stage=%s epoch %d/%d: reconstruction loss %.6f%s",
            config["corpus_id"],
            config["stage"],
            epoch,
            total,
            loss,
            epoch_suffix(self.model),
        )

    def after_train(self) -> None:
        """Measure final-weight quality while the decoder still exists."""
        self.stats["train_ms"] = elapsed_ms(self._train_started)
        safely("training", self._after_train)

    def _after_train(self) -> None:
        model = self.model
        recorded = getattr(model, "training_stats", None)
        sample = _take(self.vectors, sample_indices(self.vectors.shape[0], EVAL_SAMPLE_SIZE))
        data = model._prepare_inputs(sample) if model.normalize_input else sample
        if not recorded:
            recorded = TrainingMonitor(model, data).finish()
        self.stats.update(recorded)
        pca = pca_variance_explained(data, model.bottleneck_dim)
        explained = self.stats.get("variance_explained")
        self.stats["pca_variance_explained"] = pca
        self.stats["pca_ratio"] = (
            _num(explained / pca) if explained is not None and pca else None
        )
        snapshot = self.snapshot
        if self.before is not None:
            snapshot = snapshot_encoder(self.before)
        if snapshot is not None:
            self.stats["weight_changes"] = relative_weight_change(snapshot, model)
        self.snapshot = None
        self.stats.update(activation_stats(model, data))

    def start_project(self) -> None:
        self._project_started = time.perf_counter()

    def finish(self, full: np.ndarray, projected: np.ndarray | None) -> dict:
        """Add projection statistics, log the summary, and return ``stats``.

        ``projected`` must align with ``full``, or be ``None`` when only part of
        the corpus was projected; a sample is then encoded here.
        """
        if self._project_started is not None:
            self.stats["project_ms"] = elapsed_ms(self._project_started)
        safely("projection", lambda: self._projection(full, projected))
        event = safely("fit summary", self._report)
        if event is not None and self.on_progress is not None:
            self.on_progress(event)
        return self.stats

    def _projection(self, full: np.ndarray, projected: np.ndarray | None) -> None:
        indices = sample_indices(full.shape[0], NEIGHBOR_POOL_SIZE)
        pool = _take(full, indices)
        if projected is None:
            previous = self.model.last_compute_device
            try:
                codes = self.model.encode(pool)
            finally:
                self.model.last_compute_device = previous
        else:
            codes = _take(projected, indices)
        self.stats.update(anisotropy_stats(codes))
        self.stats.update(neighbor_recall(pool, codes))

    def _report(self) -> dict:
        warnings = fit_warnings(self.stats)
        self.stats["warnings"] = warnings
        summary = format_fit_stats(self.stats)
        self.stats["summary"] = summary
        config = self.stats["config"]
        message = f"Fit stats corpus_id={config['corpus_id']} stage={config['stage']}: {summary}"
        if warnings:
            message += ". Warning: " + "; ".join(warnings)
        LOGGER.log(logging.WARNING if warnings else logging.INFO, "%s", message)
        return {
            "stage": f"project{self.suffix}",
            "level": "warn" if warnings else "info",
            "message": message + ".",
            "stats": dict(self.stats),
        }


def format_fit_headline(stats: dict) -> str:
    if not stats:
        return ""
    return (
        f"var_explained={_pct(stats.get('variance_explained'))} "
        f"pca={_pct(stats.get('pca_variance_explained'))} "
        f"pca_ratio={_fmt(stats.get('pca_ratio'), '.2f')} "
        f"nn_recall@10={_fmt(stats.get('neighbor_recall_at_10'))} "
        f"nn_recall@100={_fmt(stats.get('neighbor_recall_at_100'))}"
    )


def format_fit_stats(stats: dict) -> str:
    parts = [
        format_fit_headline(stats),
        f"mean_mse={_fmt(stats.get('mean_predictor_mse'), '.6f')}",
        f"final_mse={_fmt(stats.get('final_mse'), '.6f')}",
    ]
    changes = stats.get("weight_changes") or []
    if changes:
        parts.append(
            "weight_change=["
            + ", ".join(
                f"{c['layer']} "
                + ("n/a" if c["relative_change"] is None else f"{c['relative_change'] * 100:.2g}%")
                for c in changes
            )
            + "]"
        )
    layers = stats.get("relu_layers") or []
    if layers:
        parts.append(
            "relu_dead/active=["
            + ", ".join(
                f"{'enc' if l['part'] == 'encoder' else 'dec'} {l['layer']} {l['dead_units']}/{l['units']} dead {_pct(l['active_fraction'])} active"
                for l in layers
            )
            + "]"
        )
    if stats.get("bottleneck_active_units_per_chunk") is not None:
        parts.append(
            f"bottleneck_active={stats['bottleneck_active_units_per_chunk']:.1f}/{stats.get('bottleneck_units')}"
        )
    parts.append(f"pair_cosine={_fmt(stats.get('random_pair_cosine'))}")
    parts.append(f"shared_mean={_fmt(stats.get('shared_mean_length'))}")
    parts.append(f"train_s={_fmt((stats.get('train_ms') or 0.0) / 1000.0, '.2f')}")
    parts.append(f"project_s={_fmt((stats.get('project_ms') or 0.0) / 1000.0, '.2f')}")
    return " ".join(parts)


def stats_of(result: Any) -> dict:
    """The ``stats`` dict on a result, or an empty dict for results without one."""
    stats = getattr(result, "stats", None)
    return stats if isinstance(stats, dict) else {}


def ready_suffix(stats: dict) -> str:
    if not stats:
        return ""
    text = f" Stats: {format_fit_headline(stats)}."
    step = stats.get("vector_32")
    if isinstance(step, dict) and step:
        text += f" 32-d stats: {format_fit_headline(step)}."
    return text


def new_retrieval_stats() -> dict:
    return {"timings_ms": {}, "empty_reason": None}


@contextmanager
def timed(stats: dict | None, name: str) -> Iterator[None]:
    if stats is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        stats.setdefault("timings_ms", {})[name] = elapsed_ms(started)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - counts + ends + 1) / 2.0)[inverse]


def spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape[0] < 2:
        return None
    a = _average_ranks(left)
    b = _average_ranks(right)
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return _num(np.dot(a, b) / denom) if denom > 0 else None


def ranking_stats(
    ids: Sequence[int],
    scores_256: np.ndarray,
    scores_full: np.ndarray,
    kept_rows: np.ndarray,
    threshold: float,
) -> dict:
    ids_arr = np.asarray(ids, dtype=np.int64)
    s256 = np.asarray(scores_256, dtype=np.float64)
    sfull = np.asarray(scores_full, dtype=np.float64)
    count = s256.shape[0]
    kept_rows = np.asarray(kept_rows, dtype=np.int64)
    kept_256 = s256[kept_rows]
    ranks = [
        int(
            1
            + np.count_nonzero(s256 > s256[row])
            + np.count_nonzero((s256 == s256[row]) & (ids_arr < ids_arr[row]))
        )
        for row in kept_rows
    ]
    sample = sample_indices(count, RETRIEVAL_SAMPLE_SIZE)
    margins = [_num(v - threshold) for v in kept_256]
    return {
        "scored_candidates": int(count),
        "score_256_min": _num(s256.min()),
        "score_256_median": _num(np.median(s256)),
        "score_256_max": _num(s256.max()),
        "kept_margin_256": margins,
        "kept_margin_256_min": _num(kept_256.min() - threshold) if kept_256.size else None,
        "kept_rank_256": ranks,
        "worst_kept_rank_256": max(ranks) if ranks else None,
        "rank_correlation": spearman(s256[sample], sfull[sample]),
        "full_score_median": _num(np.median(sfull)),
        "full_score_p99": _num(np.percentile(sfull, 99)),
        "keep_cutoff": _num(sfull[kept_rows[-1]]) if kept_rows.size else None,
    }


def _fraction(value: int | None, total: int) -> float | None:
    if value is None or total <= 0:
        return None
    return _num(value / total)


def retrieval_warnings(stats: dict) -> list[str]:
    reason = stats.get("empty_reason")
    if reason == "no_32d_candidates":
        return ["The 32-d stage returned no candidates"]
    if reason == "no_256d_candidates":
        return ["The 256-d stage returned no candidates"]
    worst = stats.get("worst_kept_rank_256")
    count = stats.get("scored_candidates") or 0
    kept = len(stats.get("kept_rank_256") or [])
    if (
        worst is not None
        and count >= MIN_CANDIDATES_FOR_RANK_WARNING
        and count > 2 * kept
        and worst > BOTTOM_RANK_FRACTION * count
    ):
        return [
            f"A kept hit ranks {worst} of {count} in the 256-d ordering, "
            "near the bottom of the candidates; the 256-d filter may be too tight"
        ]
    return []


def format_retrieval_stats(stats: dict) -> str:
    parts = []
    if stats.get("pass_fraction_32") is not None:
        parts.append(f"pass32={stats['pass_fraction_32'] * 100:.2f}%")
    if stats.get("pass_fraction_256") is not None:
        parts.append(f"pass256={stats['pass_fraction_256'] * 100:.2f}%")
    if stats.get("question_nonzero_256_units") is not None:
        parts.append(f"q_nonzero256={stats['question_nonzero_256_units']:.0f}/256")
    if stats.get("empty_reason"):
        parts.append(f"empty={stats['empty_reason']}")
    if stats.get("scored_candidates"):
        parts.append(
            "s256[min/med/max]="
            f"{_fmt(stats.get('score_256_min'))}/{_fmt(stats.get('score_256_median'))}/{_fmt(stats.get('score_256_max'))}"
        )
        margins = stats.get("kept_margin_256") or []
        parts.append("margin256=[" + ",".join(_fmt(m) for m in margins) + "]")
        ranks = stats.get("kept_rank_256") or []
        parts.append("rank256=[" + ",".join(map(str, ranks)) + "]")
        parts.append(f"worst_rank256={stats.get('worst_kept_rank_256')}/{stats['scored_candidates']}")
        parts.append(f"rank_corr={_fmt(stats.get('rank_correlation'))}")
        parts.append(f"full_med={_fmt(stats.get('full_score_median'))}")
        parts.append(f"full_p99={_fmt(stats.get('full_score_p99'))}")
        parts.append(f"keep_cutoff={_fmt(stats.get('keep_cutoff'))}")
    timings = stats.get("timings_ms") or {}
    if timings:
        parts.append("ms[" + " ".join(f"{k}={v:.1f}" for k, v in timings.items()) + "]")
    return " ".join(parts)


def refresh_retrieval_summary(stats: dict) -> dict:
    stats["warnings"] = retrieval_warnings(stats)
    stats["summary"] = format_retrieval_stats(stats)
    return stats


def finalize_retrieval_stats(stats: dict, result, started: float) -> dict:
    def build() -> dict:
        total = int(result.corpus_chunk_count)
        coarse = result.coarse_candidate_count
        stats["pass_fraction_32"] = _fraction(coarse, total)
        stats["pass_fraction_256"] = (
            None if stats.get("empty_reason") == "no_32d_candidates"
            else _fraction(int(result.candidate_count), total)
        )
        stats.setdefault("timings_ms", {})["total"] = elapsed_ms(started)
        refresh_retrieval_summary(stats)
        LOGGER.log(
            logging.WARNING if stats["warnings"] else logging.INFO,
            "Retrieval stats corpus_id=%s path=%s %s",
            int(result.corpus_id),
            result.retrieval_path,
            stats["summary"],
        )
        return stats

    return safely("retrieval", build, stats)
