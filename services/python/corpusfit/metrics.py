"""Diagnostic statistics for PCA fitting and question retrieval.

Everything here is read-only. Projection statistics use fixed-size samples
drawn from their own random generator. Only aggregate numbers and fixed labels
are recorded; question text, chunk text, file paths, and credentials are never
logged.
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from corpusfit import LARGE_CORPUS_CHUNK_THRESHOLD, PCA_CANDIDATE_LIMIT

LOGGER = logging.getLogger("corpusfit.metrics")
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    LOGGER.addHandler(_handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False

SAMPLE_SEED = 0x5EED
PROJECTION_SAMPLE_SIZE = 2_048
PAIR_SAMPLES = 4_096
NEIGHBOR_QUERIES = 64
NEIGHBOR_TRUTH_K = 10
NEIGHBOR_KS = (10, 100, PCA_CANDIDATE_LIMIT)
NEIGHBOR_POOL_SIZE = 20_000
RETRIEVAL_SAMPLE_SIZE = 20_000

MIN_NEIGHBOR_RECALL = 0.9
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
    """Warn when PCA-256 retrieval would likely drop true neighbors.

    Only corpora large enough to use the PCA-256 candidate stage are checked.
    """
    config = stats.get("config") or {}
    chunks = config.get("corpus_chunks") or 0
    k = PCA_CANDIDATE_LIMIT
    recall = stats.get(f"neighbor_recall_at_{k}")
    pool = stats.get("neighbor_pool_size") or 0
    if (
        chunks > LARGE_CORPUS_CHUNK_THRESHOLD
        and recall is not None
        and pool > k + 1
        and recall < MIN_NEIGHBOR_RECALL
    ):
        return [f"neighbor recall@{k} is {recall:.2f} (below {MIN_NEIGHBOR_RECALL:.2f})"]
    return []


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _fmt(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def subspace_overlap(before, after) -> float | None:
    """Share of the smaller fitted subspace that the two projections share."""
    a = before.components[:, : before.fitted_components]
    b = after.components[:, : after.fitted_components]
    k = min(a.shape[1], b.shape[1])
    if k == 0 or a.shape[0] != b.shape[0]:
        return None
    cross = a.T @ b
    return _num(min(1.0, float(np.einsum("ij,ij->", cross, cross)) / k))


def components_for_variance(component_variance: np.ndarray, total: float, share: float) -> int | None:
    if not total or component_variance.size == 0:
        return None
    cumulative = np.cumsum(component_variance) / total
    reached = np.flatnonzero(cumulative >= share - 1e-12)
    return int(reached[0]) + 1 if reached.size else None


class PCAFitMetrics:
    """Collects and reports the statistics for one PCA-256 fit."""

    def __init__(
        self,
        vectors: np.ndarray,
        *,
        corpus_id: int,
        output_dim: int,
        incremental: bool = False,
        new_chunks: int | None = None,
        on_progress=None,
    ) -> None:
        self.vectors = vectors
        self.on_progress = on_progress
        self.model = None
        self.stats: dict[str, Any] = {}
        config = {
            "corpus_id": int(corpus_id),
            "stage": "256",
            "method": "pca",
            "centering": "mean",
            "incremental": bool(incremental),
            "corpus_chunks": int(vectors.shape[0]),
            "new_chunks": int(vectors.shape[0] if new_chunks is None else new_chunks),
            "input_dim": int(vectors.shape[1]),
            "output_dim": int(output_dim),
            "max_components": int(max(0, min(output_dim, vectors.shape[1], vectors.shape[0] - 1))),
            "device": "cpu",
        }
        self.stats["config"] = config
        line = (
            f"Fit config corpus_id={config['corpus_id']} method=pca centering=mean "
            f"mode={'incremental' if incremental else 'full'} "
            f"chunks={config['corpus_chunks']} new_chunks={config['new_chunks']} "
            f"projection={config['input_dim']}->{config['output_dim']} "
            f"max_components={config['max_components']} device=cpu"
        )
        LOGGER.info("%s", line)
        if on_progress is not None:
            on_progress(
                {
                    "stage": "train",
                    "level": "info",
                    "message": line + ".",
                    "stats": {"config": dict(config)},
                }
            )
        self._train_started = time.perf_counter()
        self._project_started: float | None = None

    def after_fit(self, model, loss: float, previous=None) -> None:
        self.model = model
        self.stats["train_ms"] = elapsed_ms(self._train_started)
        safely("pca", lambda: self._after_fit(model, loss, previous))

    def _after_fit(self, model, loss: float, previous) -> None:
        total = model.total_variance or 0.0
        baseline = _num(total / model.input_dim)
        final = _num(loss)
        self.stats.update(
            {
                "fitted_components": int(model.fitted_components),
                "padded_components": int(model.bottleneck_dim - model.fitted_components),
                "mean_predictor_mse": baseline,
                "final_mse": final,
                "variance_explained": variance_explained(final, baseline),
                "components_for_80pct": components_for_variance(
                    model.component_variance, total, 0.8
                ),
            }
        )
        if previous is not None:
            previous_mse = _num(previous.reconstruction_loss(self.vectors))
            mean_norm = float(np.linalg.norm(previous.mean))
            self.stats["previous_variance_explained"] = variance_explained(previous_mse, baseline)
            self.stats["subspace_overlap"] = subspace_overlap(previous, model)
            self.stats["mean_shift"] = (
                _num(float(np.linalg.norm(model.mean - previous.mean)) / mean_norm)
                if mean_norm > 0
                else None
            )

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
        codes = self.model.encode(pool) if projected is None else _take(projected, indices)
        self.stats.update(anisotropy_stats(codes))
        self.stats.update(neighbor_recall(pool, codes))

    def _report(self) -> dict:
        warnings = fit_warnings(self.stats)
        self.stats["warnings"] = warnings
        summary = format_fit_stats(self.stats)
        self.stats["summary"] = summary
        config = self.stats["config"]
        message = f"Fit stats corpus_id={config['corpus_id']} pca256: {summary}"
        if warnings:
            message += ". Warning: " + "; ".join(warnings)
        LOGGER.log(logging.WARNING if warnings else logging.INFO, "%s", message)
        return {
            "stage": "project",
            "level": "warn" if warnings else "info",
            "message": message + ".",
            "stats": dict(self.stats),
        }


def format_fit_headline(stats: dict) -> str:
    if not stats:
        return ""
    parts = [f"var_explained={_pct(stats.get('variance_explained'))}"]
    if stats.get("fitted_components") is not None:
        width = (stats.get("config") or {}).get("output_dim", 256)
        parts.append(f"components={stats['fitted_components']}/{width}")
    for k in NEIGHBOR_KS:
        parts.append(f"nn_recall@{k}={_fmt(stats.get(f'neighbor_recall_at_{k}'))}")
    return " ".join(parts)


def format_fit_stats(stats: dict) -> str:
    parts = [
        format_fit_headline(stats),
        f"mean_mse={_fmt(stats.get('mean_predictor_mse'), '.6f')}",
        f"final_mse={_fmt(stats.get('final_mse'), '.6f')}",
    ]
    if stats.get("components_for_80pct") is not None:
        parts.append(f"components_80pct={stats['components_for_80pct']}")
    if stats.get("padded_components"):
        parts.append(f"zero_padded={stats['padded_components']}")
    if "subspace_overlap" in stats:
        parts.append(f"prev_var_explained={_pct(stats.get('previous_variance_explained'))}")
        parts.append(f"subspace_overlap={_fmt(stats.get('subspace_overlap'))}")
        parts.append(f"mean_shift={_fmt(stats.get('mean_shift'))}")
    parts.append(f"pair_cosine={_fmt(stats.get('random_pair_cosine'))}")
    parts.append(f"shared_mean={_fmt(stats.get('shared_mean_length'))}")
    parts.append(f"fit_s={_fmt((stats.get('train_ms') or 0.0) / 1000.0, '.2f')}")
    parts.append(f"project_s={_fmt((stats.get('project_ms') or 0.0) / 1000.0, '.2f')}")
    return " ".join(parts)


def stats_of(result: Any) -> dict:
    """The ``stats`` dict on a result, or an empty dict for results without one."""
    stats = getattr(result, "stats", None)
    return stats if isinstance(stats, dict) else {}


def ready_suffix(stats: dict) -> str:
    if not stats:
        return ""
    return f" Stats: {format_fit_headline(stats)}."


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
    threshold: float | None,
) -> dict:
    """Rank and score diagnostics for a 256-d candidate set.

    With no ``threshold`` (top-k selection), margins are measured above the
    lowest 256-d score in the candidate set.
    """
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
    cutoff = float(s256.min()) if threshold is None else float(threshold)
    margins = [_num(v - cutoff) for v in kept_256]
    return {
        "scored_candidates": int(count),
        "score_256_min": _num(s256.min()),
        "score_256_median": _num(np.median(s256)),
        "score_256_max": _num(s256.max()),
        "kept_margin_256": margins,
        "kept_margin_256_min": _num(kept_256.min() - cutoff) if kept_256.size else None,
        "kept_rank_256": ranks,
        "worst_kept_rank_256": max(ranks) if ranks else None,
        "rank_correlation": spearman(s256[sample], sfull[sample]),
        "candidate_cutoff_256": _num(cutoff),
        **full_score_stats(sfull, kept_rows),
    }


def full_score_stats(scores_full: np.ndarray, kept_rows: np.ndarray) -> dict:
    sfull = np.asarray(scores_full, dtype=np.float64)
    kept_rows = np.asarray(kept_rows, dtype=np.int64)
    return {
        "scored_full": int(sfull.shape[0]),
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
        if stats.get("candidate_limit_256") is not None:
            return [
                f"A kept hit ranks {worst} of {count} in the PCA-256 ordering, "
                "near the bottom of the top candidates; the candidate limit may be too small"
            ]
        return [
            f"A kept hit ranks {worst} of {count} in the 256-d ordering, "
            "near the bottom of the candidates; the 256-d filter may be too tight"
        ]
    return []


def format_retrieval_stats(stats: dict) -> str:
    parts = []
    if stats.get("legacy_autoencoder"):
        parts.append("legacy=autoencoder")
    if stats.get("search_mode"):
        parts.append(f"mode={stats['search_mode']}")
    if stats.get("candidate_limit_256") is not None:
        parts.append(f"topk256={stats['candidate_limit_256']}")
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
    if stats.get("scored_candidates") or stats.get("scored_full"):
        if stats.get("search_mode") == "exact":
            parts.append(f"full_scored={stats.get('scored_full')}")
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
        skipped = (
            stats.get("empty_reason") == "no_32d_candidates"
            or stats.get("search_mode") == "exact"
        )
        stats["pass_fraction_256"] = (
            None if skipped else _fraction(int(result.candidate_count), total)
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
