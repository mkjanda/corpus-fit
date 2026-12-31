"""Fit per-collection PCA-256 projections and write them into MariaDB.

``fit_corpus`` reads the stored full embeddings (``chunks.vector_full`` or
``chunks.vector_1500``), fits a mean-centered PCA-256 projection, writes
``chunks.vector_256``, and saves the projection as ``{corpus_id}.npz``.
Running it on a legacy autoencoder collection replaces that autoencoder.

Collections are never mixed: each corpus id fits on its own embeddings only.
Reads use keyset pagination (``WHERE chunks.id > ? ORDER BY chunks.id LIMIT ?``)
and writes use batched ``cursor.executemany`` with periodic commits so large
corpora stay bounded in memory and transaction size.

CLI, from ``services/python``::

    python -m corpusfit.fit --corpus-id 1
    python -m corpusfit.fit --corpus-id 1 --verify-256
    python -m corpusfit.fit --corpus-id 1 --reembed
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from corpusfit import MANIFOLD_DIM
from corpusfit.ingest import (
    IngestError,
    VECTOR_BLOB_MAGIC,
    _param,
    _safe_rollback,
    connect,
    ensure_connection,
)
from corpusfit.metrics import PCAFitMetrics, format_fit_stats, stats_of
from corpusfit.pca import PCAProjection
from corpusfit.project import (
    checkpoint_path,
    encoder_input_dim,
    encoder_is_pca,
    encoder_path,
    load_encoder,
    stepdown_checkpoint_path,
    stepdown_encoder_path,
)

_SERVICE_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ENCODER_DIR = _SERVICE_ROOT / "var" / "encoders"

DEFAULT_READ_PAGE_SIZE = 10_000
DEFAULT_WRITE_COMMIT_EVERY = 500
DEFAULT_VERIFY_SAMPLE_SIZE = 32
DEFAULT_VERIFY_TOLERANCE = 1e-3
# "both" is accepted for older scripts and runs the PCA-256 fit only.
VALID_STAGES = ("256", "both", "32")
_ALLOWED_VECTOR_COLUMNS = {"vector_256"}


class FitError(RuntimeError):
    """Raised when a collection cannot be trained or projected."""


@dataclass(frozen=True)
class FitResult:
    """Outcome of fitting one corpus and writing its 256-d vectors."""

    corpus_id: int
    chunk_count: int
    reconstruction_loss: float
    encoder_path: Path
    encoder_changed: bool = True
    new_chunk_count: int = 0
    stage: str = "256"
    replaced_autoencoder: bool = False
    stats: dict = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class Verify256Result:
    """Outcome of checking whether ``{corpus_id}.npz`` matches ``chunks.vector_256``."""

    corpus_id: int
    encoder_path: Path
    encoder_exists: bool
    sampled_count: int
    missing_256_count: int
    max_abs_diff: float | None
    min_cosine: float | None
    matches: bool
    detail: str


def encoder_dir() -> Path:
    """Directory that stores encoder files per collection.

    ``CORPUSFIT_ENCODER_DIR`` overrides the default ``services/python/var/encoders``
    path used by the HTTP service.
    """
    override = os.environ.get("CORPUSFIT_ENCODER_DIR")
    if override:
        return Path(override)
    return _DEFAULT_ENCODER_DIR


def _is_missing_vector_full_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "vector_full" in message and (
        "unknown column" in message
        or "no such column" in message
        or "doesn't exist" in message
    )


def parse_vector(value, expected_dim: int | None = None) -> np.ndarray:
    """Turn a MariaDB VECTOR or ``vector_full`` cell into a 1-d float64 array.

    Supports compact ``CFV1`` little-endian float32 BLOBs stored in
    ``chunks.vector_full``, JSON array text/bytes returned by ``VEC_ToText``,
    and Python lists or NumPy arrays. A missing value is an error: training
    must not invent coordinates.
    """
    if value is None:
        raise FitError("chunk vector is NULL")
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(value)
        if raw_bytes.startswith(VECTOR_BLOB_MAGIC):
            payload = raw_bytes[len(VECTOR_BLOB_MAGIC) :]
            if not payload or len(payload) % 4 != 0:
                raise FitError("binary chunk vector has an invalid byte length")
            array = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        else:
            value = raw_bytes.decode("utf-8")
            array = None
    else:
        array = None

    if array is None:
        if isinstance(value, str):
            text = value.strip()
            if not text:
                raise FitError("chunk vector text is empty")
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise FitError(f"chunk vector is not valid JSON: {text[:40]}") from exc
            array = np.asarray(parsed, dtype=np.float64)
        else:
            array = np.asarray(value, dtype=np.float64)

    array = np.ravel(array)
    if array.shape[0] < 1:
        raise FitError("chunk vector is empty")
    if expected_dim is not None and array.shape[0] != expected_dim:
        raise FitError(
            f"chunk vector has {array.shape[0]} dimensions; expected {expected_dim}"
        )
    if not np.all(np.isfinite(array)):
        raise FitError("chunk vector contains NaN or infinite values")
    return array


def list_corpus_ids(conn) -> list[int]:
    """Return every corpus id that currently owns at least one document."""
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT DISTINCT documents.corpus_id "
            "FROM documents "
            "INNER JOIN chunks ON chunks.document_id = documents.id "
            "ORDER BY documents.corpus_id"
        )
        rows = cursor.fetchall()
    return [int(row[0]) for row in rows]


def _iter_keyset_pages(
    conn,
    sql: str,
    corpus_id: int,
    *,
    legacy_sql: str | None = None,
    page_size: int = DEFAULT_READ_PAGE_SIZE,
) -> Iterator[list]:
    """Stream rows for ``corpus_id`` using ``chunks.id > last_id LIMIT page_size``."""
    if page_size < 1:
        raise ValueError("page_size must be at least 1")
    last_id = 0
    use_legacy = False
    while True:
        active_sql = legacy_sql if (use_legacy and legacy_sql is not None) else sql
        with conn.cursor() as cursor:
            try:
                cursor.execute(active_sql, (corpus_id, last_id, page_size))
            except Exception as exc:
                if (
                    legacy_sql is None
                    or use_legacy
                    or not _is_missing_vector_full_error(exc)
                ):
                    raise
                use_legacy = True
                cursor.execute(legacy_sql, (corpus_id, last_id, page_size))
            rows = list(cursor.fetchall())
        if not rows:
            break
        yield rows
        page_last_id = int(rows[-1][0])
        if len(rows) < page_size or page_last_id <= last_id:
            break
        last_id = page_last_id


def count_missing_vector_256(conn, corpus_id: int) -> int:
    """Count chunks in ``corpus_id`` that have a full embedding but NULL ``vector_256``."""
    mark = _param(conn)
    sql = (
        "SELECT COUNT(*) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND (chunks.vector_full IS NOT NULL OR chunks.vector_1500 IS NOT NULL) "
        "AND chunks.vector_256 IS NULL"
    )
    legacy_sql = (
        "SELECT COUNT(*) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_1500 IS NOT NULL "
        "AND chunks.vector_256 IS NULL"
    )
    with conn.cursor() as cursor:
        try:
            cursor.execute(sql, (corpus_id,))
        except Exception as exc:
            if not _is_missing_vector_full_error(exc):
                raise
            cursor.execute(legacy_sql, (corpus_id,))
        row = cursor.fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def load_chunk_vectors(
    conn,
    corpus_id: int,
    *,
    page_size: int = DEFAULT_READ_PAGE_SIZE,
) -> tuple[list[int], np.ndarray]:
    """Read full-dimension embeddings for every chunk in ``corpus_id``.

    Uses keyset pagination (``chunks.id > ? LIMIT ?``) and reads
    ``chunks.vector_full`` when present, falling back to ``chunks.vector_1500``.
    Every chunk in one corpus must share the same embedding dimension.
    """
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, COALESCE(chunks.vector_full, VEC_ToText(chunks.vector_1500)) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        f"AND chunks.id > {mark} "
        "AND (chunks.vector_full IS NOT NULL OR chunks.vector_1500 IS NOT NULL) "
        "ORDER BY chunks.id "
        f"LIMIT {mark}"
    )
    legacy_sql = (
        "SELECT chunks.id, VEC_ToText(chunks.vector_1500) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        f"AND chunks.id > {mark} "
        "AND chunks.vector_1500 IS NOT NULL "
        "ORDER BY chunks.id "
        f"LIMIT {mark}"
    )
    chunk_ids: list[int] = []
    blocks: list[np.ndarray] = []
    corpus_dim: int | None = None
    for rows in _iter_keyset_pages(
        conn, sql, corpus_id, legacy_sql=legacy_sql, page_size=page_size
    ):
        page_vectors: list[np.ndarray] = []
        for chunk_id, raw in rows:
            parsed = parse_vector(raw, corpus_dim)
            if corpus_dim is None:
                corpus_dim = int(parsed.shape[0])
            chunk_ids.append(int(chunk_id))
            page_vectors.append(parsed)
        blocks.append(np.vstack(page_vectors))
    if not blocks:
        raise FitError(
            f"corpus {corpus_id} has no chunks with stored embeddings; "
            "ingest documents before training"
        )
    return chunk_ids, np.vstack(blocks)


def _write_vector_column(
    conn,
    column_name: str,
    expected_dim: int,
    chunk_ids: Sequence[int],
    projected: np.ndarray,
    *,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> None:
    """Batch-update a MariaDB ``VECTOR(N)`` column using ``cursor.executemany``."""
    if column_name not in _ALLOWED_VECTOR_COLUMNS:
        raise FitError(f"unsupported vector column: {column_name}")
    matrix = np.asarray(projected, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != expected_dim:
        raise FitError(f"projected vectors must have shape (N, {expected_dim})")
    if len(chunk_ids) != matrix.shape[0]:
        raise FitError("chunk id count does not match projected vector count")
    if not np.all(np.isfinite(matrix)):
        raise FitError(f"projected {column_name} vectors contain NaN or infinite values")
    total = len(chunk_ids)
    if total == 0:
        return
    mark = _param(conn)
    sql = f"UPDATE chunks SET {column_name} = VEC_FromText({mark}) WHERE id = {mark}"
    batch_size = commit_every if commit_every > 0 else total
    with conn.cursor() as cursor:
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_params = [
                (json.dumps([float(value) for value in vector]), int(chunk_id))
                for chunk_id, vector in zip(chunk_ids[start:end], matrix[start:end])
            ]
            cursor.executemany(sql, batch_params)
            if commit_every > 0 and end < total:
                conn.commit()


def write_vector_256(
    conn,
    chunk_ids: Sequence[int],
    projected: np.ndarray,
    *,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> None:
    """Batch-update ``chunks.vector_256`` with ``VEC_FromText`` and periodic commits."""
    _write_vector_column(
        conn,
        "vector_256",
        MANIFOLD_DIM,
        chunk_ids,
        projected,
        commit_every=commit_every,
    )


def load_chunk_vectors_with_projection(
    conn,
    corpus_id: int,
    *,
    page_size: int = DEFAULT_READ_PAGE_SIZE,
) -> tuple[list[int], np.ndarray, list[bool]]:
    """Read full-dimension vectors and whether each chunk already has ``vector_256``.

    After the first train every stored chunk has a 256-d projection. Newly
    ingested chunks leave ``vector_256`` NULL until the incremental train
    finishes, which is how the fitter tells old rows from new ones.
    """
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, COALESCE(chunks.vector_full, VEC_ToText(chunks.vector_1500)), "
        "chunks.vector_256 IS NULL "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        f"AND chunks.id > {mark} "
        "AND (chunks.vector_full IS NOT NULL OR chunks.vector_1500 IS NOT NULL) "
        "ORDER BY chunks.id "
        f"LIMIT {mark}"
    )
    legacy_sql = (
        "SELECT chunks.id, VEC_ToText(chunks.vector_1500), "
        "chunks.vector_256 IS NULL "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        f"AND chunks.id > {mark} "
        "AND chunks.vector_1500 IS NOT NULL "
        "ORDER BY chunks.id "
        f"LIMIT {mark}"
    )
    chunk_ids: list[int] = []
    blocks: list[np.ndarray] = []
    is_new: list[bool] = []
    corpus_dim: int | None = None
    for rows in _iter_keyset_pages(
        conn, sql, corpus_id, legacy_sql=legacy_sql, page_size=page_size
    ):
        page_vectors: list[np.ndarray] = []
        for chunk_id, raw, missing_projection in rows:
            parsed = parse_vector(raw, corpus_dim)
            if corpus_dim is None:
                corpus_dim = int(parsed.shape[0])
            chunk_ids.append(int(chunk_id))
            page_vectors.append(parsed)
            is_new.append(bool(missing_projection))
        blocks.append(np.vstack(page_vectors))
    if not blocks:
        raise FitError(
            f"corpus {corpus_id} has no chunks with stored embeddings; "
            "ingest documents before training"
        )
    return chunk_ids, np.vstack(blocks), is_new


def _row_cosine(left: np.ndarray, right: np.ndarray) -> float:
    norm_l = float(np.linalg.norm(left))
    norm_r = float(np.linalg.norm(right))
    if norm_l <= 1e-12 and norm_r <= 1e-12:
        return 1.0
    if norm_l <= 1e-12 or norm_r <= 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(left, right) / (norm_l * norm_r)))))


def verify_vector_256_corpus(
    corpus_id: int,
    *,
    connection=None,
    encoder_root: Path | None = None,
    sample_size: int = DEFAULT_VERIFY_SAMPLE_SIZE,
    tolerance: float = DEFAULT_VERIFY_TOLERANCE,
) -> Verify256Result:
    """Sample stored ``chunks.vector_256`` and check whether ``{corpus_id}.npz`` reproduces it.

    Query-time projection requires ``{corpus_id}.npz`` on disk to match the
    stored ``chunks.vector_256`` rows. Works for PCA and legacy encoders.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    owns_connection = connection is None
    conn = connection or connect()
    try:
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        enc_file = encoder_path(root, str(corpus_id))
        missing_256 = count_missing_vector_256(conn, corpus_id)
        if not enc_file.is_file():
            return Verify256Result(
                corpus_id=corpus_id,
                encoder_path=enc_file,
                encoder_exists=False,
                sampled_count=0,
                missing_256_count=missing_256,
                max_abs_diff=None,
                min_cosine=None,
                matches=False,
                detail=(
                    f"no saved 256-d encoder at {enc_file}; "
                    "run python -m corpusfit.fit --corpus-id to create one"
                ),
            )

        mark = _param(conn)
        sql = (
            "SELECT chunks.id, "
            "COALESCE(chunks.vector_full, VEC_ToText(chunks.vector_1500)), "
            "VEC_ToText(chunks.vector_256) "
            "FROM chunks "
            "INNER JOIN documents ON documents.id = chunks.document_id "
            f"WHERE documents.corpus_id = {mark} "
            "AND (chunks.vector_full IS NOT NULL OR chunks.vector_1500 IS NOT NULL) "
            "AND chunks.vector_256 IS NOT NULL "
            "ORDER BY chunks.id "
            f"LIMIT {mark}"
        )
        legacy_sql = (
            "SELECT chunks.id, "
            "VEC_ToText(chunks.vector_1500), "
            "VEC_ToText(chunks.vector_256) "
            "FROM chunks "
            "INNER JOIN documents ON documents.id = chunks.document_id "
            f"WHERE documents.corpus_id = {mark} "
            "AND chunks.vector_1500 IS NOT NULL "
            "AND chunks.vector_256 IS NOT NULL "
            "ORDER BY chunks.id "
            f"LIMIT {mark}"
        )
        with conn.cursor() as cursor:
            try:
                cursor.execute(sql, (corpus_id, sample_size))
            except Exception as exc:
                if not _is_missing_vector_full_error(exc):
                    raise
                cursor.execute(legacy_sql, (corpus_id, sample_size))
            rows = list(cursor.fetchall())

        if not rows:
            return Verify256Result(
                corpus_id=corpus_id,
                encoder_path=enc_file,
                encoder_exists=True,
                sampled_count=0,
                missing_256_count=missing_256,
                max_abs_diff=None,
                min_cosine=None,
                matches=False,
                detail="no chunks with both full embeddings and vector_256 were found",
            )

        model = load_encoder(enc_file)
        full_vectors: list[np.ndarray] = []
        stored_256: list[np.ndarray] = []
        for _chunk_id, raw_full, raw_256 in rows:
            parsed_full = parse_vector(raw_full)
            if parsed_full.shape[0] != model.input_dim:
                return Verify256Result(
                    corpus_id=corpus_id,
                    encoder_path=enc_file,
                    encoder_exists=True,
                    sampled_count=len(rows),
                    missing_256_count=missing_256,
                    max_abs_diff=None,
                    min_cosine=None,
                    matches=False,
                    detail=(
                        f"dimension mismatch: stored full embedding is {parsed_full.shape[0]}-d "
                        f"but {enc_file.name} expects {model.input_dim}-d"
                    ),
                )
            full_vectors.append(parsed_full)
            stored_256.append(parse_vector(raw_256, MANIFOLD_DIM))

        reprojected = model.encode(np.vstack(full_vectors))
        stored_matrix = np.vstack(stored_256)
        max_abs_diff = float(np.max(np.abs(reprojected - stored_matrix)))
        min_cosine = min(
            _row_cosine(left, right) for left, right in zip(reprojected, stored_matrix)
        )
        matches = (
            missing_256 == 0
            and max_abs_diff <= tolerance
            and min_cosine >= 0.9999
        )
        if matches:
            detail = "saved encoder matches stored chunks.vector_256"
        elif missing_256 > 0:
            detail = (
                f"{missing_256} chunk(s) are missing vector_256 "
                f"(sampled max_abs_diff={max_abs_diff:.6g}, min_cosine={min_cosine:.6f})"
            )
        else:
            detail = (
                f"saved encoder does not match stored chunks.vector_256 "
                f"(max_abs_diff={max_abs_diff:.6g}, min_cosine={min_cosine:.6f}); "
                "run python -m corpusfit.fit --corpus-id to rebuild vector_256"
            )
        return Verify256Result(
            corpus_id=corpus_id,
            encoder_path=enc_file,
            encoder_exists=True,
            sampled_count=len(rows),
            missing_256_count=missing_256,
            max_abs_diff=max_abs_diff,
            min_cosine=min_cosine,
            matches=matches,
            detail=detail,
        )
    finally:
        if owns_connection:
            conn.close()


def _previous_encoder_kind(root: Path, corpus_id: int) -> str | None:
    path = encoder_path(root, str(corpus_id))
    if path.is_file():
        return "pca" if encoder_is_pca(path) else "autoencoder"
    if checkpoint_path(root, str(corpus_id)).is_file():
        return "autoencoder"
    return None


def _remove_legacy_artifacts(root: Path, corpus_id: int) -> None:
    stem = str(corpus_id)
    for stale in (
        checkpoint_path(root, stem),
        stepdown_encoder_path(root, stem),
        stepdown_checkpoint_path(root, stem),
    ):
        stale.unlink(missing_ok=True)


def _notify(on_progress, stage: str, message: str) -> None:
    if on_progress is not None:
        on_progress({"stage": stage, "message": message})


def _fit_and_store(
    conn,
    corpus_id: int,
    chunk_ids: Sequence[int],
    vectors: np.ndarray,
    root: Path,
    *,
    on_progress,
    commit_every: int,
    previous_kind: str | None,
    is_new: Sequence[bool] | None = None,
) -> FitResult:
    """Fit PCA-256 on ``vectors``, write ``vector_256``, and save the projection."""
    path = encoder_path(root, str(corpus_id))
    incremental = is_new is not None
    new_count = int(sum(bool(flag) for flag in is_new)) if incremental else len(chunk_ids)
    previous = None
    if incremental and previous_kind == "pca":
        previous = PCAProjection.load_encoder(path)
    if previous_kind == "autoencoder":
        _notify(
            on_progress,
            "train",
            f"Replacing the legacy autoencoder for corpus {corpus_id} with PCA-{MANIFOLD_DIM}.",
        )
    metrics = PCAFitMetrics(
        vectors,
        corpus_id=corpus_id,
        output_dim=MANIFOLD_DIM,
        incremental=incremental,
        new_chunks=new_count,
        on_progress=on_progress,
    )
    model = PCAProjection.fit(vectors)
    loss = model.reconstruction_loss(vectors)
    metrics.after_fit(model, loss, previous=previous)
    changed = not model.same_as(previous)
    if incremental and not changed:
        mask = np.asarray(is_new, dtype=bool)
        project_ids = [cid for cid, flag in zip(chunk_ids, is_new) if flag]
        source = vectors[mask]
        message = (
            f"PCA projection unchanged. Projecting {len(project_ids)} new chunks "
            f"onto PCA-{MANIFOLD_DIM}."
        )
    else:
        project_ids = chunk_ids
        source = vectors
        message = (
            f"Projecting all {len(chunk_ids)} chunks in corpus {corpus_id} "
            f"onto PCA-{MANIFOLD_DIM}."
        )
    _notify(on_progress, "project", message)
    metrics.start_project()
    projected = model.encode(source)
    write_conn = ensure_connection(conn)
    try:
        write_vector_256(write_conn, project_ids, projected, commit_every=commit_every)
        write_conn.commit()
    except Exception:
        if write_conn is not conn:
            _safe_rollback(write_conn)
        raise
    finally:
        if write_conn is not conn:
            write_conn.close()
    model.save_encoder(path)
    _remove_legacy_artifacts(root, corpus_id)
    from corpusfit.pca_cache import drop_pca_vector_cache

    drop_pca_vector_cache(corpus_id)
    stats = metrics.finish(vectors, projected if source is vectors else None)
    return FitResult(
        corpus_id=corpus_id,
        chunk_count=len(chunk_ids),
        reconstruction_loss=loss,
        encoder_path=path,
        encoder_changed=changed,
        new_chunk_count=new_count,
        replaced_autoencoder=previous_kind == "autoencoder",
        stats=stats,
    )


def fine_tune_corpus(
    corpus_id: int,
    *,
    connection=None,
    encoder_root: Path | None = None,
    on_progress=None,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> FitResult:
    """Refit the PCA-256 projection after new chunks were ingested.

    Existing documents and chunks stay in the corpus. The projection is refit
    on all old and new chunks, and every chunk is re-projected when it
    changes, so the stored 256-d vectors match query-time projection. A legacy
    autoencoder collection is converted to PCA.
    """
    owns_connection = connection is None
    conn = connection or connect()
    try:
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        chunk_ids, vectors, is_new = load_chunk_vectors_with_projection(conn, corpus_id)
        new_count = sum(1 for flag in is_new if flag)
        old_count = len(is_new) - new_count
        if new_count == 0:
            raise FitError(
                f"corpus {corpus_id} has no new chunks to add; ingest documents first"
            )
        if old_count == 0:
            raise FitError(
                f"corpus {corpus_id} has no previously trained chunks; "
                "run a full train before an incremental train"
            )
        previous_kind = _previous_encoder_kind(root, corpus_id)
        if previous_kind is None:
            raise FitError(
                f"corpus {corpus_id} has no saved encoder; train the collection first"
            )
        saved = encoder_path(root, str(corpus_id))
        if not saved.is_file():
            saved = checkpoint_path(root, str(corpus_id))
        expected_dim = encoder_input_dim(saved)
        if vectors.shape[1] != expected_dim:
            raise FitError(
                f"corpus {corpus_id} chunks have {vectors.shape[1]}-d vectors, "
                f"but the saved encoder expects {expected_dim}-d; start a "
                "new collection after changing embedding provider or dimension"
            )
        _notify(
            on_progress,
            "train",
            f"Refitting PCA-{MANIFOLD_DIM} for corpus {corpus_id} on {old_count} "
            f"existing and {new_count} new chunks.",
        )
        return _fit_and_store(
            conn,
            corpus_id,
            chunk_ids,
            vectors,
            root,
            on_progress=on_progress,
            commit_every=commit_every,
            previous_kind=previous_kind,
            is_new=is_new,
        )
    except Exception:
        _safe_rollback(conn)
        raise
    finally:
        if owns_connection:
            conn.close()


def fit_corpus(
    corpus_id: int,
    *,
    connection=None,
    encoder_root: Path | None = None,
    on_progress=None,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> FitResult:
    """Fit a PCA-256 projection for one corpus and write ``chunks.vector_256``."""
    owns_connection = connection is None
    conn = connection or connect()
    try:
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        chunk_ids, vectors = load_chunk_vectors(conn, corpus_id)
        try:
            previous_kind = _previous_encoder_kind(root, corpus_id)
        except Exception:  # noqa: BLE001 - a full fit replaces an unreadable encoder
            previous_kind = None
        _notify(
            on_progress,
            "train",
            f"Loaded {len(chunk_ids)} chunk vectors ({vectors.shape[1]}-d) for "
            f"corpus {corpus_id}. Fitting PCA-{MANIFOLD_DIM}.",
        )
        return _fit_and_store(
            conn,
            corpus_id,
            chunk_ids,
            vectors,
            root,
            on_progress=on_progress,
            commit_every=commit_every,
            previous_kind=previous_kind,
        )
    except Exception:
        _safe_rollback(conn)
        raise
    finally:
        if owns_connection:
            conn.close()


def fit_collections(
    corpus_ids: Sequence[int] | None = None,
    *,
    connection=None,
    encoder_root: Path | None = None,
    stage: str = "256",
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> list[FitResult]:
    """Fit one or more corpora. With no ids, fit every corpus that has chunks."""
    if stage not in VALID_STAGES:
        raise ValueError(f"stage must be one of {VALID_STAGES}; got {stage!r}")
    if stage == "32":
        raise ValueError(
            "the 32-d stage was removed; run with --stage 256 to fit a PCA-256 projection"
        )
    owns_connection = connection is None
    conn = connection or connect()
    try:
        ids = list(corpus_ids) if corpus_ids is not None else list_corpus_ids(conn)
        if not ids:
            raise FitError("no corpora with chunks were found")
        return [
            fit_corpus(
                corpus_id,
                connection=conn,
                encoder_root=encoder_root,
                commit_every=commit_every,
            )
            for corpus_id in ids
        ]
    finally:
        if owns_connection:
            conn.close()


def verify_collections_256(
    corpus_ids: Sequence[int] | None = None,
    *,
    connection=None,
    encoder_root: Path | None = None,
    sample_size: int = DEFAULT_VERIFY_SAMPLE_SIZE,
    tolerance: float = DEFAULT_VERIFY_TOLERANCE,
) -> list[Verify256Result]:
    """Verify saved 256-d encoders against stored ``chunks.vector_256`` rows."""
    owns_connection = connection is None
    conn = connection or connect()
    try:
        ids = list(corpus_ids) if corpus_ids is not None else list_corpus_ids(conn)
        if not ids:
            raise FitError("no corpora with chunks were found")
        return [
            verify_vector_256_corpus(
                corpus_id,
                connection=conn,
                encoder_root=encoder_root,
                sample_size=sample_size,
                tolerance=tolerance,
            )
            for corpus_id in ids
        ]
    finally:
        if owns_connection:
            conn.close()


def _format_verify_line(result: Verify256Result) -> str:
    status = "MATCH" if result.matches else "MISMATCH"
    diff_part = (
        f"max_abs_diff={result.max_abs_diff:.6g}"
        if result.max_abs_diff is not None
        else "max_abs_diff=n/a"
    )
    cos_part = (
        f"min_cosine={result.min_cosine:.6f}"
        if result.min_cosine is not None
        else "min_cosine=n/a"
    )
    return (
        f"verify_256 corpus_id={result.corpus_id} status={status} "
        f"sampled={result.sampled_count} missing_256={result.missing_256_count} "
        f"{diff_part} {cos_part} encoder={result.encoder_path} "
        f"detail={result.detail!r}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.fit",
        description=(
            "Fit per-corpus mean-centered PCA-256 projections and write "
            "chunks.vector_256, replacing any legacy autoencoder. Pass --reembed to rewrite "
            "stored chunk bodies as current-provider chunks.vector_full blobs."
        ),
    )
    parser.add_argument(
        "--corpus-id",
        type=int,
        action="append",
        dest="corpus_ids",
        help="Corpus (collection) id to fit. Repeat to fit several. "
        "Default: every corpus that has chunks.",
    )
    parser.add_argument(
        "--stage",
        choices=VALID_STAGES,
        default=None,
        help=(
            "'256' (default) fits PCA-256 and writes chunks.vector_256. "
            "'both' is accepted and does the same. '32' has been removed."
        ),
    )
    parser.add_argument(
        "--verify-256",
        action="store_true",
        help=(
            "Sample stored chunks.vector_256 and check whether {corpus_id}.npz on "
            "disk reproduces it. When passed without --stage, runs read-only "
            "verification without training."
        ),
    )
    parser.add_argument(
        "--reembed",
        action="store_true",
        help=(
            "Re-embed existing chunks.body rows with the current provider and "
            "write chunks.vector_full CFV1 float32 blobs. Skips rows that already "
            "have vector_full. Requires --corpus-id. Does not delete the corpus, "
            "change chunk text, or overwrite vector_1500 / vector_256 / vector_32. "
            "Allowed for corpus id 1. Cannot be combined with --stage or --verify-256."
        ),
    )
    parser.add_argument(
        "--reembed-batch-size",
        type=int,
        default=None,
        help=(
            "Chunks per re-embed read/embed page. Default: the active provider "
            "batch size (Voyage paid-rate default 128)."
        ),
    )
    parser.add_argument(
        "--verify-sample-size",
        type=int,
        default=DEFAULT_VERIFY_SAMPLE_SIZE,
        help=f"Number of chunks per corpus to sample for --verify-256 (default {DEFAULT_VERIFY_SAMPLE_SIZE})",
    )
    parser.add_argument(
        "--commit-every",
        type=int,
        default=DEFAULT_WRITE_COMMIT_EVERY,
        help=f"Rows per MariaDB executemany batch/commit (default {DEFAULT_WRITE_COMMIT_EVERY})",
    )
    parser.add_argument(
        "--encoder-dir",
        type=Path,
        default=None,
        help="Directory for saved encoder .npz files",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if str(_SERVICE_ROOT) not in sys.path:
        sys.path.insert(0, str(_SERVICE_ROOT))
    try:
        if args.reembed:
            if args.stage is not None or args.verify_256:
                raise ValueError(
                    "--reembed cannot be combined with --stage or --verify-256"
                )
            if not args.corpus_ids:
                raise ValueError("--reembed requires --corpus-id")
            from corpusfit.reembed import reembed_collections

            def _on_reembed_progress(event: dict) -> None:
                print(event.get("message") or event, flush=True)

            reembed_results = reembed_collections(
                args.corpus_ids,
                page_size=args.reembed_batch_size,
                on_progress=_on_reembed_progress,
            )
            for item in reembed_results:
                dim_part = (
                    f" dim={item.embedding_dim}"
                    if item.embedding_dim is not None
                    else ""
                )
                print(
                    f"reembed corpus_id={item.corpus_id} written={item.written} "
                    f"skipped={item.skipped} remaining={item.remaining} "
                    f"total={item.total} provider={item.provider} "
                    f"model={item.model}{dim_part}"
                )
            return 0 if all(item.remaining == 0 for item in reembed_results) else 3

        if args.verify_256:
            verify_results = verify_collections_256(
                args.corpus_ids,
                encoder_root=args.encoder_dir,
                sample_size=args.verify_sample_size,
            )
            for item in verify_results:
                print(_format_verify_line(item))
            if args.stage is None:
                return 0 if all(item.matches for item in verify_results) else 3

        stage = args.stage or "256"
        results = fit_collections(
            args.corpus_ids,
            encoder_root=args.encoder_dir,
            stage=stage,
            commit_every=args.commit_every,
        )
    except (FitError, IngestError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected IO/database failures
        print(f"error: fit failed: {exc}", file=sys.stderr)
        return 1
    for result in results:
        line = (
            f"corpus_id={result.corpus_id} stage={result.stage} projection=pca256 "
            f"chunks={result.chunk_count} "
            f"reconstruction_loss={result.reconstruction_loss:.6f} "
            f"encoder={result.encoder_path}"
        )
        if result.replaced_autoencoder:
            line += " replaced=autoencoder"
        stats = stats_of(result)
        if stats:
            line += f" {format_fit_stats(stats)}"
        print(line)
        for warning in stats.get("warnings") or []:
            print(f"warning: corpus_id={result.corpus_id} stage={result.stage} {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
