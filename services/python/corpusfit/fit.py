"""Train collection autoencoders and write 256-d / 32-d vectors into MariaDB.

Two-stage manifold compression per corpus (collection):

1. **Stage 256** (`fit_corpus` / `--stage 256`): read stored full embeddings
   (``chunks.vector_full`` or ``chunks.vector_1500``), train the bottleneck
   autoencoder ``D → ... → 256``, discard the decoder, save ``{corpus_id}.npz``
   (plus ``{corpus_id}.train.npz`` checkpoint), and write ``chunks.vector_256``.
2. **Stage 32** (`fit_vector_32_corpus` / `--stage 32`): read existing
   ``chunks.vector_256`` directly (without touching or recalculating
   ``vector_256``), L2-normalize inputs internally, train the staged nonlinear
   stepdown ``256 → 128 → 64 → 32`` with a linear signed 32-d bottleneck, save
   ``{corpus_id}.32.npz`` (plus ``{corpus_id}.32.train.npz`` checkpoint), and
   write ``chunks.vector_32``.

Collections are never mixed: each corpus id trains on its own embeddings only.
Reads use keyset pagination (``WHERE chunks.id > ? ORDER BY chunks.id LIMIT ?``)
and writes use batched ``cursor.executemany`` with periodic commits so large
corpora stay bounded in memory and transaction size.

CLI, from ``services/python``::

    python -m corpusfit.fit --stage 32
    python -m corpusfit.fit --corpus-id 1 --stage 32
    python -m corpusfit.fit --corpus-id 1 --verify-256
    python -m corpusfit.fit --corpus-id 1 --stage both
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

from corpusfit import (
    COARSE_DIM,
    EMBEDDING_DIM,
    MANIFOLD_DIM,
    STEPDOWN_32_HIDDEN_DIMS,
)
from corpusfit.autoencoder import Autoencoder
from corpusfit.device import as_numpy, select_device
from corpusfit.ingest import (
    IngestError,
    VECTOR_BLOB_MAGIC,
    _param,
    _safe_rollback,
    connect,
    ensure_chunks_vector_32,
    ensure_connection,
)
from corpusfit.metrics import FitMetrics, epoch_suffix, format_fit_stats, stats_of
from corpusfit.project import (
    checkpoint_path,
    encoder_path,
    stepdown_checkpoint_path,
    stepdown_encoder_path,
)

_SERVICE_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ENCODER_DIR = _SERVICE_ROOT / "var" / "encoders"

# Training defaults match Autoencoder.train. They are repeated here so the CLI
# help text can show them without importing private constants.
DEFAULT_EPOCHS = 25
DEFAULT_LR = 1e-3
DEFAULT_BATCH_SIZE = 32
INCREMENTAL_EPOCHS = 12
REPLAY_FRACTION = 0.25
DEFAULT_READ_PAGE_SIZE = 10_000
DEFAULT_WRITE_COMMIT_EVERY = 500
DEFAULT_VERIFY_SAMPLE_SIZE = 32
DEFAULT_VERIFY_TOLERANCE = 1e-3
VALID_STAGES = ("32", "256", "both")
_ALLOWED_VECTOR_COLUMNS = {"vector_256", "vector_32"}


class FitError(RuntimeError):
    """Raised when a collection cannot be trained or projected."""


@dataclass(frozen=True)
class FitResult:
    """Outcome of fitting one corpus and writing its manifold vectors."""

    corpus_id: int
    chunk_count: int
    reconstruction_loss: float
    encoder_path: Path
    encoder_changed: bool = True
    replay_count: int = 0
    new_chunk_count: int = 0
    stage: str = "256"
    vector_32_loss: float | None = None
    vector_32_encoder_path: Path | None = None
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


def make_stepdown_32_autoencoder(
    rng: np.random.Generator | None = None,
    device: str | None = None,
) -> Autoencoder:
    """Create the staged ``256 → 128 → 64 → 32`` autoencoder.

    Inputs are L2-normalized internally (matching cosine retrieval on
    ``vector_256`` without modifying the stored column), hidden layers use ReLU
    for nonlinear manifold curvature, and the 32-d bottleneck is linear (signed)
    to preserve angular separation across the full 32-d hypersphere.
    """
    return Autoencoder(
        rng=rng,
        device=device,
        input_dim=MANIFOLD_DIM,
        bottleneck_dim=COARSE_DIM,
        hidden_dims=STEPDOWN_32_HIDDEN_DIMS,
        bottleneck_relu=False,
        normalize_input=True,
    )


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


def load_chunk_vectors_256(
    conn,
    corpus_id: int,
    *,
    page_size: int = DEFAULT_READ_PAGE_SIZE,
) -> tuple[list[int], np.ndarray]:
    """Read stored ``chunks.vector_256`` rows for ``corpus_id`` via keyset pagination."""
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, VEC_ToText(chunks.vector_256) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        f"AND chunks.id > {mark} "
        "AND chunks.vector_256 IS NOT NULL "
        "ORDER BY chunks.id "
        f"LIMIT {mark}"
    )
    chunk_ids: list[int] = []
    blocks: list[np.ndarray] = []
    for rows in _iter_keyset_pages(conn, sql, corpus_id, page_size=page_size):
        page_vectors: list[np.ndarray] = []
        for chunk_id, raw in rows:
            chunk_ids.append(int(chunk_id))
            page_vectors.append(parse_vector(raw, MANIFOLD_DIM))
        blocks.append(np.vstack(page_vectors))
    if not blocks:
        raise FitError(
            f"corpus {corpus_id} has no chunks with vector_256; "
            "fit 256-d vectors before fitting vector_32"
        )
    return chunk_ids, np.vstack(blocks)


def load_chunk_vectors_256_with_stepdown(
    conn,
    corpus_id: int,
    *,
    page_size: int = DEFAULT_READ_PAGE_SIZE,
) -> tuple[list[int], np.ndarray, list[bool]]:
    """Read ``chunks.vector_256`` and whether each chunk is missing ``vector_32``."""
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, VEC_ToText(chunks.vector_256), chunks.vector_32 IS NULL "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        f"AND chunks.id > {mark} "
        "AND chunks.vector_256 IS NOT NULL "
        "ORDER BY chunks.id "
        f"LIMIT {mark}"
    )
    chunk_ids: list[int] = []
    blocks: list[np.ndarray] = []
    is_new: list[bool] = []
    for rows in _iter_keyset_pages(conn, sql, corpus_id, page_size=page_size):
        page_vectors: list[np.ndarray] = []
        for chunk_id, raw, missing_stepdown in rows:
            chunk_ids.append(int(chunk_id))
            page_vectors.append(parse_vector(raw, MANIFOLD_DIM))
            is_new.append(bool(missing_stepdown))
        blocks.append(np.vstack(page_vectors))
    if not blocks:
        raise FitError(
            f"corpus {corpus_id} has no chunks with vector_256; "
            "fit 256-d vectors before fitting vector_32"
        )
    return chunk_ids, np.vstack(blocks), is_new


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


def write_vector_32(
    conn,
    chunk_ids: Sequence[int],
    projected: np.ndarray,
    *,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> None:
    """Batch-update ``chunks.vector_32`` with ``VEC_FromText`` and periodic commits."""
    _write_vector_column(
        conn,
        "vector_32",
        COARSE_DIM,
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


def replay_sample_indices(
    existing_count: int,
    new_count: int,
    corpus_id: int,
) -> np.ndarray:
    """Pick a deterministic replay sample from already-trained chunk rows.

    The sample is at least as large as the new batch when the old collection
    is big enough, and at least a quarter of the existing rows, so the
    encoder keeps reconstructing the documents that were already trained.
    """
    if existing_count <= 0:
        return np.zeros(0, dtype=np.int64)
    quarter = max(1, int(round(existing_count * REPLAY_FRACTION)))
    take = min(existing_count, max(new_count, quarter))
    rng = np.random.default_rng(int(corpus_id) + 17)
    chosen = rng.choice(existing_count, size=take, replace=False)
    chosen.sort()
    return chosen.astype(np.int64)


def encoder_weights_changed(before: Autoencoder, after: Autoencoder) -> bool:
    """Return True when any encoder matrix or bias differs."""
    for i in range(before.bottleneck_index):
        left_w, left_b = before._layer(i)
        right_w, right_b = after._layer(i)
        if not np.array_equal(as_numpy(left_w), as_numpy(right_w)) or not np.array_equal(
            as_numpy(left_b), as_numpy(right_b)
        ):
            return True
    return False


def load_model_for_finetune(root: Path, corpus_id: int) -> Autoencoder:
    """Resume from the saved 256-d checkpoint, or from encoder weights if needed."""
    check = checkpoint_path(root, str(corpus_id))
    encoder_file = encoder_path(root, str(corpus_id))
    if check.is_file():
        return Autoencoder.load_checkpoint(check)
    if not encoder_file.is_file():
        raise FitError(
            f"corpus {corpus_id} has no saved encoder; train the collection first"
        )
    loaded_encoder = Autoencoder.load_encoder(encoder_file)
    model = Autoencoder(
        input_dim=loaded_encoder.input_dim,
        bottleneck_dim=loaded_encoder.bottleneck_dim,
        hidden_dims=loaded_encoder.hidden_dims,
        bottleneck_relu=loaded_encoder.bottleneck_relu,
        normalize_input=loaded_encoder.normalize_input,
    )
    model.restore_encoder_weights(loaded_encoder)
    return model


def load_stepdown_32_model_for_finetune(
    root: Path,
    corpus_id: int,
) -> Autoencoder | None:
    """Resume the saved 32-d stepdown checkpoint/encoder, or return None if absent."""
    check = stepdown_checkpoint_path(root, str(corpus_id), COARSE_DIM)
    encoder_file = stepdown_encoder_path(root, str(corpus_id), COARSE_DIM)
    if check.is_file():
        return Autoencoder.load_checkpoint(check)
    if not encoder_file.is_file():
        return None
    loaded_encoder = Autoencoder.load_encoder(encoder_file)
    model = Autoencoder(
        input_dim=loaded_encoder.input_dim,
        bottleneck_dim=loaded_encoder.bottleneck_dim,
        hidden_dims=loaded_encoder.hidden_dims,
        bottleneck_relu=loaded_encoder.bottleneck_relu,
        normalize_input=loaded_encoder.normalize_input,
    )
    model.restore_encoder_weights(loaded_encoder)
    return model


def fit_vector_32_corpus(
    corpus_id: int,
    *,
    connection=None,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder_root: Path | None = None,
    on_progress=None,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
    preloaded_256: tuple[Sequence[int], np.ndarray] | None = None,
) -> FitResult:
    """Train the staged ``256 → 128 → 64 → 32`` autoencoder and write ``chunks.vector_32``.

    Reads existing ``chunks.vector_256`` directly (unless ``preloaded_256`` is
    supplied by ``fit_corpus``) and never modifies ``chunks.vector_256``.
    Fails clearly if any chunks with full embeddings are missing ``vector_256``.
    """
    owns_connection = connection is None
    conn = connection or connect()
    write_conn = conn
    try:
        ensure_chunks_vector_32(conn)
        if preloaded_256 is None:
            missing_256 = count_missing_vector_256(conn, corpus_id)
            if missing_256 > 0:
                raise FitError(
                    f"corpus {corpus_id} has {missing_256} chunk(s) missing vector_256; "
                    "run with --stage both (or --stage 256) to populate vector_256 "
                    "before fitting vector_32"
                )
            chunk_ids, vectors_256 = load_chunk_vectors_256(conn, corpus_id)
        else:
            chunk_ids = [int(chunk_id) for chunk_id in preloaded_256[0]]
            vectors_256 = np.asarray(preloaded_256[1], dtype=np.float64)
            if vectors_256.ndim != 2 or vectors_256.shape[1] != MANIFOLD_DIM:
                raise FitError(
                    f"preloaded 256-d vectors must have shape (N, {MANIFOLD_DIM})"
                )
            if len(chunk_ids) != vectors_256.shape[0]:
                raise FitError("preloaded chunk id count does not match 256-d vector count")
            if not chunk_ids:
                raise FitError(f"corpus {corpus_id} has no 256-d vectors to fit")

        if on_progress is not None:
            on_progress(
                {
                    "stage": "train_32",
                    "message": (
                        f"Loaded {len(chunk_ids)} {MANIFOLD_DIM}-d vectors for corpus "
                        f"{corpus_id}. Training {MANIFOLD_DIM}-"
                        f"{'-'.join(str(w) for w in STEPDOWN_32_HIDDEN_DIMS)}-"
                        f"{COARSE_DIM} stepdown on {select_device().name}."
                    ),
                }
            )

        model = make_stepdown_32_autoencoder()
        metrics = FitMetrics(
            model,
            vectors_256,
            corpus_id=corpus_id,
            corpus_chunks=len(chunk_ids),
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            stage="32",
            on_progress=on_progress,
        )

        def _on_epoch(epoch: int, total: int, loss: float) -> None:
            metrics.log_epoch(epoch, total, loss)
            if on_progress is None:
                return
            on_progress(
                {
                    "stage": "train_32",
                    "epoch": epoch,
                    "epochs": total,
                    "loss": loss,
                    "message": (
                        f"Stepdown 32-d epoch {epoch}/{total}: "
                        f"reconstruction loss {loss:.6f}{epoch_suffix(model)}."
                    ),
                }
            )

        loss = model.train(
            vectors_256,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            on_epoch=_on_epoch,
        )
        metrics.after_train()
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        path_32 = stepdown_encoder_path(root, str(corpus_id), COARSE_DIM)
        model.save_checkpoint(stepdown_checkpoint_path(root, str(corpus_id), COARSE_DIM))
        model.discard_decoder()
        model.save_encoder(path_32)

        if on_progress is not None:
            on_progress(
                {
                    "stage": "project_32",
                    "message": (
                        f"Projecting {len(chunk_ids)} chunks in corpus {corpus_id} "
                        f"onto the {COARSE_DIM}-d manifold."
                    ),
                }
            )
        metrics.start_project()
        projected_32 = model.encode(vectors_256)
        write_conn = ensure_connection(conn)
        write_vector_32(write_conn, chunk_ids, projected_32, commit_every=commit_every)
        write_conn.commit()
        stats = metrics.finish(vectors_256, projected_32)
        return FitResult(
            corpus_id=corpus_id,
            chunk_count=len(chunk_ids),
            reconstruction_loss=loss,
            encoder_path=path_32,
            encoder_changed=True,
            replay_count=0,
            new_chunk_count=len(chunk_ids),
            stage="32",
            vector_32_loss=loss,
            vector_32_encoder_path=path_32,
            stats=stats,
        )
    except Exception:
        _safe_rollback(write_conn)
        raise
    finally:
        if write_conn is not conn:
            write_conn.close()
        if owns_connection:
            conn.close()


def fine_tune_vector_32_corpus(
    corpus_id: int,
    *,
    connection=None,
    epochs: int = INCREMENTAL_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder_root: Path | None = None,
    on_progress=None,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
    preloaded_256: tuple[Sequence[int], np.ndarray] | None = None,
    reproject_all: bool = False,
) -> FitResult:
    """Fine-tune the saved ``256 → 32`` stepdown encoder and update ``chunks.vector_32``.

    If no ``{corpus_id}.32.npz`` / ``.32.train.npz`` exists yet (for example on
    a corpus created before 32-d stepdowns existed), automatically falls back to
    ``fit_vector_32_corpus`` so the corpus upgrades seamlessly. Never modifies
    ``chunks.vector_256``.
    """
    owns_connection = connection is None
    conn = connection or connect()
    write_conn = conn
    try:
        ensure_chunks_vector_32(conn)
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        model = load_stepdown_32_model_for_finetune(root, corpus_id)
        if model is None:
            return fit_vector_32_corpus(
                corpus_id,
                connection=conn,
                epochs=DEFAULT_EPOCHS,
                lr=lr,
                batch_size=batch_size,
                encoder_root=root,
                on_progress=on_progress,
                commit_every=commit_every,
                preloaded_256=preloaded_256,
            )

        if reproject_all:
            if preloaded_256 is None:
                missing_256 = count_missing_vector_256(conn, corpus_id)
                if missing_256 > 0:
                    raise FitError(
                        f"corpus {corpus_id} has {missing_256} chunk(s) missing vector_256; "
                        "populate vector_256 before fine-tuning vector_32"
                    )
                chunk_ids, vectors_256 = load_chunk_vectors_256(conn, corpus_id)
            else:
                chunk_ids = [int(chunk_id) for chunk_id in preloaded_256[0]]
                vectors_256 = np.asarray(preloaded_256[1], dtype=np.float64)
            train_vectors = vectors_256
            new_count = len(chunk_ids)
            replay_count = 0
            is_new = [True] * len(chunk_ids)
        else:
            missing_256 = count_missing_vector_256(conn, corpus_id)
            if missing_256 > 0:
                raise FitError(
                    f"corpus {corpus_id} has {missing_256} chunk(s) missing vector_256; "
                    "populate vector_256 before fine-tuning vector_32"
                )
            chunk_ids, vectors_256, is_new = load_chunk_vectors_256_with_stepdown(
                conn, corpus_id
            )
            new_mask = np.asarray(is_new, dtype=bool)
            old_mask = ~new_mask
            new_count = int(np.sum(new_mask))
            old_count = int(np.sum(old_mask))
            if new_count == 0:
                raise FitError(
                    f"corpus {corpus_id} has no new chunks missing vector_32"
                )
            if old_count == 0:
                return fit_vector_32_corpus(
                    corpus_id,
                    connection=conn,
                    epochs=DEFAULT_EPOCHS,
                    lr=lr,
                    batch_size=batch_size,
                    encoder_root=root,
                    on_progress=on_progress,
                    commit_every=commit_every,
                    preloaded_256=(chunk_ids, vectors_256),
                )
            replay_idx = replay_sample_indices(old_count, new_count, corpus_id)
            replay_count = int(len(replay_idx))
            train_vectors = np.vstack(
                [vectors_256[new_mask], vectors_256[old_mask][replay_idx]]
            )

        before = Autoencoder(
            input_dim=model.input_dim,
            bottleneck_dim=model.bottleneck_dim,
            hidden_dims=model.hidden_dims,
            bottleneck_relu=model.bottleneck_relu,
            normalize_input=model.normalize_input,
        )
        before.restore_encoder_weights(model)
        metrics = FitMetrics(
            model,
            train_vectors,
            corpus_id=corpus_id,
            corpus_chunks=len(chunk_ids),
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            stage="32",
            incremental=True,
            before=before,
            on_progress=on_progress,
        )

        def _on_epoch(epoch: int, total: int, loss: float) -> None:
            metrics.log_epoch(epoch, total, loss)
            if on_progress is None:
                return
            on_progress(
                {
                    "stage": "train_32",
                    "epoch": epoch,
                    "epochs": total,
                    "loss": loss,
                    "message": (
                        f"Incremental 32-d stepdown epoch {epoch}/{total}: "
                        f"reconstruction loss {loss:.6f}{epoch_suffix(model)}."
                    ),
                }
            )

        loss = model.train(
            train_vectors,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            on_epoch=_on_epoch,
        )
        metrics.after_train()
        changed = encoder_weights_changed(before, model)
        path_32 = stepdown_encoder_path(root, str(corpus_id), COARSE_DIM)
        model.save_checkpoint(stepdown_checkpoint_path(root, str(corpus_id), COARSE_DIM))
        model.discard_decoder()
        model.save_encoder(path_32)

        if reproject_all or changed:
            project_ids = chunk_ids
            project_vectors_256 = vectors_256
        else:
            new_mask = np.asarray(is_new, dtype=bool)
            project_ids = [cid for cid, flag in zip(chunk_ids, is_new) if flag]
            project_vectors_256 = vectors_256[new_mask]

        if on_progress is not None:
            on_progress(
                {
                    "stage": "project_32",
                    "message": (
                        f"Projecting {len(project_ids)} chunks in corpus {corpus_id} "
                        f"onto the {COARSE_DIM}-d manifold."
                    ),
                }
            )
        metrics.start_project()
        projected_32 = model.encode(project_vectors_256)
        write_conn = ensure_connection(conn)
        write_vector_32(write_conn, project_ids, projected_32, commit_every=commit_every)
        write_conn.commit()
        stats = metrics.finish(
            vectors_256, projected_32 if reproject_all or changed else None
        )
        return FitResult(
            corpus_id=corpus_id,
            chunk_count=len(chunk_ids),
            reconstruction_loss=loss,
            encoder_path=path_32,
            encoder_changed=changed or reproject_all,
            replay_count=replay_count,
            new_chunk_count=new_count,
            stage="32",
            vector_32_loss=loss,
            vector_32_encoder_path=path_32,
            stats=stats,
        )
    except Exception:
        _safe_rollback(write_conn)
        raise
    finally:
        if write_conn is not conn:
            write_conn.close()
        if owns_connection:
            conn.close()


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

    Useful before running ``--stage 32`` on an existing corpus: backfilling
    ``chunks.vector_32`` only needs ``chunks.vector_256``, but query-time
    ``full → 256 → 32`` projection requires ``{corpus_id}.npz`` on disk to
    match the stored ``chunks.vector_256`` rows.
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
                    f"no saved 256-d encoder at {enc_file}; vector_32 can still be "
                    "backfilled from chunks.vector_256, but query-time projection "
                    "requires matching {corpus_id}.npz (or --stage both)"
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

        model = Autoencoder.load_encoder(enc_file)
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
                "run --stage both to rebuild vector_256 and vector_32 together"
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


def fine_tune_corpus(
    corpus_id: int,
    *,
    connection=None,
    epochs: int = INCREMENTAL_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder_root: Path | None = None,
    on_progress=None,
    include_vector_32: bool = False,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> FitResult:
    """Continue training a saved encoder on new chunks plus a replay sample.

    Existing documents and chunks stay in the corpus. After the encoder is
    saved, every chunk is re-projected when the encoder weights changed so
    the 256-d index stays consistent with query-time projection. When
    ``include_vector_32`` is True, also fine-tunes/updates ``chunks.vector_32``.
    """
    owns_connection = connection is None
    conn = connection or connect()
    write_conn = conn
    try:
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        chunk_ids, vectors, is_new = load_chunk_vectors_with_projection(conn, corpus_id)
        new_mask = np.asarray(is_new, dtype=bool)
        old_mask = ~new_mask
        new_count = int(np.sum(new_mask))
        old_count = int(np.sum(old_mask))
        if new_count == 0:
            raise FitError(
                f"corpus {corpus_id} has no new chunks to add; ingest documents first"
            )
        if old_count == 0:
            raise FitError(
                f"corpus {corpus_id} has no previously trained chunks; "
                "run a full train before an incremental train"
            )

        replay_idx = replay_sample_indices(old_count, new_count, corpus_id)
        old_vectors = vectors[old_mask]
        new_vectors = vectors[new_mask]
        replay_vectors = old_vectors[replay_idx]
        train_vectors = np.vstack([new_vectors, replay_vectors])
        if on_progress is not None:
            on_progress(
                {
                    "stage": "train",
                    "message": (
                        f"Fine-tuning corpus {corpus_id} on {new_count} new chunks "
                        f"plus a replay sample of {len(replay_idx)} existing chunks."
                    ),
                }
            )

        device = select_device()
        model = load_model_for_finetune(root, corpus_id)
        if vectors.shape[1] != model.input_dim:
            raise FitError(
                f"corpus {corpus_id} chunks have {vectors.shape[1]}-d vectors, "
                f"but the saved encoder expects {model.input_dim}-d; start a "
                "new collection after changing embedding provider or dimension"
            )
        before = Autoencoder(
            input_dim=model.input_dim,
            bottleneck_dim=model.bottleneck_dim,
            hidden_dims=model.hidden_dims,
            bottleneck_relu=model.bottleneck_relu,
            normalize_input=model.normalize_input,
        )
        before.restore_encoder_weights(model)
        if on_progress is not None:
            on_progress(
                {
                    "stage": "train",
                    "message": (
                        f"Fine-tuning corpus {corpus_id} on {device.name} "
                        f"(backend={device.backend})."
                    ),
                }
            )

        metrics = FitMetrics(
            model,
            train_vectors,
            corpus_id=corpus_id,
            corpus_chunks=len(chunk_ids),
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            incremental=True,
            before=before,
            on_progress=on_progress,
        )

        def _on_epoch(epoch: int, total: int, loss: float) -> None:
            metrics.log_epoch(epoch, total, loss)
            if on_progress is None:
                return
            on_progress(
                {
                    "stage": "train",
                    "epoch": epoch,
                    "epochs": total,
                    "loss": loss,
                    "message": (
                        f"Incremental epoch {epoch}/{total}: "
                        f"reconstruction loss {loss:.6f}{epoch_suffix(model)}."
                    ),
                }
            )

        loss = model.train(
            train_vectors,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            on_epoch=_on_epoch,
        )
        metrics.after_train()
        changed = encoder_weights_changed(before, model)
        path = encoder_path(root, str(corpus_id))
        model.save_checkpoint(checkpoint_path(root, str(corpus_id)))
        model.discard_decoder()
        model.save_encoder(path)

        if changed:
            project_ids = chunk_ids
            project_vectors_1500 = vectors
            project_message = (
                f"Encoder weights changed. Re-projecting all {len(chunk_ids)} "
                f"chunks in corpus {corpus_id} onto the {MANIFOLD_DIM}-d manifold."
            )
        else:
            project_ids = [chunk_id for chunk_id, flag in zip(chunk_ids, is_new) if flag]
            project_vectors_1500 = new_vectors
            project_message = (
                f"Encoder weights were unchanged. Projecting {len(project_ids)} "
                f"new chunks onto the {MANIFOLD_DIM}-d manifold."
            )
        if on_progress is not None:
            on_progress({"stage": "project", "message": project_message})
        metrics.start_project()
        projected = model.encode(project_vectors_1500)
        write_conn = ensure_connection(conn)
        write_vector_256(write_conn, project_ids, projected, commit_every=commit_every)
        write_conn.commit()
        stats = metrics.finish(vectors, projected if changed else None)

        vector_32_loss: float | None = None
        vector_32_path: Path | None = None
        stage = "256"
        if include_vector_32:
            step32 = fine_tune_vector_32_corpus(
                corpus_id,
                connection=write_conn,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                encoder_root=root,
                on_progress=on_progress,
                commit_every=commit_every,
                preloaded_256=(chunk_ids, projected) if changed else None,
                reproject_all=changed,
            )
            vector_32_loss = step32.reconstruction_loss
            vector_32_path = step32.encoder_path
            stats["vector_32"] = stats_of(step32)
            stage = "both"

        return FitResult(
            corpus_id=corpus_id,
            chunk_count=len(chunk_ids),
            reconstruction_loss=loss,
            encoder_path=path,
            encoder_changed=changed,
            replay_count=int(len(replay_idx)),
            new_chunk_count=new_count,
            stage=stage,
            vector_32_loss=vector_32_loss,
            vector_32_encoder_path=vector_32_path,
            stats=stats,
        )
    except Exception:
        _safe_rollback(write_conn)
        raise
    finally:
        if write_conn is not conn:
            write_conn.close()
        if owns_connection:
            conn.close()


def fit_corpus(
    corpus_id: int,
    *,
    connection=None,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder_root: Path | None = None,
    on_progress=None,
    include_vector_32: bool = False,
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> FitResult:
    """Train, project, and store 256-d (and optionally 32-d) vectors for one corpus.

    The decoder exists only for the reconstruction-loss training loop. After
    ``train`` returns, the decoder is discarded and the encoder is saved.
    Projection then uses that encoder to fill ``vector_256``. When
    ``include_vector_32`` is True, also fits the staged ``256 → 128 → 64 → 32``
    stepdown directly on the freshly projected 256-d vectors and writes
    ``chunks.vector_32``.
    """
    owns_connection = connection is None
    conn = connection or connect()
    write_conn = conn
    try:
        chunk_ids, vectors = load_chunk_vectors(conn, corpus_id)
        input_dim = int(vectors.shape[1])
        if on_progress is not None:
            on_progress(
                {
                    "stage": "train",
                    "message": (
                        f"Loaded {len(chunk_ids)} chunk vectors "
                        f"({input_dim}-d) for corpus {corpus_id}."
                    ),
                }
            )
        device = select_device()
        if on_progress is not None:
            on_progress(
                {
                    "stage": "train",
                    "message": (
                        f"Training corpus {corpus_id} on {device.name} "
                        f"(backend={device.backend})."
                    ),
                }
            )
        model = Autoencoder(input_dim=input_dim)
        metrics = FitMetrics(
            model,
            vectors,
            corpus_id=corpus_id,
            corpus_chunks=len(chunk_ids),
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            on_progress=on_progress,
        )

        def _on_epoch(epoch: int, total: int, loss: float) -> None:
            metrics.log_epoch(epoch, total, loss)
            if on_progress is None:
                return
            on_progress(
                {
                    "stage": "train",
                    "epoch": epoch,
                    "epochs": total,
                    "loss": loss,
                    "message": (
                        f"Training epoch {epoch}/{total}: "
                        f"reconstruction loss {loss:.6f}{epoch_suffix(model)}."
                    ),
                }
            )

        # Reconstruction loss: decoder rebuilds full embeddings from the 256-d code.
        loss = model.train(
            vectors,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            on_epoch=_on_epoch,
        )
        metrics.after_train()
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        path = encoder_path(root, str(corpus_id))
        # Keep a trainable checkpoint so a later incremental run can resume.
        model.save_checkpoint(checkpoint_path(root, str(corpus_id)))
        # README: keep the encoder, discard the decoder after training.
        model.discard_decoder()
        model.save_encoder(path)
        if on_progress is not None:
            on_progress(
                {
                    "stage": "project",
                    "message": (
                        f"Decoder discarded. Projecting {len(chunk_ids)} "
                        f"chunks onto the {MANIFOLD_DIM}-d manifold."
                    ),
                }
            )
        metrics.start_project()
        projected = model.encode(vectors)
        write_conn = ensure_connection(conn)
        write_vector_256(write_conn, chunk_ids, projected, commit_every=commit_every)
        write_conn.commit()
        stats = metrics.finish(vectors, projected)

        vector_32_loss: float | None = None
        vector_32_path: Path | None = None
        stage = "256"
        if include_vector_32:
            step32 = fit_vector_32_corpus(
                corpus_id,
                connection=write_conn,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                encoder_root=root,
                on_progress=on_progress,
                commit_every=commit_every,
                preloaded_256=(chunk_ids, projected),
            )
            vector_32_loss = step32.reconstruction_loss
            vector_32_path = step32.encoder_path
            stats["vector_32"] = stats_of(step32)
            stage = "both"

        return FitResult(
            corpus_id=corpus_id,
            chunk_count=len(chunk_ids),
            reconstruction_loss=loss,
            encoder_path=path,
            encoder_changed=True,
            replay_count=0,
            new_chunk_count=len(chunk_ids),
            stage=stage,
            vector_32_loss=vector_32_loss,
            vector_32_encoder_path=vector_32_path,
            stats=stats,
        )
    except Exception:
        _safe_rollback(write_conn)
        raise
    finally:
        if write_conn is not conn:
            write_conn.close()
        if owns_connection:
            conn.close()


def fit_collections(
    corpus_ids: Sequence[int] | None = None,
    *,
    connection=None,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder_root: Path | None = None,
    stage: str = "256",
    commit_every: int = DEFAULT_WRITE_COMMIT_EVERY,
) -> list[FitResult]:
    """Fit one or more corpora. With no ids, fit every corpus that has chunks.

    ``stage`` selects which manifold vectors to train and write:
    - ``"32"``: train ``256 → 128 → 64 → 32`` on existing ``chunks.vector_256``
      and write ``chunks.vector_32`` without modifying ``chunks.vector_256``.
    - ``"256"``: recalculate ``chunks.vector_256`` from stored full embeddings.
    - ``"both"``: recalculate ``chunks.vector_256`` and then ``chunks.vector_32``.
    """
    if stage not in VALID_STAGES:
        raise ValueError(f"stage must be one of {VALID_STAGES}; got {stage!r}")
    owns_connection = connection is None
    conn = connection or connect()
    try:
        ids = list(corpus_ids) if corpus_ids is not None else list_corpus_ids(conn)
        if not ids:
            raise FitError("no corpora with chunks were found")
        results: list[FitResult] = []
        for corpus_id in ids:
            if stage == "32":
                results.append(
                    fit_vector_32_corpus(
                        corpus_id,
                        connection=conn,
                        epochs=epochs,
                        lr=lr,
                        batch_size=batch_size,
                        encoder_root=encoder_root,
                        commit_every=commit_every,
                    )
                )
            else:
                results.append(
                    fit_corpus(
                        corpus_id,
                        connection=conn,
                        epochs=epochs,
                        lr=lr,
                        batch_size=batch_size,
                        encoder_root=encoder_root,
                        include_vector_32=(stage == "both"),
                        commit_every=commit_every,
                    )
                )
        return results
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
            "Train per-corpus bottleneck autoencoders and write chunks.vector_256 "
            "and/or staged 256->32 chunks.vector_32. Pass --reembed to rewrite "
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
            "Which stage to run: '32' trains 256->128->64->32 directly from existing "
            "chunks.vector_256 without touching vector_256; '256' recalculates "
            "chunks.vector_256 from stored full embeddings (default when omitted); "
            "'both' recalculates vector_256 then vector_32."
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
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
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
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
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
            f"corpus_id={result.corpus_id} stage={result.stage} "
            f"chunks={result.chunk_count} "
            f"reconstruction_loss={result.reconstruction_loss:.6f} "
            f"encoder={result.encoder_path}"
        )
        if result.stage == "both" and result.vector_32_loss is not None:
            line += (
                f" vector_32_loss={result.vector_32_loss:.6f}"
                f" encoder_32={result.vector_32_encoder_path}"
            )
        stats = stats_of(result)
        if stats:
            line += f" {format_fit_stats(stats)}"
        print(line)
        stage_stats = [(result.stage if result.stage != "both" else "256", stats)]
        if stats.get("vector_32"):
            step_stats = stats["vector_32"]
            print(f"corpus_id={result.corpus_id} stage=32 {format_fit_stats(step_stats)}")
            stage_stats.append(("32", step_stats))
        for stage_name, item in stage_stats:
            for warning in item.get("warnings") or []:
                print(f"warning: corpus_id={result.corpus_id} stage={stage_name} {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
