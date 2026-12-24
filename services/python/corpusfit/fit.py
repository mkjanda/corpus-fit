"""Train a collection autoencoder and write 256-d vectors into MariaDB.

Pipeline for one corpus (a collection):

1. Read every chunk that belongs to the corpus and already has ``vector_1500``.
2. Train the bottleneck autoencoder 1500 → 1024 → 512 → 256 on those vectors
   with reconstruction loss.
3. Keep the encoder, discard the decoder, and save the encoder weights.
4. Project the same 1500-d rows through the encoder.
5. Write each 256-d result back to ``chunks.vector_256``.

Collections are never mixed: each corpus id trains on its own embeddings only.
The original 1500-d vectors are left unchanged so later retrieval can re-rank
with them.

CLI, from ``services/python``::

    python -m corpusfit.fit
    python -m corpusfit.fit --corpus-id 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM
from corpusfit.autoencoder import Autoencoder
from corpusfit.ingest import IngestError, _param, connect
from corpusfit.project import encoder_path

_SERVICE_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ENCODER_DIR = _SERVICE_ROOT / "var" / "encoders"

# Training defaults match Autoencoder.train. They are repeated here so the CLI
# help text can show them without importing private constants.
DEFAULT_EPOCHS = 25
DEFAULT_LR = 1e-3
DEFAULT_BATCH_SIZE = 32


class FitError(RuntimeError):
    """Raised when a collection cannot be trained or projected."""


@dataclass(frozen=True)
class FitResult:
    """Outcome of fitting one corpus and writing its 256-d vectors."""

    corpus_id: int
    chunk_count: int
    reconstruction_loss: float
    encoder_path: Path


def encoder_dir() -> Path:
    """Directory that stores one encoder file per collection.

    ``CORPUSFIT_ENCODER_DIR`` overrides the default ``services/python/var/encoders``
    path used by the HTTP service.
    """
    override = os.environ.get("CORPUSFIT_ENCODER_DIR")
    if override:
        return Path(override)
    return _DEFAULT_ENCODER_DIR


def parse_vector(value, expected_dim: int) -> np.ndarray:
    """Turn a MariaDB VECTOR cell into a 1-d float64 array of ``expected_dim``.

    ``VEC_ToText`` returns a JSON-looking string such as ``[0.1,0.2,...]``.
    Drivers may also hand back bytes, a list, or a NumPy array. A missing
    value is an error: training must not invent coordinates.
    """
    if value is None:
        raise FitError("chunk vector is NULL")
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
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
    if array.shape[0] != expected_dim:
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


def load_chunk_vectors(conn, corpus_id: int) -> tuple[list[int], np.ndarray]:
    """Read ``chunks.vector_1500`` for every chunk in ``corpus_id``.

    Chunks join to a corpus through ``documents``. Rows whose 1500-d vector
    is still NULL are skipped, because the autoencoder cannot train on them.
    Returns parallel lists: chunk ids, and a matrix of shape ``(N, 1500)``.
    """
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, VEC_ToText(chunks.vector_1500) "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "AND chunks.vector_1500 IS NOT NULL "
        "ORDER BY chunks.id"
    )
    with conn.cursor() as cursor:
        cursor.execute(sql, (corpus_id,))
        rows = cursor.fetchall()
    if not rows:
        raise FitError(
            f"corpus {corpus_id} has no chunks with vector_1500; "
            "ingest documents before training"
        )
    chunk_ids: list[int] = []
    vectors: list[np.ndarray] = []
    for chunk_id, raw in rows:
        chunk_ids.append(int(chunk_id))
        vectors.append(parse_vector(raw, EMBEDDING_DIM))
    return chunk_ids, np.vstack(vectors)


def write_vector_256(conn, chunk_ids: Sequence[int], projected: np.ndarray) -> None:
    """Update ``chunks.vector_256`` for each projected row.

    ``VEC_FromText`` accepts the same JSON array text that ingest uses for
    ``vector_1500``. The original 1500-d column is not modified.
    """
    if projected.ndim != 2 or projected.shape[1] != MANIFOLD_DIM:
        raise FitError(f"projected vectors must have shape (N, {MANIFOLD_DIM})")
    if len(chunk_ids) != projected.shape[0]:
        raise FitError("chunk id count does not match projected vector count")
    mark = _param(conn)
    sql = (
        f"UPDATE chunks SET vector_256 = VEC_FromText({mark}) "
        f"WHERE id = {mark}"
    )
    with conn.cursor() as cursor:
        for chunk_id, vector in zip(chunk_ids, projected):
            payload = json.dumps([float(value) for value in vector])
            cursor.execute(sql, (payload, int(chunk_id)))


def fit_corpus(
    corpus_id: int,
    *,
    connection=None,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    encoder_root: Path | None = None,
    on_progress=None,
) -> FitResult:
    """Train, project, and store 256-d vectors for one corpus.

    The decoder exists only for the reconstruction-loss training loop. After
    ``train`` returns, the decoder is discarded and the encoder is saved.
    Projection then uses that encoder to fill ``vector_256``.
    """
    owns_connection = connection is None
    conn = connection or connect()
    try:
        chunk_ids, vectors = load_chunk_vectors(conn, corpus_id)
        if on_progress is not None:
            on_progress(
                {
                    "stage": "train",
                    "message": (
                        f"Loaded {len(chunk_ids)} chunk vectors "
                        f"({EMBEDDING_DIM}-d) for corpus {corpus_id}."
                    ),
                }
            )
        model = Autoencoder()

        def _on_epoch(epoch: int, total: int, loss: float) -> None:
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
                        f"reconstruction loss {loss:.6f}."
                    ),
                }
            )

        # Reconstruction loss: decoder rebuilds 1500-d from the 256-d code.
        loss = model.train(
            vectors,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            on_epoch=_on_epoch,
        )
        # README: keep the encoder, discard the decoder after training.
        model.discard_decoder()
        root = Path(encoder_root) if encoder_root is not None else encoder_dir()
        path = encoder_path(root, str(corpus_id))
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
        projected = model.encode(vectors)
        write_vector_256(conn, chunk_ids, projected)
        conn.commit()
        return FitResult(
            corpus_id=corpus_id,
            chunk_count=len(chunk_ids),
            reconstruction_loss=loss,
            encoder_path=path,
        )
    except Exception:
        conn.rollback()
        raise
    finally:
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
) -> list[FitResult]:
    """Fit one or more corpora. With no ids, fit every corpus that has chunks.

    Each corpus is trained independently so a user collection never shares an
    encoder with another collection or with Britannica.
    """
    owns_connection = connection is None
    conn = connection or connect()
    try:
        ids = list(corpus_ids) if corpus_ids is not None else list_corpus_ids(conn)
        if not ids:
            raise FitError("no corpora with chunks were found")
        results = [
            fit_corpus(
                corpus_id,
                connection=conn,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                encoder_root=encoder_root,
            )
            for corpus_id in ids
        ]
        return results
    finally:
        if owns_connection:
            conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.fit",
        description=(
            "Train a bottleneck autoencoder on chunks.vector_1500, project "
            "onto 256 dimensions, and write chunks.vector_256."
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
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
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
        results = fit_collections(
            args.corpus_ids,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            encoder_root=args.encoder_dir,
        )
    except (FitError, IngestError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected IO/database failures
        print(f"error: fit failed: {exc}", file=sys.stderr)
        return 1
    for result in results:
        print(
            f"corpus_id={result.corpus_id} chunks={result.chunk_count} "
            f"reconstruction_loss={result.reconstruction_loss:.6f} "
            f"encoder={result.encoder_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
