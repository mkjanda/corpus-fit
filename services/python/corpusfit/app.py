"""HTTP API for embedding, training, and projection."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM
from corpusfit.autoencoder import Autoencoder
from corpusfit.embed import embed_texts
from corpusfit.project import encoder_path, project_vectors

ROOT = Path(__file__).resolve().parents[1]
ENCODER_DIR = Path(os.environ.get("CORPUSFIT_ENCODER_DIR", ROOT / "var" / "encoders"))

app = FastAPI(title="CorpusFit Python service", version="0.1.0")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)


class TrainRequest(BaseModel):
    collection_id: str
    vectors: list[list[float]]


class ProjectRequest(BaseModel):
    collection_id: str
    vectors: list[list[float]]


def _as_matrix(vectors: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIM:
        raise HTTPException(
            status_code=400,
            detail=f"vectors must have shape (N, {EMBEDDING_DIM})",
        )
    return matrix


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "embedding_dim": EMBEDDING_DIM,
        "manifold_dim": MANIFOLD_DIM,
        "encoder_dir": str(ENCODER_DIR),
    }


@app.post("/embed")
def embed(payload: EmbedRequest) -> dict:
    try:
        matrix, stub = embed_texts(payload.texts)
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return {
        "dim": EMBEDDING_DIM,
        "stub": stub,
        "vectors": matrix.tolist(),
    }


@app.post("/train")
def train(payload: TrainRequest) -> dict:
    """Fit a collection autoencoder on the supplied 1500-d vectors.

    Training uses reconstruction loss. After the loss is recorded the decoder
    is discarded and only the encoder is written to disk, matching the README.
    This HTTP path does not touch MariaDB; ``python -m corpusfit.fit`` reads
    ``chunks.vector_1500`` and writes ``chunks.vector_256``.
    """
    matrix = _as_matrix(payload.vectors)
    model = Autoencoder()
    loss = model.train(matrix)
    model.discard_decoder()
    path = encoder_path(ENCODER_DIR, payload.collection_id)
    model.save_encoder(path)
    return {
        "collection_id": payload.collection_id,
        "reconstruction_loss": loss,
        "encoder_saved": True,
        "manifold_dim": MANIFOLD_DIM,
    }


@app.post("/project")
def project(payload: ProjectRequest) -> dict:
    """Project 1500-d vectors through a previously saved collection encoder."""
    matrix = _as_matrix(payload.vectors)
    path = encoder_path(ENCODER_DIR, payload.collection_id)
    try:
        projected = project_vectors(path, matrix)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "collection_id": payload.collection_id,
        "dim": MANIFOLD_DIM,
        "vectors": projected.tolist(),
    }
