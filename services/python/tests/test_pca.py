"""Tests for the PCA-256 projection, its fit path, and PCA retrieval."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import MANIFOLD_DIM, PCA_CANDIDATE_LIMIT  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.chunk import CHUNK_SIZES, chunk_markdown, max_tokens_for_document_type  # noqa: E402
from corpusfit.fit import (  # noqa: E402
    FitError,
    fine_tune_corpus,
    fit_corpus,
    verify_vector_256_corpus,
)
from corpusfit.fit import main as fit_main  # noqa: E402
from corpusfit.ingest import encode_vector_blob  # noqa: E402
from corpusfit.pca import PCAProjection  # noqa: E402
from corpusfit.pipeline import ask_collection  # noqa: E402
from corpusfit.project import (  # noqa: E402
    checkpoint_path,
    encoder_input_dim,
    encoder_is_pca,
    encoder_output_dim,
    encoder_path,
    project_vectors,
    stepdown_checkpoint_path,
    stepdown_encoder_path,
)
from corpusfit.retrieve import (  # noqa: E402
    EXACT_RETRIEVAL_PATH,
    PCA_RETRIEVAL_PATH,
    QuestionChunk,
    result_to_dict,
    retrieve,
    top_corpus_vector_256_sql,
)

DIM = 320


def _vectors(count: int, dim: int = DIM, seed: int = 0, rank: int = 24) -> np.ndarray:
    basis = np.random.default_rng(dim).normal(size=(rank, dim))
    offset = np.random.default_rng(dim + 1).normal(size=dim) * 3
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(count, rank)) @ basis + offset + 0.1 * rng.normal(size=(count, dim))
    return data / np.linalg.norm(data, axis=1, keepdims=True)


def _cos_distance(left: str, right: str) -> float | None:
    a = np.asarray(json.loads(left))
    b = np.asarray(json.loads(right))
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return None if denom == 0 else float(1 - np.dot(a, b) / denom)


class _Cursor:
    def __init__(self, db: "FakeCorpusDb") -> None:
        self.db = db
        self.cursor = db.sql.cursor()

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.cursor.close()

    def execute(self, sql, params=()) -> None:
        self.db.statements.append(sql)
        self.cursor.execute(sql, params)

    def executemany(self, sql, rows) -> None:
        self.db.statements.append(sql)
        self.cursor.executemany(sql, rows)

    def fetchall(self):
        return self.cursor.fetchall()

    def fetchmany(self, size=None):
        return self.cursor.fetchmany(size)

    def fetchone(self):
        return self.cursor.fetchone()


class FakeCorpusDb:
    """SQLite stand-in that runs the fit and retrieval SQL."""

    corpusfit_paramstyle = "qmark"

    def __init__(self) -> None:
        self.sql = sqlite3.connect(":memory:")
        self.sql.create_function("VEC_ToText", 1, lambda v: v)
        self.sql.create_function("VEC_FromText", 1, lambda v: v)
        self.sql.create_function("VEC_DISTANCE_COSINE", 2, _cos_distance)
        self.sql.create_function("LEAST", -1, lambda *v: None if None in v else min(v))
        self.sql.executescript(
            "CREATE TABLE documents (id INTEGER PRIMARY KEY, corpus_id INTEGER);"
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, document_id INTEGER, body TEXT,"
            " metadata TEXT, vector_full BLOB, vector_1500 TEXT, vector_256 TEXT, vector_32 TEXT,"
            " vector_256_present INTEGER GENERATED ALWAYS AS (vector_256 IS NOT NULL) VIRTUAL,"
            " vector_32_present INTEGER GENERATED ALWAYS AS (vector_32 IS NOT NULL) VIRTUAL);"
        )
        self.statements: list[str] = []

    def add(self, corpus_id: int, vectors: np.ndarray) -> list[int]:
        doc = self.sql.execute("INSERT INTO documents (corpus_id) VALUES (?)", (corpus_id,)).lastrowid
        ids = []
        for row in vectors:
            ids.append(
                self.sql.execute(
                    "INSERT INTO chunks (document_id, body, vector_full) VALUES (?, ?, ?)",
                    (doc, "passage", encode_vector_blob(row)),
                ).lastrowid
            )
        return ids

    def column(self, name: str) -> list:
        return [row[0] for row in self.sql.execute(f"SELECT {name} FROM chunks ORDER BY id")]

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        self.sql.commit()

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass


class PCAProjectionTests(unittest.TestCase):
    def test_matches_svd_for_tall_and_wide_inputs(self) -> None:
        for count in (400, 60):
            with self.subTest(count=count):
                data = _vectors(count, dim=300)
                data = np.vstack([data, data + 0.01 * np.random.default_rng(5).normal(size=data.shape)])
                model = PCAProjection.fit(data)
                centered = data - data.mean(0)
                _u, sv, vt = np.linalg.svd(centered, full_matrices=False)
                k = model.fitted_components
                self.assertEqual(k, min(MANIFOLD_DIM, data.shape[0] - 1, 300))
                basis = model.components[:, :k]
                np.testing.assert_allclose(model.mean, data.mean(0), atol=1e-12)
                np.testing.assert_allclose(basis.T @ basis, np.eye(k), atol=1e-8)
                np.testing.assert_allclose(np.abs(np.sum(basis[:, :10] * vt[:10].T, axis=0)), 1.0, atol=1e-6)
                projected = model.encode(data)
                self.assertEqual(projected.shape, (data.shape[0], MANIFOLD_DIM))
                np.testing.assert_allclose(projected.mean(0), 0.0, atol=1e-12)
                expected = ((sv ** 2).sum() - (sv[:k] ** 2).sum()) / data.size
                self.assertAlmostEqual(model.reconstruction_loss(data), expected, places=12)

    def test_small_and_degenerate_corpora_are_zero_padded(self) -> None:
        for count in (1, 2, 3, 256, 257, 258):
            with self.subTest(count=count):
                data = np.random.default_rng(count).normal(size=(count, 400))
                model = PCAProjection.fit(data)
                expected = min(MANIFOLD_DIM, count - 1)
                self.assertEqual(model.fitted_components, expected)
                projected = model.encode(data)
                self.assertTrue(np.all(np.isfinite(projected)))
                self.assertFalse(projected[:, expected:].any())
                self.assertFalse(model.encode(data[0] + 1)[:, expected:].any())

        identical = np.ones((20, 300)) / np.sqrt(300)
        flat = PCAProjection.fit(identical)
        self.assertEqual(flat.fitted_components, 0)
        self.assertEqual(flat.reconstruction_loss(identical), 0.0)
        self.assertFalse(flat.encode(identical).any())

        narrow = PCAProjection.fit(np.random.default_rng(1).normal(size=(50, 16)))
        self.assertEqual(narrow.fitted_components, 16)
        self.assertEqual(narrow.encode(np.ones((2, 16))).shape, (2, MANIFOLD_DIM))

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            PCAProjection.fit(np.empty((0, 4)))
        with self.assertRaises(ValueError):
            PCAProjection.fit(np.array([[0.0, np.nan], [1.0, 2.0]]))
        with self.assertRaises(ValueError):
            PCAProjection.fit(_vectors(5, dim=16, rank=4)).encode(np.ones((1, 8)))

    def test_round_trip_and_legacy_dispatch(self) -> None:
        data = _vectors(40)
        model = PCAProjection.fit(data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "2.npz"
            model.save_encoder(path)
            self.assertEqual([p.name for p in path.parent.iterdir()], ["2.npz"])
            self.assertTrue(encoder_is_pca(path))
            self.assertEqual((encoder_input_dim(path), encoder_output_dim(path)), (DIM, MANIFOLD_DIM))
            self.assertTrue(PCAProjection.load_encoder(path).same_as(model))
            np.testing.assert_allclose(project_vectors(path, data[0]), model.encode(data[:1]))

            legacy = Path(tmp) / "3.npz"
            auto = Autoencoder(device="cpu", input_dim=DIM)
            auto.discard_decoder()
            auto.save_encoder(legacy)
            self.assertFalse(encoder_is_pca(legacy))
            np.testing.assert_allclose(project_vectors(legacy, data[:2]), auto.encode(data[:2]))


class CorpusTestCase(unittest.TestCase):
    def setUp(self) -> None:
        from corpusfit.pca_cache import drop_pca_vector_cache

        drop_pca_vector_cache()
        self.addCleanup(drop_pca_vector_cache)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = FakeCorpusDb()
        self.addCleanup(self.db.sql.close)

    def save_legacy(self, corpus_id: int, data: np.ndarray) -> Autoencoder:
        auto = Autoencoder(device="cpu", input_dim=DIM, hidden_dims=(300,))
        auto.save_checkpoint(checkpoint_path(self.root, str(corpus_id)))
        auto.discard_decoder()
        auto.save_encoder(encoder_path(self.root, str(corpus_id)))
        stepdown_encoder_path(self.root, str(corpus_id)).write_bytes(b"stale")
        stepdown_checkpoint_path(self.root, str(corpus_id)).write_bytes(b"stale")
        for cid, row in enumerate(auto.encode(data), start=1):
            self.db.sql.execute("UPDATE chunks SET vector_256 = ? WHERE id = ?", (json.dumps(row.tolist()), cid))
        return auto

    def retrieve(self, vector: np.ndarray, corpus_id: int = 2, **kwargs):
        return retrieve(
            "what is a piston?", corpus_id, connection=self.db, encoder_root=self.root,
            embed_fn=lambda texts: [vector.tolist() for _ in texts], **kwargs,
        )


class PCAFitTests(CorpusTestCase):
    def test_cli_refits_legacy_corpus_one(self) -> None:
        data = _vectors(12)
        self.db.add(1, data)
        self.save_legacy(1, data)
        self.assertEqual(self.retrieve(data[0], 1).retrieval_path, "256d->full")

        out = io.StringIO()
        with patch("corpusfit.fit.connect", return_value=self.db), redirect_stdout(out):
            self.assertEqual(fit_main(["--corpus-id", "1", "--encoder-dir", str(self.root)]), 0)
        self.assertIn("replaced=autoencoder", out.getvalue())
        self.assertEqual([p.name for p in self.root.iterdir()], ["1.npz"])
        self.assertTrue(verify_vector_256_corpus(1, connection=self.db, encoder_root=self.root).matches)
        result = self.retrieve(data[0], 1)
        self.assertEqual(result.retrieval_path, EXACT_RETRIEVAL_PATH)
        self.assertEqual(result.hits[0].chunk_id, 1)

    def test_incremental_training_upgrades_legacy_and_checks_inputs(self) -> None:
        data = _vectors(10)
        self.db.add(2, data)
        self.save_legacy(2, data)
        self.db.add(2, _vectors(4, seed=3))
        result = fine_tune_corpus(2, connection=self.db, encoder_root=self.root)
        self.assertTrue(result.replaced_autoencoder)
        self.assertEqual(result.new_chunk_count, 4)
        self.assertTrue(encoder_is_pca(encoder_path(self.root, "2")))
        self.assertTrue(verify_vector_256_corpus(2, connection=self.db, encoder_root=self.root).matches)

        self.db.add(3, _vectors(4))
        self.db.sql.execute("UPDATE chunks SET vector_256 = '[]' WHERE id IN (15, 16)")
        with self.assertRaisesRegex(FitError, "no saved encoder"):
            fine_tune_corpus(3, connection=self.db, encoder_root=self.root)
        PCAProjection.fit(_vectors(4, dim=64, rank=4)).save_encoder(encoder_path(self.root, "3"))
        with self.assertRaisesRegex(FitError, "expects 64-d"):
            fine_tune_corpus(3, connection=self.db, encoder_root=self.root)

    def test_single_chunk_corpus_fits_searches_and_grows(self) -> None:
        first = _vectors(1)
        self.db.add(2, first)
        fit_corpus(2, connection=self.db, encoder_root=self.root)
        self.assertEqual(self.retrieve(first[0]).hits[0].chunk_id, 1)
        more = _vectors(3, seed=8)
        ids = self.db.add(2, more)
        fine_tune_corpus(2, connection=self.db, encoder_root=self.root)
        self.assertEqual(PCAProjection.load_encoder(encoder_path(self.root, "2")).fitted_components, 3)
        self.assertEqual(self.retrieve(more[1]).hits[0].chunk_id, ids[1])

    def test_stored_256_token_chunks_still_retrieve_and_refit(self) -> None:
        text = " ".join(f"word{i}" for i in range(1200))
        legacy = chunk_markdown(text, max_tokens=256)
        data = _vectors(len(legacy))
        ids = self.db.add(2, data)
        for cid, chunk in zip(ids, legacy):
            self.db.sql.execute(
                "UPDATE chunks SET body = ?, metadata = ? WHERE id = ?",
                (chunk.body, json.dumps(chunk.metadata), cid),
            )
        fit_corpus(2, connection=self.db, encoder_root=self.root)
        self.assertEqual(self.retrieve(data[1]).hits[0].body, legacy[1].body)

        self.db.add(2, _vectors(3, seed=5))
        fine_tune_corpus(2, connection=self.db, encoder_root=self.root)
        hit = self.retrieve(data[1]).hits[0]
        self.assertEqual(hit.chunk_id, ids[1])
        self.assertEqual(hit.body, legacy[1].body)
        self.assertEqual(legacy[1].token_count, 256)

    def test_chunk_size_options_and_preset_defaults(self) -> None:
        sizes = [max_tokens_for_document_type(t) for t in ("narrative", "web_page", "analytical")]
        self.assertEqual(sizes, [128, 128, 128])
        self.assertEqual(CHUNK_SIZES, (128,))

    def test_http_train_saves_pca(self) -> None:
        from corpusfit import app

        data = _vectors(6)
        with patch.object(app, "ENCODER_DIR", self.root):
            reply = app.train(app.TrainRequest(collection_id="5", vectors=data.tolist()))
            projected = app.project(app.ProjectRequest(collection_id="5", vectors=data[:1].tolist()))
        self.assertTrue(reply["encoder_saved"])
        self.assertTrue(encoder_is_pca(encoder_path(self.root, "5")))
        self.assertEqual(len(projected["vectors"][0]), MANIFOLD_DIM)


class PCARetrievalTests(CorpusTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.data = _vectors(260, seed=11)
        self.ids = self.db.add(2, self.data)
        fit_corpus(2, connection=self.db, encoder_root=self.root)
        self.model = PCAProjection.load_encoder(encoder_path(self.root, "2"))

    def _exact_ranking(self, query: np.ndarray) -> list[int]:
        stored = np.asarray([v for v in self.data], dtype=np.float32).astype(np.float64)
        scores = stored @ query / (np.linalg.norm(stored, axis=1) * np.linalg.norm(query))
        return [self.ids[i] for i in np.argsort(-scores)]

    def test_small_corpus_searches_every_full_vector(self) -> None:
        query = self.data[7]
        self.db.statements.clear()
        with patch("corpusfit.retrieve.top_corpus_vector_256", side_effect=AssertionError):
            result = self.retrieve(query)
        self.assertEqual(result.retrieval_path, EXACT_RETRIEVAL_PATH)
        self.assertEqual(result.candidate_count, len(self.ids))
        expected = self._exact_ranking(query)
        self.assertEqual([h.chunk_id for h in result.hits], expected[: result.keep_count])
        self.assertAlmostEqual(result.hits[0].similarity_256, 1.0, places=4)
        self.assertIsNone(result_to_dict(result)["manifold_threshold"])
        self.assertFalse(any("VEC_DISTANCE_COSINE" in s for s in self.db.statements))

    def test_threshold_boundary_selects_the_path(self) -> None:
        query = self.data[0]
        count = len(self.ids)
        self.assertEqual(self.retrieve(query, tiered_chunk_threshold=count).retrieval_path, EXACT_RETRIEVAL_PATH)
        self.assertEqual(self.retrieve(query, tiered_chunk_threshold=count - 1).retrieval_path, PCA_RETRIEVAL_PATH)

    def test_large_corpus_takes_top_200_pca_candidates_and_reranks(self) -> None:
        query = self.data[3]
        self.db.statements.clear()
        seen: list[int] = []
        from corpusfit import retrieve as module

        original = module.load_chunk_vectors_1500

        def spy(conn, ids, **kwargs):
            seen.extend(ids)
            return original(conn, ids, **kwargs)

        with patch("corpusfit.retrieve.load_chunk_vectors_1500", side_effect=spy):
            result = self.retrieve(query, tiered_chunk_threshold=100)
        self.assertEqual(result.retrieval_path, PCA_RETRIEVAL_PATH)
        self.assertEqual(result.candidate_count, PCA_CANDIDATE_LIMIT)
        self.assertIsNone(result.coarse_candidate_count)
        self.assertIsNone(result_to_dict(result)["manifold_threshold"])
        self.assertFalse(any("VEC_DISTANCE_COSINE(chunks.vector_32" in s for s in self.db.statements))

        from corpusfit.retrieve import QuestionChunk, top_corpus_vector_256_sql

        q = self.model.encode(query)[0]
        sql_candidates, _by_id = top_corpus_vector_256_sql(
            self.db,
            2,
            [QuestionChunk("q", 0, query, q)],
            limit=PCA_CANDIDATE_LIMIT,
        )
        self.assertEqual(seen, [chunk_id for chunk_id, _score in sql_candidates])
        self.assertTrue(any("SELECT chunks.id, chunks.vector_256" in s for s in self.db.statements))
        candidates = set(seen)
        expected = [cid for cid in self._exact_ranking(query) if cid in candidates]
        self.assertEqual([h.chunk_id for h in result.hits], expected[: result.keep_count])

    def test_top_k_uses_best_of_several_question_chunks(self) -> None:
        stored = np.asarray([json.loads(v) for v in self.db.column("vector_256")])
        queries = stored[[10, 20]]
        chunks = [QuestionChunk("q", 0, self.data[0], q) for q in queries]
        candidates, by_id = top_corpus_vector_256_sql(self.db, 2, chunks, limit=5)
        self.assertEqual({c for c, _ in candidates[:2]}, {self.ids[10], self.ids[20]})
        self.assertEqual(len(by_id), 5)
        scores = [s for _, s in candidates]
        self.assertEqual(scores, sorted(scores, reverse=True))
        topk_sql = next(sql for sql in self.db.statements if "ORDER BY dist_256" in sql)
        order_by = topk_sql.split("ORDER BY", 1)[1]
        self.assertNotIn("VEC_FromText", order_by)
        self.assertIn("CROSS JOIN (SELECT VEC_FromText(?) AS q0, VEC_FromText(?) AS q1)", topk_sql)
        self.assertIn("query_vec.q0", topk_sql)
        self.assertIn("query_vec.q1", topk_sql)

    def test_count_excludes_rows_without_vector_256(self) -> None:
        from corpusfit.retrieve import count_corpus_chunks

        self.db.sql.execute(
            "UPDATE chunks SET vector_32 = ? WHERE vector_256 IS NOT NULL",
            (json.dumps([0.0] * 32),),
        )
        self.db.sql.execute(
            "UPDATE chunks SET vector_256 = NULL, vector_32 = NULL WHERE id IN (?, ?)",
            (self.ids[0], self.ids[1]),
        )
        self.db.sql.execute(
            "UPDATE chunks SET vector_32 = NULL WHERE id = ?",
            (self.ids[2],),
        )
        total_256, total_32, has_vector_32 = count_corpus_chunks(self.db, 2)
        fitted = len(self.ids) - 2
        self.assertEqual(total_256, fitted)
        self.assertEqual(total_32, fitted - 1)
        self.assertTrue(has_vector_32)
        count_sql = self.db.statements[-1]
        self.assertIn("vector_256_present", count_sql)
        self.assertIn("vector_32_present", count_sql)
        self.assertNotIn("vector_256 IS NOT NULL", count_sql)

        query = self.data[7]
        result = self.retrieve(query, tiered_chunk_threshold=100)
        self.assertEqual(result.corpus_chunk_count, fitted)
        self.assertNotIn(self.ids[0], [hit.chunk_id for hit in result.hits])
        self.assertNotIn(self.ids[1], [hit.chunk_id for hit in result.hits])

    def test_degenerate_projection_falls_back_to_exact_search(self) -> None:
        self.db.sql.execute("DELETE FROM chunks")
        same = np.repeat(self.data[:1], 4, axis=0)
        self.db.add(2, same)
        fit_corpus(2, connection=self.db, encoder_root=self.root)
        with self.assertLogs("corpusfit.retrieve", "WARNING"):
            result = self.retrieve(self.data[5], tiered_chunk_threshold=2)
        self.assertEqual(result.retrieval_path, EXACT_RETRIEVAL_PATH)
        self.assertIsNotNone(result.fallback_reason)
        self.assertEqual(len(result.hits), 4)

    def test_ask_reports_pca_path(self) -> None:
        result = self.retrieve(self.data[0])
        events: list[dict] = []
        rewrite = {"rewrite_used": True, "rewrite_fallback": None, "rewrite_model": "m"}
        with (
            patch("corpusfit.embed.voyage_configured", return_value=False),
            patch("corpusfit.pipeline.qwen_reachable", return_value=False),
            patch("corpusfit.pipeline.claude_configured", return_value=False),
            patch("corpusfit.pipeline.retrieve", return_value=result),
            patch("corpusfit.pipeline.rewrite_from_passages", return_value=rewrite),
        ):
            payload = ask_collection("q", corpus_source="britannica", on_progress=events.append)
        self.assertEqual(payload["retrieval_path"], EXACT_RETRIEVAL_PATH)
        self.assertTrue(any("full vectors searched=260" in e.get("message", "") for e in events))


if __name__ == "__main__":
    unittest.main()
