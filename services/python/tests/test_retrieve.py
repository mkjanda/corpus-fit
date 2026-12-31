"""Tests for question chunking, two-stage retrieval, and dropoff cutoff."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import COARSE_DIM, EMBEDDING_DIM, MANIFOLD_DIM, STEPDOWN_32_HIDDEN_DIMS  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.chunk import chunk_markdown  # noqa: E402
from corpusfit.ingest import connect  # noqa: E402
from corpusfit.project import encoder_path, project_vectors, stepdown_encoder_path  # noqa: E402
from corpusfit.qwen_embed import qwen_reachable  # noqa: E402
from corpusfit.retrieve import (  # noqa: E402
    COARSE_COSINE_MIN,
    MANIFOLD_COSINE_MIN,
    TIERED_CHUNK_THRESHOLD,
    TIERED_MANIFOLD_COSINE_MIN,
    QuestionChunk,
    RetrieveError,
    _rank_candidates_full,
    batched_max_cosine_against_questions,
    chunk_question,
    cosine_similarity,
    cosine_similarity_from_distance,
    filter_coarse_candidates,
    filter_manifold_candidates,
    keep_count_from_dropoff,
    load_chunk_vectors_1500,
    load_corpus_vector_256,
    max_cosine_against_questions,
    project_question_to_32,
    result_to_dict,
    retrieve,
)


def _unit(dim: int, axis: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    vector[axis] = 1.0
    return vector


def _question_chunk(
    vector_256: np.ndarray,
    vector_1500: np.ndarray | None = None,
    vector_32: np.ndarray | None = None,
) -> QuestionChunk:
    embedding = vector_1500 if vector_1500 is not None else np.zeros(EMBEDDING_DIM)
    return QuestionChunk(
        body="question chunk",
        offset=0,
        vector_1500=np.asarray(embedding, dtype=np.float64),
        vector_256=np.asarray(vector_256, dtype=np.float64),
        vector_32=None if vector_32 is None else np.asarray(vector_32, dtype=np.float64),
    )


def _vec_with_cosine(dim: int, target_cos: float, *, scale: float = 1.0) -> np.ndarray:
    """Return a vector with exact cosine ``target_cos`` against axis-0 unit vector."""
    v = np.zeros(dim, dtype=np.float64)
    v[0] = target_cos
    v[1] = float(np.sqrt(max(0.0, 1.0 - target_cos ** 2)))
    return v * scale


class QuestionChunkTests(unittest.TestCase):
    def test_question_uses_the_same_chunker_as_documents(self) -> None:
        question = (
            "What is a piston?\n\n"
            "Explain the connecting rod as well, with enough extra words "
            "that a tiny window has to split the question."
        )
        expected = chunk_markdown(question, max_tokens=12)
        actual = chunk_question(question, max_tokens=12)
        self.assertEqual(
            [(chunk.body, chunk.start_char, chunk.end_char, chunk.index) for chunk in actual],
            [(chunk.body, chunk.start_char, chunk.end_char, chunk.index) for chunk in expected],
        )
        self.assertGreater(len(actual), 1)
        self.assertLess(actual[1].start_char, actual[0].end_char)

    def test_default_question_window_is_128_tokens_with_25_percent_overlap(self) -> None:
        long_question = " ".join(["piston"] * 300)
        chunks = chunk_question(long_question)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].token_count, 128)
        self.assertEqual(chunks[1].token_count, 128)
        self.assertEqual(chunks[2].token_count, 108)  # 32 overlap + 76 remaining tokens

    def test_ask_path_chunks_britannica_questions_at_128_tokens(self) -> None:
        import inspect

        from corpusfit.pipeline import ask_collection
        from corpusfit.retrieve import retrieve

        self.assertEqual(inspect.signature(retrieve).parameters["max_tokens"].default, 128)
        self.assertNotIn("max_tokens", inspect.getsource(ask_collection))
        chunks = chunk_question("What is a piston in a steam engine?")
        self.assertEqual(len(chunks), 1)
        self.assertLessEqual(chunks[0].token_count, 128)

    def test_empty_question_is_rejected(self) -> None:
        with self.assertRaises(RetrieveError):
            chunk_question("   \n")


class CosineTests(unittest.TestCase):
    def test_identical_vectors_have_cosine_one(self) -> None:
        vector = np.array([0.2, 0.4, 0.4], dtype=np.float64)
        self.assertAlmostEqual(cosine_similarity(vector, vector), 1.0)

    def test_orthogonal_vectors_have_cosine_zero(self) -> None:
        self.assertAlmostEqual(
            cosine_similarity(_unit(4, 0), _unit(4, 1)),
            0.0,
        )

    def test_zero_vector_similarity_is_zero(self) -> None:
        self.assertEqual(cosine_similarity(np.zeros(3), _unit(3, 0)), 0.0)

    def test_max_cosine_uses_the_best_question_chunk(self) -> None:
        corpus = _unit(3, 1)
        questions = np.vstack([_unit(3, 0), _unit(3, 1)])
        self.assertAlmostEqual(max_cosine_against_questions(corpus, questions), 1.0)


def _per_candidate_scores(corpus: np.ndarray, questions: np.ndarray) -> np.ndarray:
    return np.array(
        [max_cosine_against_questions(row, questions) for row in corpus],
        dtype=np.float64,
    )


class BatchedCosineTests(unittest.TestCase):
    def _assert_matches_per_candidate(
        self, corpus: np.ndarray, questions: np.ndarray
    ) -> np.ndarray:
        batched = batched_max_cosine_against_questions(corpus, questions)
        expected = _per_candidate_scores(corpus, questions)
        self.assertEqual(batched.shape, (corpus.shape[0],))
        np.testing.assert_allclose(batched, expected, rtol=0.0, atol=1e-12)
        return batched

    def test_matches_per_candidate_scores_across_shapes(self) -> None:
        rng = np.random.default_rng(7)
        for dim, query_count in ((8, 1), (1024, 1), (1024, 4), (EMBEDDING_DIM, 3)):
            with self.subTest(dim=dim, query_count=query_count):
                corpus = rng.standard_normal((64, dim)) * rng.uniform(0.1, 10.0, (64, 1))
                questions = rng.standard_normal((query_count, dim))
                self._assert_matches_per_candidate(corpus, questions)

    def test_takes_the_best_question_chunk_for_each_candidate(self) -> None:
        questions = np.vstack([_unit(4, 0), _unit(4, 1)])
        corpus = np.vstack(
            [
                _vec_with_cosine(4, 0.6),  # 0.6 against the first, 0.8 against the second
                _unit(4, 1) * 5.0,
                _unit(4, 0),
                -_unit(4, 0),
            ]
        )
        batched = self._assert_matches_per_candidate(corpus, questions)
        np.testing.assert_allclose(batched, [0.8, 1.0, 1.0, 0.0], atol=1e-12)

    def test_handles_negative_zero_and_degenerate_vectors(self) -> None:
        questions = np.vstack([_unit(3, 0), np.zeros(3), np.full(3, np.nan)])
        corpus = np.vstack([_unit(3, 0), -_unit(3, 0), np.zeros(3), np.full(3, 1e200)])
        with np.errstate(over="ignore", invalid="ignore"):
            batched = self._assert_matches_per_candidate(corpus, questions)
        np.testing.assert_allclose(batched, [1.0, 0.0, 0.0, 0.0], atol=1e-12)
        negative = self._assert_matches_per_candidate(-_unit(3, 0)[None, :], _unit(3, 0))
        self.assertAlmostEqual(negative[0], -1.0)

    def test_empty_candidates_and_invalid_shapes(self) -> None:
        empty = batched_max_cosine_against_questions(np.empty((0, 4)), _unit(4, 0))
        self.assertEqual(empty.shape, (0,))
        with self.assertRaises(RetrieveError):
            batched_max_cosine_against_questions(np.ones((2, 4)), np.empty((0, 4)))
        with self.assertRaises(RetrieveError):
            batched_max_cosine_against_questions(np.ones((2, 4)), np.ones((1, 5)))
        with self.assertRaises(RetrieveError):
            batched_max_cosine_against_questions(np.ones(4), np.ones((1, 4)))

    def _rank(self, vectors: dict[int, np.ndarray], questions: list[np.ndarray]):
        chunks = [_question_chunk(_unit(MANIFOLD_DIM, 0), q) for q in questions]
        ids = list(vectors)
        with patch(
            "corpusfit.retrieve.load_chunk_vectors_1500",
            return_value=dict(vectors),
        ):
            return _rank_candidates_full(
                None,
                corpus_id=2,
                question="question",
                question_chunks=chunks,
                corpus_chunk_count=len(ids),
                candidates_256=[(cid, 0.8) for cid in ids],
                by_id={cid: (1, f"body {cid}", {"id": cid}) for cid in ids},
                retrieval_path="32d->256d->full",
                manifold_threshold=TIERED_MANIFOLD_COSINE_MIN,
                similarity_32_by_id={cid: 0.9 for cid in ids},
            )

    def _assert_ranking_matches(
        self, vectors: dict[int, np.ndarray], questions: list[np.ndarray]
    ):
        with patch(
            "corpusfit.retrieve.max_cosine_against_questions",
            side_effect=AssertionError("per-candidate scoring was used"),
        ), patch(
            "corpusfit.retrieve.batched_max_cosine_against_questions",
            wraps=batched_max_cosine_against_questions,
        ) as batched_call:
            batched = self._rank(vectors, questions)
        self.assertEqual(batched_call.call_count, 1)
        self.assertEqual(batched_call.call_args.args[0].shape[0], len(vectors))
        with patch(
            "corpusfit.retrieve.batched_max_cosine_against_questions",
            side_effect=_per_candidate_scores,
        ):
            expected = self._rank(vectors, questions)
        self.assertEqual(batched.candidate_count, expected.candidate_count)
        self.assertEqual(batched.keep_count, expected.keep_count)
        self.assertEqual(
            [hit.chunk_id for hit in batched.hits],
            [hit.chunk_id for hit in expected.hits],
        )
        for got, want in zip(batched.hits, expected.hits):
            self.assertIsInstance(got.similarity_1500, float)
            self.assertAlmostEqual(got.similarity_1500, want.similarity_1500, places=12)
            self.assertEqual(got.similarity_256, want.similarity_256)
            self.assertEqual(got.similarity_32, want.similarity_32)
            self.assertEqual(got.body, want.body)
            self.assertEqual(got.metadata, want.metadata)
        return batched

    def test_ranking_and_dropoff_match_per_candidate_scoring(self) -> None:
        rng = np.random.default_rng(11)
        dim = 1024
        questions = list(rng.standard_normal((3, dim)))
        vectors = {}
        for index in range(200):
            base = questions[index % 3] * rng.uniform(0.0, 2.0)
            vectors[1000 - index] = base + rng.standard_normal(dim)
        self._assert_ranking_matches(vectors, questions)

        cliff = [0.99, 0.97, 0.96, 0.95, 0.94, 0.93, 0.70, 0.68, 0.66, 0.64]
        cliff_vectors = {
            50 - index: _vec_with_cosine(16, score) for index, score in enumerate(cliff)
        }
        result = self._assert_ranking_matches(cliff_vectors, [_unit(16, 0)])
        self.assertEqual(result.keep_count, 6)

        few = {cid: cliff_vectors[cid] for cid in (50, 49, 48)}
        self.assertEqual(self._assert_ranking_matches(few, [_unit(16, 0)]).keep_count, 3)

    def test_tied_scores_keep_chunk_id_order(self) -> None:
        shared = np.random.default_rng(3).standard_normal(1024)
        question = np.random.default_rng(4).standard_normal(1024)
        vectors = {cid: shared.copy() for cid in (9, 3, 7, 1, 5, 2, 8, 4, 6)}
        result = self._assert_ranking_matches(vectors, [question])
        self.assertEqual([hit.chunk_id for hit in result.hits], list(range(1, 9)))


class ManifoldFilterTests(unittest.TestCase):
    def test_keeps_cosine_at_or_above_manifold_threshold(self) -> None:
        question = _question_chunk(_unit(MANIFOLD_DIM, 0))
        close = _unit(MANIFOLD_DIM, 0)
        self.assertEqual(MANIFOLD_COSINE_MIN, 0.45)
        below = _vec_with_cosine(MANIFOLD_DIM, 0.4499)
        boundary = _vec_with_cosine(MANIFOLD_DIM, 0.45)
        above = _vec_with_cosine(MANIFOLD_DIM, 0.50)
        far = _unit(MANIFOLD_DIM, 1)
        kept = filter_manifold_candidates(
            [question],
            [1, 2, 3, 4, 5],
            np.vstack([close, below, boundary, above, far]),
            threshold=MANIFOLD_COSINE_MIN,
        )
        self.assertEqual([chunk_id for chunk_id, _score in kept], [1, 3, 4])
        self.assertTrue(all(score >= MANIFOLD_COSINE_MIN - 1e-12 for _cid, score in kept))

    def test_coarse_filter_keeps_cosine_at_or_above_threshold_even_when_unnormalized(self) -> None:
        question = _question_chunk(
            _unit(MANIFOLD_DIM, 0),
            vector_32=_unit(COARSE_DIM, 0) * 3.7,
        )
        self.assertEqual(COARSE_COSINE_MIN, 0.90)
        below = _vec_with_cosine(COARSE_DIM, 0.8999, scale=2.5)
        boundary = _vec_with_cosine(COARSE_DIM, 0.90, scale=4.2)
        above = _vec_with_cosine(COARSE_DIM, 0.9001, scale=0.3)
        negative = -_unit(COARSE_DIM, 0) * 2.0
        kept = filter_coarse_candidates(
            [question],
            [10, 11, 12, 13],
            np.vstack([below, boundary, above, negative]),
            threshold=COARSE_COSINE_MIN,
        )
        self.assertEqual([chunk_id for chunk_id, _score in kept], [11, 12])

    def test_cosine_similarity_from_mariadb_distance(self) -> None:
        self.assertAlmostEqual(cosine_similarity_from_distance(0.0), 1.0)
        self.assertAlmostEqual(cosine_similarity_from_distance(0.10), 0.90)
        self.assertAlmostEqual(cosine_similarity_from_distance(0.25), 0.75)
        self.assertAlmostEqual(cosine_similarity_from_distance(0.55), 0.45)
        self.assertAlmostEqual(cosine_similarity_from_distance(0.75), 0.25)
        self.assertAlmostEqual(cosine_similarity_from_distance(1.0), 0.0)
        self.assertAlmostEqual(cosine_similarity_from_distance(2.0), -1.0)


class DropoffTests(unittest.TestCase):
    def test_steepest_drop_after_sixth_keeps_six(self) -> None:
        scores = [0.99, 0.97, 0.96, 0.95, 0.94, 0.93, 0.70, 0.68, 0.66, 0.64]
        self.assertEqual(keep_count_from_dropoff(scores), 6)

    def test_gradual_decline_keeps_eight(self) -> None:
        scores = [0.90 - 0.01 * index for index in range(12)]
        self.assertEqual(keep_count_from_dropoff(scores), 8)

    def test_fewer_than_five_candidates_keeps_all(self) -> None:
        self.assertEqual(keep_count_from_dropoff([0.9, 0.8, 0.2]), 3)

    def test_empty_scores_keep_none(self) -> None:
        self.assertEqual(keep_count_from_dropoff([]), 0)

    def test_tied_slopes_prefer_the_larger_cutoff(self) -> None:
        scores = [0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78, 0.76, 0.74]
        self.assertEqual(keep_count_from_dropoff(scores), 8)


class CountCorpusChunksTests(unittest.TestCase):
    def test_presence_count_matches_rows_with_and_without_vectors(self) -> None:
        from corpusfit.retrieve import count_corpus_chunks

        rows = [
            {
                "id": 1,
                "corpus_id": 3,
                "document_id": 1,
                "body": "fitted",
                "metadata": {},
                "vector_32": _unit(COARSE_DIM, 0),
                "vector_256": _unit(MANIFOLD_DIM, 0),
                "vector_full": None,
                "vector_1500": None,
            },
            {
                "id": 2,
                "corpus_id": 3,
                "document_id": 1,
                "body": "missing 256",
                "metadata": {},
                "vector_32": _unit(COARSE_DIM, 0),
                "vector_256": None,
                "vector_full": None,
                "vector_1500": None,
            },
            {
                "id": 3,
                "corpus_id": 3,
                "document_id": 1,
                "body": "missing 32",
                "metadata": {},
                "vector_32": None,
                "vector_256": _unit(MANIFOLD_DIM, 1),
                "vector_full": None,
                "vector_1500": None,
            },
        ]
        conn = _FakeMariaDBConnection(rows)
        self.assertEqual(count_corpus_chunks(conn, 3), (2, 1, True))
        self.assertIn("vector_256_present", conn.executed_sql[0][0])
        self.assertNotIn("vector_256 IS NOT NULL", conn.executed_sql[0][0])

        fallback = _FakeMariaDBConnection(rows, has_presence_columns=False)
        self.assertEqual(count_corpus_chunks(fallback, 3), (2, 1, True))
        self.assertTrue(
            any("vector_256 IS NOT NULL" in sql for sql, _params in fallback.executed_sql)
        )

        missing_32 = _FakeMariaDBConnection(rows, has_vector_32_column=False)
        self.assertEqual(count_corpus_chunks(missing_32, 3), (2, 0, False))


class DatabaseReadTests(unittest.TestCase):
    def test_load_256d_vectors_for_one_corpus(self) -> None:
        raw = json.dumps([0.1] * MANIFOLD_DIM)
        cursor = MagicMock()
        cursor.fetchall.return_value = [
            (11, 3, "alpha", '{"offset": 0}', raw),
            (12, 3, "beta", '{"offset": 10}', raw.encode("utf-8")),
        ]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        chunk_ids, document_ids, bodies, metadata, vectors = load_corpus_vector_256(
            conn, corpus_id=4
        )
        self.assertEqual(chunk_ids, [11, 12])
        self.assertEqual(document_ids, [3, 3])
        self.assertEqual(bodies, ["alpha", "beta"])
        self.assertEqual(metadata[0], {"offset": 0})
        self.assertEqual(vectors.shape, (2, MANIFOLD_DIM))
        sql = cursor.execute.call_args.args[0]
        self.assertIn("VEC_ToText(chunks.vector_256)", sql)
        self.assertIn("documents.corpus_id", sql)
        self.assertEqual(cursor.execute.call_args.args[1], (4,))

    def test_load_1500d_vectors_only_for_candidate_ids(self) -> None:
        raw = json.dumps([0.2] * EMBEDDING_DIM)
        cursor = MagicMock()
        cursor.fetchall.return_value = [(21, raw), (22, raw.encode("utf-8"))]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"

        loaded = load_chunk_vectors_1500(conn, [21, 22])
        self.assertEqual(sorted(loaded), [21, 22])
        self.assertEqual(loaded[21].shape, (EMBEDDING_DIM,))
        sql = cursor.execute.call_args.args[0]
        self.assertIn("VEC_ToText(chunks.vector_1500)", sql)
        self.assertIn("IN (%s, %s)", sql)
        self.assertEqual(cursor.execute.call_args.args[1], (21, 22))


class RetrievePipelineTests(unittest.TestCase):
    def test_retrieve_filters_then_reranks_and_applies_dropoff(self) -> None:
        question_1500 = _unit(EMBEDDING_DIM, 0)
        question_256 = _unit(MANIFOLD_DIM, 0)
        # Eight close manifold neighbors plus one far chunk. After the 0.45
        # filter the far chunk is gone. 1500-d scores then drop sharply
        # after the sixth survivor, so dropoff keeps six hits.
        load_256_rows = []
        candidate_ids = []
        for index in range(8):
            vector_256 = _unit(MANIFOLD_DIM, 0)
            candidate_ids.append(100 + index)
            load_256_rows.append(
                (
                    100 + index,
                    7,
                    f"passage {index}",
                    json.dumps({"offset": index}),
                    json.dumps(vector_256.tolist()),
                )
            )
        far_256 = _unit(MANIFOLD_DIM, 1)
        load_256_rows.append(
            (200, 7, "unrelated", json.dumps({"offset": 99}), json.dumps(far_256.tolist()))
        )

        # 1500-d ranking cliff after the sixth candidate.
        cliff_rows = []
        for index, chunk_id in enumerate(candidate_ids):
            vector = np.zeros(EMBEDDING_DIM, dtype=np.float64)
            if index < 6:
                vector[0] = 0.99 - 0.01 * index
            else:
                vector[0] = 0.40 - 0.01 * (index - 6)
            vector[1] = float(np.sqrt(max(0.0, 1.0 - vector[0] ** 2)))
            cliff_rows.append((chunk_id, json.dumps(vector.tolist())))

        cursor = MagicMock()
        cursor.fetchone.return_value = (len(load_256_rows), 0)
        cursor.fetchall.side_effect = [load_256_rows, cliff_rows]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            encoder_file = encoder_path(Path(tmp), "5")
            model = Autoencoder(rng=np.random.default_rng(0))
            model.discard_decoder()
            model.save_encoder(encoder_file)
            with patch(
                "corpusfit.retrieve.embed_texts",
                return_value=[question_1500.tolist()],
            ), patch(
                "corpusfit.retrieve.project_vectors",
                return_value=question_256.reshape(1, -1),
            ):
                result = retrieve(
                    "What is a piston?",
                    5,
                    connection=conn,
                    encoder_root=Path(tmp),
                )

        self.assertEqual(result.corpus_chunk_count, 9)
        self.assertEqual(result.retrieval_path, "256d->full")
        self.assertIsNone(result.coarse_candidate_count)
        self.assertEqual(result.manifold_threshold, MANIFOLD_COSINE_MIN)
        self.assertEqual(result.candidate_count, 8)
        self.assertEqual(result.keep_count, 6)
        self.assertEqual(len(result.hits), 6)
        self.assertEqual([hit.chunk_id for hit in result.hits], [100, 101, 102, 103, 104, 105])
        self.assertTrue(all(hit.similarity_256 >= MANIFOLD_COSINE_MIN for hit in result.hits))
        sql_count = cursor.execute.call_args_list[0].args[0]
        sql_256 = cursor.execute.call_args_list[1].args[0]
        sql_1500 = cursor.execute.call_args_list[2].args[0]
        self.assertIn("SELECT COUNT(*)", sql_count)
        self.assertIn("vector_256_present", sql_count)
        self.assertIn("VEC_ToText(chunks.vector_256)", sql_256)
        self.assertIn("VEC_ToText(chunks.vector_1500)", sql_1500)
        self.assertNotIn(200, cursor.execute.call_args_list[2].args[1])


class _FakeMariaDBCursor:
    """In-memory MariaDB cursor simulator supporting VEC_DISTANCE_COSINE queries."""

    def __init__(self, conn: "_FakeMariaDBConnection") -> None:
        self._conn = conn
        self._one = None
        self._rows: list[tuple] = []

    def __enter__(self) -> "_FakeMariaDBCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def execute(self, sql: str, params=()) -> None:
        self._conn.executed_sql.append((sql, tuple(params)))
        self._one = None
        self._rows = []

        if "SELECT COUNT(*)" in sql:
            if (
                "vector_256_present" in sql or "vector_32_present" in sql
            ) and not self._conn.has_presence_columns:
                missing = (
                    "vector_32_present"
                    if "vector_32_present" in sql
                    else "vector_256_present"
                )
                raise RuntimeError(f"Unknown column 'chunks.{missing}' in 'field list'")
            wants_vector_32 = "chunks.vector_32" in sql or "vector_32_present" in sql
            if "vector_32_present" in sql and not self._conn.has_vector_32_column:
                raise RuntimeError("Unknown column 'chunks.vector_32_present' in 'field list'")
            if wants_vector_32 and not self._conn.has_vector_32_column:
                raise RuntimeError("Unknown column 'chunks.vector_32' in 'field list'")
            total_256 = (
                self._conn.reported_count_256
                if self._conn.reported_count_256 is not None
                else sum(1 for row in self._conn.rows if row["vector_256"] is not None)
            )
            if wants_vector_32:
                total_32 = (
                    self._conn.reported_count_32
                    if self._conn.reported_count_32 is not None
                    else sum(
                        1
                        for row in self._conn.rows
                        if row["vector_256"] is not None and row["vector_32"] is not None
                    )
                )
                self._one = (total_256, total_32)
            else:
                self._one = (total_256,)
            return

        if "VEC_DISTANCE_COSINE(chunks.vector_32" in sql:
            if not self._conn.has_vector_32_column:
                raise RuntimeError("Unknown column 'chunks.vector_32' in 'field list'")
            q_count = sql.split("FROM chunks")[0].count("VEC_DISTANCE_COSINE(chunks.vector_32")
            queries = [np.asarray(json.loads(params[i]), dtype=np.float64) for i in range(q_count)]
            corpus_id = int(params[q_count])
            where_pairs = params[q_count + 1 :]
            max_dist = float(where_pairs[1])
            out = []
            for row in sorted(self._conn.rows, key=lambda r: r["id"]):
                if row["corpus_id"] != corpus_id or row["vector_32"] is None or row["vector_256"] is None:
                    continue
                dists = [1.0 - cosine_similarity(row["vector_32"], q) for q in queries]
                best_dist = min(dists)
                if best_dist <= max_dist:
                    out.append((row["id"], best_dist))
            self._rows = out
            return

        if "VEC_DISTANCE_COSINE(chunks.vector_256" in sql:
            q_count = sql.split("FROM chunks")[0].count("VEC_DISTANCE_COSINE(chunks.vector_256")
            queries = [np.asarray(json.loads(params[i]), dtype=np.float64) for i in range(q_count)]
            if "WHERE chunks.id IN (" in sql:
                id_count = sql.split("WHERE chunks.id IN (")[1].split(")")[0].count("?")
                allowed_ids = {int(v) for v in params[q_count : q_count + id_count]}
                where_pairs = params[q_count + id_count :]
                max_dist = float(where_pairs[1])
                candidates = [
                    row
                    for row in sorted(self._conn.rows, key=lambda r: r["id"])
                    if row["id"] in allowed_ids and row["vector_256"] is not None
                ]
            else:
                corpus_id = int(params[q_count])
                where_pairs = params[q_count + 1 :]
                max_dist = float(where_pairs[1])
                candidates = [
                    row
                    for row in sorted(self._conn.rows, key=lambda r: r["id"])
                    if row["corpus_id"] == corpus_id and row["vector_256"] is not None
                ]
            out = []
            for row in candidates:
                dists = [1.0 - cosine_similarity(row["vector_256"], q) for q in queries]
                best_dist = min(dists)
                if best_dist <= max_dist:
                    out.append(
                        (
                            row["id"],
                            row["document_id"],
                            row["body"],
                            json.dumps(row["metadata"]),
                            best_dist,
                        )
                    )
            self._rows = out
            return

        if "VEC_ToText(chunks.vector_256)" in sql:
            corpus_id = int(params[0])
            self._rows = [
                (
                    row["id"],
                    row["document_id"],
                    row["body"],
                    json.dumps(row["metadata"]),
                    json.dumps(row["vector_256"].tolist()),
                )
                for row in sorted(self._conn.rows, key=lambda r: r["id"])
                if row["corpus_id"] == corpus_id and row["vector_256"] is not None
            ]
            return

        if "chunks.vector_full" in sql and not self._conn.has_vector_full_column:
            raise RuntimeError("Unknown column 'chunks.vector_full' in 'field list'")

        if "chunks.vector_1500" in sql or "chunks.vector_full" in sql:
            wanted = {int(v) for v in params}
            out = []
            for row in sorted(self._conn.rows, key=lambda r: r["id"]):
                if row["id"] not in wanted:
                    continue
                if self._conn.has_vector_full_column and row.get("vector_full") is not None:
                    raw = json.dumps(row["vector_full"].tolist())
                elif row.get("vector_1500") is not None:
                    raw = json.dumps(row["vector_1500"].tolist())
                else:
                    continue
                out.append((row["id"], raw))
            self._rows = out
            return

        raise AssertionError(f"Unexpected SQL in test simulator: {sql}")

    def fetchone(self):
        return self._one

    def fetchall(self):
        return list(self._rows)


class _FakeMariaDBConnection:
    corpusfit_paramstyle = "qmark"

    def __init__(
        self,
        rows: list[dict],
        *,
        reported_count_256: int | None = None,
        reported_count_32: int | None = None,
        has_vector_32_column: bool = True,
        has_vector_full_column: bool = True,
        has_presence_columns: bool = True,
    ) -> None:
        self.rows = rows
        self.reported_count_256 = reported_count_256
        self.reported_count_32 = reported_count_32
        self.has_vector_32_column = has_vector_32_column
        self.has_vector_full_column = has_vector_full_column
        self.has_presence_columns = has_presence_columns
        self.executed_sql: list[tuple[str, tuple]] = []

    def cursor(self) -> _FakeMariaDBCursor:
        return _FakeMariaDBCursor(self)

    def close(self) -> None:
        pass


def _save_test_encoders(
    root: Path,
    corpus_id: int,
    *,
    input_dim: int = EMBEDDING_DIM,
    include_stepdown: bool = True,
    rng_seed: int = 0,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(rng_seed)
    enc = Autoencoder(input_dim=input_dim, rng=rng)
    enc.discard_decoder()
    enc_path = encoder_path(root, str(corpus_id))
    enc.save_encoder(enc_path)
    step_path = stepdown_encoder_path(root, str(corpus_id), COARSE_DIM)
    if include_stepdown:
        step = Autoencoder(
            input_dim=MANIFOLD_DIM,
            hidden_dims=STEPDOWN_32_HIDDEN_DIMS,
            bottleneck_dim=COARSE_DIM,
            bottleneck_relu=False,
            normalize_input=True,
            rng=np.random.default_rng(rng_seed + 1),
        )
        step.discard_decoder()
        step.save_encoder(step_path)
    return enc_path, step_path


class TieredRetrievalCascadeTests(unittest.TestCase):
    def _build_boundary_rows(self, corpus_id: int, *, full_dim: int = EMBEDDING_DIM, use_vector_full: bool = False) -> list[dict]:
        """Build synthetic rows exercising exact 0.90, 0.45, and 0.75 cosine boundaries."""
        specs = [
            # (id, cos32, cos256, cos_full, scale32, scale256)
            (1, 0.8999, 0.99, 0.99, 2.0, 3.0),   # Fails 32-d (< 0.90) on >10k; passes 256-d on <=10k
            (2, 0.9000, 0.7499, 0.98, 4.5, 1.5), # Passes 32-d (== 0.90), fails 256-d (< 0.75) on >10k; passes <=10k
            (3, 0.9000, 0.7500, 0.85, 3.2, 2.2), # Exact 0.90 & 0.75 boundary -> PASSES >10k!
            (4, 0.9001, 0.7501, 0.95, 0.7, 5.1), # Just above both boundaries, highest full score -> rank #1 on >10k!
            (5, 0.9200, 0.9100, 0.90, 1.8, 2.7), # Strong match on all stages -> rank #2 on >10k
            (6, 0.9500, 0.6000, 0.97, 2.1, 1.9), # Passes 32-d & <=10k 256-d (>=0.45), fails >10k 256-d (<0.75)
            (7, 0.1000, 0.4500, 0.82, 1.0, 4.0), # Exact 0.45 boundary -> passes <=10k, fails >10k
            (8, 0.1000, 0.4499, 0.99, 1.0, 4.0), # Just below 0.45 -> fails both paths
        ]
        rows = []
        for cid, c32, c256, cfull, s32, s256 in specs:
            full_vec = _vec_with_cosine(full_dim, cfull)
            row = {
                "id": cid,
                "corpus_id": corpus_id,
                "document_id": 10,
                "body": f"chunk body {cid}",
                "metadata": {"chunk": cid},
                "vector_32": _vec_with_cosine(COARSE_DIM, c32, scale=s32),
                "vector_256": _vec_with_cosine(MANIFOLD_DIM, c256, scale=s256),
                "vector_full": full_vec if use_vector_full else None,
                "vector_1500": None if use_vector_full else full_vec,
            }
            rows.append(row)
        return rows

    def test_default_constants_match_tiered_specification(self) -> None:
        self.assertEqual(TIERED_CHUNK_THRESHOLD, 10_000)
        self.assertEqual(COARSE_COSINE_MIN, 0.90)
        self.assertEqual(TIERED_MANIFOLD_COSINE_MIN, 0.75)
        self.assertEqual(MANIFOLD_COSINE_MIN, 0.45)

    def test_above_10000_chunks_uses_32d_then_256d_then_full_with_exact_boundaries(self) -> None:
        rows = self._build_boundary_rows(corpus_id=42)
        conn = _FakeMariaDBConnection(
            rows,
            reported_count_256=10_001,
            reported_count_32=10_001,
        )
        q_full = _unit(EMBEDDING_DIM, 0)
        q_256 = _unit(MANIFOLD_DIM, 0) * 2.5
        q_32 = _unit(COARSE_DIM, 0) * 3.1

        with tempfile.TemporaryDirectory() as tmp:
            enc_path, step_path = _save_test_encoders(Path(tmp), 42, include_stepdown=True)

            def fake_project(path, matrix):
                if Path(path) == step_path:
                    return q_32.reshape(1, -1)
                return q_256.reshape(1, -1)

            with patch("corpusfit.retrieve.project_vectors", side_effect=fake_project):
                result = retrieve(
                    "What is the boundary?",
                    42,
                    connection=conn,
                    encoder_root=Path(tmp),
                    embed_fn=lambda _texts: [q_full.tolist()],
                )

        self.assertEqual(result.retrieval_path, "32d->256d->full")
        self.assertEqual(result.corpus_chunk_count, 10_001)
        self.assertEqual(result.coarse_threshold, 0.90)
        self.assertEqual(result.manifold_threshold, 0.75)
        # 32-d >= 0.90 passes chunks {2, 3, 4, 5, 6} (rejects 1 at 0.8999, 7, 8).
        self.assertEqual(result.coarse_candidate_count, 5)
        # 256-d >= 0.75 on those 5 passes {3, 4, 5} (rejects 2 at 0.7499 and 6 at 0.60).
        self.assertEqual(result.candidate_count, 3)
        self.assertEqual(result.keep_count, 3)
        # Full-vector ranking: 4 (0.95) > 5 (0.90) > 3 (0.85).
        self.assertEqual([h.chunk_id for h in result.hits], [4, 5, 3])
        self.assertIsNone(result.fallback_reason)
        self.assertAlmostEqual(result.hits[2].similarity_32, 0.90, places=4)
        self.assertAlmostEqual(result.hits[2].similarity_256, 0.75, places=4)
        # Verify SQL stages ran in order: COUNT -> vector_32 VEC_DISTANCE_COSINE -> vector_256 IN (...) -> full.
        sqls = [sql for sql, _params in conn.executed_sql]
        self.assertIn("SELECT COUNT(*)", sqls[0])
        self.assertIn("vector_256_present", sqls[0])
        self.assertIn("vector_32_present", sqls[0])
        self.assertIn("VEC_DISTANCE_COSINE(chunks.vector_32", sqls[1])
        self.assertIn("VEC_DISTANCE_COSINE(chunks.vector_256", sqls[2])
        self.assertIn("WHERE chunks.id IN (", sqls[2])
        self.assertIn("chunks.vector_full", sqls[3])
        # Chunk 1 (failed 32-d) must never have been passed to stage 2.
        stage2_params = conn.executed_sql[2][1]
        self.assertNotIn(1, stage2_params[1:6])

        payload = result_to_dict(result)
        self.assertEqual(payload["retrieval_path"], "32d->256d->full")
        self.assertEqual(payload["coarse_candidate_count"], 5)
        self.assertEqual(payload["coarse_threshold"], 0.90)
        self.assertEqual(payload["manifold_threshold"], 0.75)
        self.assertIsNone(payload["fallback_reason"])
        self.assertAlmostEqual(payload["hits"][0]["similarity_32"], 0.9001, places=4)

    def test_at_exact_10000_chunks_skips_32d_and_uses_256d_045(self) -> None:
        rows = self._build_boundary_rows(corpus_id=43)
        conn = _FakeMariaDBConnection(
            rows,
            reported_count_256=10_000,
            reported_count_32=10_000,
        )
        q_full = _unit(EMBEDDING_DIM, 0)
        q_256 = _unit(MANIFOLD_DIM, 0) * 1.9

        with tempfile.TemporaryDirectory() as tmp:
            _save_test_encoders(Path(tmp), 43, include_stepdown=True)
            with patch(
                "corpusfit.retrieve.project_vectors",
                return_value=q_256.reshape(1, -1),
            ):
                result = retrieve(
                    "Exact 10k boundary check",
                    43,
                    connection=conn,
                    encoder_root=Path(tmp),
                    embed_fn=lambda _texts: [q_full.tolist()],
                )

        self.assertEqual(result.retrieval_path, "256d->full")
        self.assertIsNone(result.coarse_candidate_count)
        self.assertIsNone(result.coarse_threshold)
        self.assertEqual(result.manifold_threshold, 0.45)
        self.assertIsNone(result.fallback_reason)
        # 256-d >= 0.45 keeps {1, 2, 3, 4, 5, 6, 7} and rejects 8 (0.4499).
        self.assertEqual(result.candidate_count, 7)
        returned_ids = {h.chunk_id for h in result.hits}
        self.assertIn(1, returned_ids)  # would have failed 32-d if 32-d had run
        self.assertIn(6, returned_ids)  # 0.60 passes 0.45 but would fail 0.75
        self.assertNotIn(8, returned_ids)
        self.assertTrue(all(h.similarity_32 is None for h in result.hits))
        # Confirm no vector_32 distance filter SQL was executed.
        self.assertFalse(
            any("VEC_DISTANCE_COSINE(chunks.vector_32" in sql for sql, _p in conn.executed_sql)
        )

    def test_graceful_fallback_when_over_10000_missing_stepdown_encoder(self) -> None:
        rows = self._build_boundary_rows(corpus_id=44)
        conn = _FakeMariaDBConnection(
            rows,
            reported_count_256=12_500,
            reported_count_32=12_500,
        )
        q_full = _unit(EMBEDDING_DIM, 0)
        q_256 = _unit(MANIFOLD_DIM, 0)

        with tempfile.TemporaryDirectory() as tmp:
            _save_test_encoders(Path(tmp), 44, include_stepdown=False)
            with patch(
                "corpusfit.retrieve.project_vectors",
                return_value=q_256.reshape(1, -1),
            ), self.assertLogs("corpusfit.retrieve", level="WARNING") as logs:
                result = retrieve(
                    "Fallback without 32.npz",
                    44,
                    connection=conn,
                    encoder_root=Path(tmp),
                    embed_fn=lambda _texts: [q_full.tolist()],
                )

        self.assertEqual(result.retrieval_path, "256d->full (fallback)")
        self.assertIsNone(result.coarse_candidate_count)
        self.assertEqual(result.manifold_threshold, 0.45)
        self.assertIsNotNone(result.fallback_reason)
        self.assertIn("44.32.npz", result.fallback_reason)
        self.assertTrue(any("44.32.npz" in msg for msg in logs.output))
        self.assertEqual(result.candidate_count, 7)
        self.assertEqual(result.hits[0].chunk_id, 1)

    def test_graceful_fallback_when_over_10000_has_no_or_partial_vector_32(self) -> None:
        for count_32, has_col, expected_snippet in [
            (0, True, "no chunks have populated vector_32"),
            (5_000, True, "only 5000 have populated vector_32"),
            (0, False, "chunks.vector_32 column is absent"),
        ]:
            with self.subTest(count_32=count_32, has_col=has_col):
                rows = self._build_boundary_rows(corpus_id=45)
                conn = _FakeMariaDBConnection(
                    rows,
                    reported_count_256=15_000,
                    reported_count_32=count_32,
                    has_vector_32_column=has_col,
                )
                q_full = _unit(EMBEDDING_DIM, 0)
                q_256 = _unit(MANIFOLD_DIM, 0)
                with tempfile.TemporaryDirectory() as tmp:
                    _save_test_encoders(Path(tmp), 45, include_stepdown=True)
                    with patch(
                        "corpusfit.retrieve.project_vectors",
                        return_value=q_256.reshape(1, -1),
                    ), self.assertLogs("corpusfit.retrieve", level="WARNING"):
                        result = retrieve(
                            "Fallback without populated vector_32",
                            45,
                            connection=conn,
                            encoder_root=Path(tmp),
                            embed_fn=lambda _texts: [q_full.tolist()],
                        )
                self.assertEqual(result.retrieval_path, "256d->full (fallback)")
                self.assertIn(expected_snippet, result.fallback_reason or "")
                self.assertEqual(result.candidate_count, 7)
                self.assertGreaterEqual(len(result.hits), 5)

    def test_tiered_cascade_end_to_end_with_real_1024d_voyage_and_stepdown_encoders(self) -> None:
        rng = np.random.default_rng(17)
        dim = 1024
        full_vectors = rng.normal(size=(12, dim))
        full_vectors /= np.linalg.norm(full_vectors, axis=1, keepdims=True)
        # Anchor chunk 0 close to query, and spread others out.
        query_vec = full_vectors[0].copy()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc = Autoencoder(input_dim=dim, rng=np.random.default_rng(1))
            enc.train(full_vectors, epochs=5, batch_size=4)
            enc.discard_decoder()
            enc_file = encoder_path(root, "77")
            enc.save_encoder(enc_file)
            corpus_256 = project_vectors(enc_file, full_vectors)

            step = Autoencoder(
                input_dim=MANIFOLD_DIM,
                hidden_dims=STEPDOWN_32_HIDDEN_DIMS,
                bottleneck_dim=COARSE_DIM,
                bottleneck_relu=False,
                normalize_input=True,
                rng=np.random.default_rng(2),
            )
            step.train(corpus_256, epochs=5, batch_size=4)
            step.discard_decoder()
            step_file = stepdown_encoder_path(root, "77", COARSE_DIM)
            step.save_encoder(step_file)
            corpus_32 = project_vectors(step_file, corpus_256)

            rows = [
                {
                    "id": 100 + i,
                    "corpus_id": 77,
                    "document_id": 9,
                    "body": f"Voyage 1024d chunk {i}",
                    "metadata": {"index": i},
                    "vector_32": corpus_32[i],
                    "vector_256": corpus_256[i],
                    "vector_full": full_vectors[i],
                    "vector_1500": None,
                }
                for i in range(len(full_vectors))
            ]
            conn = _FakeMariaDBConnection(
                rows,
                reported_count_256=25_000,
                reported_count_32=25_000,
                has_vector_full_column=True,
            )

            result = retrieve(
                "Voyage query",
                77,
                connection=conn,
                encoder_root=root,
                embed_fn=lambda _texts: [query_vec.tolist()],
            )

        self.assertEqual(result.retrieval_path, "32d->256d->full")
        self.assertIsNotNone(result.question_chunks[0].vector_32)
        self.assertEqual(result.question_chunks[0].vector_32.shape, (COARSE_DIM,))
        self.assertEqual(result.hits[0].chunk_id, 100)
        self.assertAlmostEqual(result.hits[0].similarity_1500, 1.0, places=4)
        self.assertAlmostEqual(result.hits[0].similarity_256, 1.0, places=4)
        self.assertAlmostEqual(result.hits[0].similarity_32, 1.0, places=4)
        self.assertEqual(result_to_dict(result)["embedding_dim"], 1024)

    def test_tiered_cascade_compatible_with_legacy_vector_1500_without_vector_full_column(self) -> None:
        rows = self._build_boundary_rows(corpus_id=46, full_dim=EMBEDDING_DIM, use_vector_full=False)
        conn = _FakeMariaDBConnection(
            rows,
            reported_count_256=10_500,
            reported_count_32=10_500,
            has_vector_full_column=False,
        )
        q_full = _unit(EMBEDDING_DIM, 0)
        q_256 = _unit(MANIFOLD_DIM, 0)
        q_32 = _unit(COARSE_DIM, 0)

        with tempfile.TemporaryDirectory() as tmp:
            _enc_path, step_path = _save_test_encoders(Path(tmp), 46, include_stepdown=True)

            def fake_project(path, matrix):
                if Path(path) == step_path:
                    return q_32.reshape(1, -1)
                return q_256.reshape(1, -1)

            with patch("corpusfit.retrieve.project_vectors", side_effect=fake_project):
                result = retrieve(
                    "Legacy 1500d tiered query",
                    46,
                    connection=conn,
                    encoder_root=Path(tmp),
                    embed_fn=lambda _texts: [q_full.tolist()],
                )

        self.assertEqual(result.retrieval_path, "32d->256d->full")
        self.assertEqual([h.chunk_id for h in result.hits], [4, 5, 3])
        # Verify legacy vector_1500 fallback SQL ran after vector_full column error.
        self.assertTrue(
            any(
                "VEC_ToText(chunks.vector_1500)" in sql and "vector_full" not in sql
                for sql, _p in conn.executed_sql
            )
        )

    def test_multi_chunk_question_uses_least_distance_in_tiered_sql(self) -> None:
        rows = self._build_boundary_rows(corpus_id=47)
        conn = _FakeMariaDBConnection(
            rows,
            reported_count_256=11_000,
            reported_count_32=11_000,
        )
        # Two question chunks: first orthogonal (axis 2), second matches axis 0.
        q_full = np.vstack([_unit(EMBEDDING_DIM, 2), _unit(EMBEDDING_DIM, 0)])
        q_256 = np.vstack([_unit(MANIFOLD_DIM, 2), _unit(MANIFOLD_DIM, 0)])
        q_32 = np.vstack([_unit(COARSE_DIM, 2), _unit(COARSE_DIM, 0)])

        with tempfile.TemporaryDirectory() as tmp:
            _enc_path, step_path = _save_test_encoders(Path(tmp), 47, include_stepdown=True)

            def fake_project(path, matrix):
                if Path(path) == step_path:
                    return q_32
                return q_256

            with patch("corpusfit.retrieve.project_vectors", side_effect=fake_project):
                result = retrieve(
                    " ".join(["piston"] * 200),
                    47,
                    connection=conn,
                    encoder_root=Path(tmp),
                    max_tokens=128,
                    embed_fn=lambda texts: q_full[: len(texts)].tolist(),
                )

        self.assertGreater(len(result.question_chunks), 1)
        self.assertEqual([h.chunk_id for h in result.hits], [4, 5, 3])
        sqls = [sql for sql, _p in conn.executed_sql]
        self.assertTrue(any("LEAST(" in sql and "chunks.vector_32" in sql for sql in sqls))
        self.assertTrue(any("LEAST(" in sql and "chunks.vector_256" in sql for sql in sqls))


def _database_available() -> bool:
    conn = None
    try:
        conn = connect()
        conn.ping(reconnect=False)
        return True
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


@unittest.skipUnless(_database_available(), "local MariaDB is not reachable or login failed")
class LiveDatabaseRetrieveTests(unittest.TestCase):
    def test_live_count_and_topk_match_clustered_scan(self) -> None:
        from corpusfit.ingest import _param
        from corpusfit.retrieve import count_corpus_chunks, top_corpus_vector_256_sql

        conn = connect()
        try:
            mark = _param(conn)
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT documents.corpus_id, COUNT(*) "
                    "FROM documents "
                    "INNER JOIN chunks ON chunks.document_id = documents.id "
                    "GROUP BY documents.corpus_id "
                    "ORDER BY COUNT(*) DESC "
                    "LIMIT 1"
                )
                row = cursor.fetchone()
                if row is None:
                    self.skipTest("no corpus chunks")
                corpus_id = int(row[0])
                cursor.execute(
                    "SELECT COUNT(*), SUM(chunks.vector_32 IS NOT NULL) "
                    "FROM chunks "
                    "INNER JOIN documents ON documents.id = chunks.document_id "
                    f"WHERE documents.corpus_id = {mark} "
                    "AND chunks.vector_256 IS NOT NULL",
                    (corpus_id,),
                )
                expected = cursor.fetchone()
                cursor.execute(
                    "SELECT VEC_ToText(vector_256) FROM chunks "
                    "INNER JOIN documents ON documents.id = chunks.document_id "
                    f"WHERE documents.corpus_id = {mark} "
                    "AND chunks.vector_256 IS NOT NULL "
                    "LIMIT 1",
                    (corpus_id,),
                )
                raw = cursor.fetchone()
            counted = count_corpus_chunks(conn, corpus_id)
            self.assertEqual(counted[0], int(expected[0] or 0))
            if counted[2]:
                self.assertEqual(counted[1], int(expected[1] or 0))
            if raw is None:
                self.skipTest("corpus has no vector_256")
            vector = np.asarray(json.loads(raw[0]), dtype=np.float64)
            chunk = QuestionChunk(
                body="question chunk",
                offset=0,
                vector_1500=np.zeros(EMBEDDING_DIM),
                vector_256=vector,
            )
            candidates, _by_id = top_corpus_vector_256_sql(
                conn, corpus_id, [chunk], limit=20
            )
            payload = json.dumps([float(v) for v in vector])
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT chunks.id FROM chunks "
                    "INNER JOIN documents ON documents.id = chunks.document_id "
                    f"WHERE documents.corpus_id = {mark} "
                    "AND chunks.vector_256 IS NOT NULL "
                    "ORDER BY COALESCE(VEC_DISTANCE_COSINE("
                    f"chunks.vector_256, VEC_FromText({mark})), 3.0), chunks.id "
                    "LIMIT 20",
                    (corpus_id, payload),
                )
                before_ids = [int(item[0]) for item in cursor.fetchall()]
            self.assertEqual([chunk_id for chunk_id, _score in candidates], before_ids)
        finally:
            conn.close()

    def test_retrieve_reads_vectors_when_a_fitted_corpus_exists(self) -> None:
        conn = connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT documents.corpus_id "
                    "FROM documents "
                    "INNER JOIN chunks ON chunks.document_id = documents.id "
                    "WHERE chunks.vector_256 IS NOT NULL "
                    "AND chunks.vector_1500 IS NOT NULL "
                    "ORDER BY documents.corpus_id "
                    "LIMIT 1"
                )
                row = cursor.fetchone()
        finally:
            conn.close()
        if row is None:
            self.skipTest("no fitted corpus with vector_256 and vector_1500")
        corpus_id = int(row[0])
        encoder_file = encoder_path(ROOT / "var" / "encoders", str(corpus_id))
        if not encoder_file.is_file():
            self.skipTest(f"no encoder file for corpus {corpus_id}")
        result = retrieve("What does this collection describe?", corpus_id)
        self.assertEqual(result.corpus_id, corpus_id)
        self.assertGreaterEqual(result.corpus_chunk_count, 1)
        self.assertLessEqual(result.keep_count, 8)


@unittest.skipUnless(qwen_reachable(), "local Qwen is not listening on 127.0.0.1:11434")
class LiveQwenQuestionEmbedTests(unittest.TestCase):
    def test_question_chunk_embeds_to_1500d_and_projects_to_256d(self) -> None:
        from corpusfit.retrieve import embed_and_project_question

        chunks = chunk_question("What is a piston in a steam engine?")
        self.assertEqual(len(chunks), 1)
        vectors = np.vstack(
            [
                np.linspace(0.0, 1.0, EMBEDDING_DIM),
                np.linspace(1.0, 0.0, EMBEDDING_DIM),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "1.npz"
            model = Autoencoder(rng=np.random.default_rng(0))
            model.train(vectors, epochs=2, batch_size=2)
            model.discard_decoder()
            model.save_encoder(path)
            projected = embed_and_project_question(chunks, path)
        self.assertEqual(len(projected), 1)
        self.assertEqual(projected[0].vector_1500.shape, (EMBEDDING_DIM,))
        self.assertEqual(projected[0].vector_256.shape, (MANIFOLD_DIM,))
        self.assertTrue(np.all(projected[0].vector_256 >= 0.0))


if __name__ == "__main__":
    unittest.main()
