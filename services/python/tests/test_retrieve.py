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

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.chunk import chunk_markdown  # noqa: E402
from corpusfit.ingest import connect  # noqa: E402
from corpusfit.project import encoder_path  # noqa: E402
from corpusfit.qwen_embed import qwen_reachable  # noqa: E402
from corpusfit.retrieve import (  # noqa: E402
    MANIFOLD_COSINE_MIN,
    QuestionChunk,
    RetrieveError,
    chunk_question,
    cosine_similarity,
    filter_manifold_candidates,
    keep_count_from_dropoff,
    load_chunk_vectors_1500,
    load_corpus_vector_256,
    max_cosine_against_questions,
    retrieve,
)


def _unit(dim: int, axis: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    vector[axis] = 1.0
    return vector


def _question_chunk(vector_256: np.ndarray, vector_1500: np.ndarray | None = None) -> QuestionChunk:
    embedding = vector_1500 if vector_1500 is not None else np.zeros(EMBEDDING_DIM)
    return QuestionChunk(
        body="question chunk",
        offset=0,
        vector_1500=np.asarray(embedding, dtype=np.float64),
        vector_256=np.asarray(vector_256, dtype=np.float64),
    )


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


class ManifoldFilterTests(unittest.TestCase):
    def test_keeps_only_cosine_strictly_above_threshold(self) -> None:
        question = _question_chunk(_unit(MANIFOLD_DIM, 0))
        close = _unit(MANIFOLD_DIM, 0)
        self.assertEqual(MANIFOLD_COSINE_MIN, 0.45)
        # Mix enough of another axis that cosine falls to 0.45 exactly:
        # cos = 0.45 when the other component is sqrt(1-0.45^2).
        boundary = np.zeros(MANIFOLD_DIM, dtype=np.float64)
        boundary[0] = 0.45
        boundary[1] = float(np.sqrt(1.0 - 0.45 ** 2))
        # Cosine 0.50 is above the 0.45 cutoff.
        above = np.zeros(MANIFOLD_DIM, dtype=np.float64)
        above[0] = 0.50
        above[1] = float(np.sqrt(1.0 - 0.50 ** 2))
        far = _unit(MANIFOLD_DIM, 1)
        kept = filter_manifold_candidates(
            [question],
            [1, 2, 3, 4],
            np.vstack([close, boundary, above, far]),
            threshold=MANIFOLD_COSINE_MIN,
        )
        self.assertEqual([chunk_id for chunk_id, _score in kept], [1, 3])
        self.assertTrue(all(score > MANIFOLD_COSINE_MIN for _chunk_id, score in kept))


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
        self.assertEqual(result.candidate_count, 8)
        self.assertEqual(result.keep_count, 6)
        self.assertEqual(len(result.hits), 6)
        self.assertEqual([hit.chunk_id for hit in result.hits], [100, 101, 102, 103, 104, 105])
        self.assertTrue(all(hit.similarity_256 > MANIFOLD_COSINE_MIN for hit in result.hits))
        sql_256 = cursor.execute.call_args_list[0].args[0]
        sql_1500 = cursor.execute.call_args_list[1].args[0]
        self.assertIn("VEC_ToText(chunks.vector_256)", sql_256)
        self.assertIn("VEC_ToText(chunks.vector_1500)", sql_1500)
        self.assertNotIn(200, cursor.execute.call_args_list[1].args[1])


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
