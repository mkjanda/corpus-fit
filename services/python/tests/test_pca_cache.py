"""Tests for the in-process PCA-256 vector cache and top-200 scoring."""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import MANIFOLD_DIM, PCA_CANDIDATE_LIMIT  # noqa: E402
from corpusfit.fit import fit_corpus, fine_tune_corpus  # noqa: E402
from corpusfit.ingest import connect  # noqa: E402
from corpusfit.pca_cache import (  # noqa: E402
    drop_pca_vector_cache,
    get_pca_vector_cache,
    parse_manifold_vector,
    pca_vector_cache_info,
    score_pca_vectors,
    top_cached_pca_candidates,
)
from corpusfit.retrieve import (  # noqa: E402
    PCA_RETRIEVAL_PATH,
    QuestionChunk,
    top_corpus_vector_256,
    top_corpus_vector_256_sql,
)

TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from test_pca import CorpusTestCase, _vectors  # noqa: E402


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


def _question(vector_256: np.ndarray, full: np.ndarray | None = None) -> QuestionChunk:
    embedding = full if full is not None else np.zeros(8, dtype=np.float64)
    return QuestionChunk(
        body="q",
        offset=0,
        vector_1500=np.asarray(embedding, dtype=np.float64),
        vector_256=np.asarray(vector_256, dtype=np.float64),
    )


class ParseManifoldVectorTests(unittest.TestCase):
    def test_reads_mariadb_float32_bytes(self) -> None:
        values = np.linspace(-1.0, 1.0, MANIFOLD_DIM, dtype=np.float32)
        parsed = parse_manifold_vector(values.tobytes())
        self.assertEqual(parsed.dtype, np.float32)
        np.testing.assert_array_equal(parsed, values)

    def test_reads_json_text(self) -> None:
        values = [0.25] * MANIFOLD_DIM
        parsed = parse_manifold_vector(json.dumps(values))
        np.testing.assert_allclose(parsed, values, atol=1e-7)


class CacheScoringTests(unittest.TestCase):
    def test_orders_by_cosine_then_chunk_id(self) -> None:
        query = np.zeros(MANIFOLD_DIM, dtype=np.float64)
        query[0] = 1.0
        vectors = np.zeros((4, MANIFOLD_DIM), dtype=np.float32)
        vectors[0, 0] = 0.5
        vectors[1, 0] = 0.9
        vectors[2, 0] = 0.9
        vectors[3, 1] = 1.0
        from corpusfit.pca_cache import PcaVectorCache

        cache = PcaVectorCache(
            corpus_id=9,
            chunk_ids=np.asarray([40, 10, 30, 20], dtype=np.int64),
            vectors=vectors,
        )
        kept = top_cached_pca_candidates(cache, query, limit=3)
        self.assertEqual([chunk_id for chunk_id, _score in kept], [10, 30, 40])

    def test_undefined_zero_vectors_sort_last(self) -> None:
        query = np.zeros(MANIFOLD_DIM, dtype=np.float64)
        query[0] = 1.0
        vectors = np.zeros((3, MANIFOLD_DIM), dtype=np.float32)
        vectors[0, 0] = -1.0
        vectors[2, 0] = 0.2
        scores, defined = score_pca_vectors(vectors, query)
        self.assertFalse(bool(defined[1]))
        self.assertTrue(bool(defined[0]))
        from corpusfit.pca_cache import PcaVectorCache

        cache = PcaVectorCache(
            corpus_id=9,
            chunk_ids=np.asarray([1, 2, 3], dtype=np.int64),
            vectors=vectors,
        )
        kept = top_cached_pca_candidates(cache, query, limit=3)
        self.assertEqual([chunk_id for chunk_id, _score in kept], [3, 1, 2])
        self.assertEqual(kept[-1][1], 0.0)

    def test_uses_best_question_chunk(self) -> None:
        queries = np.zeros((2, MANIFOLD_DIM), dtype=np.float64)
        queries[0, 0] = 1.0
        queries[1, 1] = 1.0
        vectors = np.zeros((2, MANIFOLD_DIM), dtype=np.float32)
        vectors[0, 1] = 1.0
        vectors[1, 0] = 0.1
        vectors[1, 1] = 1.0
        scores, defined = score_pca_vectors(vectors, queries)
        self.assertTrue(np.all(defined))
        self.assertAlmostEqual(float(scores[0]), 1.0, places=6)
        expected = 1.0 / float(np.sqrt(1.0 + 0.1 ** 2))
        self.assertAlmostEqual(float(scores[1]), expected, places=5)


class CachedRetrievalTests(CorpusTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.data = _vectors(260, seed=11)
        self.ids = self.db.add(2, self.data)
        fit_corpus(2, connection=self.db, encoder_root=self.root)

    def test_cached_top_200_matches_mariadb_pca_query(self) -> None:
        query = self.data[3]
        from corpusfit.project import encoder_path, project_vectors

        projected = project_vectors(encoder_path(self.root, "2"), query)[0]
        chunk = _question(projected, query)
        cached, cached_passages = top_corpus_vector_256(
            self.db, 2, [chunk], limit=PCA_CANDIDATE_LIMIT
        )
        sql, sql_passages = top_corpus_vector_256_sql(
            self.db, 2, [chunk], limit=PCA_CANDIDATE_LIMIT
        )
        self.assertEqual(
            [chunk_id for chunk_id, _score in cached],
            [chunk_id for chunk_id, _score in sql],
        )
        self.assertEqual(set(cached_passages), set(sql_passages))
        self.assertEqual(len(cached), PCA_CANDIDATE_LIMIT)
        stored = np.asarray(
            [json.loads(v) for v in self.db.column("vector_256")[:3]], dtype=np.float64
        )
        multi = [_question(row, self.data[0]) for row in stored]
        cached_multi, _ = top_corpus_vector_256(
            self.db, 2, multi, limit=PCA_CANDIDATE_LIMIT
        )
        sql_multi, _ = top_corpus_vector_256_sql(
            self.db, 2, multi, limit=PCA_CANDIDATE_LIMIT
        )
        self.assertEqual(
            [chunk_id for chunk_id, _score in cached_multi],
            [chunk_id for chunk_id, _score in sql_multi],
        )

    def test_second_question_reuses_cached_vectors(self) -> None:
        first = self.retrieve(self.data[1], tiered_chunk_threshold=100)
        self.assertEqual(first.retrieval_path, PCA_RETRIEVAL_PATH)
        loads = [
            sql
            for sql in self.db.statements
            if "SELECT chunks.id, chunks.vector_256" in sql
        ]
        self.assertEqual(len(loads), 1)
        self.db.statements.clear()
        second = self.retrieve(self.data[2], tiered_chunk_threshold=100)
        self.assertEqual(second.retrieval_path, PCA_RETRIEVAL_PATH)
        self.assertFalse(
            any("SELECT chunks.id, chunks.vector_256" in sql for sql in self.db.statements)
        )
        self.assertFalse(any("ORDER BY dist_256" in sql for sql in self.db.statements))
        info = pca_vector_cache_info()
        self.assertEqual(info[2]["chunk_count"], len(self.ids))
        self.assertEqual(info[2]["bytes"], len(self.ids) * (8 + MANIFOLD_DIM * 4))

    def test_fit_and_incremental_fit_drop_the_cache(self) -> None:
        self.retrieve(self.data[0], tiered_chunk_threshold=100)
        self.assertIn(2, pca_vector_cache_info())
        fit_corpus(2, connection=self.db, encoder_root=self.root)
        self.assertNotIn(2, pca_vector_cache_info())

        self.retrieve(self.data[0], tiered_chunk_threshold=100)
        self.assertIn(2, pca_vector_cache_info())
        self.db.add(2, _vectors(4, seed=4))
        fine_tune_corpus(2, connection=self.db, encoder_root=self.root)
        self.assertNotIn(2, pca_vector_cache_info())
        result = self.retrieve(self.data[0], tiered_chunk_threshold=100)
        self.assertEqual(result.corpus_chunk_count, len(self.ids) + 4)
        self.assertEqual(pca_vector_cache_info()[2]["chunk_count"], len(self.ids) + 4)

    def test_retrieve_pca_path_does_not_run_vector_256_distance_sql(self) -> None:
        self.db.statements.clear()
        result = self.retrieve(self.data[4], tiered_chunk_threshold=100)
        self.assertEqual(result.retrieval_path, PCA_RETRIEVAL_PATH)
        self.assertEqual(result.candidate_count, PCA_CANDIDATE_LIMIT)
        self.assertFalse(
            any("VEC_DISTANCE_COSINE(chunks.vector_256" in sql for sql in self.db.statements)
        )
        self.assertTrue(
            any("chunks.vector_full" in sql or "vector_1500" in sql for sql in self.db.statements)
        )


class CacheInvalidationHookTests(unittest.TestCase):
    def setUp(self) -> None:
        drop_pca_vector_cache()

    def tearDown(self) -> None:
        drop_pca_vector_cache()

    def test_drop_forgets_one_corpus_or_all(self) -> None:
        from corpusfit.pca_cache import PcaVectorCache, _corpora

        dummy = PcaVectorCache(
            corpus_id=1,
            chunk_ids=np.asarray([1], dtype=np.int64),
            vectors=np.ones((1, MANIFOLD_DIM), dtype=np.float32),
        )
        other = PcaVectorCache(
            corpus_id=2,
            chunk_ids=np.asarray([2], dtype=np.int64),
            vectors=np.ones((1, MANIFOLD_DIM), dtype=np.float32),
        )
        _corpora[1] = dummy
        _corpora[2] = other
        drop_pca_vector_cache(1)
        self.assertEqual(set(pca_vector_cache_info()), {2})
        drop_pca_vector_cache()
        self.assertEqual(pca_vector_cache_info(), {})

    def test_delete_and_prune_drop_cached_vectors(self) -> None:
        from corpusfit.pca_cache import PcaVectorCache, _corpora
        from corpusfit.ingest import delete_session_corpus, prune_expired_session_corpora

        _corpora[8] = PcaVectorCache(
            corpus_id=8,
            chunk_ids=np.asarray([1], dtype=np.int64),
            vectors=np.ones((1, MANIFOLD_DIM), dtype=np.float32),
        )
        conn = _DeleteConn(deleted=1)
        self.assertTrue(
            delete_session_corpus(conn, 8, session_id="sess", encoder_dir=Path("/tmp"))
        )
        self.assertNotIn(8, pca_vector_cache_info())

        _corpora[9] = PcaVectorCache(
            corpus_id=9,
            chunk_ids=np.asarray([1], dtype=np.int64),
            vectors=np.ones((1, MANIFOLD_DIM), dtype=np.float32),
        )
        prune_conn = _PruneConn([9])
        with patch("corpusfit.ingest.delete_encoder_artifacts"):
            pruned = prune_expired_session_corpora(prune_conn, encoder_dir=Path("/tmp"))
        self.assertEqual(pruned, 1)
        self.assertNotIn(9, pca_vector_cache_info())


class _Cursor:
    def __init__(self, conn) -> None:
        self.conn = conn
        self.rowcount = 0
        self._rows: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> bool:
        return False

    def execute(self, sql, params=()) -> None:
        self.conn.statements.append(sql)
        if sql.startswith("DELETE FROM corpus WHERE id IN"):
            self.rowcount = len(getattr(self.conn, "expired", []))
            return
        if sql.startswith("DELETE FROM corpus WHERE id"):
            self.rowcount = int(getattr(self.conn, "deleted", 0))
            return
        if sql.startswith("SELECT id FROM corpus"):
            self._rows = [(cid,) for cid in getattr(self.conn, "expired", [])]
            return
        raise AssertionError(sql)

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return None


class _DeleteConn:
    corpusfit_paramstyle = "qmark"

    def __init__(self, deleted: int) -> None:
        self.deleted = deleted
        self.statements: list[str] = []

    def cursor(self):
        return _Cursor(self)

    def commit(self) -> None:
        pass


class _PruneConn:
    corpusfit_paramstyle = "qmark"

    def __init__(self, expired: list[int]) -> None:
        self.expired = expired
        self.statements: list[str] = []

    def cursor(self):
        return _Cursor(self)

    def commit(self) -> None:
        pass


@unittest.skipUnless(_database_available(), "local MariaDB is not reachable or login failed")
class LiveCachedTopkTests(unittest.TestCase):
    def setUp(self) -> None:
        drop_pca_vector_cache()

    def tearDown(self) -> None:
        drop_pca_vector_cache()

    def test_cached_ids_match_sql_and_second_search_is_in_memory(self) -> None:
        conn = connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT documents.corpus_id, COUNT(*) "
                    "FROM documents "
                    "INNER JOIN chunks ON chunks.document_id = documents.id "
                    "WHERE chunks.vector_256 IS NOT NULL "
                    "GROUP BY documents.corpus_id "
                    "ORDER BY COUNT(*) DESC "
                    "LIMIT 1"
                )
                row = cursor.fetchone()
            if row is None:
                self.skipTest("no corpus chunks")
            corpus_id = int(row[0])
            with conn.cursor() as cursor:
                mark = "%s" if getattr(conn, "corpusfit_paramstyle", "") == "format" else "?"
                cursor.execute(
                    "SELECT VEC_ToText(vector_256) FROM chunks "
                    "INNER JOIN documents ON documents.id = chunks.document_id "
                    f"WHERE documents.corpus_id = {mark} "
                    "AND chunks.vector_256 IS NOT NULL "
                    "LIMIT 1",
                    (corpus_id,),
                )
                raw = cursor.fetchone()
            if raw is None:
                self.skipTest("corpus has no vector_256")
            vector = np.asarray(json.loads(raw[0]), dtype=np.float64)
            chunk = QuestionChunk("q", 0, np.zeros(8), vector)
            cache = get_pca_vector_cache(conn, corpus_id)
            started = time.perf_counter()
            cached, _passages = top_corpus_vector_256(conn, corpus_id, [chunk], limit=200)
            cached_ms = (time.perf_counter() - started) * 1000
            sql, _sql_passages = top_corpus_vector_256_sql(conn, corpus_id, [chunk], limit=200)
            self.assertEqual(
                [chunk_id for chunk_id, _score in cached],
                [chunk_id for chunk_id, _score in sql],
            )
            self.assertGreater(cache.nbytes, 0)
            self.assertLess(cached_ms, 5_000)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
