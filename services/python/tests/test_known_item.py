"""Tests for synthetic known-item generation and per-corpus metrics."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.chunk import chunk_markdown  # noqa: E402
from corpusfit.known_item import (  # noqa: E402
    CorpusChunk,
    KnownItem,
    KnownItemError,
    aggregate_by_corpus,
    evaluate_known_items,
    excerpt_from_chunk,
    generate_known_items,
    load_corpus_chunks,
    question_from_excerpt,
    relevant_ids_for_chunk,
    score_retrieval,
)
from corpusfit.retrieve import RetrievedChunk, RetrieveResult  # noqa: E402


LONG_A = (
    "A piston is a cylindrical component that moves inside the cylinder of "
    "a steam engine and transmits force through the connecting rod."
)
LONG_B = (
    "The connecting rod joins the piston to the crankshaft and converts "
    "reciprocating motion into rotation of the flywheel."
)
LONG_C = (
    "Photosynthesis stores light energy in carbohydrates inside the "
    "chloroplasts of green plant cells and some bacteria."
)


def _chunk(
    chunk_id: int,
    body: str,
    *,
    corpus_id: int = 1,
    document_id: int = 10,
) -> CorpusChunk:
    return CorpusChunk(
        corpus_id=corpus_id,
        chunk_id=chunk_id,
        document_id=document_id,
        body=body,
    )


def _item(chunk_id: int = 11, corpus_id: int = 1) -> KnownItem:
    chunk = _chunk(chunk_id, LONG_A, corpus_id=corpus_id)
    items = generate_known_items([chunk])
    return items[0]


def _result(corpus_id: int, chunk_ids: list[int], keep_count: int | None = None) -> RetrieveResult:
    hits = tuple(
        RetrievedChunk(
            chunk_id=chunk_id,
            document_id=10,
            body="passage",
            metadata={"offset": 0},
            similarity_256=0.9,
            similarity_1500=0.8,
        )
        for chunk_id in chunk_ids
    )
    kept = len(hits) if keep_count is None else keep_count
    return RetrieveResult(
        corpus_id=corpus_id,
        question="question",
        question_chunks=(),
        corpus_chunk_count=9,
        candidate_count=len(hits),
        keep_count=kept,
        hits=hits[:kept],
    )


class ExcerptTests(unittest.TestCase):
    def test_same_chunk_always_yields_the_same_excerpt_and_question(self) -> None:
        first = excerpt_from_chunk(LONG_A)
        second = excerpt_from_chunk(LONG_A)
        self.assertEqual(first, second)
        self.assertIsNotNone(first)
        self.assertEqual(question_from_excerpt(first), question_from_excerpt(second))
        self.assertIn(first, LONG_A)

    def test_excerpt_is_taken_from_the_chunk_body(self) -> None:
        body = (
            "Short lead-in.\n\n"
            "The crankshaft converts the reciprocating motion of the piston "
            "into rotation that the flywheel can store as angular momentum.\n\n"
            "A later sentence mentions oil."
        )
        excerpt = excerpt_from_chunk(body)
        self.assertIsNotNone(excerpt)
        self.assertIn(excerpt, body)
        self.assertIn("crankshaft", excerpt)

    def test_short_chunk_is_skipped(self) -> None:
        self.assertIsNone(excerpt_from_chunk("Too short."))
        self.assertEqual(generate_known_items([_chunk(1, "Too short.")]), [])

    def test_question_wording_is_fixed(self) -> None:
        question = question_from_excerpt("A piston moves in a cylinder.")
        self.assertEqual(
            question,
            "Which passage contains the following text?\n\nA piston moves in a cylinder.",
        )


class RelevantSetTests(unittest.TestCase):
    def test_relevant_set_is_only_the_known_chunk(self) -> None:
        self.assertEqual(relevant_ids_for_chunk(42), (42,))

    def test_neighbor_chunks_are_not_marked_relevant(self) -> None:
        markdown = LONG_A + "\n\n" + LONG_B + "\n\n" + LONG_C
        pieces = chunk_markdown(markdown, max_tokens=28)
        self.assertGreaterEqual(len(pieces), 2)
        for piece in pieces:
            self.assertEqual(markdown[piece.start_char : piece.end_char], piece.body)
        # Adjacent chunks overlap by 25%, yet neighbors stay out of the relevant set.
        self.assertLess(pieces[1].start_char, pieces[0].end_char)
        chunks = [
            _chunk(100 + index, piece.body, document_id=7)
            for index, piece in enumerate(pieces)
        ]
        items = generate_known_items(chunks)
        self.assertGreaterEqual(len(items), 2)
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        for item in items:
            self.assertEqual(item.relevant_chunk_ids, (item.chunk_id,))
            source = by_id[item.chunk_id]
            self.assertIn(item.excerpt, source.body)
            for other in chunks:
                if other.chunk_id == item.chunk_id:
                    continue
                self.assertNotIn(other.chunk_id, item.relevant_chunk_ids)

    def test_limit_applies_per_corpus_after_short_chunks_are_skipped(self) -> None:
        chunks = [
            _chunk(1, "tiny", corpus_id=1),
            _chunk(2, LONG_A, corpus_id=1),
            _chunk(3, LONG_B, corpus_id=1),
            _chunk(4, LONG_C, corpus_id=2),
            _chunk(5, LONG_A, corpus_id=2),
        ]
        items = generate_known_items(chunks, limit=1)
        self.assertEqual(
            [(item.corpus_id, item.chunk_id) for item in items],
            [(1, 2), (2, 4)],
        )


class ScoreTests(unittest.TestCase):
    def test_hit_when_known_chunk_is_inside_k(self) -> None:
        item = _item(11)
        score = score_retrieval(item, [10, 11, 12, 13, 14, 15], k=6)
        self.assertEqual(score.k, 6)
        self.assertEqual(score.recall_at_k, 1.0)
        self.assertEqual(score.hit_rate_at_k, 1.0)
        self.assertEqual(score.relevant_chunk_ids, (11,))

    def test_miss_when_known_chunk_is_outside_k(self) -> None:
        item = _item(11)
        score = score_retrieval(item, [10, 12, 13, 14, 15, 11], k=5)
        self.assertEqual(score.retrieved_chunk_ids, (10, 12, 13, 14, 15))
        self.assertEqual(score.recall_at_k, 0.0)
        self.assertEqual(score.hit_rate_at_k, 0.0)

    def test_empty_hits_score_zero(self) -> None:
        score = score_retrieval(_item(11), [], k=0)
        self.assertEqual(score.recall_at_k, 0.0)
        self.assertEqual(score.hit_rate_at_k, 0.0)

    def test_empty_relevant_set_is_rejected(self) -> None:
        item = KnownItem(
            corpus_id=1,
            chunk_id=11,
            document_id=10,
            question="q",
            excerpt=LONG_A,
            relevant_chunk_ids=(),
        )
        with self.assertRaises(KnownItemError):
            score_retrieval(item, [11], k=1)


class AggregateAndLogTests(unittest.TestCase):
    def test_means_are_computed_per_corpus_not_only_globally(self) -> None:
        scores = [
            score_retrieval(_item(11, corpus_id=1), [11, 12, 13, 14, 15], k=5),
            score_retrieval(_item(12, corpus_id=1), [20, 21, 22, 23, 24], k=5),
            score_retrieval(_item(21, corpus_id=2), [21, 22, 23, 24, 25], k=5),
        ]
        metrics = aggregate_by_corpus(scores)
        self.assertEqual([row.corpus_id for row in metrics], [1, 2])
        self.assertEqual(metrics[0].queries_scored, 2)
        self.assertAlmostEqual(metrics[0].mean_recall_at_k, 0.5)
        self.assertAlmostEqual(metrics[0].mean_hit_rate_at_k, 0.5)
        self.assertEqual(metrics[1].queries_scored, 1)
        self.assertAlmostEqual(metrics[1].mean_recall_at_k, 1.0)
        self.assertAlmostEqual(metrics[1].mean_hit_rate_at_k, 1.0)

    def test_evaluate_uses_dropoff_keep_count_and_logs_each_corpus(self) -> None:
        items = generate_known_items(
            [
                _chunk(11, LONG_A, corpus_id=1),
                _chunk(21, LONG_C, corpus_id=2),
            ]
        )

        def fake_retrieve(question: str, corpus_id: int) -> RetrieveResult:
            if corpus_id == 1:
                return _result(1, [11, 30, 31, 32, 33, 34], keep_count=6)
            return _result(2, [90, 91, 92, 93, 94], keep_count=5)

        log_file = io.StringIO()
        with self.assertLogs("corpusfit.known_item", level="INFO") as captured:
            scores, metrics = evaluate_known_items(
                items, fake_retrieve, log_file=log_file
            )

        self.assertEqual(scores[0].k, 6)
        self.assertEqual(scores[0].hit_rate_at_k, 1.0)
        self.assertEqual(scores[1].k, 5)
        self.assertEqual(scores[1].hit_rate_at_k, 0.0)
        self.assertEqual([row.corpus_id for row in metrics], [1, 2])
        joined = "\n".join(captured.output)
        self.assertIn("corpus_id=1", joined)
        self.assertIn("corpus_id=2", joined)
        self.assertIn("mean_recall_at_k=", joined)
        self.assertIn("mean_hit_rate_at_k=", joined)
        lines = [json.loads(line) for line in log_file.getvalue().splitlines()]
        self.assertEqual([row["type"] for row in lines], ["query", "query", "corpus", "corpus"])
        self.assertEqual({row["corpus_id"] for row in lines if row["type"] == "corpus"}, {1, 2})


class DatabaseReadTests(unittest.TestCase):
    def test_load_chunks_for_one_corpus_without_a_live_database(self) -> None:
        cursor = MagicMock()
        cursor.fetchall.return_value = [
            (11, 3, LONG_A),
            (12, 3, None),
        ]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        chunks = load_corpus_chunks(conn, corpus_id=4)
        self.assertEqual([chunk.chunk_id for chunk in chunks], [11, 12])
        self.assertEqual(chunks[0].corpus_id, 4)
        self.assertEqual(chunks[0].body, LONG_A)
        self.assertEqual(chunks[1].body, "")
        sql = cursor.execute.call_args.args[0]
        self.assertIn("documents.corpus_id", sql)
        self.assertEqual(cursor.execute.call_args.args[1], (4,))


if __name__ == "__main__":
    unittest.main()
