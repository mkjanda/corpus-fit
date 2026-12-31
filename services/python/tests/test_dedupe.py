"""Tests for duplicate detection before embedding."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.chunk import chunk_markdown  # noqa: E402
from corpusfit.dedupe import (  # noqa: E402
    DUPLICATE_REJECT_RATIO,
    DuplicateDetector,
    DuplicateReport,
    jaccard,
    minhash,
    normalized_hash,
    shingles,
    unique_span,
)
from corpusfit.ingest import IngestError, IngestResult, iter_corpus_chunk_texts  # noqa: E402
from corpusfit.pipeline import BuildResult, build_collection, increment_collection  # noqa: E402
from corpusfit.project import encoder_path  # noqa: E402

_VOCAB = [f"term{chr(97 + i // 26 % 26)}{chr(97 + i % 26)}{chr(97 + i // 676)}" for i in range(4000)]


def prose(seed: int, words: int = 1200) -> str:
    rng = random.Random(seed)
    picked = [rng.choice(_VOCAB) for _ in range(words)]
    return "\n\n".join(" ".join(picked[i : i + 60]) + "." for i in range(0, words, 60)) + "\n"


def edited(text: str, every: int = 80) -> str:
    words = text.split(" ")
    for i in range(every // 2, len(words), every):
        words[i] = "changed"
    return " ".join(words)


class FingerprintTests(unittest.TestCase):
    def test_normalized_hash_ignores_case_spacing_and_punctuation(self) -> None:
        self.assertEqual(normalized_hash("# Hello,   World!"), normalized_hash("hello world"))
        self.assertNotEqual(normalized_hash("hello world"), normalized_hash("world hello"))
        self.assertNotEqual(normalized_hash("***"), normalized_hash("---"))

    def test_minhash_tracks_jaccard(self) -> None:
        import numpy as np

        a = shingles(np.arange(400, dtype=np.uint64))
        b = shingles(np.arange(100, 500, dtype=np.uint64))
        estimate = float((minhash(a) == minhash(b)).mean())
        self.assertAlmostEqual(estimate, jaccard(a, b), delta=0.15)

    def test_unique_span_drops_overlap_and_keeps_split_words_whole(self) -> None:
        text = "alpha beta42 gamma"
        first = unique_span(text[:10], 0, 0, text[10])
        second = unique_span(text[6:], 6, 10)
        self.assertEqual(first + second, text)
        self.assertTrue(second.startswith("beta42"))


class DetectorTests(unittest.TestCase):
    def test_chunk_overlap_is_not_duplication(self) -> None:
        for size in (128, 512):
            detector = DuplicateDetector()
            plan = detector.plan_document(prose(1, 3000), max_tokens=size)
            self.assertGreater(plan.chunk_count, 1)
            self.assertEqual(plan.skipped, set())

    def test_short_final_chunk_made_mostly_of_overlap_is_kept(self) -> None:
        text = " ".join(_VOCAB[:129])
        chunks = chunk_markdown(text)
        self.assertEqual(len(chunks), 2)
        self.assertLess(chunks[1].start_char, chunks[0].end_char)
        self.assertEqual(DuplicateDetector().plan_document(text).skipped, set())

    def test_exact_duplicate_within_a_document(self) -> None:
        # Chunk 1 adds words 128-223; repeat exactly those as chunk 2's new words.
        words = _VOCAB[:224] + _VOCAB[128:224] + _VOCAB[224:400]
        detector = DuplicateDetector()
        plan = detector.plan_document(" ".join(words))
        self.assertEqual(plan.skipped, {2})
        self.assertEqual(detector.report().exact_chunks, 1)

    def test_shifted_repeat_within_a_document(self) -> None:
        section = prose(2, 800)
        detector = DuplicateDetector()
        plan = detector.plan_document(section + "\n" + prose(3, 333) + "\n" + section)
        self.assertGreater(len(plan.skipped), plan.chunk_count // 4)

    def test_exact_and_near_duplicates_across_documents(self) -> None:
        detector = DuplicateDetector()
        original = prose(4)
        detector.plan_document(original)
        copy = detector.plan_document(original.upper().replace(" ", "  "))
        self.assertTrue(copy.fully_duplicate)
        self.assertEqual(detector.report().exact_chunks, copy.chunk_count)

        near = detector.plan_document(edited(original))
        self.assertGreater(len(near.skipped), near.chunk_count * 0.8)
        self.assertGreater(detector.report().near_chunks, 0)

        other = detector.plan_document(prose(5))
        self.assertEqual(other.skipped, set())

    def test_duplicate_with_a_different_chunk_size(self) -> None:
        detector = DuplicateDetector()
        original = prose(6, 3000)
        detector.plan_document(original, max_tokens=512)
        plan = detector.plan_document(original, max_tokens=128)
        self.assertTrue(plan.fully_duplicate)

        detector = DuplicateDetector()
        detector.plan_document(original, max_tokens=128)
        plan = detector.plan_document("Intro words here. " + original[2000:12000], max_tokens=512)
        self.assertGreater(len(plan.skipped), plan.chunk_count // 2)

    def test_stored_documents_are_compared(self) -> None:
        original = prose(7)
        detector = DuplicateDetector()
        detector.add_stored_document(
            (c.body, c.start_char, c.end_char) for c in chunk_markdown(original)
        )
        self.assertTrue(detector.plan_document(original).fully_duplicate)
        near = detector.plan_document(edited(original))
        self.assertGreater(len(near.skipped), near.chunk_count * 0.8)
        self.assertEqual(detector.report().total_chunks, near.chunk_count * 2)

    def test_stored_chunks_without_offsets(self) -> None:
        detector = DuplicateDetector()
        detector.add_stored_document([("Stored passage about engines.", None, None)])
        self.assertTrue(detector.plan_document("stored passage about engines").fully_duplicate)

    def test_keep_filters_skipped_chunks(self) -> None:
        detector = DuplicateDetector()
        detector.plan_document(prose(8))
        text = prose(9) + "\n" + prose(8)
        plan = detector.plan_document(text)
        kept = list(plan.keep(chunk_markdown(text)))
        self.assertEqual(len(kept), plan.chunk_count - len(plan.skipped))
        self.assertTrue(plan.skipped)

    def test_reject_threshold_is_more_than_half(self) -> None:
        self.assertEqual(DUPLICATE_REJECT_RATIO, 0.5)
        self.assertFalse(DuplicateReport(10, 5).rejected)
        self.assertTrue(DuplicateReport(10, 4, 2).rejected)
        self.assertIn("more than 50%", DuplicateReport(10, 6).rejection_message())

    def test_scales_to_large_collections(self) -> None:
        detector = DuplicateDetector()
        started = time.perf_counter()
        for seed in range(20):
            detector.plan_document(prose(100 + seed, 5000))
        self.assertLess(time.perf_counter() - started, 20)
        self.assertEqual(detector.report().removed_chunks, 0)


class PipelineDedupeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.embedded: list[str] = []
        self.stored: list[tuple] = []

        def ingest(markdown, filename, **kwargs):
            chunks = kwargs.get("precomputed_chunks")
            if chunks is None:
                chunks = chunk_markdown(
                    markdown, max_tokens=kwargs["max_tokens"], document_type=kwargs["document_type"]
                )
            chunks = list(chunks)
            self.embedded.extend(chunk.body for chunk in chunks)
            return IngestResult(
                corpus_id=kwargs.get("corpus_id") or 12,
                document_id=1,
                filename=filename,
                chunk_count=len(chunks),
            )

        fit = SimpleNamespace(chunk_count=1, reconstruction_loss=0.1, encoder_changed=True)
        encoder_path(self.root, "12").write_bytes(b"encoder")
        mocks = {
            "connect": MagicMock(),
            "ensure_document_page_count": None,
            "ensure_chunks_vector_full": None,
            "encoder_dir": self.root,
            "corpus_session_id": "s1",
            "corpus_stored_page_count": 1,
            "corpus_document_count": 1,
            "fit_corpus": fit,
            "fine_tune_corpus": fit,
        }
        for name, value in mocks.items():
            self.stack.enter_context(patch(f"corpusfit.pipeline.{name}", return_value=value))
        self.ingest = self.stack.enter_context(
            patch("corpusfit.pipeline.ingest_markdown", side_effect=ingest)
        )
        self.stack.enter_context(
            patch("corpusfit.pipeline.iter_corpus_chunk_texts", side_effect=lambda *_: iter(self.stored))
        )
        self.stack.enter_context(patch.dict(os.environ, {"CORPUSFIT_EMBED_PROVIDER": "stub"}))

    def files(self, *texts: str) -> list[Path]:
        paths = []
        for i, text in enumerate(texts):
            path = self.root / f"doc{i}.md"
            path.write_text(text, encoding="utf-8")
            paths.append(path)
        return paths

    def test_build_skips_duplicates_before_embedding(self) -> None:
        events: list[dict] = []
        a, b = prose(20), prose(21)
        result = build_collection(self.files(a, b, a), session_id="s1", on_progress=events.append)
        expected = len(chunk_markdown(a)) + len(chunk_markdown(b))
        self.assertEqual(len(self.embedded), expected)
        self.assertEqual(self.ingest.call_count, 2)
        self.assertEqual(result.document_count, 2)
        self.assertEqual(result.duplicates["removed_chunks"], len(chunk_markdown(a)))
        self.assertEqual(result.duplicates["skipped_documents"], 1)
        stages = [event.get("stage") for event in events]
        self.assertLess(stages.index("dedupe"), stages.index("embedding"))
        self.assertTrue(any(event.get("duplicates") == result.duplicates for event in events))

    def test_build_filters_partial_duplicates(self) -> None:
        a = prose(22)
        mixed = prose(23, 2400) + "\n" + a
        result = build_collection(self.files(a, mixed), session_id="s1")
        total = len(chunk_markdown(a)) + len(chunk_markdown(mixed))
        removed = result.duplicates["removed_chunks"]
        self.assertGreater(removed, 0)
        self.assertEqual(len(self.embedded), total - removed)

    def test_mostly_duplicate_upload_is_rejected_before_embedding(self) -> None:
        a = prose(24)
        with self.assertRaises(IngestError) as raised:
            build_collection(self.files(a, a, a), session_id="s1")
        self.assertIn("Upload rejected", str(raised.exception))
        self.ingest.assert_not_called()

    def test_increment_compares_against_stored_documents(self) -> None:
        stored = prose(25)
        self.stored = [(5, c.body, c.start_char, c.end_char) for c in chunk_markdown(stored)]
        with self.assertRaises(IngestError):
            increment_collection(self.files(stored), corpus_id=12, session_id="s1")
        self.ingest.assert_not_called()

        fresh = prose(26, 2400)
        result = increment_collection(self.files(fresh, stored), corpus_id=12, session_id="s1")
        self.assertEqual(result.document_count, 2)
        self.assertEqual(len(self.embedded), len(chunk_markdown(fresh)))
        self.assertEqual(result.duplicates["removed_chunks"], len(chunk_markdown(stored)))


    def test_chunk_sizes_drive_dedupe_and_ingest(self) -> None:
        a = prose(27, 3000)
        mixed = prose(28, 6000) + "\n" + a
        result = build_collection(
            self.files(a, mixed), session_id="s1", chunk_sizes=[512, 512]
        )
        total = len(chunk_markdown(a, max_tokens=128)) + len(chunk_markdown(mixed, max_tokens=128))
        removed = result.duplicates["removed_chunks"]
        self.assertGreater(removed, 0)
        self.assertEqual(result.duplicates["total_chunks"], total)
        self.assertEqual(len(self.embedded), total - removed)
        self.assertEqual(self.embedded[0], chunk_markdown(a, max_tokens=128)[0].body)
        self.assertIn("precomputed_chunks", self.ingest.call_args.kwargs)

    def test_increment_keeps_stored_256_token_chunks(self) -> None:
        stored = prose(29, 2000)
        legacy = chunk_markdown(stored, max_tokens=256)
        self.assertGreater(max(c.token_count for c in legacy), 128)
        self.stored = [(5, c.body, c.start_char, c.end_char) for c in legacy]
        fresh = prose(30, 2000)
        result = increment_collection(
            self.files(fresh), corpus_id=12, session_id="s1", chunk_sizes=[512]
        )
        self.assertEqual(result.corpus_id, 12)
        self.assertEqual(self.embedded, [c.body for c in chunk_markdown(fresh, max_tokens=128)])
        self.assertEqual(result.duplicates["removed_chunks"], 0)

        with self.assertRaises(IngestError):
            increment_collection(self.files(stored), corpus_id=12, session_id="s1")


class StorageAndEndpointTests(unittest.TestCase):
    def test_iter_corpus_chunk_texts_pages_through_rows(self) -> None:
        cursor = MagicMock()
        cursor.fetchall.side_effect = [
            [(1, 9, "one", json.dumps({"start_char": 0, "end_char": 3})), (2, 9, b"two", None)],
            [(3, 10, "three", "{}")],
        ]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        rows = list(iter_corpus_chunk_texts(conn, 12, batch_size=2))
        self.assertEqual(rows, [(9, "one", 0, 3), (9, "two", None, None), (10, "three", None, None)])
        self.assertEqual(cursor.execute.call_args_list[1].args[1], (12, 2))

    def test_endpoints_forward_and_validate_chunk_sizes(self) -> None:
        from fastapi.testclient import TestClient

        from corpusfit.app import app

        built = BuildResult(
            corpus_id=99, document_count=1, chunk_count=3, page_count=1,
            reconstruction_loss=0.01, stub_embeddings=True, elapsed_ms=1,
        )
        client = TestClient(app)
        files = [("files", ("d.md", b"# D\n", "text/markdown"))]
        for path, name, data in (
            ("/collections/build", "build_collection", {"session_id": "s"}),
            ("/collections/increment", "increment_collection", {"session_id": "s", "corpus_id": "99"}),
        ):
            with patch(f"corpusfit.app.{name}", return_value=built) as job:
                ignored = client.post(path, data={**data, "chunk_sizes": "[512]"}, files=files)
                self.assertEqual(ignored.status_code, 200)
                self.assertEqual(job.call_args.kwargs["chunk_sizes"], [128])
                good = client.post(path, data={**data, "chunk_sizes": "[128]"}, files=files)
                self.assertEqual(good.status_code, 200)
                self.assertEqual(job.call_args.kwargs["chunk_sizes"], [128])

    def test_done_events_include_duplicates(self) -> None:
        from fastapi.testclient import TestClient

        from corpusfit.app import app

        built = BuildResult(
            corpus_id=99, document_count=1, chunk_count=3, page_count=1,
            reconstruction_loss=0.01, stub_embeddings=True, elapsed_ms=1,
            duplicates={"total_chunks": 4, "removed_chunks": 1},
        )
        client = TestClient(app)
        with (
            patch("corpusfit.app.build_collection", return_value=built),
            patch("corpusfit.app.increment_collection", return_value=built),
        ):
            for path, data in (
                ("/collections/build", {"session_id": "s"}),
                ("/collections/increment", {"session_id": "s", "corpus_id": "99"}),
            ):
                res = client.post(path, data=data, files=[("files", ("d.md", b"# D\n", "text/markdown"))])
                done = json.loads(res.text.strip().splitlines()[-1])
                self.assertEqual(done["duplicates"], built.duplicates)


if __name__ == "__main__":
    unittest.main()
