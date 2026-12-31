"""Tests for token-based Markdown chunking, local Qwen embeddings, and ingest helpers."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit.chunk import (  # noqa: E402
    CHUNK_SIZES,
    DEFAULT_DOCUMENT_TYPE,
    DEFAULT_MAX_TOKENS,
    MarkdownChunk,
    _MIN_BREAK_RATIO,
    _resolve_window,
    chunk_markdown,
    count_tokens,
    document_type_label,
    estimate_chunk_count,
    iter_chunks,
    max_tokens_for_document_type,
    normalize_chunk_size,
    normalize_document_type,
    parse_chunk_sizes_values,
    parse_document_types_values,
    tokenize_spans,
)
from corpusfit.ingest import (  # noqa: E402
    DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES,
    HARD_DOCUMENT_MARKDOWN_MAX_BYTES,
    IngestError,
    IngestResult,
    _insert_document,
    connect,
    document_markdown_max_bytes,
    ingest_markdown,
    load_cleaned_markdown,
    truncate_markdown_for_storage,
)
from corpusfit.pipeline import build_collection  # noqa: E402
from corpusfit.qwen_embed import (  # noqa: E402
    EmbeddingError,
    _assert_local_url,
    _fit_dimension,
    embed_texts,
    qwen_reachable,
)


SAMPLE_MARKDOWN = """\
# Collection Guide

This cleaned document describes a sample corpus.

## Sources

Britannica and a short handbook are included.

- Keep source headings
- Collapse extra whitespace
"""


def _word_doc(count: int) -> str:
    vocab = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
    return " ".join(vocab[i % len(vocab)] for i in range(count))


def _reference_chunk_markdown(
    markdown: str,
    max_tokens: int | None = None,
    *,
    overlap_tokens: int | None = None,
    overlap_ratio: float = 0.25,
    document_type: str | None = None,
) -> list[MarkdownChunk]:
    """Full-span reference implementation used to verify streaming parity."""
    resolved_max, resolved_overlap = _resolve_window(
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        overlap_ratio=overlap_ratio,
        document_type=document_type,
    )
    if not markdown:
        return []
    spans = tokenize_spans(markdown)
    total_tokens = len(spans)
    if total_tokens == 0:
        return []
    min_break = min(
        resolved_max,
        max(resolved_overlap + 1, int(resolved_max * _MIN_BREAK_RATIO)),
    )
    chunks: list[MarkdownChunk] = []
    start_tok = 0
    while start_tok < total_tokens:
        remaining = total_tokens - start_tok
        start_char = 0 if start_tok == 0 else spans[start_tok][0]
        if remaining <= resolved_max:
            end_char = len(markdown)
            chunks.append(
                MarkdownChunk(
                    body=markdown[start_char:end_char],
                    start_char=start_char,
                    end_char=end_char,
                    index=len(chunks),
                    token_count=remaining,
                )
            )
            break
        limit_tok = start_tok + resolved_max
        earliest_tok = start_tok + min_break
        end_tok = limit_tok
        found = False
        for sep in ("\n\n", "\n"):
            for cand in range(limit_tok, earliest_tok - 1, -1):
                if sep in markdown[spans[cand - 1][1] : spans[cand][0]]:
                    end_tok = cand
                    found = True
                    break
            if found:
                break
        end_char = spans[end_tok - 1][1]
        chunks.append(
            MarkdownChunk(
                body=markdown[start_char:end_char],
                start_char=start_char,
                end_char=end_char,
                index=len(chunks),
                token_count=end_tok - start_tok,
            )
        )
        start_tok = max(start_tok + 1, end_tok - resolved_overlap)
    return chunks


class ChunkMarkdownTests(unittest.TestCase):
    def test_chunks_cover_markdown_with_25_percent_overlap_and_accurate_metadata(self) -> None:
        chunks = chunk_markdown(SAMPLE_MARKDOWN, max_tokens=12)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].start_char, 0)
        self.assertEqual(chunks[-1].end_char, len(SAMPLE_MARKDOWN))
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.index, idx)
            self.assertEqual(chunk.offset, chunk.start_char)
            self.assertEqual(SAMPLE_MARKDOWN[chunk.start_char : chunk.end_char], chunk.body)
            self.assertLessEqual(chunk.token_count, 12)
            self.assertEqual(chunk.token_count, count_tokens(chunk.body))
            self.assertEqual(
                chunk.metadata,
                {
                    "index": idx,
                    "offset": chunk.start_char,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "token_count": chunk.token_count,
                },
            )
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertLess(prev.start_char, nxt.start_char)
            self.assertLess(prev.end_char, nxt.end_char)
            # 25% of 12 tokens = 3 tokens of overlap between adjacent chunks.
            self.assertLess(nxt.start_char, prev.end_char)
            overlap_slice = SAMPLE_MARKDOWN[nxt.start_char : prev.end_char]
            self.assertEqual(count_tokens(overlap_slice), 3)

    def test_document_type_presets_use_expected_windows_and_25_percent_overlap(self) -> None:
        self.assertEqual(DEFAULT_DOCUMENT_TYPE, "narrative")
        self.assertEqual(DEFAULT_MAX_TOKENS, 128)
        self.assertEqual(CHUNK_SIZES, (128,))
        for doc_type in (None, "narrative", "fiction", "web_page", "webpage", "web-page", "analytical", "nonfiction"):
            self.assertEqual(max_tokens_for_document_type(doc_type), 128)
        self.assertEqual(document_type_label(None), "Narrative")
        self.assertEqual(document_type_label("web_page"), "Web Page")
        self.assertEqual(document_type_label("analytical"), "Analytical")

        text = _word_doc(1500)
        for doc_type, size, expected_max, expected_overlap in (
            (None, None, 128, 32),
            ("narrative", None, 128, 32),
            ("web_page", None, 128, 32),
            ("analytical", None, 128, 32),
            ("analytical", 512, 512, 128),
        ):
            with self.subTest(document_type=doc_type, size=size):
                chunks = chunk_markdown(text, max_tokens=size, document_type=doc_type)
                self.assertGreater(len(chunks), 1)
                self.assertEqual(chunks[0].token_count, expected_max)
                for idx, chunk in enumerate(chunks):
                    self.assertEqual(chunk.index, idx)
                    self.assertEqual(text[chunk.start_char : chunk.end_char], chunk.body)
                    self.assertLessEqual(chunk.token_count, expected_max)
                for prev, nxt in zip(chunks, chunks[1:]):
                    overlap_text = text[nxt.start_char : prev.end_char]
                    self.assertEqual(count_tokens(overlap_text), expected_overlap)

    def test_empty_and_whitespace_markdown_yields_no_chunks(self) -> None:
        self.assertEqual(chunk_markdown(""), [])
        self.assertEqual(chunk_markdown("   \n\t\n  "), [])

    def test_short_and_exact_window_markdown_produce_one_chunk_without_duplicate_tail(self) -> None:
        short = chunk_markdown("# Title\n")
        self.assertEqual(len(short), 1)
        self.assertEqual(short[0].index, 0)
        self.assertEqual(short[0].start_char, 0)
        self.assertEqual(short[0].offset, 0)
        self.assertEqual(short[0].end_char, len("# Title\n"))
        self.assertEqual(short[0].body, "# Title\n")
        self.assertEqual(short[0].token_count, 2)

        exact = _word_doc(DEFAULT_MAX_TOKENS)
        exact_chunks = chunk_markdown(exact)
        self.assertEqual(len(exact_chunks), 1)
        self.assertEqual(exact_chunks[0].body, exact)
        self.assertEqual(exact_chunks[0].token_count, DEFAULT_MAX_TOKENS)

        one_past = _word_doc(DEFAULT_MAX_TOKENS + 1)
        two_chunks = chunk_markdown(one_past)
        self.assertEqual(len(two_chunks), 2)
        self.assertEqual(two_chunks[0].token_count, DEFAULT_MAX_TOKENS)
        self.assertEqual(two_chunks[1].token_count, 33)  # 32 overlap + 1 new token
        self.assertEqual(
            count_tokens(one_past[two_chunks[1].start_char : two_chunks[0].end_char]),
            32,
        )

    def test_forward_progress_on_single_long_token_tiny_windows_and_max_overlap(self) -> None:
        giant = "a" * 5000
        giant_chunks = chunk_markdown(giant, max_tokens=1)
        self.assertEqual(len(giant_chunks), 1)
        self.assertEqual(giant_chunks[0].body, giant)
        self.assertEqual(giant_chunks[0].start_char, 0)
        self.assertEqual(giant_chunks[0].end_char, 5000)

        two_giants = ("a" * 500) + " " + ("b" * 500)
        split_giants = chunk_markdown(two_giants, max_tokens=1)
        self.assertEqual(len(split_giants), 2)
        self.assertEqual(split_giants[0].body, "a" * 500)
        self.assertEqual(split_giants[1].body, "b" * 500)

        text = _word_doc(12)
        for max_tok, overlap in ((1, 0), (2, 0), (2, 1), (4, 1), (6, 5)):
            with self.subTest(max_tokens=max_tok, overlap_tokens=overlap):
                chunks = chunk_markdown(text, max_tokens=max_tok, overlap_tokens=overlap)
                self.assertGreater(len(chunks), 1)
                self.assertEqual(chunks[0].start_char, 0)
                self.assertEqual(chunks[-1].end_char, len(text))
                for prev, nxt in zip(chunks, chunks[1:]):
                    self.assertLess(prev.start_char, nxt.start_char)
                    self.assertLess(prev.end_char, nxt.end_char)

    def test_paragraph_breaks_still_advance_with_25_percent_overlap(self) -> None:
        # Paragraph break near the middle of a small window.
        markdown = (
            _word_doc(6) + "\n\n" + _word_doc(6) + "\n\n" + _word_doc(6)
        )
        chunks = chunk_markdown(markdown, max_tokens=8)
        self.assertGreater(len(chunks), 1)
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertLess(prev.start_char, nxt.start_char)
            self.assertLess(prev.end_char, nxt.end_char)
            self.assertEqual(count_tokens(markdown[nxt.start_char : prev.end_char]), 2)

    def test_zero_overlap_produces_non_overlapping_chunks(self) -> None:
        text = _word_doc(25)
        chunks = chunk_markdown(text, max_tokens=10, overlap_tokens=0)
        self.assertEqual([chunk.token_count for chunk in chunks], [10, 10, 5])
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertLessEqual(prev.end_char, nxt.start_char)

    def test_offline_tokenizer_handles_contractions_numbers_punctuation_and_cjk(self) -> None:
        text = "Don't stop 1500, 日本語!"
        spans = tokenize_spans(text)
        tokens = [text[start:end] for start, end in spans]
        self.assertEqual(tokens, ["Don", "'t", "stop", "150", "0", ",", "日", "本", "語", "!"])

    def test_validation_rejects_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            chunk_markdown("hello", max_tokens=0)
        with self.assertRaises(ValueError):
            chunk_markdown("hello", max_tokens=True)
        with self.assertRaises(ValueError):
            chunk_markdown("hello", max_tokens=10, overlap_tokens=-1)
        with self.assertRaises(ValueError):
            chunk_markdown("hello", max_tokens=10, overlap_tokens=10)
        with self.assertRaises(ValueError):
            chunk_markdown("hello", max_tokens=10, overlap_ratio=-0.1)
        with self.assertRaises(ValueError):
            chunk_markdown("hello", max_tokens=10, overlap_ratio=1.0)
        with self.assertRaises(ValueError):
            chunk_markdown("hello", max_tokens=10, overlap_ratio=float("nan"))
        with self.assertRaises(ValueError):
            chunk_markdown("hello", document_type="poetry")
        with self.assertRaises(ValueError):
            normalize_document_type("biography")

    def test_parse_document_types_values_handles_json_repeated_and_omitted(self) -> None:
        self.assertEqual(parse_document_types_values(None, 2), ["narrative", "narrative"])
        self.assertEqual(parse_document_types_values([], 2), ["narrative", "narrative"])
        self.assertEqual(
            parse_document_types_values(['["narrative", null, "web_page", "analytical"]'], 4),
            ["narrative", "narrative", "web_page", "analytical"],
        )
        self.assertEqual(
            parse_document_types_values(["narrative", "", "Web-Page", "Analytical"], 4),
            ["narrative", "narrative", "web_page", "analytical"],
        )
        self.assertEqual(
            parse_document_types_values(["fiction", "webpage", "nonfiction"], 3),
            ["narrative", "web_page", "analytical"],
        )
        with self.assertRaises(ValueError):
            parse_document_types_values(["narrative"], 2)
        with self.assertRaises(ValueError):
            parse_document_types_values(["invalid"], 1)
        with self.assertRaises(ValueError):
            parse_document_types_values(["[not-json"], 1)

    def test_iter_chunks_matches_reference_byte_for_byte_across_presets_and_breaks(self) -> None:
        paragraph_text = "\n\n".join(_word_doc(45) for _ in range(30))
        single_newline_text = "\n".join(_word_doc(35) for _ in range(35))
        no_newline_text = _word_doc(1300)
        padded_text = "   \n\n" + "\n\n".join(_word_doc(70) for _ in range(10)) + "  \n\n  "
        mixed_text = (
            "  # Heading\n\n"
            + _word_doc(90)
            + "\n"
            + _word_doc(110)
            + "\n\n"
            + "Don't stop 2026 日本語! " * 80
            + "\n"
        )
        cases = [
            ("empty", ""),
            ("whitespace", "   \n\t\n  "),
            ("short", "# Title\n\nJust a short note.\n"),
            ("paragraph_breaks", paragraph_text),
            ("line_breaks", single_newline_text),
            ("no_newlines", no_newline_text),
            ("leading_trailing_ws", padded_text),
            ("mixed_unicode", mixed_text),
        ]
        for label, text in cases:
            for doc_type in ("narrative", "web_page", "analytical", None):
                with self.subTest(case=label, document_type=doc_type):
                    expected = _reference_chunk_markdown(text, document_type=doc_type)
                    streamed = list(iter_chunks(text, document_type=doc_type))
                    wrapped = chunk_markdown(text, document_type=doc_type)
                    self.assertEqual(streamed, expected)
                    self.assertEqual(wrapped, expected)

    def test_iter_chunks_matches_reference_for_edge_windows_and_validates_eagerly(self) -> None:
        text = _word_doc(20)
        for max_tok, overlap in ((1, 0), (2, 0), (2, 1), (4, 1), (6, 5), (20, 0), (25, 5)):
            with self.subTest(max_tokens=max_tok, overlap_tokens=overlap):
                expected = _reference_chunk_markdown(
                    text, max_tokens=max_tok, overlap_tokens=overlap
                )
                streamed = list(
                    iter_chunks(text, max_tokens=max_tok, overlap_tokens=overlap)
                )
                self.assertEqual(streamed, expected)

        with self.assertRaises(ValueError):
            iter_chunks("hello", max_tokens=0)

    def test_iter_chunks_is_lazy_and_estimate_chunk_count_scales_with_window(self) -> None:
        text = _word_doc(1000)
        gen = iter_chunks(text, document_type="narrative")
        first = next(gen)
        self.assertEqual(first.index, 0)
        self.assertEqual(first.token_count, DEFAULT_MAX_TOKENS)
        self.assertEqual(estimate_chunk_count(0), 0)
        self.assertEqual(estimate_chunk_count(100), 1)
        default_est = estimate_chunk_count(40_000, document_type=None)
        narrative = estimate_chunk_count(40_000, document_type="narrative")
        web_page = estimate_chunk_count(40_000, document_type="web_page")
        analytical = estimate_chunk_count(40_000, document_type="analytical")
        self.assertEqual(default_est, narrative)
        self.assertEqual(narrative, web_page)
        self.assertEqual(narrative, analytical)
        self.assertGreater(narrative, estimate_chunk_count(40_000, max_tokens=512))


class LocalQwenGuardTests(unittest.TestCase):
    def test_rejects_non_local_embedding_host(self) -> None:
        with self.assertRaises(EmbeddingError):
            _assert_local_url("https://example.com/v1/embeddings")

    def test_accepts_loopback_qwen_url(self) -> None:
        _assert_local_url("http://127.0.0.1:11434/v1/embeddings")

    def test_prefix_truncates_matryoshka_vector(self) -> None:
        fitted = _fit_dimension([0.1] * 1600)
        self.assertEqual(len(fitted), 1500)


class IngestHelperTests(unittest.TestCase):
    def test_insert_starts_corpus_and_stores_chunk_metadata(self) -> None:
        body = "# Title\n\nBody text.\n"
        chunks = chunk_markdown(body)
        vectors = [[0.0] * 1500]
        cursor = MagicMock()
        cursor.lastrowid = 0

        def execute(sql, params=None):
            if sql.startswith("INSERT INTO corpus"):
                cursor.lastrowid = 11
            elif sql.startswith("INSERT INTO documents"):
                cursor.lastrowid = 22

        cursor.execute.side_effect = execute
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False

        result = _insert_document(conn, "guide.md", body, chunks, vectors)
        self.assertEqual(result.corpus_id, 11)
        self.assertEqual(result.document_id, 22)
        statements = [call.args[0] for call in cursor.execute.call_args_list]
        insert_corpus = next(sql for sql in statements if sql.startswith("INSERT INTO corpus"))
        self.assertIn("NOW()", insert_corpus)
        self.assertIn("NULL", insert_corpus)
        document_sql = next(sql for sql in statements if sql.startswith("INSERT INTO documents"))
        self.assertIn("page_count", document_sql)
        chunk_call = cursor.execute.call_args_list[-1]
        self.assertIn("document_id", chunk_call.args[0])
        metadata = json.loads(chunk_call.args[1][3])
        self.assertEqual(
            metadata,
            {
                "index": 0,
                "offset": 0,
                "start_char": 0,
                "end_char": len(body),
                "token_count": count_tokens(body),
            },
        )

    def test_ingest_markdown_respects_document_type_window(self) -> None:
        text = _word_doc(300)
        counts: dict[str | None, int] = {}
        for doc_type in (None, "narrative", "web_page", "analytical"):
            cursor = MagicMock()
            cursor.lastrowid = 1
            conn = MagicMock()
            conn.cursor.return_value.__enter__.return_value = cursor
            conn.cursor.return_value.__exit__.return_value = False
            result = ingest_markdown(
                text,
                "sample.md",
                document_type=doc_type,
                connection=conn,
                embed_fn=lambda items: [[0.0] * 1500 for _ in items],
            )
            counts[doc_type] = result.chunk_count
        # 300 tokens at 128/32 -> 3 chunks for every preset
        self.assertEqual(set(counts.values()), {3})

    def test_build_collection_forwards_per_document_types(self) -> None:
        conn = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "novel.md"
            b = root / "notes.md"
            c = root / "manual.md"
            for path in (a, b, c):
                path.write_text("# Doc\n\nBody.\n", encoding="utf-8")

            with (
                patch("corpusfit.pipeline.connect", return_value=conn),
                patch("corpusfit.pipeline.ensure_document_page_count"),
                patch("corpusfit.embed.voyage_configured", return_value=False),
                patch("corpusfit.pipeline.qwen_reachable", return_value=False),
                patch("corpusfit.pipeline.measure_files") as measure,
                patch("corpusfit.pipeline.load_cleaned_markdown") as load_md,
                patch("corpusfit.pipeline.ingest_markdown") as ingest,
                patch("corpusfit.pipeline.fit_corpus") as fit,
            ):
                measure.return_value = (
                    [
                        type("Count", (), {"filename": p.name, "pages": 1, "detail": "1 page"})()
                        for p in (a, b, c)
                    ],
                    3,
                )
                load_md.side_effect = [(p.name, f"# Doc\n\nBody of {p.stem}.\n") for p in (a, b, c)]
                ingest.side_effect = [
                    IngestResult(corpus_id=7, document_id=1, filename="novel.md", chunk_count=3),
                    IngestResult(corpus_id=7, document_id=2, filename="notes.md", chunk_count=2),
                    IngestResult(corpus_id=7, document_id=3, filename="manual.md", chunk_count=1),
                ]
                fit.return_value = type(
                    "Fit", (), {"chunk_count": 6, "reconstruction_loss": 0.01}
                )()

                result = build_collection(
                    [a, b, c],
                    session_id="sess-1",
                    document_types=["narrative", "web_page", "analytical"],
                    chunk_sizes=[128, 512, None],
                )

        self.assertEqual(result.corpus_id, 7)
        self.assertEqual(
            [call.kwargs["document_type"] for call in ingest.call_args_list],
            ["narrative", "web_page", "analytical"],
        )
        self.assertEqual([call.kwargs["max_tokens"] for call in ingest.call_args_list], [128, 128, 128])

    def test_build_collection_rejects_mismatched_document_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.md"
            a.write_text("hello", encoding="utf-8")
            with self.assertRaises(IngestError):
                build_collection(
                    [a], session_id="sess-1", document_types=["narrative", "analytical"]
                )
            with self.assertRaises(IngestError):
                build_collection([a], session_id="sess-1", chunk_sizes=[128, 512])

    def test_parse_chunk_sizes_values(self) -> None:
        types = ["narrative", "analytical"]
        self.assertEqual(parse_chunk_sizes_values(["512", "128"], types), [128, 128])
        self.assertEqual(parse_chunk_sizes_values(["[null, 512]"], types), [128, 128])
        for bad in (256, 512, "256", "512", True, "", "1e2", None, 128.0):
            with self.assertRaises(ValueError):
                normalize_chunk_size(bad)
        self.assertEqual(parse_chunk_sizes_values(["[256, 512]"], types), [128, 128])
        for raw in (["128"], ["[128"]):
            with self.assertRaises(ValueError):
                parse_chunk_sizes_values(raw, types)

    def test_load_markdown_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.md"
            path.write_text(SAMPLE_MARKDOWN, encoding="utf-8")
            filename, markdown = load_cleaned_markdown(path)
        self.assertEqual(filename, "guide.md")
        self.assertEqual(markdown, SAMPLE_MARKDOWN)

    def test_load_tab_file_converts_and_chunks_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "entries.TAB"
            path.write_bytes(
                "Term\tSummary\nPiston\tCompresses mixture in cylinder\nRadiator\tSheds coolant heat\n".encode(
                    "utf-8-sig"
                )
            )
            with patch("corpusfit.ingest._read_text", side_effect=AssertionError("should not double-read")):
                filename, markdown = load_cleaned_markdown(path)
        self.assertEqual(filename, "entries.TAB")
        self.assertIn("| Term | Summary |", markdown)
        self.assertIn("| Piston | Compresses mixture in cylinder |", markdown)
        chunks = chunk_markdown(markdown, max_tokens=16)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(markdown[chunks[0].start_char : chunks[0].end_char], chunks[0].body)

    def test_truncate_markdown_for_storage_preserves_small_and_bounds_oversized_utf8(self) -> None:
        small = "# Short\n\nUnder the cap.\n"
        stored, truncated = truncate_markdown_for_storage(small, max_bytes=1024)
        self.assertFalse(truncated)
        self.assertEqual(stored, small)

        # Multi-byte UTF-8 lines (3-byte CJK + 4-byte emoji) crossing the byte cap.
        big = ("見出し行: 日本語テスト 🚀 " * 10 + "\n") * 200
        cap = 512
        stored_big, truncated_big = truncate_markdown_for_storage(big, max_bytes=cap)
        self.assertTrue(truncated_big)
        encoded = stored_big.encode("utf-8")
        self.assertLessEqual(len(encoded), cap)
        self.assertIn("Truncated for documents.markdown storage", stored_big)
        self.assertIn("stored across chunks", stored_big)
        # Cleanly decodes without replacement characters.
        self.assertEqual(encoded.decode("utf-8"), stored_big)

    def test_document_markdown_max_bytes_env_parsing_and_ceiling(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            with patch("corpusfit.envfile._REPO_ROOT", Path(tmp)):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES", None)
                    self.assertEqual(
                        document_markdown_max_bytes(),
                        DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES,
                    )
                with patch.dict(
                    os.environ, {"CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES": "1048576"}
                ):
                    self.assertEqual(document_markdown_max_bytes(), 1_048_576)
                with patch.dict(
                    os.environ, {"CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES": "999999999"}
                ):
                    self.assertEqual(
                        document_markdown_max_bytes(),
                        HARD_DOCUMENT_MARKDOWN_MAX_BYTES,
                    )
                with patch.dict(
                    os.environ, {"CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES": "invalid"}
                ):
                    self.assertEqual(
                        document_markdown_max_bytes(),
                        DEFAULT_DOCUMENT_MARKDOWN_MAX_BYTES,
                    )

    def test_ingest_markdown_truncates_oversized_header_preview_while_storing_all_chunks(
        self,
    ) -> None:
        # 600 words -> > 3,500 chars; cap documents.markdown at 400 bytes while keeping all chunks.
        text = "\n\n".join(f"Paragraph {i}: " + _word_doc(20) for i in range(30))
        expected_chunks = chunk_markdown(text, document_type="narrative")
        cursor = MagicMock()
        cursor.lastrowid = 1
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        logs: list[str] = []

        with self.assertLogs("corpusfit.ingest", level="INFO") as captured:
            result = ingest_markdown(
                text,
                "huge.tab",
                document_type="narrative",
                connection=conn,
                embed_fn=lambda items: [[0.0] * 1500 for _ in items],
                max_markdown_bytes=400,
                on_log=logs.append,
            )

        self.assertTrue(result.markdown_truncated)
        self.assertEqual(result.chunk_count, len(expected_chunks))
        self.assertEqual(len(logs), 1)
        self.assertIn("truncated documents.markdown preview", logs[0])
        self.assertTrue(any("truncated documents.markdown preview" in line for line in captured.output))

        doc_call = next(
            call
            for call in cursor.execute.call_args_list
            if str(call.args[0]).startswith("INSERT INTO documents")
        )
        stored_markdown = doc_call.args[1][2]
        stored_pages = doc_call.args[1][3]
        self.assertLessEqual(len(stored_markdown.encode("utf-8")), 400)
        self.assertIn("stored across chunks", stored_markdown)
        # Page count must still be estimated from the full document, not the truncated preview.
        self.assertGreaterEqual(stored_pages, 2)

        chunk_bodies = [
            call.args[1][1]
            for call in cursor.execute.call_args_list
            if str(call.args[0]).startswith("INSERT INTO chunks")
        ]
        self.assertEqual(chunk_bodies, [chunk.body for chunk in expected_chunks])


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
class LiveDatabaseIngestTests(unittest.TestCase):
    def test_ingest_sets_corpus_document_and_chunk_rows(self) -> None:
        markdown = SAMPLE_MARKDOWN
        result = ingest_markdown(markdown, "guide.md")
        conn = connect()
        mark = "?" if getattr(conn, "corpusfit_paramstyle", "format") == "qmark" else "%s"
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"SELECT session_id, last_access FROM corpus WHERE id = {mark}",
                    (result.corpus_id,),
                )
                session_id, last_access = cursor.fetchone()
                self.assertIsNone(session_id)
                self.assertIsNotNone(last_access)
                cursor.execute(
                    f"SELECT filename, corpus_id, markdown FROM documents WHERE id = {mark}",
                    (result.document_id,),
                )
                filename, corpus_id, stored = cursor.fetchone()
                self.assertEqual(filename, "guide.md")
                self.assertEqual(corpus_id, result.corpus_id)
                self.assertEqual(stored, markdown)
                cursor.execute(
                    f"SELECT body, metadata FROM chunks WHERE document_id = {mark} ORDER BY id",
                    (result.document_id,),
                )
                rows = cursor.fetchall()
        finally:
            conn.close()
        self.assertEqual(len(rows), result.chunk_count)
        for index, (body, metadata) in enumerate(rows):
            payload = json.loads(metadata) if isinstance(metadata, str) else metadata
            start_char = payload["start_char"]
            end_char = payload["end_char"]
            self.assertEqual(payload["index"], index)
            self.assertEqual(payload["offset"], start_char)
            self.assertEqual(markdown[start_char:end_char], body)


@unittest.skipUnless(qwen_reachable(), "local Qwen is not listening on 127.0.0.1:11434")
class LiveQwenEmbedTests(unittest.TestCase):
    def test_embed_sample_chunk_is_1500d(self) -> None:
        vectors = embed_texts(["CorpusFit cleaned Markdown chunk."])
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), 1500)


if __name__ == "__main__":
    unittest.main()
