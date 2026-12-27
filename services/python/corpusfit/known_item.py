"""Synthetic known-item evaluation of two-stage retrieval.

A known-item query is built from one corpus chunk. The relevant set for that
query is exactly that chunk's id. Retrieval is unchanged: this module calls
``retrieve`` and scores the hits it already returns.

Question generation is deterministic and uses only the chunk body. No language
model is called. Although chunks written by ``chunk_markdown`` overlap by 25%
at token boundaries, this evaluator keeps a conservative singleton relevant
set: only the source chunk id is marked relevant, and neighboring chunks are
not added to the relevant set.

``k`` is the existing dropoff cutoff, ``RetrieveResult.keep_count`` (5 to 8
when enough candidates survive, otherwise the number of remaining candidates).
Recall@k and Hit Rate@k follow the definitions used for per-corpus logging:

- Recall@k = |H ∩ R| / |R|
- Hit Rate@k = 1 if H ∩ R is non-empty, else 0

Here R is the singleton known chunk id, so both metrics are 0 or 1 for one
query. Means are reported per ``corpus_id``.

CLI, from ``services/python``::

    python -m corpusfit.known_item --corpus-id 1
    python -m corpusfit.known_item --corpus-id 1 --generate-only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, TextIO

from corpusfit.ingest import IngestError, _param, connect
from corpusfit.retrieve import RetrieveError, RetrieveResult, retrieve

_SERVICE_ROOT = Path(__file__).resolve().parents[1]

# Chunks shorter than this after whitespace collapse do not yield a stable
# excerpt, so they are left out of the synthetic set.
MIN_BODY_CHARS = 40
# Known-item queries use a contiguous excerpt, not the whole chunk, so the
# question is shorter than the passage it must recover.
MAX_EXCERPT_CHARS = 280

LOGGER = logging.getLogger("corpusfit.known_item")

RetrieveFn = Callable[[str, int], RetrieveResult]


class KnownItemError(RuntimeError):
    """Raised when known-item evaluation cannot be completed."""


@dataclass(frozen=True)
class CorpusChunk:
    """One stored chunk that can seed a known-item question."""

    corpus_id: int
    chunk_id: int
    document_id: int
    body: str


@dataclass(frozen=True)
class KnownItem:
    """One synthetic question and the chunk it was taken from."""

    corpus_id: int
    chunk_id: int
    document_id: int
    question: str
    excerpt: str
    # Conservative relevant set: the source chunk only.
    relevant_chunk_ids: tuple[int, ...]


@dataclass(frozen=True)
class ItemScore:
    """Recall@k and Hit Rate@k for one known-item query."""

    corpus_id: int
    chunk_id: int
    question: str
    k: int
    retrieved_chunk_ids: tuple[int, ...]
    relevant_chunk_ids: tuple[int, ...]
    recall_at_k: float
    hit_rate_at_k: float


@dataclass(frozen=True)
class CorpusMetrics:
    """Mean Recall@k and Hit Rate@k for one corpus."""

    corpus_id: int
    queries_scored: int
    mean_recall_at_k: float
    mean_hit_rate_at_k: float


def collapse_whitespace(text: str) -> str:
    """Unify newlines and collapse runs of whitespace to single spaces."""
    unified = str(text).replace("\r\n", "\n").replace("\r", "\n")
    return " ".join(unified.split())


def _sentence_spans(body: str) -> list[str]:
    """Split ``body`` into contiguous sentence-like spans.

    A span ends after ``.``, ``?``, or ``!`` when the next character is
    whitespace or the end of the chunk. The spans are slices of the original
    body, so an excerpt stays a substring of the chunk.
    """
    spans: list[str] = []
    start = 0
    index = 0
    length = len(body)
    while index < length:
        char = body[index]
        if char in ".?!":
            nxt = index + 1
            if nxt >= length or body[nxt].isspace():
                span = body[start : index + 1].strip()
                if span:
                    spans.append(span)
                start = nxt
        index += 1
    tail = body[start:].strip()
    if tail:
        spans.append(tail)
    return spans


def _distinct_long_words(text: str) -> int:
    words = {
        token.lower()
        for token in collapse_whitespace(text).split()
        if sum(char.isalpha() for char in token) >= 4
    }
    return len(words)


def _clip_excerpt(text: str, max_chars: int = MAX_EXCERPT_CHARS) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    break_at = window.rfind(" ")
    if break_at >= max_chars // 2:
        return window[:break_at].rstrip()
    return window.rstrip()


def excerpt_from_chunk(body: str) -> str | None:
    """Pick a deterministic excerpt from one chunk body.

    The excerpt is the sentence with the most distinct words of four or more
    letters. Ties keep the longer sentence, then the earlier one. A chunk
    with no usable sentence falls back to a clipped prefix of the body.
    Returns ``None`` when the collapsed body is shorter than
    ``MIN_BODY_CHARS``.
    """
    if body is None:
        return None
    collapsed = collapse_whitespace(body)
    if len(collapsed) < MIN_BODY_CHARS:
        return None
    spans = _sentence_spans(str(body))
    ranked = [
        span
        for span in spans
        if len(collapse_whitespace(span)) >= MIN_BODY_CHARS
    ]
    if ranked:
        best = ranked[0]
        best_key = (
            _distinct_long_words(best),
            len(collapse_whitespace(best)),
        )
        for span in ranked[1:]:
            key = (
                _distinct_long_words(span),
                len(collapse_whitespace(span)),
            )
            # Strict ``>`` keeps the earlier sentence on a tie.
            if key > best_key:
                best = span
                best_key = key
        excerpt = _clip_excerpt(best)
    else:
        excerpt = _clip_excerpt(collapsed)
    if len(collapse_whitespace(excerpt)) < MIN_BODY_CHARS:
        return None
    return excerpt


def question_from_excerpt(excerpt: str) -> str:
    """Turn a chunk excerpt into a known-item question.

    The wording is fixed. The only variable text is the excerpt copied from
    the source chunk, so the same chunk always produces the same question.
    """
    cleaned = excerpt.strip()
    if not cleaned:
        raise KnownItemError("excerpt is empty")
    return f"Which passage contains the following text?\n\n{cleaned}"


def relevant_ids_for_chunk(chunk_id: int) -> tuple[int, ...]:
    """Return the relevant set for a known item.

    Even with 25% chunk overlap at boundaries, this evaluator uses a
    conservative singleton relevant set and does not add neighboring chunks.
    The source chunk is the only judged hit.
    """
    if not isinstance(chunk_id, int) or isinstance(chunk_id, bool) or chunk_id < 1:
        raise KnownItemError("chunk_id must be a positive integer")
    return (chunk_id,)


def known_item_from_chunk(chunk: CorpusChunk) -> KnownItem | None:
    """Build one known item, or ``None`` when the chunk is too short."""
    excerpt = excerpt_from_chunk(chunk.body)
    if excerpt is None:
        return None
    return KnownItem(
        corpus_id=int(chunk.corpus_id),
        chunk_id=int(chunk.chunk_id),
        document_id=int(chunk.document_id),
        question=question_from_excerpt(excerpt),
        excerpt=excerpt,
        relevant_chunk_ids=relevant_ids_for_chunk(int(chunk.chunk_id)),
    )


def generate_known_items(
    chunks: Sequence[CorpusChunk],
    *,
    limit: int | None = None,
) -> list[KnownItem]:
    """Generate known items in ``corpus_id``, ``chunk_id`` order.

    ``limit`` caps how many items are kept for each corpus after short
    chunks have been skipped. ``None`` keeps every eligible chunk.
    """
    if limit is not None and limit < 1:
        raise KnownItemError("limit must be at least 1")
    ordered = sorted(chunks, key=lambda chunk: (chunk.corpus_id, chunk.chunk_id))
    items: list[KnownItem] = []
    kept_for_corpus: dict[int, int] = {}
    for chunk in ordered:
        item = known_item_from_chunk(chunk)
        if item is None:
            continue
        count = kept_for_corpus.get(item.corpus_id, 0)
        if limit is not None and count >= limit:
            continue
        items.append(item)
        kept_for_corpus[item.corpus_id] = count + 1
    return items


def score_retrieval(
    item: KnownItem,
    retrieved_chunk_ids: Sequence[int],
    k: int,
) -> ItemScore:
    """Score one retrieval against the known relevant set.

    ``k`` is the dropoff ``keep_count``. Only the first ``k`` retrieved ids
    are counted. The relevant set is the known item; an empty relevant set
    is an error rather than a skipped query.
    """
    if k < 0:
        raise KnownItemError("k must be non-negative")
    relevant = tuple(int(chunk_id) for chunk_id in item.relevant_chunk_ids)
    if not relevant:
        raise KnownItemError("known item is missing a relevant chunk id")
    hits = tuple(int(chunk_id) for chunk_id in retrieved_chunk_ids[:k])
    overlap = set(hits).intersection(relevant)
    recall = len(overlap) / len(set(relevant))
    hit_rate = 1.0 if overlap else 0.0
    return ItemScore(
        corpus_id=item.corpus_id,
        chunk_id=item.chunk_id,
        question=item.question,
        k=k,
        retrieved_chunk_ids=hits,
        relevant_chunk_ids=relevant,
        recall_at_k=recall,
        hit_rate_at_k=hit_rate,
    )


def aggregate_by_corpus(scores: Sequence[ItemScore]) -> list[CorpusMetrics]:
    """Mean Recall@k and Hit Rate@k separately for each ``corpus_id``."""
    grouped: dict[int, list[ItemScore]] = {}
    for score in scores:
        grouped.setdefault(score.corpus_id, []).append(score)
    metrics: list[CorpusMetrics] = []
    for corpus_id in sorted(grouped):
        rows = grouped[corpus_id]
        n = len(rows)
        metrics.append(
            CorpusMetrics(
                corpus_id=corpus_id,
                queries_scored=n,
                mean_recall_at_k=sum(row.recall_at_k for row in rows) / n,
                mean_hit_rate_at_k=sum(row.hit_rate_at_k for row in rows) / n,
            )
        )
    return metrics


def item_score_to_dict(score: ItemScore) -> dict:
    return {
        "type": "query",
        "corpus_id": score.corpus_id,
        "chunk_id": score.chunk_id,
        "question": score.question,
        "k": score.k,
        "retrieved_chunk_ids": list(score.retrieved_chunk_ids),
        "relevant_chunk_ids": list(score.relevant_chunk_ids),
        "recall_at_k": score.recall_at_k,
        "hit_rate_at_k": score.hit_rate_at_k,
    }


def corpus_metrics_to_dict(metrics: CorpusMetrics) -> dict:
    return {
        "type": "corpus",
        "corpus_id": metrics.corpus_id,
        "queries_scored": metrics.queries_scored,
        "mean_recall_at_k": metrics.mean_recall_at_k,
        "mean_hit_rate_at_k": metrics.mean_hit_rate_at_k,
    }


def log_item_score(score: ItemScore, log_file: TextIO | None = None) -> None:
    """Log one query's Recall@k and Hit Rate@k, keyed by ``corpus_id``."""
    LOGGER.info(
        "corpus_id=%s chunk_id=%s k=%s recall_at_k=%.4f hit_rate_at_k=%.4f",
        score.corpus_id,
        score.chunk_id,
        score.k,
        score.recall_at_k,
        score.hit_rate_at_k,
    )
    if log_file is not None:
        log_file.write(json.dumps(item_score_to_dict(score), ensure_ascii=False) + "\n")


def log_corpus_metrics(
    metrics: CorpusMetrics, log_file: TextIO | None = None
) -> None:
    """Log the per-corpus means. Corpora are never collapsed into one line only."""
    LOGGER.info(
        "corpus_id=%s queries_scored=%s mean_recall_at_k=%.4f mean_hit_rate_at_k=%.4f",
        metrics.corpus_id,
        metrics.queries_scored,
        metrics.mean_recall_at_k,
        metrics.mean_hit_rate_at_k,
    )
    if log_file is not None:
        log_file.write(
            json.dumps(corpus_metrics_to_dict(metrics), ensure_ascii=False) + "\n"
        )


def evaluate_known_items(
    items: Sequence[KnownItem],
    retrieve_fn: RetrieveFn,
    *,
    log_file: TextIO | None = None,
) -> tuple[list[ItemScore], list[CorpusMetrics]]:
    """Retrieve and score every known item, then log metrics per corpus.

    ``retrieve_fn(question, corpus_id)`` must return a ``RetrieveResult``.
    Ranking stays inside ``retrieve``; this function only reads ``hits`` and
    ``keep_count``.
    """
    scores: list[ItemScore] = []
    for item in items:
        result = retrieve_fn(item.question, item.corpus_id)
        retrieved = tuple(hit.chunk_id for hit in result.hits)
        score = score_retrieval(item, retrieved, result.keep_count)
        log_item_score(score, log_file=log_file)
        scores.append(score)
    metrics = aggregate_by_corpus(scores)
    for row in metrics:
        log_corpus_metrics(row, log_file=log_file)
    return scores, metrics


def load_corpus_chunks(conn, corpus_id: int) -> list[CorpusChunk]:
    """Read chunk ids and bodies for one corpus. Vectors are not required."""
    if not isinstance(corpus_id, int) or isinstance(corpus_id, bool) or corpus_id < 1:
        raise KnownItemError("corpus_id must be a positive integer")
    mark = _param(conn)
    sql = (
        "SELECT chunks.id, chunks.document_id, chunks.body "
        "FROM chunks "
        "INNER JOIN documents ON documents.id = chunks.document_id "
        f"WHERE documents.corpus_id = {mark} "
        "ORDER BY chunks.id"
    )
    with conn.cursor() as cursor:
        cursor.execute(sql, (corpus_id,))
        rows = cursor.fetchall()
    chunks: list[CorpusChunk] = []
    for chunk_id, document_id, body in rows:
        chunks.append(
            CorpusChunk(
                corpus_id=corpus_id,
                chunk_id=int(chunk_id),
                document_id=int(document_id),
                body="" if body is None else str(body),
            )
        )
    return chunks


def _default_retrieve(
    question: str,
    corpus_id: int,
    *,
    encoder_root: Path | None = None,
) -> RetrieveResult:
    return retrieve(question, corpus_id, encoder_root=encoder_root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpusfit.known_item",
        description=(
            "Build synthetic known-item questions from stored chunks and "
            "score Recall@k and Hit Rate@k per corpus. k is the retrieval "
            "dropoff keep_count."
        ),
    )
    parser.add_argument(
        "--corpus-id",
        type=int,
        action="append",
        required=True,
        dest="corpus_ids",
        help="Corpus id to evaluate. Repeat to score several corpora separately.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum known items per corpus after short chunks are skipped.",
    )
    parser.add_argument(
        "--encoder-dir",
        type=Path,
        default=None,
        help="Directory that holds saved encoder .npz files",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Append query and per-corpus JSON lines to this file.",
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Print generated questions and exit without retrieval.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the evaluation summary as JSON.",
    )
    return parser


def _configure_logging() -> None:
    if LOGGER.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if str(_SERVICE_ROOT) not in sys.path:
        sys.path.insert(0, str(_SERVICE_ROOT))
    _configure_logging()
    corpus_ids = list(dict.fromkeys(args.corpus_ids))
    conn = None
    log_handle: TextIO | None = None
    try:
        conn = connect()
        chunks: list[CorpusChunk] = []
        for corpus_id in corpus_ids:
            loaded = load_corpus_chunks(conn, corpus_id)
            if not loaded:
                raise KnownItemError(f"corpus {corpus_id} has no chunks")
            chunks.extend(loaded)
        items = generate_known_items(chunks, limit=args.limit)
        if not items:
            raise KnownItemError("no chunk was long enough to form a known-item question")
        if args.generate_only:
            payload = [
                {
                    "corpus_id": item.corpus_id,
                    "chunk_id": item.chunk_id,
                    "document_id": item.document_id,
                    "relevant_chunk_ids": list(item.relevant_chunk_ids),
                    "question": item.question,
                }
                for item in items
            ]
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if args.log_file is not None:
            args.log_file.parent.mkdir(parents=True, exist_ok=True)
            log_handle = args.log_file.open("a", encoding="utf-8")

        def retrieve_fn(question: str, corpus_id: int) -> RetrieveResult:
            return _default_retrieve(
                question, corpus_id, encoder_root=args.encoder_dir
            )

        scores, metrics = evaluate_known_items(
            items, retrieve_fn, log_file=log_handle
        )
    except (KnownItemError, RetrieveError, IngestError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - unexpected IO/database failures
        print(f"error: known-item evaluation failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if log_handle is not None:
            log_handle.close()
        if conn is not None:
            conn.close()

    if args.json:
        print(
            json.dumps(
                {
                    "queries": [item_score_to_dict(score) for score in scores],
                    "corpora": [corpus_metrics_to_dict(row) for row in metrics],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    for row in metrics:
        print(
            f"corpus_id={row.corpus_id} queries_scored={row.queries_scored} "
            f"mean_recall_at_k={row.mean_recall_at_k:.4f} "
            f"mean_hit_rate_at_k={row.mean_hit_rate_at_k:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
