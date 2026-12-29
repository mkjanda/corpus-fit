"""Find exact and near-duplicate chunks before they are embedded.

Each chunk is fingerprinted on the text it adds after the previous chunk of
the same document, so the chunker's intentional overlap is never counted as
duplication. Exact duplicates share a hash of their normalized words. Near
duplicates are found with MinHash over word shingles and confirmed by the
Jaccard similarity of those shingles.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from corpusfit.chunk import MarkdownChunk, iter_chunks
from corpusfit.jobs import check_cancelled

SHINGLE_SIZE = 3
MINHASH_PERMUTATIONS = 64
LSH_BANDS = 32
LSH_ROWS = MINHASH_PERMUTATIONS // LSH_BANDS
NEAR_DUPLICATE_THRESHOLD = 0.8
# A chunk whose shingles nearly all occur in a short run of neighboring
# chunks is a repeat that the chunker split at different boundaries.
CONTAINMENT_THRESHOLD = 0.9
MIN_NEAR_DUPLICATE_WORDS = 20
DUPLICATE_REJECT_RATIO = 0.5

_MAX_BUCKET = 8
_MAX_CANDIDATES = 16
_MAX_REACH = 6
_CANCEL_EVERY = 256

_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
_WORD_RE = re.compile(rf"[{_CJK}]|[^\W_{_CJK}]+")
_CJK_RE = re.compile(rf"[{_CJK}]")

_rng = np.random.default_rng(0xC0FFEE)
_MUL = (_rng.integers(1, 2**31, size=MINHASH_PERMUTATIONS, dtype=np.uint64) << np.uint64(1)) | np.uint64(1)
_ADD = _rng.integers(0, 2**32, size=MINHASH_PERMUTATIONS, dtype=np.uint64)
_MASK32 = np.uint64(0xFFFFFFFF)


def normalize_words(text: str) -> list[str]:
    """Return case-folded words with punctuation and whitespace removed."""
    return _WORD_RE.findall(unicodedata.normalize("NFKC", text).casefold())


def _digest(words: list[str], text: str) -> bytes:
    if words:
        joined = " ".join(words)
    else:
        joined = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.blake2b(joined.encode("utf-8", "surrogatepass"), digest_size=16).digest()


def normalized_hash(text: str) -> bytes:
    """Hash the normalized words of ``text``."""
    return _digest(normalize_words(text), text)


def _word_ids(words: list[str], cache: dict[str, int]) -> np.ndarray:
    values = []
    append = values.append
    get = cache.get
    for word in words:
        value = get(word)
        if value is None:
            value = zlib.crc32(word.encode("utf-8", "surrogatepass"))
            cache[word] = value
        append(value)
    return np.array(values, dtype=np.uint64)


def shingles(word_ids: np.ndarray, size: int = SHINGLE_SIZE) -> np.ndarray:
    """Return the sorted unique hashes of ``size``-word shingles."""
    count = len(word_ids) - size + 1
    if count <= 0:
        return np.empty(0, dtype=np.uint32)
    out = word_ids[:count].copy()
    with np.errstate(over="ignore"):
        for offset in range(1, size):
            out = (out * np.uint64(0x9E3779B97F4A7C15)) ^ word_ids[offset : offset + count]
        out ^= out >> np.uint64(29)
        out *= np.uint64(0xBF58476D1CE4E5B9)
        out ^= out >> np.uint64(32)
    return np.unique((out & _MASK32).astype(np.uint32))


def minhash(shingle_ids: np.ndarray) -> np.ndarray:
    """Return the MinHash signature of a shingle set."""
    signature = np.full(MINHASH_PERMUTATIONS, 0xFFFFFFFF, dtype=np.uint64)
    for start in range(0, len(shingle_ids), 4096):
        block = shingle_ids[start : start + 4096, None].astype(np.uint64)
        with np.errstate(over="ignore"):
            hashed = (block * _MUL + _ADD) & _MASK32
        np.minimum(signature, hashed.min(axis=0), out=signature)
    return signature.astype(np.uint32)


def _bands(signature: np.ndarray) -> list[int]:
    return signature.view(np.uint64).tolist()


def _intersection(a: np.ndarray, b: np.ndarray) -> int:
    if not len(a) or not len(b):
        return 0
    positions = np.searchsorted(b, a)
    positions = np.minimum(positions, len(b) - 1)
    return int(np.count_nonzero(b[positions] == a))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    shared = _intersection(a, b)
    union = len(a) + len(b) - shared
    return shared / union if union else 0.0


class _Index:
    """Exact-hash and MinHash LSH lookup over kept fingerprints."""

    def __init__(self) -> None:
        self.exact: set[bytes] = set()
        self.sets: list[np.ndarray] = []
        self.buckets: list[dict[int, int | list[int]]] = [{} for _ in range(LSH_BANDS)]
        self.previous: list[int] = []
        self.following: list[int] = []

    def add(self, digest: bytes, signature: np.ndarray | None, shingle_set: np.ndarray | None,
            previous: int = -1) -> int:
        self.exact.add(digest)
        if signature is None or shingle_set is None:
            return -1
        entry = len(self.sets)
        self.sets.append(shingle_set)
        self.previous.append(previous)
        self.following.append(-1)
        if previous >= 0:
            self.following[previous] = entry
        for table, key in zip(self.buckets, _bands(signature)):
            bucket = table.get(key)
            if bucket is None:
                table[key] = entry
            elif isinstance(bucket, int):
                table[key] = [bucket, entry]
            elif len(bucket) < _MAX_BUCKET:
                bucket.append(entry)
        return entry

    def candidates(self, signature: np.ndarray) -> list[int]:
        votes: dict[int, int] = {}
        for table, key in zip(self.buckets, _bands(signature)):
            bucket = table.get(key)
            if bucket is None:
                continue
            if isinstance(bucket, int):
                votes[bucket] = votes.get(bucket, 0) + 1
            else:
                for entry in bucket:
                    votes[entry] = votes.get(entry, 0) + 1
        if len(votes) <= _MAX_CANDIDATES:
            return list(votes)
        return sorted(votes, key=votes.__getitem__, reverse=True)[:_MAX_CANDIDATES]

    def find_near(self, signature: np.ndarray, shingle_set: np.ndarray, *, neighbors: bool) -> int:
        for entry in self.candidates(signature):
            other = self.sets[entry]
            shared = _intersection(shingle_set, other)
            if not shared:
                continue
            union = len(shingle_set) + len(other) - shared
            if shared / union >= NEAR_DUPLICATE_THRESHOLD:
                return entry
            if neighbors and self._contained(entry, shingle_set):
                return entry
        return -1

    def _contained(self, entry: int, shingle_set: np.ndarray) -> bool:
        covered = np.zeros(len(shingle_set), dtype=bool)
        # Widen the run when the stored chunks are smaller than this one.
        reach = max(1, min(_MAX_REACH, -(-len(shingle_set) // max(1, len(self.sets[entry])))))
        members = [entry]
        for links in (self.previous, self.following):
            member = links[entry]
            for _ in range(reach):
                if member < 0:
                    break
                members.append(member)
                member = links[member]
        for member in members:
            part = self.sets[member]
            positions = np.minimum(np.searchsorted(part, shingle_set), len(part) - 1)
            covered |= part[positions] == shingle_set
        return float(covered.mean()) >= CONTAINMENT_THRESHOLD


@dataclass(frozen=True)
class DuplicateReport:
    total_chunks: int = 0
    exact_chunks: int = 0
    near_chunks: int = 0
    skipped_documents: int = 0

    @property
    def removed_chunks(self) -> int:
        return self.exact_chunks + self.near_chunks

    @property
    def ratio(self) -> float:
        return self.removed_chunks / self.total_chunks if self.total_chunks else 0.0

    @property
    def rejected(self) -> bool:
        return self.ratio > DUPLICATE_REJECT_RATIO

    def to_dict(self) -> dict[str, object]:
        return {
            "total_chunks": self.total_chunks,
            "removed_chunks": self.removed_chunks,
            "exact_chunks": self.exact_chunks,
            "near_chunks": self.near_chunks,
            "skipped_documents": self.skipped_documents,
            "ratio": round(self.ratio, 4),
            "reject_ratio": DUPLICATE_REJECT_RATIO,
        }

    def summary(self) -> str:
        if not self.removed_chunks:
            return f"No duplicate chunks found in {self.total_chunks:,} chunks."
        return (
            f"Removed {self.removed_chunks:,} of {self.total_chunks:,} chunks "
            f"({self.ratio:.0%}) as duplicates before embedding: "
            f"{self.exact_chunks:,} exact, {self.near_chunks:,} near."
        )

    def rejection_message(self) -> str:
        return (
            f"Upload rejected: {self.removed_chunks:,} of {self.total_chunks:,} chunks "
            f"({self.ratio:.0%}) are duplicates of content in this upload or collection "
            f"({self.exact_chunks:,} exact, {self.near_chunks:,} near). "
            f"Uploads with more than {DUPLICATE_REJECT_RATIO:.0%} duplicate chunks are not embedded."
        )


@dataclass
class DocumentPlan:
    chunk_count: int = 0
    skipped: set[int] = field(default_factory=set)

    @property
    def fully_duplicate(self) -> bool:
        return self.chunk_count > 0 and len(self.skipped) == self.chunk_count

    def keep(self, chunks: Iterable[MarkdownChunk]) -> Iterator[MarkdownChunk]:
        skipped = self.skipped
        return (chunk for chunk in chunks if chunk.index not in skipped)


def _is_word_char(char: str) -> bool:
    return char.isalnum() and not _CJK_RE.match(char)


def _word_boundary(body: str, offset: int, following: str = "") -> int:
    """Move ``offset`` back to the start of a word the chunker split."""
    after = body[offset] if offset < len(body) else following
    if not after or not _is_word_char(after):
        return offset
    while offset > 0 and _is_word_char(body[offset - 1]):
        offset -= 1
    return offset


def unique_span(body: str, start_char: int, previous_end: int, following: str = "") -> str:
    """Return the part of a chunk body that follows the previous chunk.

    ``following`` is the character right after the chunk. Both ends sit on
    word boundaries, so a word split by the chunker belongs to one span.
    """
    begin = _word_boundary(body, previous_end - start_char) if previous_end > start_char else 0
    finish = _word_boundary(body, len(body), following) if following else len(body)
    return body[begin:finish]


def _tail(context: list[str], words: list[str]) -> list[str]:
    keep = SHINGLE_SIZE - 1
    return words[-keep:] if len(words) >= keep else (context + words)[-keep:]


class DuplicateDetector:
    """Track kept content for one collection and plan which new chunks to skip."""

    def __init__(self) -> None:
        self._chunks = _Index()
        self._documents = _Index()
        self._cache: dict[str, int] = {}
        self._total = 0
        self._exact = 0
        self._near = 0
        self._skipped_documents = 0

    def _near_fingerprint(self, words: list[str], context: list[str] | None = None):
        if len(words) < MIN_NEAR_DUPLICATE_WORDS:
            return None, None
        # ``context`` restores the shingles that cross the chunk boundary.
        source = context + words if context else words
        shingle_set = shingles(_word_ids(source, self._cache))
        return minhash(shingle_set), shingle_set

    def _index_document(self, text: str) -> None:
        words = normalize_words(text)
        digest = _digest(words, text)
        if digest not in self._documents.exact:
            self._documents.add(digest, *self._near_fingerprint(words))

    def add_stored_document(self, chunks: Iterable[tuple[str, int | None, int | None]]) -> None:
        """Index an already stored document given ``(body, start_char, end_char)`` rows."""
        previous_end = 0
        previous_entry = -1
        spans: list[str] = []
        contiguous = True
        context: list[str] = []
        rows = iter(chunks)
        current = next(rows, None)
        count = 0
        while current is not None:
            upcoming = next(rows, None)
            body, start, end = current
            current = upcoming
            if count % _CANCEL_EVERY == 0:
                check_cancelled()
            count += 1
            if start is None or end is None:
                span = body
                contiguous = False
            else:
                if start > previous_end:
                    contiguous = False
                    previous_entry = -1
                    context = []
                following = ""
                if upcoming is not None and upcoming[1] is not None and upcoming[1] <= end:
                    following = upcoming[0][end - upcoming[1] : end - upcoming[1] + 1]
                span = unique_span(body, start, previous_end, following)
                previous_end = max(previous_end, end)
            if contiguous:
                spans.append(span)
            words = normalize_words(span)
            digest = _digest(words, span)
            if digest in self._chunks.exact:
                previous_entry = -1
            else:
                previous_entry = self._chunks.add(
                    digest, *self._near_fingerprint(words, context), previous_entry
                )
            context = _tail(context, words)
        if contiguous and spans:
            self._index_document("".join(spans))

    def plan_document(
        self,
        markdown: str,
        document_type: str | None = None,
        max_tokens: int | None = None,
    ) -> DocumentPlan:
        """Decide which chunks of one new document duplicate kept content."""
        plan = DocumentPlan()
        check_cancelled()
        document_words = normalize_words(markdown)
        doc_digest = _digest(document_words, markdown)
        doc_signature = doc_set = None
        matched_document = None
        exact_document = doc_digest in self._documents.exact
        if not exact_document:
            doc_signature, doc_set = self._near_fingerprint(document_words)
            if doc_signature is not None:
                entry = self._documents.find_near(doc_signature, doc_set, neighbors=False)
                if entry >= 0:
                    matched_document = self._documents.sets[entry]

        previous_end = 0
        previous_entry = -1
        context: list[str] = []
        for chunk in iter_chunks(markdown, max_tokens=max_tokens, document_type=document_type):
            if chunk.index % _CANCEL_EVERY == 0:
                check_cancelled()
            plan.chunk_count += 1
            if exact_document:
                plan.skipped.add(chunk.index)
                self._exact += 1
                continue
            span = unique_span(
                chunk.body, chunk.start_char, previous_end, markdown[chunk.end_char : chunk.end_char + 1]
            )
            previous_end = chunk.end_char
            words = normalize_words(span)
            digest = _digest(words, span)
            before = context
            context = _tail(context, words)
            kind = None
            signature = shingle_set = None
            if not span.strip():
                previous_entry = -1
                continue
            if digest in self._chunks.exact:
                kind = "exact"
            else:
                signature, shingle_set = self._near_fingerprint(words, before)
                if signature is not None:
                    if matched_document is not None and (
                        _intersection(shingle_set, matched_document) / len(shingle_set)
                        >= CONTAINMENT_THRESHOLD
                    ):
                        kind = "near"
                    elif self._chunks.find_near(signature, shingle_set, neighbors=True) >= 0:
                        kind = "near"
            if kind is not None:
                plan.skipped.add(chunk.index)
                if kind == "exact":
                    self._exact += 1
                else:
                    self._near += 1
                previous_entry = -1
                continue
            previous_entry = self._chunks.add(digest, signature, shingle_set, previous_entry)

        self._total += plan.chunk_count
        if plan.fully_duplicate:
            self._skipped_documents += 1
        elif plan.chunk_count and not plan.skipped:
            self._documents.add(doc_digest, doc_signature, doc_set)
        return plan

    def report(self) -> DuplicateReport:
        return DuplicateReport(self._total, self._exact, self._near, self._skipped_documents)
