"""Per-user page usage that outlives the corpus it was spent on.

Usage is stored in ``page_usage`` under the same session and client-IP keys
the embedding job lock uses, so a new tab or an incognito window on the same
network shares one allowance. A record expires after 14 days without activity.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from corpusfit import BRITANNICA_CORPUS_ID
from corpusfit.ingest import (
    SESSION_CORPUS_MAX_AGE_HOURS,
    SESSION_CORPUS_TTL_DAYS,
    IngestError,
    _param,
    _safe_rollback,
    assert_mutable_corpus_id,
    connect,
    delete_session_corpus,
    ensure_document_page_count,
    is_protected_corpus_id,
    prune_expired_session_corpora,
)
from corpusfit.jobs import user_keys
from corpusfit.pages import PAGE_LIMIT, PageLimitError

logger = logging.getLogger(__name__)

PAGE_USAGE_TTL_DAYS = SESSION_CORPUS_TTL_DAYS
_TTL_SECONDS = int(SESSION_CORPUS_MAX_AGE_HOURS * 3600)

CREATE_PAGE_USAGE_SQL = (
    "CREATE TABLE IF NOT EXISTS page_usage ("
    "usage_key CHAR(64) CHARACTER SET ascii NOT NULL, "
    "pages_used INT UNSIGNED NOT NULL DEFAULT 0, "
    "last_activity DATETIME NOT NULL, "
    "PRIMARY KEY (usage_key), "
    "KEY page_usage_last_activity (last_activity)"
    ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci"
)

_write_lock = threading.RLock()
_table_ready = False
# Jobs whose stored pages are still provisional, keyed by usage key.
_active_jobs: dict[str, "PageUsageJob"] = {}


class CorpusAccessError(IngestError):
    """Raised when a session tries to clear a corpus it does not own."""


class CorpusNotFoundError(IngestError):
    """Raised when the corpus to clear no longer exists."""


@dataclass(frozen=True)
class PageUsage:
    used: int
    limit: int = PAGE_LIMIT
    corpus_ids: tuple[int, ...] = ()

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def to_dict(self) -> dict:
        return {
            "used": self.used,
            "limit": self.limit,
            "remaining": self.remaining,
            "ttl_days": PAGE_USAGE_TTL_DAYS,
            "corpus_ids": list(self.corpus_ids),
        }


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ensure_page_usage_table(conn) -> None:
    """Create ``page_usage`` when allowed, or confirm an admin already created it."""
    global _table_ready
    if _table_ready:
        return
    with conn.cursor() as cursor:
        try:
            cursor.execute(CREATE_PAGE_USAGE_SQL)
        except Exception:
            _safe_rollback(conn)
            try:
                cursor.execute("SELECT usage_key FROM page_usage LIMIT 1")
                cursor.fetchall()
            except Exception as exc:
                raise IngestError(
                    "the page_usage table is missing; run db_schema/page_usage.sql"
                ) from exc
    conn.commit()
    _table_ready = True


def session_corpus_pages(conn, session_id: str | None) -> dict[int, int]:
    """Return stored pages for each live corpus owned by ``session_id``, newest first."""
    if not session_id:
        return {}
    ensure_document_page_count(conn)
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT corpus.id, COALESCE(SUM(CASE WHEN documents.id IS NULL THEN 0 "
            "WHEN documents.page_count > 0 THEN documents.page_count "
            "ELSE CEIL(CHAR_LENGTH(TRIM(documents.markdown)) / 3000) END), 0) "
            "FROM corpus LEFT JOIN documents ON documents.corpus_id = corpus.id "
            f"WHERE corpus.session_id = {mark} AND corpus.id != {BRITANNICA_CORPUS_ID} "
            "AND (corpus.last_access IS NULL OR "
            f"corpus.last_access >= DATE_SUB(NOW(), INTERVAL {mark} SECOND)) "
            "GROUP BY corpus.id, corpus.last_access "
            "ORDER BY corpus.last_access DESC, corpus.id DESC",
            (session_id, _TTL_SECONDS),
        )
        rows = cursor.fetchall()
    conn.commit()
    return {
        int(corpus_id): int(pages or 0)
        for corpus_id, pages in rows
        if not is_protected_corpus_id(int(corpus_id))
    }


def _stored_usage(conn, keys: tuple[str, ...]) -> dict[str, int]:
    if not keys:
        return {}
    mark = _param(conn)
    hashed = [_hash_key(key) for key in keys]
    placeholders = ", ".join(mark for _ in hashed)
    with conn.cursor() as cursor:
        cursor.execute(
            f"SELECT usage_key, pages_used FROM page_usage WHERE usage_key IN ({placeholders}) "
            f"AND last_activity >= DATE_SUB(NOW(), INTERVAL {mark} SECOND)",
            (*hashed, _TTL_SECONDS),
        )
        rows = cursor.fetchall()
    conn.commit()
    return {
        (key.decode() if isinstance(key, (bytes, bytearray)) else str(key)): int(pages or 0)
        for key, pages in rows
    }


def _write_usage(conn, keys: tuple[str, ...], pages: int) -> None:
    mark = _param(conn)
    with conn.cursor() as cursor:
        cursor.execute(
            f"DELETE FROM page_usage WHERE last_activity < DATE_SUB(NOW(), INTERVAL {mark} SECOND)",
            (_TTL_SECONDS,),
        )
        for key in keys:
            cursor.execute(
                "INSERT INTO page_usage (usage_key, pages_used, last_activity) "
                f"VALUES ({mark}, {mark}, NOW()) "
                "ON DUPLICATE KEY UPDATE pages_used = GREATEST(pages_used, VALUES(pages_used)), "
                "last_activity = NOW()",
                (_hash_key(key), int(pages)),
            )
    conn.commit()


def _effective(conn, keys: tuple[str, ...], corpora: dict[int, int]) -> int:
    stored = _stored_usage(conn, keys)
    return max([sum(corpora.values()), *stored.values()])


def read_page_usage(conn, session_id: str | None, client_ip: str | None = None) -> PageUsage:
    """Return the user's consumed pages.

    While the session owns a live corpus, the record is refreshed so usage
    never expires before that corpus does.
    """
    keys = user_keys(session_id or None, client_ip)
    ensure_page_usage_table(conn)
    with _write_lock:
        corpora = session_corpus_pages(conn, session_id)
        running = next((_active_jobs[key] for key in keys if key in _active_jobs), None)
        if running is not None:
            stored = _stored_usage(conn, keys)
            return PageUsage(
                used=max([running.used_before, *stored.values()]), corpus_ids=tuple(corpora)
            )
        used = _effective(conn, keys, corpora)
        if corpora and used > 0:
            _write_usage(conn, keys, used)
    return PageUsage(used=used, corpus_ids=tuple(corpora))


def enforce_page_usage(used: int, new_pages: int, limit: int = PAGE_LIMIT) -> None:
    if used + new_pages > limit:
        remaining = max(0, limit - used)
        raise PageLimitError(
            f"these documents need {new_pages} pages, but only {remaining} of your "
            f"{limit}-page allowance remain ({used} already used)"
        )


def clear_session_corpora(
    conn,
    session_id: str,
    client_ip: str | None = None,
    *,
    corpus_id: int | None = None,
    encoder_dir: Path | None = None,
) -> tuple[list[int], PageUsage]:
    """Delete every corpus owned by ``session_id`` and keep its page usage."""
    if not session_id:
        raise CorpusAccessError("a session id is required to clear a collection")
    if corpus_id is not None:
        assert_mutable_corpus_id(corpus_id, action="cleared")
    ensure_page_usage_table(conn)
    prune_expired_session_corpora(conn, encoder_dir=encoder_dir)
    keys = user_keys(session_id, client_ip)
    with _write_lock:
        corpora = session_corpus_pages(conn, session_id)
        if corpus_id is not None and corpus_id not in corpora:
            mark = _param(conn)
            with conn.cursor() as cursor:
                cursor.execute(f"SELECT id FROM corpus WHERE id = {mark}", (corpus_id,))
                exists = cursor.fetchone()
            conn.commit()
            if exists:
                raise CorpusAccessError("this collection does not belong to the current session")
            raise CorpusNotFoundError(f"collection {corpus_id} was not found")
        used = _effective(conn, keys, corpora)
        if used > 0:
            _write_usage(conn, keys, used)
    cleared = [
        owned
        for owned in corpora
        if delete_session_corpus(conn, owned, session_id=session_id, encoder_dir=encoder_dir)
    ]
    return cleared, PageUsage(used=used)


class PageUsageJob:
    """Check and charge one embedding job against its user's page allowance."""

    def __init__(self, session_id: str, client_ip: str | None = None) -> None:
        self.session_id = session_id
        self.keys = user_keys(session_id, client_ip)
        self._before: dict[int, int] | None = None
        self.used_before = 0

    def enforce(self, new_pages: int) -> None:
        conn = connect()
        try:
            ensure_page_usage_table(conn)
            with _write_lock:
                before = session_corpus_pages(conn, self.session_id)
                self.used_before = _effective(conn, self.keys, before)
                enforce_page_usage(self.used_before, new_pages)
                if self.used_before > 0:
                    _write_usage(conn, self.keys, self.used_before)
                self._before = before
                for key in self.keys:
                    _active_jobs[key] = self
        finally:
            conn.close()

    def settle(self) -> int:
        """Charge the pages this job left stored and return that count."""
        if self._before is None:
            return 0
        before, self._before = self._before, None
        try:
            conn = connect()
            try:
                with _write_lock:
                    after = session_corpus_pages(conn, self.session_id)
                    charged = sum(
                        max(0, pages - before.get(cid, 0)) for cid, pages in after.items()
                    )
                    if charged > 0:
                        _write_usage(conn, self.keys, self.used_before + charged)
                    return charged
            finally:
                conn.close()
        finally:
            with _write_lock:
                for key in self.keys:
                    if _active_jobs.get(key) is self:
                        del _active_jobs[key]


_current_usage: ContextVar[PageUsageJob | None] = ContextVar("corpusfit_page_usage", default=None)


@contextmanager
def use_page_usage(job: PageUsageJob) -> Iterator[PageUsageJob]:
    """Apply ``job`` to the pipeline running on this thread and settle it afterwards."""
    handle = _current_usage.set(job)
    try:
        yield job
    finally:
        _current_usage.reset(handle)
        try:
            job.settle()
        except Exception:
            logger.exception("could not record page usage for an embedding job")


def check_page_usage(new_pages: int) -> None:
    """Reject ``new_pages`` when they exceed the current job's remaining allowance."""
    job = _current_usage.get()
    if job is not None:
        job.enforce(new_pages)
