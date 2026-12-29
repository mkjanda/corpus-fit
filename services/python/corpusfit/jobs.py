"""Cancellation and per-user locking for embedding jobs."""

from __future__ import annotations

import ipaddress
import logging
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Iterator

from corpusfit.envfile import env_setting

logger = logging.getLogger(__name__)

DEFAULT_CANCEL_GRACE_SECONDS = 3.0
DEFAULT_JOB_LEASE_SECONDS = 60.0

JOB_IN_PROGRESS_MESSAGE = (
    "Another embedding job is already running for this browser session or network. "
    "Wait for it to finish, or close the tab running it, and then try again."
)


class JobCancelled(Exception):
    """Raised inside an embedding job once its client has gone away."""


def _seconds_setting(name: str, default: float, *, minimum: float) -> float:
    raw = env_setting(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    if value != value or value < minimum or value == float("inf"):
        return default
    return value


def cancel_grace_seconds() -> float:
    return _seconds_setting(
        "CORPUSFIT_CANCEL_GRACE_SECONDS", DEFAULT_CANCEL_GRACE_SECONDS, minimum=0.0
    )


def job_lease_seconds() -> float:
    return _seconds_setting(
        "CORPUSFIT_JOB_LEASE_SECONDS", DEFAULT_JOB_LEASE_SECONDS, minimum=1.0
    )


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise JobCancelled("embedding job cancelled")

    def wait(self, seconds: float) -> None:
        if self._event.wait(seconds):
            raise JobCancelled("embedding job cancelled")


_current_token: ContextVar[CancelToken | None] = ContextVar(
    "corpusfit_cancel_token", default=None
)


@contextmanager
def use_cancel_token(token: CancelToken) -> Iterator[CancelToken]:
    handle = _current_token.set(token)
    try:
        yield token
    finally:
        _current_token.reset(handle)


def check_cancelled() -> None:
    """Raise ``JobCancelled`` when the current thread's job was cancelled."""
    token = _current_token.get()
    if token is not None:
        token.check()


def cancellable_sleep(seconds: float, sleep_fn: Callable[[float], None] = time.sleep) -> None:
    token = _current_token.get()
    if token is not None and sleep_fn is time.sleep:
        token.wait(seconds)
        return
    sleep_fn(seconds)
    check_cancelled()


def client_ip_key(raw: str | None) -> str | None:
    """Normalize a client IP for locking. IPv6 addresses share one key per /64."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        if address.is_loopback:
            return "127.0.0.1"
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return str(address)


def is_loopback(raw: str | None) -> bool:
    try:
        address = ipaddress.ip_address((raw or "").strip())
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def user_keys(session_id: str | None, client_ip: str | None = None) -> tuple[str, ...]:
    """Return the session and client-IP keys that identify one user."""
    keys = [] if session_id is None else [f"session:{session_id}"]
    ip_key = client_ip_key(client_ip)
    if ip_key:
        keys.append(f"ip:{ip_key}")
    return tuple(keys)


@dataclass(eq=False)
class EmbeddingJob:
    keys: tuple[str, ...]
    expires_at: float
    token: CancelToken = field(default_factory=CancelToken)
    finished: threading.Event = field(default_factory=threading.Event)
    _grace_timer: threading.Timer | None = None

    def schedule_cancel(self, grace_s: float) -> None:
        if self.finished.is_set() or self._grace_timer is not None:
            return
        if grace_s <= 0:
            self.token.cancel()
            return
        timer = threading.Timer(grace_s, self._cancel_if_running)
        timer.daemon = True
        self._grace_timer = timer
        timer.start()

    def _cancel_if_running(self) -> None:
        if not self.finished.is_set():
            logger.info("cancelling embedding job after client disconnect")
            self.token.cancel()


class JobRegistry:
    """Hold at most one leased embedding job per session and per client IP."""

    def __init__(
        self,
        lease_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lease_seconds = lease_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._jobs: dict[str, EmbeddingJob] = {}

    def lease_seconds(self) -> float:
        return self._lease_seconds if self._lease_seconds is not None else job_lease_seconds()

    def acquire(self, session_id: str, client_ip: str | None = None) -> EmbeddingJob | None:
        keys = user_keys(session_id, client_ip)
        with self._lock:
            now = self._clock()
            for key in keys:
                holder = self._jobs.get(key)
                if holder is None:
                    continue
                if holder.expires_at > now:
                    return None
                self._evict(holder)
            job = EmbeddingJob(keys=keys, expires_at=now + self.lease_seconds())
            for key in keys:
                self._jobs[key] = job
            return job

    def _evict(self, job: EmbeddingJob) -> None:
        job.token.cancel()
        for key in job.keys:
            if self._jobs.get(key) is job:
                del self._jobs[key]

    def renew(self, job: EmbeddingJob) -> bool:
        with self._lock:
            if job.finished.is_set() or any(self._jobs.get(key) is not job for key in job.keys):
                return False
            job.expires_at = self._clock() + self.lease_seconds()
            return True

    def release(self, job: EmbeddingJob) -> None:
        with self._lock:
            job.finished.set()
            if job._grace_timer is not None:
                job._grace_timer.cancel()
            for key in job.keys:
                if self._jobs.get(key) is job:
                    del self._jobs[key]

    def start_renewal(self, job: EmbeddingJob, worker: threading.Thread) -> None:
        """Renew the lease while ``worker`` lives; release it if the worker died."""
        interval = max(0.05, self.lease_seconds() / 4)

        def _loop() -> None:
            while not job.finished.wait(interval):
                if not worker.is_alive():
                    self.release(job)
                    return
                if not self.renew(job):
                    return

        threading.Thread(target=_loop, daemon=True, name="corpusfit-job-lease").start()

    def active_count(self) -> int:
        with self._lock:
            now = self._clock()
            return len({job for job in self._jobs.values() if job.expires_at > now})


job_registry = JobRegistry()
