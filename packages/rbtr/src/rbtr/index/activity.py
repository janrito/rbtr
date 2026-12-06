"""The work running now, and every event about it.

Long work (builds, embeds, gc, migrations) runs inside `Activity.track`,
named by the domain's `Work`, which status and notifications carry as it
is; the block records it as running and reports its start, progress and
end. Other
events (a build ready, an embedding ended, an indexing error, a ref due for
a rebuild) go through `Activity.report`. Each process builds one `Activity`
and chooses where events go: the daemon publishes them to its clients, the
CLI draws a bar, a test collects them.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from uuid import uuid4

from rbtr.domain.models import IndexResult, SnapshotCounts, SnapshotRef, Work
from rbtr.index import watcher
from rbtr.index.progress import EmbedOutcome, ProgressCallback


@dataclass(frozen=True)
class WorkProgress:
    """A piece of running work and its latest progress; `started_at` is monotonic.

    `Activity` keeps one per piece of work while it runs, and reports it
    as the work starts and each time it makes progress.
    """

    work: Work
    run_id: str
    started_at: float
    phase: str
    current: int = 0
    total: int = 0

    @property
    def elapsed_seconds(self) -> float:
        """Seconds since the work started."""
        return time.monotonic() - self.started_at


@dataclass(frozen=True)
class WorkEnded:
    """A piece of tracked work ended, however it ended."""

    work: Work


@dataclass(frozen=True)
class BuildReady:
    """A completed snapshot build, with its current counts and build result."""

    at: SnapshotRef
    counts: SnapshotCounts
    result: IndexResult


@dataclass(frozen=True)
class EmbeddingEnded:
    """An embedding run's final counts and finished/stood-aside/stopped outcome."""

    at: SnapshotRef
    counts: SnapshotCounts
    outcome: EmbedOutcome


@dataclass(frozen=True)
class IndexingError:
    """An indexing failure for one repository."""

    repo_path: str
    message: str


type ActivityEvent = (
    WorkProgress
    | WorkEnded
    | BuildReady
    | EmbeddingEnded
    | IndexingError
    | watcher.WatchedTarget
    | watcher.DirtyWorktree
)


def _ignore(_event: ActivityEvent) -> None:
    pass


class Activity:
    """The work running now, a record kept from the events it reports.

    Every method may be called from any thread. `report` receives events in
    the order they are made and must not block; the daemon's hands them to
    its event loop, so the loop must outlive every caller.
    """

    # `report`'s result is discarded, so any return type is accepted.
    def __init__(self, report: Callable[[ActivityEvent], object] = _ignore) -> None:
        self._report = report
        self._lock = threading.Lock()
        # Replaced whole under the lock, so a reader sees one state or the other.
        self._running: dict[str, WorkProgress] = {}
        self._idle_since = time.monotonic()

    def report(self, event: ActivityEvent) -> None:
        """Pass on an event that is not work's start, progress or end."""
        self._report(event)

    def running(self) -> list[WorkProgress]:
        """The work running now; empty when idle."""
        with self._lock:
            return list(self._running.values())

    def idle_seconds(self) -> float:
        """Seconds since the last work ended; 0 while any runs."""
        with self._lock:
            return 0.0 if self._running else time.monotonic() - self._idle_since

    @contextlib.contextmanager
    def track(self, work: Work, phase: str) -> Iterator[ProgressCallback]:
        """Record *work* as running for the block, reporting its start, its progress and its end.

        Yields the `(phase, current, total)` callback the work reports through.
        """
        run = WorkProgress(
            work=work, run_id=uuid4().hex[:8], started_at=time.monotonic(), phase=phase
        )
        self._set(run)
        try:
            yield lambda phase, current, total: self._set(
                replace(run, phase=phase, current=current, total=total)
            )
        finally:
            with self._lock:
                self._running = {k: v for k, v in self._running.items() if k != run.run_id}
                self._idle_since = time.monotonic()
            self._report(WorkEnded(work))

    def _set(self, run: WorkProgress) -> None:
        with self._lock:
            self._running = {**self._running, run.run_id: run}
        self._report(run)
