"""Keep watched repositories indexed using caller-supplied data and models."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import uuid4

import structlog

from rbtr.config import config
from rbtr.domain.models import (
    BuildWork,
    CollectWork,
    EmbedWork,
    IndexResult,
    MigrateWork,
    SnapshotCounts,
    SnapshotRef,
)
from rbtr.errors import BuildStopped, RbtrError
from rbtr.git import HEAD_REF, resolve_ref
from rbtr.index import watcher
from rbtr.index.build import build_index, drop_stale_worktree_shas
from rbtr.index.embed import embedded, embedding_batches, write_embedding_batch
from rbtr.index.embeddings import Embedder
from rbtr.index.index import Index
from rbtr.index.maintenance import run_maintenance
from rbtr.index.progress import EmbedOutcome, ProgressCallback, _noop_progress
from rbtr.logging import elapsed_ms

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class BuildJob:
    """Refs or snapshot SHAs selected for a build in one repository."""

    repo_path: str
    refs: tuple[str, ...]

    @property
    def work(self) -> BuildWork:
        """Building the first ref the build indexes."""
        return BuildWork(repo_path=self.repo_path, ref=self.refs[0])


@dataclass(frozen=True)
class EmbedJob:
    """A stored snapshot selected for embedding its chunks with missing vectors."""

    at: SnapshotRef

    @property
    def work(self) -> EmbedWork:
        """Embedding this snapshot's chunks, in the checkout containing it."""
        return EmbedWork(repo_path=self.at.repo.repo_path, ref=self.at.snapshot_sha)


@dataclass(frozen=True)
class CollectJob:
    """A gc, from a request or from maintenance; it concerns every repository."""

    @property
    def work(self) -> CollectWork:
        """Collecting garbage."""
        return CollectWork()


@dataclass(frozen=True)
class MigrateJob:
    """Migrating the project files the index left waiting; it concerns every repository."""

    @property
    def work(self) -> MigrateWork:
        """Migrating the index's files."""
        return MigrateWork()


type Job = BuildJob | EmbedJob | CollectJob | MigrateJob

type Track = Callable[
    [CollectJob | MigrateJob, str], contextlib.AbstractContextManager[ProgressCallback]
]
"""Shows *job* as running for a block, which reports its progress through the yielded callback."""


@contextlib.contextmanager
def untracked(_job: CollectJob | MigrateJob, _phase: str) -> Iterator[ProgressCallback]:
    """A `Track` that shows nothing."""
    yield _noop_progress


@dataclass(frozen=True)
class RunningJob[J: Job]:
    """Immutable progress for one piece of running work.

    `started_at` uses the monotonic clock. An active run may still be waiting
    for its execution resource, before native work starts.
    """

    job: J
    job_id: str
    started_at: float
    phase: str
    current: int = 0
    total: int = 0

    @property
    def elapsed_seconds(self) -> float:
        """Seconds since the work started."""
        return time.monotonic() - self.started_at


@dataclass(frozen=True)
class BuildReady:
    """Report a completed snapshot build with its current counts and build result."""

    at: SnapshotRef
    counts: SnapshotCounts
    result: IndexResult


@dataclass(frozen=True)
class EmbeddingEnded:
    """Report an embedding run's final counts and finished/stood-aside/stopped outcome."""

    at: SnapshotRef
    counts: SnapshotCounts
    outcome: EmbedOutcome


@dataclass(frozen=True)
class IndexingError:
    """Report an indexing failure for one repository to the output consumer."""

    repo_path: str
    message: str


@dataclass(frozen=True)
class WorkEnded:
    """Report the end of a tracked gc or migration, however it ended."""

    work: CollectJob | MigrateJob


type IndexerOutput = (
    RunningJob[Job]
    | BuildReady
    | EmbeddingEnded
    | IndexingError
    | WorkEnded
    | watcher.WatchedTarget
    | watcher.DirtyWorktree
)


class Indexer:
    """Build, embed, poll, maintain and migrate using caller-owned data, models and controls.

    Records every running job (`snapshot`) and reports its progress and end
    through `on_output`. Construct it on the loop that owns it. The caller
    awaits `migrate`, then starts `run`, `watch` and `maintain`, at most once
    each, on that loop. Stop through `request_shutdown`, not cancellation,
    and await every started operation before disposing of supplied
    resources.
    """

    def __init__(
        self,
        index: Index,
        *,
        embedder: Embedder | None,
        gpu_lock: asyncio.Lock,
        write_sem: asyncio.Semaphore,
        stop: threading.Event,
        on_output: Callable[[IndexerOutput], Awaitable[None]],
        idle_poll_interval: float | None = None,
        busy_poll_interval: float | None = None,
    ) -> None:
        """Configure shared resources and async output delivery.

        `embedder=None` selects builds only. Share `gpu_lock` and `write_sem` with
        other users of those resources. Poll intervals override central config.

        `on_output` is awaited on the owning loop after applying run-progress
        state; it must keep the loop responsive. Callback errors follow the
        failure handling of the operation that emitted the value.
        """
        self._index = index
        self._embedder = embedder
        self._gpu_lock = gpu_lock
        self._write_sem = write_sem
        self._stopping = stop
        self._on_output = on_output
        self._idle_poll_interval = (
            config.idle_poll_interval if idle_poll_interval is None else idle_poll_interval
        )
        self._busy_poll_interval = (
            config.busy_poll_interval if busy_poll_interval is None else busy_poll_interval
        )
        self._wake = asyncio.Event()
        self._stopped = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        self._state_lock = threading.Lock()
        # The work running now, by job id; replaced whole under the lock.
        # A gc can run beside an embed, which writes only between batches.
        self._running: dict[str, RunningJob[Job]] = {}
        self._failed_builds: frozenset[watcher.FailedBuild] = frozenset()
        self._idle_since = time.monotonic()

    def snapshot(self) -> list[RunningJob[Job]]:
        """Return the work running now, empty when idle, from any thread."""
        with self._state_lock:
            return list(self._running.values())

    def wake(self) -> None:
        """Signal reselection without waiting, from any thread; repeated wakes coalesce.

        Before `run` starts, its initial selection covers stored work.
        """
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._signal)

    def _signal(self) -> None:
        self._wake.set()
        if self._stopping.is_set():
            self._stopped.set()

    def request_shutdown(self) -> None:
        """Set the shared stop signal; thread-safe, non-blocking and idempotent."""
        self._stopping.set()
        self.wake()

    async def _pause(self, delay: float) -> None:
        if self._stopping.is_set():
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stopped.wait(), timeout=delay)

    async def _emit(self, output: IndexerOutput) -> None:
        """Apply progress for running work, then await the output callback."""
        if isinstance(output, RunningJob):
            with self._state_lock:
                if output.job_id in self._running:
                    self._running = {**self._running, output.job_id: output}
        await self._on_output(output)

    def _emit_native(self, output: IndexerOutput) -> None:
        """Submit output to the owning loop and block this thread until delivery finishes."""
        # asyncio requires its thread-safe entry point. The caller keeps
        # the loop alive until native producers and their output finish.
        sent = asyncio.run_coroutine_threadsafe(self._emit(output), self._loop)
        sent.result()

    def _backfill_head_watches(self, index: Index) -> None:
        """Seed a HEAD watch for each registered repo, retaining existing watches."""
        repos = index.repos()
        if not repos:
            return
        for repo in repos:
            with index.session(repo) as ws:
                ws.add_watched_refs([HEAD_REF])
        log.info("head_watch_backfill", repos=len(repos))

    def _run_build(self, run: RunningJob[BuildJob]) -> None:
        """Run one build on a native thread, reporting through its owning loop."""
        job = run.job
        index = self._index

        def report(phase: str, done: int, total: int) -> None:
            self._emit_native(replace(run, phase=phase, current=done, total=total))

        try:
            repo = index.register(job.repo_path)
            try:
                resolved = [
                    resolve_ref(job.repo_path, ref, max_untracked_files=config.max_untracked_files)
                    for ref in job.refs
                ]
            except RbtrError as exc:
                self._emit_native(IndexingError(job.repo_path, str(exc)))
                return

            for sha in resolved:
                result = build_index(
                    job.repo_path,
                    sha,
                    index,
                    on_progress=report,
                    stop=self._stopping,
                )
                counts = index.chunk_counts_for_snapshot(at=repo.at(sha))
                self._emit_native(BuildReady(repo.at(sha), counts, result))
                # Clean up stale worktree tree SHAs.  After a
                # worktree build, old tree SHAs from previous edits
                # linger in indexed_snapshots.  After a commit build,
                # the old worktree was built against the previous
                # HEAD's tree.  Either way, drop any tree-type SHA
                # that isn't the one we just built.
                drop_stale_worktree_shas(index, repo, keep=sha)
        except BuildStopped:
            log.info("build_stopped_shutdown", repo=job.repo_path)
        except Exception as exc:
            self._emit_native(IndexingError(job.repo_path, str(exc)))
            raise

    async def _run_embed_async(self, run: RunningJob[EmbedJob]) -> None:
        """Embed outstanding chunks with per-batch GPU and writer ownership."""
        job = run.job
        index = self._index
        embedder = self._embedder
        if embedder is None:
            return

        pending = await asyncio.to_thread(index.unembedded_chunk_ids, at=job.at)
        if not pending:
            return
        outstanding = len(pending)
        outcome = EmbedOutcome.FINISHED

        await self._emit(replace(run, phase="loading_model"))
        done = 0
        t0 = time.perf_counter()

        try:
            for page_ids in itertools.batched(pending, config.embedding_page_size, strict=False):
                page = await asyncio.to_thread(index.chunks_by_id, list(page_ids), at=job.at)
                for batch in embedding_batches(page):
                    try:
                        async with self._gpu_lock:
                            results = await asyncio.to_thread(
                                embedder.embed, batch["text"].to_list()
                            )
                    except (RuntimeError, ValueError):
                        # A shutdown aborts the batch in progress: no failure.
                        if self._stopping.is_set():
                            outcome = EmbedOutcome.STOPPED
                            log.info("embedding_stopped_shutdown", done=done, total=outstanding)
                            return
                        log.warning("embedding_batch_failed", exc_info=True)
                        continue
                    # Under `_write_sem` like every other write: gc
                    # compacts a project by copying its file and switching
                    # to the copy, so a batch that commits to the old file
                    # during the copy is lost.  gc waits one batch.
                    async with self._write_sem:
                        await asyncio.to_thread(
                            write_embedding_batch,
                            index,
                            job.at.repo,
                            embedded(batch, results),
                        )
                    done += len(batch)
                    await self._emit(
                        replace(run, phase="embedding", current=done, total=outstanding)
                    )
                    if self._stopping.is_set():
                        outcome = EmbedOutcome.STOPPED
                        log.info("embedding_stopped_shutdown", done=done, total=outstanding)
                        return
                    # Stand aside for a build: it wants the worker, which
                    # runs one job at a time, so only returning frees it.
                    if await asyncio.to_thread(
                        watcher.pending_builds, index, frozenset(self._failed_builds)
                    ):
                        outcome = EmbedOutcome.STOOD_ASIDE
                        log.info("embedding_preempted", done=done, total=outstanding)
                        return
        finally:
            if done == 0 and outcome is not EmbedOutcome.STOPPED:
                # Every batch was rejected by the model.  Without this the
                # run reports an end with nothing embedded and no reason,
                # and the worker picks the same job up again.
                log.warning("embedding_made_no_progress", total=outstanding)
            final = await asyncio.to_thread(index.chunk_counts_for_snapshot, at=job.at)
            await self._emit(EmbeddingEnded(job.at, final, outcome))
        log.info("embedded_chunks", done=done, total=outstanding, elapsed_ms=elapsed_ms(t0))

    def next_job(self) -> BuildJob | EmbedJob | None:
        """Return a due build, else a missing-vector job, else `None`.

        This synchronous query reads Git and stored data; call it off a UI loop.
        It selects without reserving work or changing active-run state. Builds
        suppressed after failure are excluded. Builds take priority; embedding
        chooses the most recently indexed incomplete snapshot across repositories
        and is considered only when an embedder was supplied.
        """
        index = self._index
        with self._state_lock:
            failed_builds = self._failed_builds
        for target in watcher.pending_builds(index, failed_builds):
            return BuildJob(repo_path=target.repo_path, refs=(target.snapshot_sha,))

        if self._embedder is None:
            return None

        # Embeds: the newest indexed snapshot with un-embedded chunks.
        to_embed = index.snapshots_to_embed()
        return EmbedJob(at=to_embed[0]) if to_embed else None

    def _set_active[J: Job](self, job: J, job_id: str, phase: str) -> RunningJob[J]:
        """Record *job* as running, from any thread, and return its immutable identity."""
        run = RunningJob(job=job, job_id=job_id, started_at=time.monotonic(), phase=phase)
        with self._state_lock:
            self._running = {**self._running, job_id: run}
        return run

    def _clear_active(self, job_id: str) -> None:
        """Record that the work *job_id* has ended, from any thread."""
        with self._state_lock:
            self._running = {k: v for k, v in self._running.items() if k != job_id}
        self._idle_since = time.monotonic()

    @contextlib.contextmanager
    def track(self, job: CollectJob | MigrateJob, phase: str) -> Iterator[ProgressCallback]:
        """Record *job* as running for the block, reporting progress and its end however it ends.

        Yields the `(phase, current, total)` callback.  Call it from a native
        thread while the owning loop runs.
        """
        run = self._set_active(job, uuid4().hex[:8], phase)
        try:
            self._emit_native(run)
            yield lambda phase, current, total: self._emit_native(
                replace(run, phase=phase, current=current, total=total)
            )
        finally:
            self._clear_active(run.job_id)
            self._emit_native(WorkEnded(job))

    async def migrate(self) -> None:
        """Migrate the project files the Index left waiting, under the writer semaphore; raises on failure."""
        if not self._index.migrating:
            return
        async with self._write_sem:
            await asyncio.to_thread(self._migrate)

    def _migrate(self) -> None:
        """Run the migration on a native thread, tracked as a `MigrateJob`."""
        with self.track(MigrateJob(), "migrating") as report:
            self._index.migrate(report)

    async def run(self) -> None:
        """Process jobs sequentially until stop, selecting immediately and after wakes.

        Seeds a HEAD watch for every registered repo first. Start `watch`
        separately to detect later Git changes. Job failures are logged and
        selection continues; failed build targets stay suppressed in this
        instance. Selection errors are raised to the caller.
        """
        async with self._write_sem:
            await asyncio.to_thread(self._backfill_head_watches, self._index)
        self._wake.set()
        while not self._stopping.is_set():
            await self._wake.wait()
            self._wake.clear()
            while not self._stopping.is_set():
                # Off the loop: `next_job` walks git per repo and
                # reads the embedding column.  Safe in a thread because
                # it only reads, and every store read goes through a
                # cursor of the reading thread's own (`Index`'s
                # class docstring).
                job = await asyncio.to_thread(self.next_job)
                if job is None:
                    break
                work = job.work
                job_ctx: dict[str, str] = {
                    "job_id": uuid4().hex[:8],
                    "repo": work.repo_path,
                    "job_kind": work.kind,
                    "ref": work.ref if isinstance(job, EmbedJob) else work.ref[:12],
                }
                # Bound for the job's lifetime; `to_thread` copies the
                # context, so build/embed logs in worker threads carry it.
                with structlog.contextvars.bound_contextvars(**job_ctx):
                    try:
                        if isinstance(job, EmbedJob):
                            await self._run_embed_async(
                                self._set_active(job, job_ctx["job_id"], "embedding")
                            )
                        else:
                            run = self._set_active(job, job_ctx["job_id"], "starting")
                            async with self._write_sem:
                                await asyncio.to_thread(self._run_build, run)
                    except Exception:
                        log.exception("job_failed", job=str(job))
                        if isinstance(job, BuildJob):
                            with self._state_lock:
                                self._failed_builds |= frozenset(
                                    watcher.FailedBuild(job.repo_path, sha) for sha in job.refs
                                )
                    finally:
                        self._clear_active(job_ctx["job_id"])

    def poll_interval(self) -> float:
        """Return the configured busy interval while work runs, else idle interval."""
        if self.snapshot():
            return self._busy_poll_interval
        return self._idle_poll_interval

    async def watch(self) -> None:
        """Poll Git at the current interval, report due targets and wake selection.

        Start `run` separately to perform the work. Poll/output errors are raised
        to the caller.
        """
        while not self._stopping.is_set():
            await self._pause(self.poll_interval())
            if self._stopping.is_set():
                break
            with structlog.contextvars.bound_contextvars(watch_cycle=uuid4().hex[:8]):
                for target in await asyncio.to_thread(
                    watcher.pending_builds, self._index, frozenset(self._failed_builds)
                ):
                    match target:
                        case watcher.WatchedTarget():
                            log.info(
                                "watched_ref_stale",
                                repo=target.repo_path,
                                ref=target.ref,
                                sha=target.snapshot_sha[:12],
                            )
                        case watcher.DirtyWorktree():
                            log.info(
                                "dirty_worktree",
                                repo=target.repo_path,
                                tree=target.snapshot_sha[:12],
                            )
                    await self._emit(target)
                    self._wake.set()

    async def maintain(self) -> None:
        """Retire eligible files periodically and run maintenance when idle.

        Retirement uses each idle-interval poll. Maintenance requires configured
        `maintenance_idle_s` without a job; later passes wait `maintenance_interval_s`
        after the previous pass. Both hold the writer semaphore, and a started
        pass finishes before stopping. A pass is tracked as a `CollectJob`;
        errors are raised to the caller.
        """
        last_pass: float | None = None
        while not self._stopping.is_set():
            await self._pause(self._idle_poll_interval)
            index = self._index
            if self._stopping.is_set():
                continue
            async with self._write_sem:
                if self._stopping.is_set():
                    return
                await asyncio.to_thread(index.retire_due)
            if self._stopping.is_set():
                return
            now = time.monotonic()
            idle = not self.snapshot()
            due = last_pass is None or now - last_pass >= config.maintenance_interval_s
            if idle and due and now - self._idle_since >= config.maintenance_idle_s:
                async with self._write_sem:
                    if self._stopping.is_set():
                        return
                    await asyncio.to_thread(self._maintain, index)
                last_pass = time.monotonic()

    def _maintain(self, index: Index) -> None:
        """Run a native maintenance pass, tracked as a `CollectJob`."""
        log.info("maintenance_started")
        with self.track(CollectJob(), "collecting") as report:
            run_maintenance(
                index,
                now=datetime.now(UTC),
                on_progress=lambda _repo_path, done, total: report("collecting", done, total),
            )
