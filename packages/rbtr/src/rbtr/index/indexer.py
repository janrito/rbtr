"""Keep watched repositories indexed using caller-supplied data and models."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import threading
import time
from datetime import UTC, datetime
from uuid import uuid4

import structlog

from rbtr.config import config
from rbtr.domain.models import BuildWork, CollectWork, EmbedWork, MigrateWork
from rbtr.errors import BuildStopped, RbtrError, RepoNotFoundError
from rbtr.git import HEAD_REF, resolve_ref
from rbtr.index import watcher
from rbtr.index.activity import Activity, BuildReady, EmbeddingEnded, IndexingError
from rbtr.index.build import build_index, drop_stale_worktree_shas
from rbtr.index.embed import embedded, embedding_batches, write_embedding_batch
from rbtr.index.embeddings import Embedder
from rbtr.index.index import Index
from rbtr.index.maintenance import run_maintenance
from rbtr.index.progress import EmbedOutcome, ProgressCallback
from rbtr.logging import elapsed_ms

log = structlog.get_logger(__name__)


class Indexer:
    """Build, embed, poll, maintain and migrate using caller-owned data, models and controls.

    Runs every job inside `activity.track`, and reports its other events
    through `activity.report`. Construct it on the loop that owns it. The caller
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
        activity: Activity,
        idle_poll_interval: float | None = None,
        busy_poll_interval: float | None = None,
    ) -> None:
        """Configure shared resources and where activity is recorded.

        `embedder=None` selects builds only. Share `gpu_lock` and `write_sem` with
        other users of those resources, and `activity` with other work that
        reports. Poll intervals override central config.
        """
        self._index = index
        self._embedder = embedder
        self._gpu_lock = gpu_lock
        self._write_sem = write_sem
        self._stopping = stop
        self._activity = activity
        self._idle_poll_interval = (
            config.idle_poll_interval if idle_poll_interval is None else idle_poll_interval
        )
        self._busy_poll_interval = (
            config.busy_poll_interval if busy_poll_interval is None else busy_poll_interval
        )
        self._wake = asyncio.Event()
        # Set when a wake asks the watcher to poll before its interval ends.
        self._poll_now = asyncio.Event()
        self._stopped = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        self._state_lock = threading.Lock()
        self._failed_builds: frozenset[watcher.FailedBuild] = frozenset()
        # What the watcher's last poll found due; replaced whole, under the lock.
        self._due_builds: tuple[watcher.WatchedTarget | watcher.DirtyWorktree, ...] = ()

    def wake(self) -> None:
        """Ask the watcher to poll and selection to look again, from any thread; wakes coalesce.

        Before `run` starts, its initial selection covers stored work.
        """
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._signal)

    def _signal(self) -> None:
        self._wake.set()
        self._poll_now.set()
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

    async def _pause_until_poll(self, delay: float) -> None:
        """Wait *delay* seconds, or less when a wake (or stop) asks the watcher to poll."""
        if self._poll_now.is_set():
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._poll_now.wait(), timeout=delay)

    def _backfill_head_watches(self, index: Index) -> None:
        """Seed a HEAD watch for each registered repo, retaining existing watches."""
        repos = index.repos()
        if not repos:
            return
        for repo in repos:
            with index.session(repo) as ws:
                ws.add_watched_refs([HEAD_REF])
        log.info("head_watch_backfill", repos=len(repos))

    def _run_build(self, work: BuildWork, progress: ProgressCallback) -> None:
        """Run one build on a native thread, reporting its progress through *progress*."""
        index = self._index
        try:
            repo = index.register(work.repo_path)
            try:
                sha = resolve_ref(
                    work.repo_path, work.ref, max_untracked_files=config.max_untracked_files
                )
            except RbtrError as exc:
                self._activity.report(IndexingError(work.repo_path, str(exc)))
                return
            result = build_index(
                work.repo_path, sha, index, on_progress=progress, stop=self._stopping
            )
            counts = index.chunk_counts_for_snapshot(at=repo.at(sha))
            self._activity.report(BuildReady(repo.at(sha), counts, result))
            # Clean up stale worktree tree SHAs.  After a
            # worktree build, old tree SHAs from previous edits
            # linger in indexed_snapshots.  After a commit build,
            # the old worktree was built against the previous
            # HEAD's tree.  Either way, drop any tree-type SHA
            # that isn't the one we just built.
            drop_stale_worktree_shas(index, repo, keep=sha)
        except BuildStopped:
            log.info("build_stopped_shutdown", repo=work.repo_path)
        except Exception as exc:
            self._activity.report(IndexingError(work.repo_path, str(exc)))
            raise

    async def _run_embed_async(self, work: EmbedWork, progress: ProgressCallback) -> None:
        """Embed outstanding chunks with per-batch GPU and writer ownership."""
        index = self._index
        embedder = self._embedder
        if embedder is None:
            return
        # From the registry copy, in memory: a repo forgotten since the
        # work was selected raises `RepoNotFoundError`, failing the job.
        at = index.repo(work.repo_path).at(work.ref)

        pending = await asyncio.to_thread(index.unembedded_chunk_ids, at=at)
        if not pending:
            return
        outstanding = len(pending)
        outcome = EmbedOutcome.FINISHED

        progress("loading_model", 0, 0)
        done = 0
        t0 = time.perf_counter()

        try:
            for page_ids in itertools.batched(pending, config.embedding_page_size, strict=False):
                page = await asyncio.to_thread(index.chunks_by_id, list(page_ids), at=at)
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
                            at.repo,
                            embedded(batch, results),
                        )
                    done += len(batch)
                    progress("embedding", done, outstanding)
                    if self._stopping.is_set():
                        outcome = EmbedOutcome.STOPPED
                        log.info("embedding_stopped_shutdown", done=done, total=outstanding)
                        return
                    # Stand aside for a build the watcher found: the worker
                    # runs one job at a time, so only returning frees it.
                    if self._due_builds and await asyncio.to_thread(self._due_build) is not None:
                        outcome = EmbedOutcome.STOOD_ASIDE
                        log.info("embedding_preempted", done=done, total=outstanding)
                        return
        finally:
            if done == 0 and outcome is not EmbedOutcome.STOPPED:
                # Every batch was rejected by the model.  Without this the
                # run reports an end with nothing embedded and no reason,
                # and the worker picks the same job up again.
                log.warning("embedding_made_no_progress", total=outstanding)
            final = await asyncio.to_thread(index.chunk_counts_for_snapshot, at=at)
            self._activity.report(EmbeddingEnded(at, final, outcome))
        log.info("embedded_chunks", done=done, total=outstanding, elapsed_ms=elapsed_ms(t0))

    def _due_build(self) -> BuildWork | None:
        """Return the first build the watcher's last poll found that is still due, else `None`.

        Reads stored data, not Git; call it off a UI loop. Skips builds that
        failed in this instance, repositories forgotten since the poll, and
        snapshots indexed since it.
        """
        index = self._index
        with self._state_lock:
            due, failed = self._due_builds, self._failed_builds
        for target in due:
            if watcher.FailedBuild(target.repo_path, target.snapshot_sha) in failed:
                continue
            try:
                repo = index.repo(target.repo_path)
            except RepoNotFoundError:
                continue
            if not index.has_indexed(at=repo.at(target.snapshot_sha)):
                return BuildWork(repo_path=target.repo_path, ref=target.snapshot_sha)
        return None

    def next_work(self) -> BuildWork | EmbedWork | None:
        """Return a due build, else an embed of a snapshot missing vectors, else `None`.

        This synchronous query reads stored data; call it off a UI loop. It
        selects without reserving work or changing active-run state. Builds
        come from the watcher's last poll (`poll`) and take priority; embedding
        chooses the most recently indexed incomplete snapshot across
        repositories and is considered only when an embedder was supplied.
        """
        if (build := self._due_build()) is not None:
            return build

        index = self._index
        if self._embedder is None:
            return None

        # Embeds: the newest indexed snapshot with un-embedded chunks.
        to_embed = index.snapshots_to_embed()
        if not to_embed:
            return None
        return EmbedWork(repo_path=to_embed[0].repo.repo_path, ref=to_embed[0].snapshot_sha)

    async def migrate(self) -> None:
        """Migrate the project files the Index left waiting, under the writer semaphore; raises on failure."""
        if not self._index.migrating:
            return
        async with self._write_sem:
            await asyncio.to_thread(self._migrate)

    def _migrate(self) -> None:
        """Run the migration on a native thread, tracked as `MigrateWork`."""
        with self._activity.track(MigrateWork(), "migrating") as progress:
            self._index.migrate(progress)

    async def run(self) -> None:
        """Process jobs sequentially until stop, selecting immediately and after wakes.

        Seeds a HEAD watch for every registered repo, then wakes, which asks
        `watch` to poll at once. Start `watch` beside it: builds are found only
        by its polls. Failed work is logged and selection continues; failed
        build targets stay suppressed in this instance. Selection errors are
        raised to the caller.
        """
        async with self._write_sem:
            await asyncio.to_thread(self._backfill_head_watches, self._index)
        self._signal()
        while not self._stopping.is_set():
            await self._wake.wait()
            self._wake.clear()
            while not self._stopping.is_set():
                # Off the loop: `next_work` reads stored data.  Safe in a
                # thread because it only reads, and every store read goes
                # through a cursor of the reading thread's own (`Index`'s
                # class docstring).
                work = await asyncio.to_thread(self.next_work)
                if work is None:
                    break
                job_ctx: dict[str, str] = {
                    "job_id": uuid4().hex[:8],
                    "repo": work.repo_path,
                    "job_kind": work.kind,
                    "ref": work.ref if isinstance(work, EmbedWork) else work.ref[:12],
                }
                # Bound for the job's lifetime; `to_thread` copies the
                # context, so build/embed logs in worker threads carry it.
                with structlog.contextvars.bound_contextvars(**job_ctx):
                    try:
                        if isinstance(work, EmbedWork):
                            with self._activity.track(work, "embedding") as progress:
                                await self._run_embed_async(work, progress)
                        else:
                            with self._activity.track(work, "starting") as progress:
                                async with self._write_sem:
                                    await asyncio.to_thread(self._run_build, work, progress)
                    except Exception:
                        log.exception("job_failed", job=str(work))
                        if isinstance(work, BuildWork):
                            with self._state_lock:
                                self._failed_builds |= frozenset(
                                    {watcher.FailedBuild(work.repo_path, work.ref)}
                                )

    def poll_interval(self) -> float:
        """Return the configured busy interval while work runs, else idle interval."""
        if self._activity.running():
            return self._busy_poll_interval
        return self._idle_poll_interval

    async def watch(self) -> None:
        """Poll Git at the current interval, or sooner when woken, until stop.

        Start `run` beside it to perform the work; `run` wakes it once the HEAD
        watches are seeded, and it calls `poll` for every scan. Poll/output
        errors are raised to the caller.
        """
        while not self._stopping.is_set():
            await self._pause_until_poll(self.poll_interval())
            if self._stopping.is_set():
                break
            await self.poll()

    async def poll(self) -> None:
        """Find the builds due in Git, keep them for selection, and report and wake for new ones.

        A target is reported once, when it first becomes due. Selection and
        embedding read what the last call found, not Git.
        """
        # Cleared before the scan, so a wake during it asks for another.
        self._poll_now.clear()
        with self._state_lock:
            failed = self._failed_builds
        with structlog.contextvars.bound_contextvars(watch_cycle=uuid4().hex[:8]):
            due = tuple(await asyncio.to_thread(watcher.pending_builds, self._index, failed))
            with self._state_lock:
                previous, self._due_builds = self._due_builds, due
            for target in due:
                if target in previous:
                    continue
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
                self._activity.report(target)
                self._wake.set()

    async def maintain(self) -> None:
        """Retire eligible files periodically and run maintenance when idle.

        Retirement uses each idle-interval poll. Maintenance requires configured
        `maintenance_idle_s` without a job; later passes wait `maintenance_interval_s`
        after the previous pass. Both hold the writer semaphore, and a started
        pass finishes before stopping. A pass is tracked as `CollectWork`;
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
            due = last_pass is None or time.monotonic() - last_pass >= config.maintenance_interval_s
            if due and self._activity.idle_seconds() >= config.maintenance_idle_s:
                async with self._write_sem:
                    if self._stopping.is_set():
                        return
                    await asyncio.to_thread(self._maintain, index)
                last_pass = time.monotonic()

    def _maintain(self, index: Index) -> None:
        """Run a native maintenance pass, tracked as `CollectWork`."""
        log.info("maintenance_started")
        with self._activity.track(CollectWork(), "collecting") as progress:
            run_maintenance(index, now=datetime.now(UTC), on_progress=progress)
