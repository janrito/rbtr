"""Run the application that answers requests and keeps watched code indexed."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import os
import signal
import threading
from pathlib import Path
from typing import Never, assert_never

import structlog
import zmq
import zmq.asyncio

from rbtr import get_version
from rbtr.config import config
from rbtr.daemon.handlers import (
    ChangedSymbolsHandler,
    DaemonConfigHandler,
    FindRefsHandler,
    ForgetHandler,
    ForgetStaleHandler,
    GcAllHandler,
    GcHandler,
    ListSymbolsHandler,
    ReadSymbolHandler,
    SearchAllHandler,
    SearchHandler,
    StatusAllHandler,
    StatusHandler,
    UnwatchHandler,
    UnwatchStaleAllHandler,
    UnwatchStaleHandler,
    WatchHandler,
)
from rbtr.daemon.messages import (
    ActiveJob,
    AutoRebuildNotification,
    EmbedEndedNotification,
    ErrorCode,
    ErrorResponse,
    GcEndedNotification,
    IndexErrorNotification,
    MigrationEndedNotification,
    Notification,
    ProgressNotification,
    ReadyNotification,
    Request,
    Response,
    WatchRequest,
)
from rbtr.daemon.rpc import RPC, Handler
from rbtr.daemon.status import remove_status, write_status
from rbtr.domain.models import BuildWork, CollectWork, EmbedWork, MigrateWork, Work
from rbtr.errors import IndexNotBuiltError, MissingSnapshot
from rbtr.index import watcher
from rbtr.index.embeddings import Embedder
from rbtr.index.index import Index
from rbtr.index.indexer import (
    BuildJob,
    BuildReady,
    CollectJob,
    EmbeddingEnded,
    Indexer,
    IndexerOutput,
    IndexingError,
    RunningJob,
    WorkEnded,
)
from rbtr.index.reranker import Reranker
from rbtr.languages.manager import get_manager

log = structlog.get_logger(__name__)


def _concerns(work: Work, path: str | None) -> bool:
    """Whether *work* concerns the repository at *path*, or any one at `None`.

    Work on a snapshot names its repository; other work concerns every one.
    """
    match work:
        case BuildWork(repo_path=repo_path) | EmbedWork(repo_path=repo_path):
            return path is None or repo_path == path
        case CollectWork() | MigrateWork():
            return True


class Daemon:
    """Serve code requests and background indexing for a caller-owned Index.

    `serve` makes the indexer and the RPC on its loop, migrates the files the
    Index left waiting once ready, then indexes.

    Use `serve` once on one event loop. Stop through `request_shutdown` rather
    than cancellation, then await serving before closing the supplied Index.
    Daemon owns its models and transport and closes them during teardown.
    """

    def __init__(
        self,
        runtime_dir: Path,
        index: Index,
        *,
        idle_poll_interval: float | None = None,
        busy_poll_interval: float | None = None,
        allow_missing_plugins: bool = False,
    ) -> None:
        """Prepare runtime paths and centrally configured model handles.

        `runtime_dir` holds discovery and sockets; poll intervals override config.
        `allow_missing_plugins` permits serving data with unavailable language
        plugins; otherwise serving rejects it before readiness.
        """
        self.runtime_dir = runtime_dir
        self.rpc_addr = f"ipc://{runtime_dir / 'daemon.rpc'}"
        self.pub_addr = f"ipc://{runtime_dir / 'daemon.pub'}"
        self._zmq_ctx = zmq.asyncio.Context()
        self._allow_missing_plugins = allow_missing_plugins
        self._index = index
        self._ready = threading.Event()
        self._embedder: Embedder | None = None
        self._reranker: Reranker | None = None

        self._write_sem = asyncio.Semaphore(1)
        # Made by `serve`, on the loop the indexer reports through.
        self._indexer: Indexer | None = None
        self._rpc: RPC | None = None
        self._idle_poll_interval = idle_poll_interval
        self._busy_poll_interval = busy_poll_interval
        self._warmup = config.warmup
        # Serialises all GPU inference (search + embed batches
        # + idle-unload) so Metal is never driven concurrently.
        self._gpu_lock = asyncio.Lock()
        # Serialises model loading across slots so two concurrent
        # ggml_metal_init calls cannot saturate the GPU.
        self._gpu_load_lock = threading.Lock()
        # Set on shutdown, so an embedding batch in progress ends at once
        # and a build ends before its next file.
        self._stopping = threading.Event()

        if config.embed:
            self._embedder = Embedder(
                idle_timeout=config.embed_idle_timeout,
                gpu_lock=self._gpu_lock,
                load_lock=self._gpu_load_lock,
                abort=self._stopping,
            )
        if config.reranker_model:
            self._reranker = Reranker(
                idle_timeout=config.reranker_idle_timeout,
                gpu_lock=self._gpu_lock,
                load_lock=self._gpu_load_lock,
            )

    def _cleanup(self) -> None:
        remove_status(self.runtime_dir)
        (self.runtime_dir / "daemon.rpc").unlink(missing_ok=True)
        (self.runtime_dir / "daemon.pub").unlink(missing_ok=True)
        if self._embedder is not None:
            try:
                self._embedder.close()
            except Exception:
                log.exception("embedder_cleanup_failed")
        if self._reranker is not None:
            try:
                self._reranker.close()
            except Exception:
                log.exception("reranker_cleanup_failed")

    def _require_languages(self, index: Index) -> None:
        """Refuse an index holding languages this rbtr cannot load, unless allowed."""
        get_manager().require_languages_loaded(
            index.distinct_chunk_languages(), allow_missing=self._allow_missing_plugins
        )

    async def _prepare(
        self, index: Index, indexer: Indexer, index_tasks: list[asyncio.Task[None]]
    ) -> None:
        """Have *indexer* migrate *index*'s waiting files, check their languages, then index."""
        migrating = index.migrating
        await indexer.migrate()
        if migrating:
            await asyncio.to_thread(self._require_languages, index)
        if self._stopping.is_set():
            return
        for name, work in (
            ("job_worker", indexer.run()),
            ("watcher", indexer.watch()),
            ("maintenance", indexer.maintain()),
        ):
            task = asyncio.create_task(work, name=name)
            task.add_done_callback(self._stop_when_it_fails)
            index_tasks.append(task)

    def wait_ready(self, timeout: float = 5.0) -> bool:
        """Wait up to `timeout` seconds for bound sockets and published discovery.

        Return `True` when ready, else `False`. Call outside the serving loop.
        Model loading and indexing may still be pending.
        """
        return self._ready.wait(timeout=timeout)

    def _will_index(self, missing: MissingSnapshot | None) -> bool:
        """Whether the daemon will index what a read found missing, unasked.

        It will when it is building that commit of that repo, or when the
        repo watches the ref the read named. With no snapshot named, the
        index's tables were missing, and any build creates them.  Called
        from `to_thread`: it reads the store.
        """
        runs = self._indexer.snapshot() if self._indexer is not None else []
        builds = [run.job for run in runs if isinstance(run.job, BuildJob)]
        if missing is None:
            return bool(builds)
        index = self._index
        building_it = any(
            missing.snapshot_sha in build.refs and build.repo_path == missing.repo_path
            for build in builds
        )
        if building_it:
            return True
        repo = index.find_repo(missing.repo_path)
        return repo is not None and missing.ref in index.watched_refs(repo)

    def _active_jobs(self, path: str | None) -> list[ActiveJob]:
        """The work running for the repository at *path*, or every one at `None`, and work naming none."""
        runs = self._indexer.snapshot() if self._indexer is not None else []
        described = [(run, run.job.work) for run in runs]
        return [
            ActiveJob(
                work=work,
                phase=run.phase,
                current=run.current,
                total=run.total,
                elapsed_seconds=run.elapsed_seconds,
            )
            for run, work in described
            if _concerns(work, path)
        ]

    def request_shutdown(self) -> None:
        """Request stop without waiting; safe to call repeatedly from any thread."""
        # Set before reading `_rpc`: `serve` sets `_rpc` before reading the
        # event, so one of the two stops an RPC made meanwhile.
        self._stopping.set()
        if self._rpc is not None:
            self._rpc.request_shutdown()
        if self._indexer is not None:
            self._indexer.wake()

    def _watch_result(self, request: Request, response: Response) -> None:
        """Wake selection for a returned successful watch response, on the loop."""
        if (
            isinstance(request, WatchRequest)
            and not isinstance(response, ErrorResponse)
            and self._indexer is not None
        ):
            self._indexer.wake()

    def _index_error(self, error: IndexNotBuiltError) -> ErrorResponse:
        """Map a missing target to an in-progress or not-built response, off the loop."""
        if self._will_index(error.missing):
            return ErrorResponse(
                code=ErrorCode.INDEX_IN_PROGRESS,
                message="Index is building. Try again shortly.",
            )
        return ErrorResponse(code=ErrorCode(error.error_code), message=str(error))

    def _stop_when_it_fails(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (exc := task.exception()) is not None:
            log.error("task_failed", task=task.get_name(), exc_info=exc)
            self.request_shutdown()

    def _install_signal_handlers(self) -> None:
        """Register signal handlers via the running event loop.

        Uses `loop.add_signal_handler` which is asyncio-native.
        Only works in the main thread; silently skipped otherwise
        (tests run `serve()` in a worker thread).
        """
        if threading.current_thread() is not threading.main_thread():
            return
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.request_shutdown)

    async def serve(self) -> None:
        """Serve until stop, then finish owned work and dispose of owned resources.

        Return after native work, output, scheduled warmups and cleanup finish;
        a shutdown-request reply can precede this completion.

        Preflight, transport and background-operation failures reach the caller.
        Scheduled warmup errors are suppressed. Individual request/job errors
        use their response/output paths.
        """
        # Refuse before readiness if rebuilding would lose unavailable language
        # data; files waiting for migration are checked in `_prepare`.
        if not self._index.migrating:
            self._require_languages(self._index)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        atexit.register(self._cleanup)
        if self._embedder is not None:
            self._embedder.start_idle_monitor()
        if self._reranker is not None:
            self._reranker.start_idle_monitor()
        self._install_signal_handlers()

        ctx = self._zmq_ctx
        pub: zmq.asyncio.Socket = ctx.socket(zmq.PUB)
        progress_pull: zmq.asyncio.Socket = ctx.socket(zmq.PULL)
        progress_pull.bind("inproc://progress")
        self._notify_push: zmq.asyncio.Socket = ctx.socket(zmq.PUSH)
        self._notify_push.connect("inproc://progress")
        warmup_tasks: list[asyncio.Task[None]] = []
        index_tasks: list[asyncio.Task[None]] = []
        relay_task: asyncio.Task[None] | None = None
        index = self._index
        indexer = Indexer(
            index,
            embedder=self._embedder,
            gpu_lock=self._gpu_lock,
            write_sem=self._write_sem,
            stop=self._stopping,
            on_output=self._publish_index_output,
            idle_poll_interval=self._idle_poll_interval,
            busy_poll_interval=self._busy_poll_interval,
        )
        handlers: list[Handler[Never]] = [
            SearchHandler(index, self._embedder, self._reranker),
            SearchAllHandler(index, self._embedder, self._reranker),
            ReadSymbolHandler(index),
            ListSymbolsHandler(index),
            FindRefsHandler(index),
            ChangedSymbolsHandler(index),
            StatusHandler(index, self._active_jobs),
            StatusAllHandler(index, self._active_jobs),
            DaemonConfigHandler(),
            GcHandler(index, track=indexer.track),
            GcAllHandler(index, track=indexer.track),
            UnwatchHandler(index),
            UnwatchStaleHandler(index),
            UnwatchStaleAllHandler(index),
            ForgetHandler(index),
            ForgetStaleHandler(index),
            WatchHandler(index),
        ]
        self._indexer = indexer
        rpc = RPC(
            ctx,
            self.rpc_addr,
            handlers=handlers,
            gpu_lock=self._gpu_lock,
            write_sem=self._write_sem,
            index_error=self._index_error,
            on_shutdown=self.request_shutdown,
            on_failure=self._stop_when_it_fails,
            on_result=self._watch_result,
        )
        self._rpc = rpc
        if self._stopping.is_set():
            rpc.request_shutdown()

        def ready() -> None:
            nonlocal relay_task
            # RPC and PUB have both bound before publishing discovery.
            write_status(
                self.runtime_dir,
                pid=os.getpid(),
                rpc=self.rpc_addr,
                pub=self.pub_addr,
                version=get_version(),
                replaced=index.replaced,
            )
            log.info("daemon_listening", rpc=self.rpc_addr, pub=self.pub_addr)
            self._ready.set()
            if self._warmup:
                if self._embedder is not None:
                    warmup_tasks.append(
                        asyncio.create_task(asyncio.to_thread(self._embedder.warmup))
                    )
                if self._reranker is not None:
                    warmup_tasks.append(
                        asyncio.create_task(asyncio.to_thread(self._reranker.warmup))
                    )
            relay_task = asyncio.create_task(self._notification_relay(progress_pull, pub))
            prepare = asyncio.create_task(
                self._prepare(index, indexer, index_tasks), name="prepare"
            )
            prepare.add_done_callback(self._stop_when_it_fails)
            index_tasks.append(prepare)

        try:
            pub.bind(self.pub_addr)
            await rpc.serve(ready)
        finally:
            self.request_shutdown()
            try:
                await asyncio.gather(*index_tasks, return_exceptions=True)
                for task in index_tasks:
                    if not task.cancelled():
                        task.result()
            finally:
                if relay_task is not None:
                    relay_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await relay_task
                # Scheduled native warmups finish even if their executor await is queued.
                for task in warmup_tasks:
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await task
                self._cleanup()
                self._notify_push.close()
                progress_pull.close()
                rpc.close()
                pub.close()
                ctx.term()
                log.info("daemon_stopped")

    async def _publish_index_output(self, output: IndexerOutput) -> None:
        """Project typed indexing output onto the existing notification protocol."""
        notification: Notification
        match output:
            case RunningJob():
                notification = ProgressNotification(
                    work=output.job.work,
                    phase=output.phase,
                    current=output.current,
                    total=output.total,
                )
            case BuildReady():
                notification = ReadyNotification(
                    repo_path=output.at.repo.repo_path,
                    ref=output.at.snapshot_sha,
                    chunks=output.counts.total,
                    embedded=output.counts.embedded,
                    edges=output.result.stats.total_edges,
                    elapsed=round(output.result.stats.elapsed_seconds, 2),
                )
            case EmbeddingEnded():
                notification = EmbedEndedNotification(
                    repo_path=output.at.repo.repo_path,
                    ref=output.at.snapshot_sha,
                    chunks=output.counts.total,
                    embedded=output.counts.embedded,
                    outcome=output.outcome,
                )
            case IndexingError():
                notification = IndexErrorNotification(
                    repo_path=output.repo_path, message=output.message
                )
            case watcher.WatchedTarget() | watcher.DirtyWorktree():
                notification = AutoRebuildNotification(
                    repo_path=output.repo_path, new_ref=output.snapshot_sha
                )
            case WorkEnded(work=CollectJob()):
                notification = GcEndedNotification()
            case WorkEnded():  # the end of a `MigrateJob`
                notification = MigrationEndedNotification()
            case _:
                assert_never(output)
        await self._notify_push.send(notification.model_dump_json().encode())

    async def _notification_relay(self, pull: zmq.asyncio.Socket, pub: zmq.asyncio.Socket) -> None:
        """Forward notifications from inproc PULL to PUB."""
        while True:
            await pub.send(await pull.recv())
