"""Tests for how the embed worker shares the daemon with everything else.

Search and embed contend for the GPU and take turns on `_gpu_lock`.
The real `Embedder` runs here with a `StubModel` injected via
`model_loader`, and the stub counts concurrent calls to `embed()` —
the call site where `llama_cpp` would crash in production.

A build wants the job worker instead, which runs one job at a time, so
a build starts only once the embed job returns.  Writes take a third
turn on `_write_sem`.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import MethodType

import pygit2
import pytest
import structlog
import zmq
from pytest_mock import MockerFixture

from rbtr.config import config
from rbtr.daemon.client import DaemonClient
from rbtr.daemon.messages import (
    AutoRebuildNotification,
    CurrentSnapshot,
    CurrentWorkspaceGc,
    DaemonConfigRequest,
    EmbedEndedNotification,
    GcRequest,
    Notification,
    ReadyNotification,
    Response,
    SearchRequest,
    SearchResponse,
    WatchRequest,
    notification_adapter,
    response_adapter,
)
from rbtr.daemon.server import Daemon
from rbtr.domain.models import (
    GcCounts,
    GcMode,
    SnapshotRef,
)
from rbtr.index.embeddings import Embedder
from rbtr.index.gc import run_gc
from rbtr.index.index import Index
from rbtr.index.progress import EmbedOutcome

from ..conftest import StubModel, make_commit
from .conftest import serving


@pytest.fixture
def serving_loop() -> Future[asyncio.AbstractEventLoop]:
    return Future()


@pytest.fixture
def batch_finished() -> threading.Event:
    return threading.Event()


@pytest.fixture
def post_batch_work() -> list[threading.Event]:
    return []


@pytest.fixture
def search_started() -> threading.Event:
    return threading.Event()


@pytest.fixture
def gpu_attempted(search_started: threading.Event, mocker: MockerFixture) -> threading.Event:
    attempted = threading.Event()
    acquire = asyncio.Lock.acquire

    async def observed_acquire(lock: asyncio.Lock) -> bool:
        if search_started.is_set():
            attempted.set()
        return await acquire(lock)

    mocker.patch.object(asyncio.Lock, "acquire", observed_acquire)
    return attempted


@pytest.fixture
def observed_native_batches(
    serving_loop: Future[asyncio.AbstractEventLoop],
    batch_finished: threading.Event,
    post_batch_work: list[threading.Event],
    search_started: threading.Event,
    mocker: MockerFixture,
) -> None:
    to_thread = asyncio.to_thread

    async def observe[Result, **Params](
        function: Callable[Params, Result], /, *args: Params.args, **kwargs: Params.kwargs
    ) -> Result:
        if not serving_loop.done():
            serving_loop.set_result(asyncio.get_running_loop())
        finished = threading.Event() if batch_finished.is_set() or search_started.is_set() else None
        if finished is not None:
            post_batch_work.append(finished)
        try:
            result = await to_thread(function, *args, **kwargs)
            if (
                isinstance(function, MethodType)
                and isinstance(function.__self__, Embedder)
                and function.__name__ == "embed"
            ):
                batch_finished.set()
            return result
        finally:
            if finished is not None:
                finished.set()

    mocker.patch.object(asyncio, "to_thread", observe)


@pytest.fixture
def write_lock_held(
    daemon: Daemon,
    embed_held_at_first_batch: StubModel,
    fake_repo: str,
    write_started: threading.Event,
    write_released: threading.Event,
    mocker: MockerFixture,
) -> Generator[Daemon]:
    """Hold a real collection after it has acquired foreground writer ownership."""

    def collect(
        index: Index,
        repo_path: str,
        *,
        mode: GcMode,
        refs: list[str],
        dry_run: bool,
        compact: bool = False,
    ) -> GcCounts:
        write_started.set()
        assert write_released.wait(20), "collection was not released"
        return run_gc(index, repo_path, mode=mode, refs=refs, dry_run=dry_run, compact=compact)

    mocker.patch("rbtr.daemon.handlers.run_gc", side_effect=collect)
    with serving(daemon), ThreadPoolExecutor(max_workers=1) as clients:

        def ask() -> Response:
            with DaemonClient(daemon.runtime_dir) as client:
                return client.send(
                    GcRequest(
                        workspace=CurrentWorkspaceGc(repo_path=fake_repo, mode=GcMode.WATCHED)
                    )
                )

        collecting = clients.submit(ask)
        try:
            assert write_started.wait(10), "collection did not start"
            yield daemon
        finally:
            write_released.set()
            assert collecting.result(timeout=10).kind == "gc"


@pytest.fixture
def small_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Embed eight chunks a batch, so the 50-chunk snapshot takes seven."""
    monkeypatch.setattr(config, "embedding_batch_size", 8)


@pytest.fixture
def daemon(
    runtime_dir: Path,
    embeddable_index: Index,
    stub_embedding_model: None,
    observed_native_batches: None,
) -> Daemon:
    """Construct the real runtime before either serving fixture starts work."""
    return Daemon(
        runtime_dir,
        index=embeddable_index,
        idle_poll_interval=60.0,
        busy_poll_interval=60.0,
    )


@pytest.fixture
def running_daemon(daemon: Daemon) -> Generator[Daemon]:
    with serving(daemon):
        yield daemon


@pytest.fixture
def gpu_daemon(
    daemon: Daemon,
    embed_held_at_first_batch: StubModel,
    gpu_attempted: threading.Event,
) -> Generator[Daemon]:
    with serving(daemon):
        yield daemon


@pytest.fixture
def notifications(running_daemon: Daemon) -> Generator[list[Notification]]:
    """Every notification the daemon publishes while the test runs.

    A SUB socket on the daemon's PUB endpoint, drained on a thread: the
    outcome an embed run reports is only visible to a subscriber.
    """
    received: list[Notification] = []
    sub: zmq.Socket[bytes] = zmq.Context.instance().socket(zmq.SUB)
    sub.connect(running_daemon.pub_addr)
    sub.subscribe(b"")
    sub.setsockopt(zmq.RCVTIMEO, 200)

    stop = threading.Event()

    def drain() -> None:
        while not stop.is_set():
            try:
                received.append(notification_adapter.validate_json(sub.recv()))
            except zmq.Again:
                continue

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    yield received
    stop.set()
    reader.join(timeout=2)
    sub.close()


def test_search_works_during_embed(
    gpu_daemon: Daemon,
    fake_repo: str,
    stub_model: StubModel,
    search_started: threading.Event,
    gpu_attempted: threading.Event,
    serving_loop: Future[asyncio.AbstractEventLoop],
    post_batch_work: list[threading.Event],
) -> None:
    """A search that needs the held GPU starts inference only after release."""

    def ask() -> SearchResponse:
        with DaemonClient(gpu_daemon.runtime_dir) as client:
            return client.send_or_raise_as(
                SearchResponse,
                SearchRequest(
                    workspace=CurrentSnapshot(repo_path=fake_repo), query="func_0", limit=5
                ),
            )

    async def submitted() -> tuple[threading.Event, ...]:
        await asyncio.sleep(0)
        return tuple(post_batch_work)

    with ThreadPoolExecutor(max_workers=1) as clients:
        try:
            assert stub_model.first_batch_started.wait(10), "background inference did not start"
            search_started.set()
            response = clients.submit(ask)
            assert gpu_attempted.wait(10), "search did not attempt GPU acquisition"
            pending = asyncio.run_coroutine_threadsafe(
                submitted(), serving_loop.result(timeout=10)
            ).result(timeout=10)
            for finished in pending:
                assert finished.wait(10), "submitted foreground native work did not finish"
            assert stub_model.violations == 0, "foreground inference overlapped the held batch"
        finally:
            stub_model.first_batch_released.set()
        result = response.result(timeout=20)
    assert "func_0" in {hit.name for hit in result.results}


def test_the_embed_worker_finishes_the_snapshot(
    running_daemon: Daemon,
    embeddable_index: Index,
    embedded_snapshot: SnapshotRef,
) -> None:
    """The worker embeds every chunk in the snapshot.

    Nothing interrupts this one.  Other cases cover standing aside
    and resuming; this one covers a run left alone, which is what a
    paging bug would break.
    """
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if embeddable_index.chunk_counts_for_snapshot(at=embedded_snapshot).unembedded == 0:
            break
        time.sleep(0.05)

    counts = embeddable_index.chunk_counts_for_snapshot(at=embedded_snapshot)
    assert counts.total == 50, "fixture did not seed the chunks it claims to"
    assert counts.unembedded == 0, f"{counts.unembedded} of {counts.total} left unembedded"


@pytest.mark.usefixtures("small_batches")
def test_a_watch_request_during_embedding_builds_before_the_rest_is_embedded(
    embed_held_at_first_batch: StubModel,
    running_daemon: Daemon,
    fake_repo: str,
    embedded_snapshot: SnapshotRef,
    notifications: list[Notification],
    log_output: structlog.testing.LogCapture,
) -> None:
    """A build a watch request makes due runs between embedding batches, then the rest is embedded once.

    End to end through the daemon.  The watcher polls once a minute here,
    so the build is found because the write asks it to poll.  The worker
    stands aside after the batch it is in, runs the build, embeds the new
    snapshot, then embeds the rest of the first.  It stands aside once,
    for the due build, not for every wake.
    """
    repo = pygit2.Repository(fake_repo)
    later = str(
        make_commit(
            repo,
            {"later.py": b"x = 1\n"},
            parents=[repo.head.peel(pygit2.Commit).id],
            ref="refs/heads/later",
        )
    )
    first = embedded_snapshot.snapshot_sha
    try:
        assert embed_held_at_first_batch.first_batch_started.wait(10), "embedding did not start"
        with DaemonClient(running_daemon.runtime_dir) as client:
            client.send_or_raise(WatchRequest(repo_path=fake_repo, refs=["later"]))
        deadline = time.monotonic() + 10.0
        while not any(
            isinstance(n, AutoRebuildNotification) and n.new_ref == later for n in notifications
        ):
            assert time.monotonic() < deadline, "the write did not make the watcher poll"
            time.sleep(0.01)
    finally:
        embed_held_at_first_batch.first_batch_released.set()
    deadline = time.monotonic() + 30.0
    while not any(
        isinstance(n, EmbedEndedNotification)
        and n.ref == first
        and n.outcome == EmbedOutcome.FINISHED
        for n in notifications
    ):
        assert time.monotonic() < deadline, "the rest of the first snapshot was never embedded"
        time.sleep(0.05)

    endings = [n for n in notifications if isinstance(n, EmbedEndedNotification)]
    assert [(n.ref, n.outcome) for n in endings] == [
        (first, EmbedOutcome.STOOD_ASIDE),
        (later, EmbedOutcome.FINISHED),
        (first, EmbedOutcome.FINISHED),
    ]
    assert endings[0].embedded == config.embedding_batch_size
    [ready] = [n for n in notifications if isinstance(n, ReadyNotification)]
    assert ready.ref == later
    assert notifications.index(endings[0]) < notifications.index(ready)
    runs = [
        e["done"]
        for e in log_output.entries
        if e["event"] in {"embedded_chunks", "embedding_preempted"} and e.get("ref") == first
    ]
    assert sum(runs) == endings[2].chunks, f"runs embedded {sum(runs)} of {endings[2].chunks}"
    stood_aside = [e for e in log_output.entries if e["event"] == "embedding_preempted"]
    assert len(stood_aside) == 1, f"one build stood the worker aside {len(stood_aside)} times"


def test_no_writer_commits_while_the_write_lock_is_held(
    write_lock_held: Daemon,
    embed_held_at_first_batch: StubModel,
    write_released: threading.Event,
    batch_finished: threading.Event,
    serving_loop: Future[asyncio.AbstractEventLoop],
    post_batch_work: list[threading.Event],
    embeddable_index: Index,
    embedded_snapshot: SnapshotRef,
    fake_repo: str,
    rpc_peer: zmq.Socket[bytes],
    mocker: MockerFixture,
) -> None:
    """A foreground collection excludes watch writes and embedding commits."""
    repo = embeddable_index.repo(fake_repo)
    sessions = mocker.spy(embeddable_index, "session")
    try:
        rpc_peer.send_multipart(
            [
                b"watch",
                b"",
                WatchRequest(repo_path=fake_repo, refs=["main"]).model_dump_json().encode(),
            ]
        )
        rpc_peer.send_multipart([b"fence", b"", DaemonConfigRequest().model_dump_json().encode()])
        frames = rpc_peer.recv_multipart()
        assert frames[:2] == [b"fence", b""]
        assert response_adapter.validate_json(frames[-1]).kind == "daemon_config"

        embed_held_at_first_batch.first_batch_released.set()
        assert batch_finished.wait(10), "native embedding did not finish"

        async def advance() -> tuple[threading.Event, ...]:
            await asyncio.to_thread(lambda: None)
            return tuple(post_batch_work)

        pending = asyncio.run_coroutine_threadsafe(
            advance(), serving_loop.result(timeout=10)
        ).result(timeout=10)
        for finished in pending:
            assert finished.wait(10), "post-batch native work did not finish"
        counts = embeddable_index.chunk_counts_for_snapshot(at=embedded_snapshot)
        assert counts.unembedded == counts.total
        assert "main" not in embeddable_index.watched_refs(repo)
        assert not sessions.called, "a write session was requested during collection"
    finally:
        write_released.set()
        embed_held_at_first_batch.first_batch_released.set()

    frames = rpc_peer.recv_multipart()
    assert frames[:2] == [b"watch", b""]
    assert response_adapter.validate_json(frames[-1]).kind == "watch_set"
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if embeddable_index.chunk_counts_for_snapshot(at=embedded_snapshot).unembedded == 0:
            break
        time.sleep(0.05)

    assert "main" in embeddable_index.watched_refs(repo)
    final = embeddable_index.chunk_counts_for_snapshot(at=embedded_snapshot)
    assert final.unembedded == 0, f"{final.unembedded} of {final.total} left unembedded"
