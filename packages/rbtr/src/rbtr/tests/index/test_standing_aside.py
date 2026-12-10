"""When an embedding run stands aside for a build, driven through `Indexer` with polls the test makes.

After each batch, embedding stops while a build the last poll found is
still due.  The test calls `poll` itself, where a daemon's watcher polls
on a timer or on a wake.  The daemon's path, from a write request to a
poll, is covered end to end in `tests/daemon/test_embed_search_contention.py`.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Generator
from concurrent.futures import Future

import pygit2
import pytest
from pytest_cases import parametrize_with_cases

from rbtr.config import config
from rbtr.domain.models import SnapshotRef
from rbtr.index.activity import ActivityEvent, EmbeddingEnded
from rbtr.index.index import Index
from rbtr.index.indexer import Indexer
from rbtr.index.progress import EmbedOutcome
from rbtr.index.watcher import WatchedTarget

from ..conftest import StubModel, make_commit


@pytest.fixture
def index_for_indexer(embeddable_index: Index) -> Index:
    return embeddable_index


@pytest.fixture
def running_indexer(
    embed_held_at_first_batch: StubModel,
    indexer: Indexer,
    indexer_loop: asyncio.AbstractEventLoop,
) -> Generator[Future[None]]:
    """`indexer.run()` on its loop, its first batch held; it stops when the first embedding run ends."""
    running = asyncio.run_coroutine_threadsafe(indexer.run(), indexer_loop)
    yield running
    embed_held_at_first_batch.first_batch_released.set()
    indexer.request_shutdown()
    running.result(timeout=20)


def test_a_poll_during_a_batch_stands_embedding_aside_after_it(
    running_indexer: Future[None],
    embed_held_at_first_batch: StubModel,
    indexer: Indexer,
    indexer_loop: asyncio.AbstractEventLoop,
    indexer_outputs: list[ActivityEvent],
    fake_repo: str,
) -> None:
    """A poll that finds a due build while a batch runs ends the run after that batch, and says so."""
    assert embed_held_at_first_batch.first_batch_started.wait(10), "embedding did not start"
    repo = pygit2.Repository(fake_repo)
    make_commit(repo, {"later.py": b"x = 1\n"}, parents=[repo.head.peel(pygit2.Commit).id])
    repo.checkout_head(strategy=pygit2.GIT_CHECKOUT_FORCE)  # type: ignore[no-untyped-call]  # pygit2 untyped
    asyncio.run_coroutine_threadsafe(indexer.poll(), indexer_loop).result(timeout=10)
    embed_held_at_first_batch.first_batch_released.set()
    running_indexer.result(timeout=20)

    [ended] = [e for e in indexer_outputs if isinstance(e, EmbeddingEnded)]
    assert ended.outcome == EmbedOutcome.STOOD_ASIDE
    assert ended.counts.embedded == config.embedding_batch_size


@parametrize_with_cases("during_first_batch", cases=".cases_standing_aside")
def test_embedding_finishes_when_no_poll_has_found_a_build(
    during_first_batch: None,
    running_indexer: Future[None],
    embed_held_at_first_batch: StubModel,
    indexer_outputs: list[ActivityEvent],
) -> None:
    """With no due build from a poll, the run embeds the whole snapshot."""
    embed_held_at_first_batch.first_batch_released.set()
    running_indexer.result(timeout=20)

    [ended] = [e for e in indexer_outputs if isinstance(e, EmbeddingEnded)]
    assert ended.outcome == EmbedOutcome.FINISHED
    assert ended.counts.unembedded == 0


@pytest.fixture
def minute_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The watcher's interval, idle or busy, is a minute: no poll within a test unless asked."""
    monkeypatch.setattr(config, "idle_poll_interval", 60.0)
    monkeypatch.setattr(config, "busy_poll_interval", 60.0)


@pytest.fixture
def head_watched(index_for_indexer: Index, embedded_snapshot: SnapshotRef) -> None:
    """The repo watches HEAD, as `run` seeds it; this test runs only the watcher."""
    with index_for_indexer.session(embedded_snapshot.repo) as session:
        session.add_watched_refs(["HEAD"])


@pytest.mark.usefixtures("minute_polls", "head_watched")
def test_a_wake_makes_the_watcher_poll_before_its_interval_ends(
    indexer: Indexer,
    indexer_loop: asyncio.AbstractEventLoop,
    indexer_outputs: list[ActivityEvent],
    fake_repo: str,
) -> None:
    """`wake`, which every successful write calls, makes the watcher poll at once."""
    watching = asyncio.run_coroutine_threadsafe(indexer.watch(), indexer_loop)
    repo = pygit2.Repository(fake_repo)
    sha = str(
        make_commit(repo, {"later.py": b"x = 1\n"}, parents=[repo.head.peel(pygit2.Commit).id])
    )
    repo.checkout_head(strategy=pygit2.GIT_CHECKOUT_FORCE)  # type: ignore[no-untyped-call]  # pygit2 untyped
    try:
        indexer.wake()
        deadline = time.monotonic() + 10.0
        while not any(
            isinstance(e, WatchedTarget) and e.snapshot_sha == sha for e in indexer_outputs
        ):
            assert time.monotonic() < deadline, "the wake did not make the watcher poll"
            time.sleep(0.01)
    finally:
        indexer.request_shutdown()
        watching.result(timeout=10)
