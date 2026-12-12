"""What happens while the first embedding batch is held, when no poll finds a build.

Each case acts during the held batch and returns; the test then
releases the batch and expects the run to finish.
"""

from __future__ import annotations

from concurrent.futures import Future

import pygit2

from rbtr.index.indexer import Indexer

from ..conftest import StubModel, make_commit


def case_a_build_due_in_git_that_no_poll_found(
    running_indexer: Future[None], embed_held_at_first_batch: StubModel, fake_repo: str
) -> None:
    """HEAD moves on, and nothing polls."""
    assert embed_held_at_first_batch.first_batch_started.wait(10), "embedding did not start"
    repo = pygit2.Repository(fake_repo)
    make_commit(repo, {"later.py": b"x = 1\n"}, parents=[repo.head.peel(pygit2.Commit).id])
    repo.checkout_head(strategy=pygit2.GIT_CHECKOUT_FORCE)  # type: ignore[no-untyped-call]  # pygit2 untyped


def case_a_wake_that_makes_no_build_due(
    running_indexer: Future[None], embed_held_at_first_batch: StubModel, indexer: Indexer
) -> None:
    """The indexer is woken, as every successful write wakes it, with nothing due."""
    assert embed_held_at_first_batch.first_batch_started.wait(10), "embedding did not start"
    indexer.wake()
