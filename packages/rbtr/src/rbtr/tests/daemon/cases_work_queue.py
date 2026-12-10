"""Cases for which job the daemon picks up next, and for builds no longer due.

Scenarios describe what is indexed and what is embedded; the test
asserts which embed job `next_work` hands back, naming `None`
when the answer is that no job is due.  Cases tagged `since_poll`
change a polled build after the poll, so it is no longer due.
"""

from __future__ import annotations

from dataclasses import dataclass

import pygit2
from pytest_cases import case

from rbtr.index.build import build_index
from rbtr.index.index import Index
from rbtr.index.indexer import Indexer


@dataclass(frozen=True)
class BuiltSnapshot:
    """One snapshot to build, and how far its build and embed got.

    Built in list order, so `indexed_at` increases down the list — which
    is how a scenario expresses "this one was indexed more recently".
    *repo* names one of two repositories, `"a"` or `"b"`; *label* names
    the commit, so `expected_ref` can point at it.
    """

    repo: str
    label: str
    embedded: bool = False


@dataclass(frozen=True)
class NextWorkScenario:
    """Snapshots to build, and the label of the one the embed job should name.

    `expected_ref` of `None` means no job at all is due.
    """

    snapshots: list[BuiltSnapshot]
    expected_ref: str | None


@case(tags=["next_work"])
def case_an_unembedded_snapshot_yields_an_embed_job() -> NextWorkScenario:
    """Indexed, chunks written, no vectors yet — the plain case."""
    return NextWorkScenario(
        snapshots=[BuiltSnapshot("a", "sha1")],
        expected_ref="sha1",
    )


@case(tags=["next_work"])
def case_a_fully_embedded_snapshot_yields_no_job() -> NextWorkScenario:
    """Every chunk already carries a vector."""
    return NextWorkScenario(
        snapshots=[BuiltSnapshot("a", "sha1", embedded=True)],
        expected_ref=None,
    )


@case(tags=["next_work"])
def case_the_most_recently_indexed_wins_across_repos() -> NextWorkScenario:
    """The most recently indexed snapshot wins, whichever repo holds it.

    So a build you just ran is embedded next, ahead of an older backlog
    in a repo that happens to have been registered first.
    """
    return NextWorkScenario(
        snapshots=[
            BuiltSnapshot("a", "older"),
            BuiltSnapshot("b", "newer"),
        ],
        expected_ref="newer",
    )


@case(tags=["since_poll"])
def case_the_build_was_indexed(
    polled_dirty_indexer: Indexer, dirty_index: Index, dirty_unindexed_repo: str
) -> None:
    """A poll that ends after the build it reported has run lists a stale target."""
    head = str(pygit2.Repository(dirty_unindexed_repo).head.target)
    build_index(dirty_unindexed_repo, head, dirty_index)


@case(tags=["since_poll"])
def case_the_repo_was_forgotten(
    polled_dirty_indexer: Indexer, dirty_index: Index, dirty_unindexed_repo: str
) -> None:
    """The repo was forgotten between the poll and the selection."""
    dirty_index.forget(dirty_index.repo(dirty_unindexed_repo))
