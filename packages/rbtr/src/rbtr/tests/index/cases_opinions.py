"""Opinions a supersede may not replace, each returning the id it names."""

from __future__ import annotations

from rbtr.domain.opinion import Opinion, Origin
from rbtr.index.index import Index


def case_missing() -> str:
    """No opinion has this id."""
    return "0000000000000000"


def case_retracted(index: Index, early_return_id: str) -> str:
    """A retracted opinion is withdrawn, not replaced."""
    index.retract_opinions([early_return_id])
    return early_return_id


def case_superseded(index: Index, early_return_id: str, guard_clause: Opinion) -> str:
    """A superseded opinion already has its successor."""
    index.record_opinion(
        guard_clause, origin=Origin.STATED, repo_path=None, supersedes=[early_return_id]
    )
    return early_return_id


def case_other_language(index: Index, rust_early_return: Opinion) -> str:
    """An opinion applies in one language, so its successor must share it."""
    return index.record_opinion(
        rust_early_return, origin=Origin.STATED, repo_path=None, supersedes=[]
    )


def case_itself(index: Index, successor: Opinion) -> str:
    """An opinion cannot replace itself, so recording it again in its own place is refused."""
    return index.record_opinion(successor, origin=Origin.STATED, repo_path=None, supersedes=[])
