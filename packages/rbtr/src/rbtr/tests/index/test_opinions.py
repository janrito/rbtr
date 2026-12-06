"""Recording, superseding, retracting and listing opinions, and the file that keeps them."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pygit2
import pytest
from pytest_cases import parametrize_with_cases

from rbtr.domain.models import GcMode
from rbtr.domain.opinion import Opinion, OpinionState, Origin
from rbtr.errors import OpinionConflictError
from rbtr.index.build import build_index
from rbtr.index.gc import run_gc
from rbtr.index.index import Index


@pytest.fixture
def early_return() -> Opinion:
    """A Python opinion: return early rather than nest the path that succeeds."""
    return Opinion(
        language="python",
        statement="Return early rather than nest the path that succeeds.",
        example="""\
-    if user:
-        return user.name
-    return None
+    if not user:
+        return None
+    return user.name
""",
    )


@pytest.fixture
def guard_clause() -> Opinion:
    """A Python opinion that says more than `early_return`."""
    return Opinion(
        language="python",
        statement="Guard against a missing value first, then handle the value.",
        example="""\
-    if user:
-        return user.name
+    if user is None:
+        return None
+    return user.name
""",
    )


@pytest.fixture
def successor() -> Opinion:
    """A Python opinion recorded to replace another."""
    return Opinion(
        language="python",
        statement="Name the missing case before the present one.",
        example="""\
-    if user:
+    if user is None:
""",
    )


@pytest.fixture
def rust_early_return() -> Opinion:
    """A Rust opinion saying what `early_return` says for Python."""
    return Opinion(
        language="rust",
        statement="Return early rather than nest the path that succeeds.",
        example="""\
-    if let Some(user) = user {
-        return Some(user.name);
-    }
+    let user = user?;
+    Some(user.name)
""",
    )


@pytest.fixture
def early_return_id(index: Index, early_return: Opinion) -> str:
    """The id `early_return` is recorded under, by hand, in the in-memory `index`."""
    return index.record_opinion(early_return, origin=Origin.STATED, repo_path=None, supersedes=[])


def test_a_recorded_opinion_is_listed_live_under_a_hash_of_what_it_says(
    index: Index, early_return: Opinion
) -> None:
    """The id is sha256 of language, statement and example joined by the unit separator, its first 16 hex digits.

    Stored ids are kept, so one opinion's id is pinned here.
    """
    recorded_id = index.record_opinion(
        early_return, origin=Origin.FEEDBACK, repo_path="/work/rbtr", supersedes=[]
    )

    assert recorded_id == "a1e90b2efa2eff04"
    [row] = index.opinions(states=[OpinionState.LIVE]).to_dicts()
    assert {k: row[k] for k in ("id", "language", "statement", "example", "state")} == {
        "id": recorded_id,
        "language": "python",
        "statement": early_return.statement,
        "example": early_return.example,
        "state": "live",
    }
    assert row["superseded_by"] is None
    assert (row["origin"], row["repo_path"]) == ("feedback", "/work/rbtr")


def test_an_opinion_is_dated_when_it_was_recorded_in_utc(
    index: Index, early_return: Opinion
) -> None:
    before = datetime.now(UTC)
    index.record_opinion(early_return, origin=Origin.STATED, repo_path=None, supersedes=[])
    after = datetime.now(UTC)

    [row] = index.opinions(states=[OpinionState.LIVE]).to_dicts()
    assert before <= row["created_at"] <= after


def test_recording_an_opinion_again_returns_its_id_and_keeps_its_row(
    index: Index, early_return: Opinion, early_return_id: str
) -> None:
    index.retract_opinions([early_return_id])

    again = index.record_opinion(
        early_return, origin=Origin.REVIEW, repo_path="/work/other", supersedes=[]
    )

    assert again == early_return_id
    [row] = index.opinions(states=list(OpinionState)).to_dicts()
    assert (row["state"], row["origin"], row["repo_path"]) == ("retracted", "stated", None)


def test_superseding_marks_the_old_opinion_with_its_successor(
    index: Index, early_return_id: str, guard_clause: Opinion
) -> None:
    guard_id = index.record_opinion(
        guard_clause, origin=Origin.STATED, repo_path=None, supersedes=[early_return_id]
    )

    rows = index.opinions(states=list(OpinionState)).select("id", "state", "superseded_by")
    assert sorted(rows.rows()) == sorted(
        [(early_return_id, "superseded", guard_id), (guard_id, "live", None)]
    )
    assert index.opinions(states=[OpinionState.LIVE])["id"].to_list() == [guard_id]


@parametrize_with_cases("target", cases=".cases_opinions")
def test_a_supersede_that_breaks_a_rule_writes_nothing(
    index: Index, early_return_id: str, successor: Opinion, target: str
) -> None:
    """The successor is not recorded either: the whole record rolls back."""
    before = index.opinions(states=list(OpinionState)).sort("id")

    with pytest.raises(OpinionConflictError):
        index.record_opinion(successor, origin=Origin.STATED, repo_path=None, supersedes=[target])

    assert index.opinions(states=list(OpinionState)).sort("id").equals(before)


def test_retracting_withdraws_a_live_or_superseded_opinion(
    index: Index, early_return_id: str, guard_clause: Opinion
) -> None:
    guard_id = index.record_opinion(
        guard_clause, origin=Origin.STATED, repo_path=None, supersedes=[early_return_id]
    )

    index.retract_opinions([early_return_id, guard_id])

    rows = index.opinions(states=list(OpinionState)).select("id", "state", "superseded_by")
    assert sorted(rows.rows()) == sorted(
        [(early_return_id, "retracted", None), (guard_id, "retracted", None)]
    )
    assert index.opinions(states=[OpinionState.LIVE]).is_empty()


def test_retracting_an_opinion_that_does_not_exist_writes_nothing(
    index: Index, early_return_id: str
) -> None:
    with pytest.raises(OpinionConflictError, match="0000000000000000 does not exist"):
        index.retract_opinions([early_return_id, "0000000000000000"])

    assert index.opinions(states=[OpinionState.LIVE])["id"].to_list() == [early_return_id]


def test_listing_keeps_only_the_language_asked_for(
    index: Index, early_return_id: str, rust_early_return: Opinion
) -> None:
    rust_id = index.record_opinion(
        rust_early_return, origin=Origin.STATED, repo_path=None, supersedes=[]
    )

    rust = index.opinions(states=[OpinionState.LIVE], language="rust")

    assert rust["id"].to_list() == [rust_id]


def test_opinions_outlive_compaction_gc_and_a_replaced_index(
    tmp_path: Path, fake_repo: str, early_return: Opinion
) -> None:
    """Everything that discards derived data leaves the opinions as they were."""
    path = tmp_path / "index.duckdb"
    index = Index(path, writable=True)
    recorded_id = index.record_opinion(
        early_return, origin=Origin.STATED, repo_path=None, supersedes=[]
    )
    build_index(fake_repo, str(pygit2.Repository(fake_repo).head.target), index)
    index.compact_all()
    run_gc(index, fake_repo, mode=GcMode.HEAD_ONLY, refs=[], dry_run=False, compact=True)
    index.close()
    with duckdb.connect(str(path)) as con:
        con.execute("UPDATE meta SET value = '2000.1.1' WHERE key = 'schema_version'")

    index = Index(path, writable=True)
    try:
        assert index.replaced is not None
        assert index.opinions(states=[OpinionState.LIVE])["id"].to_list() == [recorded_id]
    finally:
        index.close()


def test_a_read_only_open_with_no_opinion_file_lists_none_and_creates_none(
    tmp_path: Path,
) -> None:
    path = tmp_path / "index.duckdb"
    Index(path, writable=True).close()
    path.with_name("opinions.duckdb").unlink()

    index = Index(path)
    try:
        assert index.opinions(states=list(OpinionState)).is_empty()
    finally:
        index.close()
    assert not path.with_name("opinions.duckdb").exists()
