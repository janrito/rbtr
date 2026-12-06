"""Cases for CLI output rendering of cross-repo attribution.

Each case returns a response model to `emit()` plus the
substrings the rendered TTY output must (and must not) contain.
Behaviour, not implementation: cases drive the public `emit`
surface, never the private renderers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel
from pytest_cases import case

from rbtr.config import config
from rbtr.daemon.dto import OpinionOut, Preview, ResolvedRef, SearchHitOut
from rbtr.daemon.messages import (
    ForgetResponse,
    GcResponse,
    IndexedRef,
    IndexState,
    OpinionListResponse,
    OpinionRecordResponse,
    OpinionRetractResponse,
    SearchResponse,
    StatusResponse,
    UnwatchResponse,
    WatchedRef,
)
from rbtr.domain.models import ChunkKind, RefSource
from rbtr.domain.opinion import OpinionState, Origin


@dataclass(frozen=True)
class RenderScenario:
    """A model to emit and what its rendered output should show."""

    model: BaseModel
    expected: tuple[str, ...]
    forbidden: tuple[str, ...] = ()


def _hit(*, repo_path: str | None) -> SearchHitOut:
    """A search hit for one file, optionally repo-attributed."""
    return SearchHitOut(
        id="c1",
        repo_path=repo_path,
        file_paths=["src/main.py"],
        kind=ChunkKind.FUNCTION,
        name="main",
        preview=Preview.from_content("def main(): ...", limit=config.search_preview_lines),
        line_start=1,
        line_end=1,
        score=0.9,
    )


@case(tags=["search"])
def case_search_attributed() -> RenderScenario:
    """A cross-repo hit is prefixed with its repo name."""
    return RenderScenario(
        model=SearchResponse(results=[_hit(repo_path="/projects/widgets")], resolved=None),
        expected=("widgets/src/main.py",),
    )


@case(tags=["search"])
def case_search_unattributed() -> RenderScenario:
    """A workspace hit shows the bare path, no repo prefix."""
    return RenderScenario(
        model=SearchResponse(
            results=[_hit(repo_path=None)], resolved=ResolvedRef(sha="abc", source=RefSource.HEAD)
        ),
        expected=("src/main.py",),
        forbidden=("widgets/src/main.py",),
    )


@case(tags=["search"])
def case_search_preview_anchors_on_match() -> RenderScenario:
    """A deep match shows the signature line, then the matched line.

    The match sits at offset 5, past the 4-line window, so the
    preview keeps the chunk's first line (the signature) for
    orientation, drops the lines in between, and anchors on the
    matched line.
    """
    content = """\
def big_function():
a = 1
GAP_HIDDEN = 2
c = 3
d = 4
NEEDLE_HERE = 5
e = 6
f = 7
"""
    hit = SearchHitOut(
        id="c1",
        file_paths=["src/big.py"],
        kind=ChunkKind.FUNCTION,
        name="big",
        language="python",
        preview=Preview.from_content(content, limit=config.search_preview_lines),
        line_start=1,
        line_end=9,
        score=0.9,
        match_line_offset=5,
        matched_terms=["needle_here"],
    )
    return RenderScenario(
        model=SearchResponse(results=[hit], resolved=ResolvedRef(sha="abc", source=RefSource.HEAD)),
        expected=("big_function", "NEEDLE_HERE"),
        forbidden=("GAP_HIDDEN",),
    )


@case(tags=["search"])
def case_search_preview_without_match_shows_head() -> RenderScenario:
    """With no anchor, the preview keeps the first-N lines."""
    content = """\
def visible_top():
    return 1
"""
    hit = SearchHitOut(
        id="c1",
        file_paths=["src/top.py"],
        kind=ChunkKind.FUNCTION,
        name="top",
        language="python",
        preview=Preview.from_content(content, limit=config.search_preview_lines),
        line_start=1,
        line_end=3,
        score=0.9,
    )
    return RenderScenario(
        model=SearchResponse(results=[hit], resolved=ResolvedRef(sha="abc", source=RefSource.HEAD)),
        expected=("visible_top",),
    )


@case(tags=["status"])
def case_status_grouped_by_repo() -> RenderScenario:
    """Cross-repo status groups refs under each repo path."""
    return RenderScenario(
        model=StatusResponse(
            state=IndexState.INDEXED,
            db_path="/db",
            db_size_bytes=3 * 2**19,  # 1.5 MiB
            indexed_refs=[
                IndexedRef(sha="a" * 40, total=10, embedded=10, repo_path="/projects/one"),
                IndexedRef(sha="b" * 40, total=20, embedded=20, repo_path="/projects/two"),
            ],
        ),
        # "indexed repos" header is the cross-repo grouping cue,
        # rendered only in TTY mode — proves the rich path, not JSON. The
        # whole-DB size renders on that line too.
        expected=("indexed repos", "1.5 MiB", "/projects/one", "/projects/two"),
    )


@case(tags=["status"])
def case_status_brackets_a_partial_embed_percentage() -> RenderScenario:
    """A partly embedded ref shows its percentage in brackets."""
    return RenderScenario(
        model=StatusResponse(
            state=IndexState.INDEXED,
            db_path="/db",
            indexed_refs=[
                IndexedRef(sha="a" * 40, total=1200, embedded=512, repo_path="/projects/one")
            ],
        ),
        # The count and the percentage are asserted apart: the percentage
        # carries its own colour, so ANSI sits between them in TTY mode.
        expected=("512 embedded", "(43%)"),
    )


@case(tags=["status"])
def case_status_names_repos_whose_untracked_files_are_not_indexed() -> RenderScenario:
    """A repo over the untracked-file limit is named, with its count and how to exclude."""
    return RenderScenario(
        model=StatusResponse(
            state=IndexState.REPO_NOT_INDEXED,
            db_path="/db",
            untracked_not_indexed={"/projects/one": 6489},
        ),
        expected=("6489 untracked files in /projects/one", ".git/info/exclude"),
    )


@case(tags=["status"])
def case_status_says_the_index_does_not_exist() -> RenderScenario:
    """No index file, or one holding no repo."""
    return RenderScenario(
        model=StatusResponse(state=IndexState.NO_INDEX, repo_path="/projects/one"),
        expected=("the index does not exist",),
    )


@case(tags=["status"])
def case_status_says_this_repo_is_not_indexed() -> RenderScenario:
    """The index exists, so its size and path are shown beside the repo's state."""
    return RenderScenario(
        model=StatusResponse(
            state=IndexState.REPO_NOT_INDEXED,
            repo_path="/projects/one",
            db_path="/db",
            db_size_bytes=2**20,
        ),
        expected=("this repo is not indexed", "1.0 MiB"),
    )


@case(tags=["status"])
def case_status_says_no_repo_is_indexed() -> RenderScenario:
    """Every repo's status, with repos registered but none built."""
    return RenderScenario(
        model=StatusResponse(state=IndexState.REPO_NOT_INDEXED, db_path="/db"),
        expected=("no repo is indexed",),
    )


@case(tags=["status"])
def case_status_says_this_ref_is_not_indexed_and_lists_those_that_are() -> RenderScenario:
    """Reads fall back to the latest indexed commit; the indexed ones are listed."""
    return RenderScenario(
        model=StatusResponse(
            state=IndexState.REF_NOT_INDEXED,
            repo_path="/projects/one",
            db_path="/db",
            indexed_refs=[
                IndexedRef(sha="a" * 40, total=3, embedded=3, names=["main"]),
                IndexedRef(sha="b" * 40, total=4, embedded=4, names=["v1"]),
            ],
        ),
        expected=("this ref is not indexed", "2 other refs of this repo are", "main", "v1"),
    )


@case(tags=["gc"])
def case_gc_reports_freed_chunks_and_scope() -> RenderScenario:
    """GC output shows chunks freed and the repo scope, beside per-repo counts."""
    return RenderScenario(
        model=GcResponse(
            repos_collected=3,
            snapshots_dropped=2,
            file_snapshots_dropped=5,
            edges_dropped=3,
            chunks_freed=4,
            elapsed_seconds=0.1,
        ),
        expected=("2 snapshots", "freed 4 chunks", "across 3 repos"),
    )


@case(tags=["gc"])
def case_gc_reports_compaction_shrink() -> RenderScenario:
    """A compacting gc shows before → after and the signed byte change."""
    return RenderScenario(
        model=GcResponse(
            repos_collected=1,
            snapshots_dropped=1,
            file_snapshots_dropped=1,
            edges_dropped=1,
            chunks_freed=1,
            size_before_bytes=2 * 2**30,  # 2.0 GiB
            size_after_bytes=2**30,  # 1.0 GiB
            elapsed_seconds=0.1,
        ),
        expected=("index 2.0 GiB → 1.0 GiB", "-1.0 GiB"),
    )


@case(tags=["gc"])
def case_gc_reports_compaction_growth() -> RenderScenario:
    """A rewrite that grows the file says so — growth is not hidden."""
    return RenderScenario(
        model=GcResponse(
            repos_collected=1,
            snapshots_dropped=0,
            file_snapshots_dropped=0,
            edges_dropped=0,
            chunks_freed=0,
            size_before_bytes=2**20,  # 1.0 MiB
            size_after_bytes=2 * 2**20,  # 2.0 MiB
            elapsed_seconds=0.1,
        ),
        expected=("index 1.0 MiB → 2.0 MiB", "+1.0 MiB"),
    )


@case(tags=["gc"])
def case_gc_reports_compaction_unchanged() -> RenderScenario:
    """No byte change shows just the size, with no arrow or delta."""
    return RenderScenario(
        model=GcResponse(
            repos_collected=1,
            snapshots_dropped=0,
            file_snapshots_dropped=0,
            edges_dropped=0,
            chunks_freed=0,
            size_before_bytes=2**20,  # 1.0 MiB
            size_after_bytes=2**20,
            elapsed_seconds=0.1,
        ),
        expected=("index 1.0 MiB",),
        forbidden=("→",),
    )


@case(tags=["status"])
def case_status_shows_watch_set() -> RenderScenario:
    """Watched refs render with indexed / pending / unresolvable markers."""
    return RenderScenario(
        model=StatusResponse(
            state=IndexState.INDEXED,
            db_path="/db",
            indexed_refs=[IndexedRef(sha="a" * 40, total=3, embedded=3)],
            watched=[
                WatchedRef(ref="main", sha="a" * 40, indexed=True),
                WatchedRef(ref="feature", sha="b" * 40, indexed=False),
                WatchedRef(ref="deleted", sha=None, indexed=False),
            ],
        ),
        expected=("watching:", "main", "pending", "unresolvable"),
    )


@case(tags=["unwatch"])
def case_unwatch_groups_refs_under_their_repo() -> RenderScenario:
    """Removed refs are grouped by the repo that watched them."""
    return RenderScenario(
        model=UnwatchResponse(
            removed={"/work/alpha": ["gone-branch", "old-tag"], "/work/beta": ["dead"]},
            dry_run=False,
        ),
        expected=("stopped watching", "gone-branch, old-tag", "alpha", "dead", "beta"),
        forbidden=("would",),
    )


@case(tags=["unwatch"])
def case_unwatch_dry_run_speaks_conditionally() -> RenderScenario:
    """A preview says what it would do, not what it did."""
    return RenderScenario(
        model=UnwatchResponse(removed={"/work/alpha": ["gone-branch"]}, dry_run=True),
        expected=("would stop watching", "gone-branch"),
        forbidden=("stopped watching",),
    )


@case(tags=["forget"])
def case_forget_names_each_repo_and_points_at_gc() -> RenderScenario:
    """A forgotten repo is named in full, with the reclaim hint."""
    return RenderScenario(
        model=ForgetResponse(forgotten=["/work/deleted", "/work/gone"], dry_run=False),
        expected=("forgot", "/work/deleted", "/work/gone", "rbtr gc"),
        forbidden=("would",),
    )


@case(tags=["forget"])
def case_forget_dry_run_offers_no_reclaim_hint() -> RenderScenario:
    """A preview has freed nothing, so there is nothing to reclaim."""
    return RenderScenario(
        model=ForgetResponse(forgotten=["/work/deleted"], dry_run=True),
        expected=("would forget", "/work/deleted"),
        forbidden=("rbtr gc",),
    )


@case(tags=["unwatch"])
def case_unwatch_found_nothing() -> RenderScenario:
    """Finding nothing is said out loud, not printed as blank."""
    return RenderScenario(model=UnwatchResponse(), expected=("nothing to unwatch",))


@case(tags=["opinion"])
def case_opinion_record_shows_the_opinion_and_what_it_replaced() -> RenderScenario:
    """A recorded opinion is shown whole, with the ids it superseded."""
    return RenderScenario(
        model=OpinionRecordResponse(
            opinion=OpinionOut(
                id="a1b2c3d4e5f60718",
                language="python",
                statement="Return early rather than nest.",
                example="""\
-    if user:
+    if not user:
""",
                state=OpinionState.LIVE,
                created_at=datetime(2026, 11, 25, 9, 30, tzinfo=UTC),
                origin=Origin.FEEDBACK,
                repo_path="/work/rbtr",
            ),
            superseded=["0f0e0d0c0b0a0908"],
        ),
        expected=(
            "recorded",
            "a1b2c3d4e5f60718",
            "python",
            "live",
            "2026-11-25 09:30",
            "feedback",
            "/work/rbtr",
            "Return early rather than nest.",
            "if not user:",
            "0f0e0d0c0b0a0908",
        ),
    )


@case(tags=["opinion"])
def case_opinion_list_names_each_successor() -> RenderScenario:
    """A superseded opinion names the one that replaced it."""
    return RenderScenario(
        model=OpinionListResponse(
            opinions=[
                OpinionOut(
                    id="0f0e0d0c0b0a0908",
                    language="python",
                    statement="Avoid nesting.",
                    example="-    if user:\n",
                    state=OpinionState.SUPERSEDED,
                    superseded_by="a1b2c3d4e5f60718",
                    created_at=datetime(2026, 11, 24, tzinfo=UTC),
                    origin=Origin.STATED,
                    repo_path=None,
                )
            ]
        ),
        expected=("0f0e0d0c0b0a0908", "superseded by a1b2c3d4e5f60718", "stated"),
    )


@case(tags=["opinion"])
def case_opinion_list_found_nothing() -> RenderScenario:
    """An empty listing is said out loud."""
    return RenderScenario(model=OpinionListResponse(opinions=[]), expected=("no opinions",))


@case(tags=["opinion"])
def case_opinion_retract_names_each_id() -> RenderScenario:
    return RenderScenario(
        model=OpinionRetractResponse(retracted=["a1b2c3d4e5f60718", "0f0e0d0c0b0a0908"]),
        expected=("retracted", "a1b2c3d4e5f60718, 0f0e0d0c0b0a0908"),
    )
