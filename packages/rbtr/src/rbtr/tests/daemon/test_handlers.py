"""Tests for daemon index handlers — end-to-end via ZMQ.

Uses `running_daemon` fixture which starts a real
server backed by an in-memory Index seeded with test data.
Tests verify typed responses via the actual socket path.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Generator
from pathlib import Path

import pygit2
import pytest
import structlog
from pytest_cases import fixture, parametrize_with_cases
from pytest_mock import MockerFixture

from rbtr.config import config
from rbtr.daemon.client import DaemonClient
from rbtr.daemon.dto import ResolvedRef
from rbtr.daemon.handlers import (
    DaemonConfigHandler,
    FindRefsHandler,
    GcAllHandler,
    ReadSymbolHandler,
    StatusAllHandler,
    StatusHandler,
    UnwatchHandler,
    WatchHandler,
)
from rbtr.daemon.messages import (
    CurrentSnapshot,
    DaemonConfigRequest,
    ErrorCode,
    ErrorResponse,
    ExcludeKinds,
    FindRefsRequest,
    FindRefsResponse,
    GcAllRequest,
    IncludeKinds,
    IndexState,
    ListSymbolsRequest,
    ListSymbolsResponse,
    ReadSymbolRequest,
    ReadSymbolResponse,
    SearchRequest,
    SearchResponse,
    StatusAllRequest,
    StatusRequest,
    StatusResponse,
    UnwatchRequest,
    WatchRequest,
    WatchSetResponse,
)
from rbtr.daemon.server import Daemon
from rbtr.domain.models import (
    ChunkKind,
    EdgeKind,
    EveryRepoGcMode,
    GcMode,
    IndexResult,
    QueryKind,
    RefSource,
)
from rbtr.git import normalise_repo_path
from rbtr.index.activity import Activity
from rbtr.index.build import build_index
from rbtr.index.index import Index
from rbtr.index.progress import ProgressCallback
from rbtr.tests.conftest import make_commit
from rbtr.tests.daemon.cases_handlers import (
    IndexStateScenario,
    StatusRootScenario,
    UnbuiltRefScenario,
)

from .conftest import serving


@pytest.fixture
def unindexed_ref(seeded_index: Index, fake_repo: str) -> str:
    """A real unindexed commit on a branch that leaves HEAD unchanged."""
    return str(
        make_commit(
            pygit2.Repository(fake_repo),
            {"pending.py": b"pending = 1\n"},
            ref="refs/heads/unindexed",
        )
    )


def test_daemon_config_reports_version_config_and_plugins() -> None:
    """The handler wires the daemon's own version, config dump, and
    loaded plugins together; it needs no store or repo."""
    resp = DaemonConfigHandler()(DaemonConfigRequest())
    assert resp.rbtr_version
    assert "chunk_lines" in resp.config
    # Manager records are projected into PluginInfo DTOs by pydantic.
    assert resp.plugins, "expected loaded language plugins"
    assert all(p.package for p in resp.plugins)


@pytest.mark.parametrize("mode", [GcMode.WATCHED, GcMode.WATCHED_ONLY])
def test_gc_all_accepts_a_retention_every_repo_can_answer(
    mode: EveryRepoGcMode, index: Index
) -> None:
    """Both retentions are expressed in each repo's own terms — its HEAD,
    its watch set — so either can be applied to every repo at once."""
    resp = GcAllHandler(index, Activity())(GcAllRequest(mode=mode))

    assert resp.repos_collected == 0  # nothing registered, but not refused


def test_search_returns_results(running_daemon: Daemon, fake_repo: str) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            SearchRequest(workspace=CurrentSnapshot(repo_path=fake_repo), query="load_config")
        )
    assert isinstance(resp, SearchResponse)
    assert len(resp.results) > 0
    names = {r.name for r in resp.results}
    assert "load_config" in names


def test_search_caps_previews_at_the_requested_lines(
    running_daemon: Daemon, fake_repo: str
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            SearchRequest(
                workspace=CurrentSnapshot(repo_path=fake_repo), query="load_config", preview_lines=1
            )
        )
    assert isinstance(resp, SearchResponse)
    hit = next(r for r in resp.results if r.name == "load_config")
    assert hit.preview.text == "def load_config(path):"
    assert hit.preview.clipped is True
    assert hit.preview.total_lines == 2


def test_search_respects_limit(running_daemon: Daemon, fake_repo: str) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            SearchRequest(workspace=CurrentSnapshot(repo_path=fake_repo), query="config", limit=1)
        )
    assert isinstance(resp, SearchResponse)
    assert len(resp.results) <= 1


@pytest.mark.parametrize(
    ("keywords", "variants"),
    [
        (["settings", "configuration"], None),
        (None, ["read configuration from file"]),
    ],
)
def test_search_accepts_expansion_inputs(
    running_daemon: Daemon,
    fake_repo: str,
    keywords: list[str] | None,
    variants: list[str] | None,
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            SearchRequest(
                workspace=CurrentSnapshot(repo_path=fake_repo),
                query="load_config",
                keywords=keywords,
                variants=variants,
            ),
        )
    assert isinstance(resp, SearchResponse)
    assert len(resp.results) > 0


@pytest.mark.parametrize("explain", [True, False])
def test_search_query_kind_only_under_explain(
    running_daemon: Daemon,
    fake_repo: str,
    explain: bool,
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            SearchRequest(
                workspace=CurrentSnapshot(repo_path=fake_repo), query="load_config", explain=explain
            ),
        )
    assert isinstance(resp, SearchResponse)
    assert (resp.query_kind is not None) == explain


def test_search_query_kind_override_without_expansion(
    running_daemon: Daemon,
    fake_repo: str,
) -> None:
    """An explicit query_kind is honoured with no keywords/variants present."""
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            SearchRequest(
                workspace=CurrentSnapshot(repo_path=fake_repo),
                query="load_config",
                query_kind="code",
                explain=True,
            ),
        )
    assert isinstance(resp, SearchResponse)
    assert resp.query_kind == QueryKind.CODE


def test_read_symbol(running_daemon: Daemon, fake_repo: str, daemon_commit: str) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ReadSymbolRequest(repo_path=fake_repo, symbol="load_config"))
    assert isinstance(resp, ReadSymbolResponse)
    assert len(resp.chunks) >= 1
    names = {c.name for c in resp.chunks}
    assert "load_config" in names
    assert resp.resolved == ResolvedRef(sha=daemon_commit, source=RefSource.HEAD)
    assert resp.file_paths is None


def test_read_symbol_returns_variable(running_daemon: Daemon, fake_repo: str) -> None:
    """Module-level VARIABLE chunks are readable like any other symbol."""
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ReadSymbolRequest(repo_path=fake_repo, symbol="MAX_SIZE"))
    assert isinstance(resp, ReadSymbolResponse)
    names = {c.name for c in resp.chunks}
    assert "MAX_SIZE" in names


def test_read_symbol_not_found(running_daemon: Daemon, fake_repo: str) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ReadSymbolRequest(repo_path=fake_repo, symbol="nonexistent_xyz"))
    assert isinstance(resp, ReadSymbolResponse)
    assert len(resp.chunks) == 0


def test_read_symbol_in_an_unregistered_repo_is_repo_not_found(
    running_daemon: Daemon, second_repo: str
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ReadSymbolRequest(repo_path=second_repo, symbol="load_config"))
    assert isinstance(resp, ErrorResponse)
    assert resp.code == ErrorCode.REPO_NOT_FOUND


@parametrize_with_cases("read", prefix="case_unindexed_read_")
def test_an_unindexed_ref_is_an_error_not_an_empty_result(
    running_daemon: Daemon,
    read: SearchRequest | ReadSymbolRequest | ListSymbolsRequest | FindRefsRequest,
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(read)
    assert isinstance(resp, ErrorResponse)
    assert "not indexed" in resp.message


@fixture
@parametrize_with_cases("scenario", prefix="case_unbuilt_")
def scenario_applied(
    runtime_dir: Path,
    seeded_index: Index,
    fake_repo: str,
    scenario: UnbuiltRefScenario,
    write_started: threading.Event,
    write_released: threading.Event,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> Generator[UnbuiltRefScenario]:
    """Serve the scenario's real watched work, held at its native operation."""
    monkeypatch.setattr(config, "embed", False)
    daemon = Daemon(runtime_dir, seeded_index, idle_poll_interval=60, busy_poll_interval=60)
    with seeded_index.session(seeded_index.repo(fake_repo)) as ws:
        ws.add_watched_refs(scenario.watched)

    def build(
        repo_path: str,
        snapshot_sha: str,
        index: Index,
        *,
        on_progress: ProgressCallback,
        stop: threading.Event,
    ) -> IndexResult:
        target = scenario.building
        if target is not None and (repo_path, snapshot_sha) == (
            target.repo.repo_path,
            target.snapshot_sha,
        ):
            write_started.set()
            assert write_released.wait(20), "build was not released"
        return build_index(repo_path, snapshot_sha, index, on_progress=on_progress, stop=stop)

    mocker.patch("rbtr.index.indexer.build_index", side_effect=build)
    with serving(daemon):
        try:
            if scenario.building is not None:
                with DaemonClient(runtime_dir) as client:
                    client.send(
                        WatchRequest(repo_path=scenario.building.repo.repo_path, refs=["building"])
                    )
                assert write_started.wait(10), "native build did not start"
            yield scenario
        finally:
            write_released.set()


def test_an_unindexed_ref_reports_building_only_when_the_daemon_will_index_it(
    runtime_dir: Path,
    fake_repo: str,
    scenario_applied: UnbuiltRefScenario,
) -> None:
    """A read of a ref that is not indexed is told the index is building
    only when the daemon is building that commit of that repo, or will
    because the repo watches the ref; anything else would have the caller
    wait for a build that never comes.
    """
    with DaemonClient(runtime_dir) as client:
        resp = client.send(
            ReadSymbolRequest(repo_path=fake_repo, symbol="load_config", ref=scenario_applied.ref)
        )
    assert isinstance(resp, ErrorResponse)
    assert resp.code == scenario_applied.expected


def test_read_symbol_with_file_paths(running_daemon: Daemon, fake_repo: str) -> None:
    """`file_paths` narrows the lookup to chunks from the listed files.

    Tiered name resolution means `load_config` exact-matches only
    the function definition in `src/config.py`.  The import line
    in `src/app.py` (name `from config import load_config`) is a
    substring match at a lower tier and is excluded.
    """
    with DaemonClient(running_daemon.runtime_dir) as client:
        unscoped = client.send(ReadSymbolRequest(repo_path=fake_repo, symbol="load_config"))
        scoped = client.send(
            ReadSymbolRequest(
                repo_path=fake_repo, symbol="load_config", file_paths=["src/config.py"]
            )
        )
        missing = client.send(
            ReadSymbolRequest(
                repo_path=fake_repo, symbol="load_config", file_paths=["nonexistent.py"]
            )
        )
    assert isinstance(unscoped, ReadSymbolResponse)
    unscoped_files = {c.file_path for c in unscoped.chunks}
    assert "src/config.py" in unscoped_files
    assert "src/app.py" not in unscoped_files  # substring match excluded
    assert isinstance(scoped, ReadSymbolResponse)
    assert len(scoped.chunks) >= 1
    assert all(c.file_path == "src/config.py" for c in scoped.chunks)
    assert isinstance(missing, ReadSymbolResponse)
    assert len(missing.chunks) == 0


def test_read_symbol_file_paths_absolute_end_to_end(running_daemon: Daemon, fake_repo: str) -> None:
    """An absolute scoping path resolves through the full wire path.

    Path-form normalisation itself is covered at the model level
    (`cases_messages.py`); this guards that the normalised request is
    what the daemon deserialises and scopes against stored chunks.
    """
    abs_path = str(Path(fake_repo) / "src/config.py")
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            ReadSymbolRequest(repo_path=fake_repo, symbol="load_config", file_paths=[abs_path])
        )
    assert isinstance(resp, ReadSymbolResponse)
    assert len(resp.chunks) >= 1
    assert all(c.file_path == "src/config.py" for c in resp.chunks)
    assert resp.file_paths == ["src/config.py"]


def test_read_symbol_implicit_falls_back_when_head_unindexed(
    running_daemon: Daemon, fake_repo: str, daemon_commit: str
) -> None:
    """A moved-but-unindexed HEAD resolves to the latest indexed commit.

    Reproduces the session-start race (HEAD advanced or still building)
    where the resolved ref isn't indexed: the implicit lookup should
    fall back rather than report the symbol missing.
    """
    repo = pygit2.Repository(fake_repo)
    sig = pygit2.Signature("t", "t@t.t")
    tree = repo.head.peel(pygit2.Commit).tree.id
    repo.create_commit("HEAD", sig, sig, "second", tree, [repo.head.target])
    assert str(repo.head.target) != daemon_commit

    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ReadSymbolRequest(repo_path=fake_repo, symbol="load_config"))
    assert isinstance(resp, ReadSymbolResponse)
    assert len(resp.chunks) >= 1
    # The response says it read an older commit, not the HEAD asked for.
    assert resp.resolved == ResolvedRef(sha=daemon_commit, source=RefSource.LATEST_INDEXED)


def test_list_symbols(running_daemon: Daemon, fake_repo: str, daemon_commit: str) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ListSymbolsRequest(repo_path=fake_repo, file_path="src/config.py"))
    assert isinstance(resp, ListSymbolsResponse)
    assert len(resp.chunks) >= 1
    names = {c.name for c in resp.chunks}
    assert "load_config" in names
    assert "MAX_SIZE" in names
    assert resp.resolved == ResolvedRef(sha=daemon_commit, source=RefSource.HEAD)
    assert resp.file_path == "src/config.py"


def test_list_symbols_absolute_path_end_to_end(running_daemon: Daemon, fake_repo: str) -> None:
    """An absolute path outlines the file, and the reply names it repo-relative."""
    abs_path = str(Path(fake_repo) / "src/config.py")
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ListSymbolsRequest(repo_path=fake_repo, file_path=abs_path))
    assert isinstance(resp, ListSymbolsResponse)
    assert {c.name for c in resp.chunks} >= {"load_config"}
    assert resp.file_path == "src/config.py"


def test_list_symbols_carries_no_source(running_daemon: Daemon, fake_repo: str) -> None:
    """An outline names symbols and spans them; bodies come from read-symbol."""
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ListSymbolsRequest(repo_path=fake_repo, file_path="src/config.py"))
    assert isinstance(resp, ListSymbolsResponse)
    payload = json.loads(resp.model_dump_json())
    assert payload["chunks"]
    assert all("content" not in chunk for chunk in payload["chunks"])


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        (ExcludeKinds(exclude=[ChunkKind.IMPORT]), {"Application"}),
        (IncludeKinds(include=[ChunkKind.IMPORT]), {"from config import load_config"}),
    ],
    ids=["exclude", "include"],
)
def test_list_symbols_filters_by_kind(
    running_daemon: Daemon,
    fake_repo: str,
    kinds: IncludeKinds | ExcludeKinds,
    expected: set[str],
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(
            ListSymbolsRequest(repo_path=fake_repo, file_path="src/app.py", kinds=kinds)
        )
    assert isinstance(resp, ListSymbolsResponse)
    assert {c.name for c in resp.chunks} == expected


def test_list_symbols_empty_file(running_daemon: Daemon, fake_repo: str) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(ListSymbolsRequest(repo_path=fake_repo, file_path="nonexistent.py"))
    assert isinstance(resp, ListSymbolsResponse)
    assert len(resp.chunks) == 0


def test_find_refs(running_daemon: Daemon, fake_repo: str, daemon_commit: str) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(FindRefsRequest(repo_path=fake_repo, symbol="load_config"))
    assert isinstance(resp, FindRefsResponse)
    assert len(resp.refs) >= 1
    # The reference resolves to the importing chunk in src/app.py.
    assert resp.refs[0].edge == EdgeKind.IMPORTS
    assert resp.refs[0].file_path == "src/app.py"
    # No ref named, clean tree: the read says it used HEAD.
    assert resp.resolved == ResolvedRef(sha=daemon_commit, source=RefSource.HEAD)
    assert resp.file_paths is None


def test_find_refs_with_file_paths(running_daemon: Daemon, fake_repo: str) -> None:
    """`file_paths` narrows name resolution before edges are queried."""
    with DaemonClient(running_daemon.runtime_dir) as client:
        scoped = client.send(
            FindRefsRequest(
                repo_path=fake_repo,
                symbol="load_config",
                file_paths=[f"{fake_repo}/src/config.py"],
            )
        )
        elsewhere = client.send(
            FindRefsRequest(repo_path=fake_repo, symbol="load_config", file_paths=["src/app.py"])
        )
    assert isinstance(scoped, FindRefsResponse)
    assert len(scoped.refs) >= 1
    # The response names the paths it scoped to, repo-relative.
    assert scoped.file_paths == ["src/config.py"]
    assert isinstance(elsewhere, FindRefsResponse)
    assert len(elsewhere.refs) == 0


def test_status_with_index(
    running_daemon: Daemon,
    fake_repo: str,
    daemon_commit: str,
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(StatusRequest(repo_path=fake_repo))
    assert isinstance(resp, StatusResponse)
    assert resp.db_size_bytes is not None  # populated (0 for the in-memory test store)
    assert resp.state is IndexState.INDEXED
    assert len(resp.indexed_refs) == 1
    assert resp.indexed_refs[0].sha == daemon_commit
    assert resp.indexed_refs[0].total > 0
    # The backfilled HEAD watch is surfaced and reported indexed.
    assert any(w.ref == "HEAD" and w.indexed for w in resp.watched)


@parametrize_with_cases("scenario", prefix="case_status_")
def test_status_names_the_repository_it_reports_on(
    running_daemon: Daemon, scenario: StatusRootScenario
) -> None:
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(scenario.request)
    assert isinstance(resp, StatusResponse)
    assert resp.repo_path == scenario.expected


@parametrize_with_cases("scenario", prefix="case_state_")
def test_status_reports_what_the_index_holds(scenario: IndexStateScenario) -> None:
    """The index missing, the repo missing from it, and the read ref missing from the repo are told apart."""
    match scenario.request:
        case StatusAllRequest():
            resp = StatusAllHandler(scenario.index, Activity())(scenario.request)
        case StatusRequest():
            resp = StatusHandler(scenario.index, Activity())(scenario.request)
    assert resp.state is scenario.expected


def test_status_unknown_repo(running_daemon: Daemon, second_repo: str) -> None:
    """Status for an unregistered repo says it is not indexed, and lists no refs.

    `second_repo` is a real repo the seeded store never registered —
    `fake_repo` is the one `running_daemon` serves.
    """
    with DaemonClient(running_daemon.runtime_dir) as client:
        resp = client.send(StatusRequest(repo_path=second_repo))
    assert isinstance(resp, StatusResponse)
    assert resp.state is IndexState.REPO_NOT_INDEXED
    assert resp.indexed_refs == []


#
# `WatchHandler` writes the watch set and nothing else, so these
# drive it against the store directly.


def test_index_always_watches_head(seeded_index: Index, tmp_path: Path) -> None:
    """A repo first seen via `index <ref>` (not startup backfill) still
    watches HEAD — the invariant that HEAD is always watched."""
    other = str(tmp_path / "other")
    WatchHandler(seeded_index)(WatchRequest(repo_path=other, refs=["main"]))
    watched = seeded_index.watched_refs(seeded_index.repo(other))
    assert "HEAD" in watched
    assert "main" in watched


def test_index_records_a_ref_in_the_watch_set(seeded_index: Index, fake_repo: str) -> None:
    """`index` records a ref; dropping one is `UnwatchHandler`."""
    repo = seeded_index.repo(fake_repo)
    added = WatchHandler(seeded_index)(WatchRequest(repo_path=fake_repo, refs=["main"]))
    assert "main" in seeded_index.watched_refs(repo)
    # The reply is the watch set now, each ref with its SHA and state.
    assert isinstance(added, WatchSetResponse)
    assert {w.ref: w.indexed for w in added.watched} == {"HEAD": True, "main": True}


def test_status_reports_watch_set_states(seeded_index: Index, fake_repo: str) -> None:
    """Each watched ref is reported as indexed, pending, or unresolvable."""
    repo = seeded_index.repo(fake_repo)
    pending_sha = "0" * 40  # a bare SHA: resolves to itself, never indexed
    with seeded_index.session(repo) as ws:
        ws.add_watched_refs(["main", pending_sha, "nonexistent-branch"])
    resp = StatusHandler(seeded_index, Activity())(StatusRequest(repo_path=fake_repo))
    watched = {w.ref: w for w in resp.watched}
    assert watched["main"].indexed is True  # resolves to the indexed HEAD
    assert watched[pending_sha].indexed is False
    assert watched[pending_sha].sha == pending_sha
    assert watched["nonexistent-branch"].sha is None  # unresolvable


def test_watch_refs_logs_intent(
    seeded_index: Index,
    fake_repo: str,
    log_output: structlog.testing.LogCapture,
) -> None:
    """Add and remove each emit a correlated intent event."""
    WatchHandler(seeded_index)(WatchRequest(repo_path=fake_repo, refs=["main"]))
    UnwatchHandler(seeded_index)(UnwatchRequest(repo_path=fake_repo, refs=["main"]))
    events = [e["event"] for e in log_output.entries]
    assert "watched_refs_added" in events
    assert "watched_refs_removed" in events


def test_read_symbol_and_find_refs_reach_an_inherited_member(
    module_index: Index, module_repo: pygit2.Repository
) -> None:
    """`Order.check`, where only `Base` defines `check`, reads and finds the refs of `Base.check`."""
    files = {
        "base.py": b"""\
class Base:
    def check(self):
        return True
""",
        "models.py": b"""\
from base import Base


class Order(Base):
    def run(self):
        return self.check()
""",
    }
    sha = str(make_commit(module_repo, files, ref="refs/heads/inherited-handlers"))
    path = normalise_repo_path(module_repo.workdir)
    build_index(path, sha, module_index)

    read = ReadSymbolHandler(module_index)(
        ReadSymbolRequest(repo_path=path, symbol="Order.check", ref=sha)
    )
    refs = FindRefsHandler(module_index)(
        FindRefsRequest(repo_path=path, symbol="Order.check", ref=sha)
    )

    assert [(c.file_path, c.scope, c.name) for c in read.chunks] == [("base.py", "Base", "check")]
    assert [(r.file_path, r.name, r.edge) for r in refs.refs] == [
        ("models.py", "run", EdgeKind.CALLS)
    ]
