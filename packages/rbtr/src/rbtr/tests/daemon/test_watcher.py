"""Behavioural tests for `rbtr.index.watcher.poll_watched` and `poll_worktree`.

`poll_watched(store)` resolves each repo's `watched_refs` and
returns those whose SHA is not recorded in `indexed_snapshots`.
Scenarios in `cases_watcher.py`.

`poll_worktree(store)` returns repos whose working tree is
dirty and not yet indexed.  Scenarios in
`cases_watcher_worktree.py`.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pygit2
import pytest
from pytest_cases import fixture, parametrize_with_cases

from rbtr.config import config
from rbtr.domain.models import SnapshotRef
from rbtr.git import normalise_repo_path, worktree_tree_sha
from rbtr.index.build import build_index
from rbtr.index.index import Index
from rbtr.index.watcher import (
    DirtyWorktree,
    WatchedTarget,
    pending_builds,
    poll_watched,
    poll_worktree,
)

from .cases_watcher import WatcherScenario
from .cases_watcher_worktree import WorktreeScenario


@dataclass(frozen=True)
class BuiltRepo:
    """A real git repo on disk plus the SHAs of its commits."""

    path: str
    shas: list[str]


@fixture
def sig() -> pygit2.Signature:
    """Author/committer identity shared by every built commit."""
    return pygit2.Signature("t", "t@t.t")


@fixture
@parametrize_with_cases("s")
def scenario(s: WatcherScenario) -> WatcherScenario:
    """Expose each case as the `scenario` fixture for downstream use."""
    return s


@fixture
def built_repos(
    scenario: WatcherScenario,
    sig: pygit2.Signature,
    tmp_path: Path,
) -> dict[str, BuiltRepo]:
    """Materialise every `RepoSpec` in *scenario* to disk."""
    out: dict[str, BuiltRepo] = {}
    for spec in scenario.repos:
        repo_dir = tmp_path / spec.name
        repo_dir.mkdir()
        shas: list[str] = []
        if spec.commits > 0:
            repo = pygit2.init_repository(str(repo_dir), bare=False, initial_head="main")
            for i in range(spec.commits):
                tb = repo.TreeBuilder()
                tb.insert(
                    f"f{i}.py",
                    repo.create_blob(f"# commit {i}\n".encode()),
                    pygit2.GIT_FILEMODE_BLOB,
                )
                parents = [repo.head.target] if not repo.head_is_unborn else []
                new = repo.create_commit("refs/heads/main", sig, sig, f"c{i}", tb.write(), parents)
                shas.append(str(new))
        out[spec.name] = BuiltRepo(path=str(repo_dir), shas=shas)
    return out


@fixture
def seeded_index(
    scenario: WatcherScenario,
    built_repos: dict[str, BuiltRepo],
    index: Index,
) -> Index:
    """Register every repo, build the commit each is indexed at, and seed watched refs."""
    for spec in scenario.repos:
        if not spec.register:
            continue
        built = built_repos[spec.name]
        marked_index = scenario.indexed_at.get(spec.name)
        if marked_index is not None:
            build_index(built.path, built.shas[marked_index], index)
        repo = index.register(built.path)
        with index.session(repo) as ws:
            symbolic = scenario.watched.get(spec.name, [])
            bare = [built.shas[i] for i in scenario.watched_sha_at.get(spec.name, [])]
            ws.add_watched_refs([*symbolic, *bare])
    return index


@fixture
def expected_targets(
    scenario: WatcherScenario,
    built_repos: dict[str, BuiltRepo],
) -> list[WatchedTarget]:
    """Compute the expected `poll_watched` output from the scenario."""
    out: list[WatchedTarget] = []
    for e in scenario.expected:
        built = built_repos[e.repo]
        sha = built.shas[e.sha_index]
        out.append(WatchedTarget(repo_path=built.path, ref=e.ref or sha, snapshot_sha=sha))
    return out


def test_poll_watched(
    seeded_index: Index,
    expected_targets: list[WatchedTarget],
) -> None:
    assert poll_watched(seeded_index) == expected_targets


@fixture
@parametrize_with_cases("s", cases=".cases_watcher_worktree")
def wt_scenario(s: WorktreeScenario) -> WorktreeScenario:
    return s


@fixture
def wt_repo(
    wt_scenario: WorktreeScenario,
    sig: pygit2.Signature,
    tmp_path: Path,
) -> str:
    """Create a real git repo on disk; return its path.

    If `repo_exists` is False, returns a path that doesn't exist.
    """
    repo_dir = tmp_path / "wt_repo"
    if not wt_scenario.repo_exists:
        return str(repo_dir)
    repo_dir.mkdir()
    repo = pygit2.init_repository(str(repo_dir), bare=False, initial_head="main")
    # Initial commit with a tracked file.
    (repo_dir / "main.py").write_text("x = 1\n")
    repo.index.add("main.py")
    repo.index.write()
    tree = repo.index.write_tree()
    repo.create_commit("refs/heads/main", sig, sig, "init", tree, [])
    # Dirty the file if the scenario asks.
    if wt_scenario.dirty_file:
        (repo_dir / "main.py").write_text("x = 2\n")
    if wt_scenario.unreadable_file:
        (repo_dir / "main.py").chmod(0)
    return str(repo_dir)


@fixture
def wt_index(
    wt_scenario: WorktreeScenario,
    wt_repo: str,
    index: Index,
) -> Index:
    """Store with the repo registered, HEAD built, and optionally the worktree tree built."""
    index.register(wt_repo)
    # HEAD is built, so poll() doesn't interfere.
    if wt_scenario.repo_exists:
        build_index(wt_repo, str(pygit2.Repository(wt_repo).head.target), index)
    if wt_scenario.tree_sha_indexed:
        tree_sha = worktree_tree_sha(wt_repo, max_untracked_files=config.max_untracked_files)
        if tree_sha is not None:
            build_index(wt_repo, tree_sha, index)
    return index


def test_poll_worktree(
    wt_scenario: WorktreeScenario,
    wt_index: Index,
    wt_repo: str,
) -> None:
    result = poll_worktree(wt_index)

    if wt_scenario.expected_dirty:
        assert len(result) == 1
        dirty = result[0]
        assert isinstance(dirty, DirtyWorktree)
        assert dirty.repo_path == wt_repo
        # tree_sha should be a valid 40-char hex SHA.
        assert len(dirty.snapshot_sha) == 40
        # And it should match the current worktree_tree_sha.
        assert dirty.snapshot_sha == worktree_tree_sha(
            wt_repo, max_untracked_files=config.max_untracked_files
        )
    else:
        assert result == []


def test_a_poll_that_loses_a_repo_finds_the_rest_next_time(
    fake_repo: str,
    git_repo: pygit2.Repository,
    index: Index,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repo forgotten while a poll reads it abandons that poll; the next
    poll reads the registry afresh and finds the repos that remain."""
    forgotten = index.register(fake_repo)
    remaining = index.register(normalise_repo_path(git_repo.workdir))
    for repo in (forgotten, remaining):
        with index.session(repo) as session:
            session.add_watched_refs(["HEAD"])
    has_indexed = index.has_indexed

    def forget_then_read(*, at: SnapshotRef) -> bool:
        if at.repo == forgotten:
            index.forget(forgotten)
        return has_indexed(at=at)

    monkeypatch.setattr(index, "has_indexed", forget_then_read)

    assert pending_builds(index, frozenset()) == []
    assert [t.repo_path for t in pending_builds(index, frozenset())] == [remaining.repo_path]


def test_poll_watched_never_forgets_a_vanished_repo(
    fake_repo: str, daemon_commit: str, index: Index
) -> None:
    """A repo whose checkout has vanished yields no build target and is
    **not** purged. Forgetting is always an explicit action — the daemon
    must never auto-reclaim, since the path may be transiently absent (an
    unmounted volume)."""
    build_index(fake_repo, daemon_commit, index)
    repo = index.register(fake_repo)
    with index.session(repo) as ws:
        ws.add_watched_refs(["HEAD"])
    registered_before = index.repos()

    shutil.rmtree(fake_repo)  # the checkout disappears
    targets = poll_watched(index)

    assert targets == []  # vanished repo yields no build
    assert index.repos() == registered_before  # still registered — not purged
    assert index.has_indexed(at=repo.at(daemon_commit)) is True  # its data is intact


def test_rbtrs_own_data_inside_a_repo_leaves_it_clean(
    git_repo: pygit2.Repository, isolated_db: Path
) -> None:
    """rbtr's data directory inside a watched repository (`isolated_db`'s,
    under the repository's root) is no change to it, so writing the index
    there does not make the repository due for another build."""
    index = Index.from_config(writable=True)
    try:
        index.register(normalise_repo_path(git_repo.workdir))
        assert poll_worktree(index) == []
    finally:
        index.close()
