"""Tiered name resolution for name_matches.

name_matches resolves a user-supplied symbol name to chunks.
It should prefer exact matches, falling back through tiers:
exact → case-insensitive exact → prefix → substring.
Only the best tier that has matches should be returned.

A qualified name (`Class.method`, `module.Class.method`) resolves to
the symbol whose module and scope end with the qualifier.
"""

from __future__ import annotations

import dataclasses

import pygit2
import pytest

from rbtr.config import config
from rbtr.domain.models import SnapshotRef
from rbtr.git import normalise_repo_path
from rbtr.index.build import build_index
from rbtr.index.index import Index
from rbtr.languages.manager import get_manager
from rbtr_lang_python.plugin import python

from ..conftest import make_commit


@pytest.fixture(scope="module")
def name_ref(module_index: Index, module_repo: pygit2.Repository) -> SnapshotRef:
    """A snapshot, built into `module_index`, whose symbols create name ambiguity.

    - `Chunk` (class) in models.py
    - `make_chunk` (function) in conftest.py
    - `_CHUNK_SQL` (variable) in store.py
    - `fuse_scores` (function) in search.py
    - `fuse` (function) in fuse.py — prefix collision
    """
    models = b"""\
class Chunk:
    pass
"""
    conftest = b"""\
def make_chunk():
    pass
"""
    store = b"""\
_CHUNK_SQL = "SELECT 1"
"""
    search = b"""\
def fuse_scores():
    pass
"""
    fuse = b"""\
def fuse():
    pass
"""
    files = {
        "src/models.py": models,
        "tests/conftest.py": conftest,
        "src/store.py": store,
        "src/search.py": search,
        "src/fuse.py": fuse,
    }
    sha = str(make_commit(module_repo, files, ref="refs/heads/names"))
    path = normalise_repo_path(module_repo.workdir)
    build_index(path, sha, module_index)
    return module_index.register(path).at(sha)


@pytest.mark.parametrize(
    ("pattern", "expected_names"),
    [
        # Tier 1: exact match
        ("Chunk", {"Chunk"}),
        ("fuse_scores", {"fuse_scores"}),
        ("make_chunk", {"make_chunk"}),
        # Tier 2: case-insensitive exact
        ("chunk", {"Chunk"}),
        ("FUSE_SCORES", {"fuse_scores"}),
        # Tier 3: prefix (no exact/iexact for "fuse_" exists)
        ("fuse_", {"fuse_scores"}),
        # Tier 4: substring (no higher tier matches "unk")
        ("unk", {"Chunk", "make_chunk", "_CHUNK_SQL"}),
        # `_` stands for one character, `%` for any run
        ("fuse_score_", {"fuse_scores"}),
        ("fuse%res", {"fuse_scores"}),
    ],
    ids=[
        "exact-Chunk",
        "exact-fuse_scores",
        "exact-make_chunk",
        "iexact-chunk",
        "iexact-FUSE_SCORES",
        "prefix-fuse_",
        "substring-unk",
        "underscore-wildcard",
        "percent-wildcard",
    ],
)
def test_name_matches_tiering(
    module_index: Index,
    name_ref: SnapshotRef,
    pattern: str,
    expected_names: set[str],
) -> None:
    assert set(module_index.name_matches(pattern, within=[name_ref])["name"]) == expected_names


@pytest.fixture(scope="module")
def qualified_ref(module_index: Index, module_repo: pygit2.Repository) -> SnapshotRef:
    """A snapshot, built into `module_index`, whose symbols are told apart only by where they are.

    - `add_cli_args` in `EngineArgs` and in `AsyncEngineArgs`, two files
    - `m` in the nested scope `Outer::Inner`
    - the doc heading `Release 1.2`, whose own name holds a separator
    """
    arg_utils = b"""\
class EngineArgs:
    def add_cli_args(self):
        pass
"""
    async_args = b"""\
class AsyncEngineArgs:
    def add_cli_args(self):
        pass
"""
    models = b"""\
class Outer:
    class Inner:
        def m(self):
            pass
"""
    changes = b"""\
# Release 1.2

Notes.
"""
    files = {
        "pkg/engine/arg_utils.py": arg_utils,
        "pkg/engine/async_args.py": async_args,
        "pkg/models.py": models,
        "CHANGES.md": changes,
    }
    sha = str(make_commit(module_repo, files, ref="refs/heads/qualified"))
    path = normalise_repo_path(module_repo.workdir)
    build_index(path, sha, module_index)
    return module_index.register(path).at(sha)


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("EngineArgs.add_cli_args", {("EngineArgs", "add_cli_args")}),
        ("EngineArgs.add_cli", {("EngineArgs", "add_cli_args")}),
        (
            "add_cli_args",
            {("EngineArgs", "add_cli_args"), ("AsyncEngineArgs", "add_cli_args")},
        ),
        ("Inner.m", {("Outer::Inner", "m")}),
        ("Outer.m", set()),
        ("Other.add_cli_args", set()),
        ("pkg.engine.arg_utils.EngineArgs.add_cli_args", {("EngineArgs", "add_cli_args")}),
        ("pkg.models.Inner.m", set()),
        ("Release 1.2", {("", "Release 1.2")}),
    ],
    ids=[
        "scope",
        "last-part-by-tier",
        "bare-name-finds-every-scope",
        "scope-suffix",
        "scope-gap-finds-nothing",
        "wrong-scope-does-not-fall-back",
        "module-then-scope",
        "after-a-module-the-scope-is-whole",
        "literal-name-with-separator",
    ],
)
def test_name_matches_qualified(
    module_index: Index,
    qualified_ref: SnapshotRef,
    pattern: str,
    expected: set[tuple[str, str]],
) -> None:
    found = module_index.name_matches(pattern, within=[qualified_ref])
    assert set(found.select("scope", "name").iter_rows()) == expected


@pytest.mark.parametrize(
    ("separators", "pattern", "expected"),
    [
        ([".", "#", "/"], "EngineArgs#add_cli_args", {("EngineArgs", "add_cli_args")}),
        (["."], "EngineArgs#add_cli_args", set()),
        (["."], "EngineArgs::add_cli_args", {("EngineArgs", "add_cli_args")}),
    ],
    ids=["configured-separator", "unconfigured-separator", "scope-separator-always"],
)
def test_qualifier_separators_decide_what_qualifies(
    module_index: Index,
    qualified_ref: SnapshotRef,
    monkeypatch: pytest.MonkeyPatch,
    separators: list[str],
    pattern: str,
    expected: set[tuple[str, str]],
) -> None:
    monkeypatch.setattr(config, "qualifier_separators", separators)
    found = module_index.name_matches(pattern, within=[qualified_ref])
    assert set(found.select("scope", "name").iter_rows()) == expected


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        ("chunk", {"Chunk": 2, "make_chunk": 4, "_CHUNK_SQL": 4}),
        ("fuse", {"fuse": 1, "fuse_scores": 3}),
        ("make chunk", {"make_chunk": 5}),
    ],
    ids=["every-match-with-its-tier", "not-only-the-best", "every-word-in-the-name"],
)
def test_name_tiers_rank_every_chunk_the_request_names(
    module_index: Index, name_ref: SnapshotRef, request_text: str, expected: dict[str, int]
) -> None:
    tiers = module_index.name_tiers(request_text, within=[name_ref])

    named = tiers.join(module_index.chunks(at=name_ref).select("id", "name").unique(), on="id")
    assert dict(named.select("name", "name_tier").iter_rows()) == expected


@pytest.fixture(scope="module")
def other_project_ref(module_index: Index, tmp_path_factory: pytest.TempPathFactory) -> SnapshotRef:
    """Another project, built into `module_index`, holding only `chunk_size`."""
    size = b"""\
def chunk_size():
    pass
"""
    repo = pygit2.init_repository(str(tmp_path_factory.mktemp("other-project")), bare=False)
    sha = str(make_commit(repo, {"size.py": size}, ref="refs/heads/main"))
    path = normalise_repo_path(repo.workdir)
    build_index(path, sha, module_index)
    return module_index.register(path).at(sha)


def test_name_matches_across_projects_keep_the_best_tier(
    module_index: Index, name_ref: SnapshotRef, other_project_ref: SnapshotRef
) -> None:
    """Each project's file returns its own best tier; the search keeps the best of those.

    The other project holds only a prefix match, which its file returns as
    its best; the first project's case-insensitive exact match outranks it.
    """
    within = [name_ref, other_project_ref]
    assert set(module_index.name_matches("chunk", within=within)["name"]) == {"Chunk"}


@pytest.fixture(scope="module")
def inherited_ref(module_index: Index, module_repo: pygit2.Repository) -> SnapshotRef:
    """`Order` extends `Base`, and `Special` extends `Order`, across two files."""
    base = b"""\
class Base:
    def check(self):
        return True

    def save(self):
        return self.check()
"""
    models = b"""\
from base import Base


class Order(Base):
    def save(self):
        return super().save()


class Special(Order):
    pass
"""
    sha = str(
        make_commit(module_repo, {"base.py": base, "models.py": models}, ref="refs/heads/inherited")
    )
    path = normalise_repo_path(module_repo.workdir)
    build_index(path, sha, module_index)
    return module_index.register(path).at(sha)


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("Order.check", {("base.py", "Base", "check")}),
        ("Special.check", {("base.py", "Base", "check")}),
        ("Special.save", {("models.py", "Order", "save"), ("base.py", "Base", "save")}),
        ("Order.missing", set()),
        ("Unknown.check", set()),
    ],
    ids=["a-base", "a-base-of-a-base", "every-base-up-the-chain", "no-base-has-it", "no-class"],
)
def test_a_class_qualified_name_reaches_its_bases_members(
    module_index: Index,
    inherited_ref: SnapshotRef,
    pattern: str,
    expected: set[tuple[str, str, str]],
) -> None:
    found = module_index.name_matches(pattern, within=[inherited_ref])
    assert set(found.select("file_path", "scope", "name").iter_rows()) == expected


@pytest.mark.xfail(
    strict=True,
    reason="names only: an override hides its bases' member, but which one a call reaches "
    "needs the language's resolution order, so every member up the chain is returned",
)
def test_a_class_qualified_name_reaches_the_override_it_calls(
    module_index: Index, inherited_ref: SnapshotRef
) -> None:
    """`Special.save` is `Order.save`, which overrides `Base.save`."""
    found = module_index.name_matches("Special.save", within=[inherited_ref])
    assert set(found.select("file_path", "scope", "name").iter_rows()) == {
        ("models.py", "Order", "save")
    }


@pytest.fixture(scope="module")
def rooted_ref(module_index: Index, module_repo: pygit2.Repository) -> SnapshotRef:
    """`helper` in `src/pkg/tools.py`, a module named `tools` only under the source root `src/pkg`."""
    tools = b"""\
def helper():
    pass
"""
    sha = str(make_commit(module_repo, {"src/pkg/tools.py": tools}, ref="refs/heads/rooted"))
    path = normalise_repo_path(module_repo.workdir)
    build_index(path, sha, module_index)
    return module_index.register(path).at(sha)


def test_a_module_qualifier_resolves_by_the_languages_the_manager_holds_now(
    module_index: Index, rooted_ref: SnapshotRef
) -> None:
    """`tools.helper` names `src/pkg/tools.py` only while Python's source roots include `src/pkg`."""
    rooted = dataclasses.replace(python, source_roots=("src/pkg",))
    before = module_index.name_matches("tools.helper", within=[rooted_ref])
    with get_manager().limited_to(rooted):
        during = module_index.name_matches("tools.helper", within=[rooted_ref])
    after = module_index.name_matches("tools.helper", within=[rooted_ref])
    assert [set(f.select("file_path", "name").iter_rows()) for f in (before, during, after)] == [
        set(),
        {("src/pkg/tools.py", "helper")},
        set(),
    ]
