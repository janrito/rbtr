"""Schema DDL, index files, version handling, and DB lifecycle tests.

Covers:
- The registry and the project files it names, and the opinion file
- Migrating each file from an older schema version, or refusing to
- Replacing an index too old to migrate
- Embedding version/model change
- DB reopen, dual-open
- FTS persistence across reopen
"""

from __future__ import annotations

import importlib.resources
import itertools
from collections.abc import Iterator
from pathlib import Path

import duckdb
import polars as pl
import pygit2
import pytest
import structlog
from pytest_cases import filters as ft, fixture, parametrize_with_cases
from pytest_mock import MockerFixture

from rbtr.config import config, index_dir_of
from rbtr.domain.models import (
    EmbeddingState,
)
from rbtr.errors import (
    IndexLockedError,
    IndexMigratingError,
    IndexNotBuiltError,
    RepoNotFoundError,
)
from rbtr.git import normalise_repo_path
from rbtr.index import load_sql
from rbtr.index.build import build_index
from rbtr.index.constants import EMBEDDING_FORMAT_VERSION, SCHEMA_VERSION
from rbtr.index.embed import embed_index
from rbtr.index.embeddings import Embedder
from rbtr.index.files import IndexFile, Opinions, Project, Registry, WriteSession
from rbtr.index.index import Index
from rbtr.index.migrations import BringForward, FileKind, Migrate, chain, parse_calver, run
from rbtr.tests.conftest import make_commit

from .cases_index_versioning import (
    FileAfter,
    MigrationScenario,
    OpinionsScenario,
    VersioningScenario,
)


@pytest.fixture
def seeded_commit(fake_repo: str) -> str:
    """A commit of `fake_repo` holding one module, defining `add`."""
    repo = pygit2.Repository(fake_repo)
    return str(
        make_commit(
            repo,
            {
                "maths.py": b"""\
def add(a, b):
    return a + b
"""
            },
            parents=[repo.head.peel(pygit2.Commit).id],
        )
    )


def test_registry_and_project_file_hold_their_tables(tmp_path: Path) -> None:
    """The registry holds the repos; a registered repo's file, in `index_dir_of` the registry, holds its data.

    The opinion file, `opinions.duckdb` beside the registry, holds the opinions.
    """
    index = Index(tmp_path / "index.duckdb", writable=True)
    index.register("/repo")
    index.close()
    query = "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
    with duckdb.connect(str(tmp_path / "index.duckdb"), read_only=True) as con:
        registry = {row[0] for row in con.sql(query).fetchall()}
    (project_file,) = index_dir_of(tmp_path / "index.duckdb").glob("*.duckdb")
    with duckdb.connect(str(project_file), read_only=True) as con:
        data = {row[0] for row in con.sql(query).fetchall()}
    with duckdb.connect(str(tmp_path / "opinions.duckdb"), read_only=True) as con:
        opinions = {row[0] for row in con.sql(query).fetchall()}
    assert {"meta", "projects", "repos"} <= registry
    assert {"meta", "file_snapshots", "chunks", "edges", "indexed_snapshots"} <= data
    assert "repos" not in data
    assert opinions == {"meta", "opinions"}


@fixture
@parametrize_with_cases(
    "scenario",
    cases=".cases_index_versioning",
    filter=~(ft.has_tag("migration") | ft.has_tag("opinions")),
)
def reopened(
    scenario: VersioningScenario,
    tmp_path: Path,
    chains: Path,
    mocker: MockerFixture,
    fake_repo: str,
    seeded_commit: str,
    stubbed_embedder: Embedder,
) -> Iterator[tuple[Index, VersioningScenario]]:
    path = tmp_path / "index.duckdb"
    before = scenario.before

    if before.create_bare_file:
        with duckdb.connect(str(path)) as con:
            con.execute("CREATE TABLE dummy (x INT)")
    else:
        seed = Index(path, writable=True)
        if before.built:
            build_index(fake_repo, seeded_commit, seed)
            if before.embedded:
                embed_index(
                    seed, at=seed.repo(fake_repo).at(seeded_commit), embedder=stubbed_embedder
                )
        else:
            seed.register(fake_repo)
        (project_file,) = (path.parent / "index").glob("*.duckdb")
        seed.close()

        # The schema version is the registry's; the embedding meta, the file's.
        updates: list[tuple[Path, str, str]] = []
        if before.schema_version != "":
            updates.append((path, "schema_version", str(before.schema_version)))
        if before.embedding_model is not None:
            updates.append((project_file, "embedding_model", before.embedding_model))
        if before.embedding_version is not None:
            updates.append((project_file, "embedding_version", before.embedding_version))
        for file, key, value in updates:
            with duckdb.connect(str(file)) as con:
                con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", [key, value])

    for name, sql in scenario.migrations.items():
        (chains / name).parent.mkdir(exist_ok=True)
        (chains / name).write_text(sql)
    if scenario.current is not None:
        mocker.patch("rbtr.index.store.SCHEMA_VERSION", scenario.current)
    if scenario.config_embedding_model is not None:
        mocker.patch(
            "rbtr.index.writer.config.embedding_model",
            scenario.config_embedding_model,
        )

    index = Index(path, writable=True)
    try:
        yield index, scenario
    finally:
        index.close()


def test_chunks_survive_matches_scenario(
    reopened: tuple[Index, VersioningScenario], seeded_commit: str
) -> None:
    index, scenario = reopened
    if not scenario.before.built:
        return
    if scenario.expected_chunks_survive:
        [repo] = index.repos()
        assert not index.chunks(at=repo.at(seeded_commit)).is_empty(), "expected chunks to survive"
    else:
        assert index.repos() == [], "expected the index to be replaced"
        projects = Path(str(index.db_path)).parent / "index"
        assert list(projects.iterdir()) == [], "expected project files deleted"


def test_embeddings_survive_matches_scenario(
    reopened: tuple[Index, VersioningScenario], seeded_commit: str
) -> None:
    index, scenario = reopened
    if not scenario.before.embedded:
        return
    if not scenario.expected_chunks_survive:
        return
    [repo] = index.repos()
    chunks = index.chunks(at=repo.at(seeded_commit))
    any_embedded = (chunks["embedding_state"] != EmbeddingState.NONE).any()
    if scenario.expected_embeddings_survive:
        assert any_embedded, "expected some embedding to survive"
    else:
        assert not any_embedded, "expected embeddings to be cleared"


def test_embedding_meta_stored_after_change(reopened: tuple[Index, VersioningScenario]) -> None:
    index, scenario = reopened
    if not scenario.expected_meta_stored:
        return
    index.close()
    (project_file,) = (Path(str(index.db_path)).parent / "index").glob("*.duckdb")
    with duckdb.connect(str(project_file), read_only=True) as con:
        rows = con.sql(
            "SELECT key, value FROM meta WHERE key IN ('embedding_model', 'embedding_version')"
        ).fetchall()
    stored = {str(r[0]): str(r[1]) for r in rows}
    assert stored["embedding_model"] == config.embedding_model
    assert stored["embedding_version"] == str(EMBEDDING_FORMAT_VERSION)


def test_an_index_under_a_path_with_a_quote_opens_and_reopens(
    tmp_path: Path, fake_repo: str, seeded_commit: str
) -> None:
    """A single quote in the index's path reaches DuckDB intact."""
    path = tmp_path / "o'brien" / "index.duckdb"
    seed = Index(path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()

    index = Index(path, writable=True)
    try:
        [repo] = index.repos()
        assert len(index.chunks(at=repo.at(seeded_commit))) == 1
    finally:
        index.close()


def test_reading_a_db_rbtr_never_built_says_it_is_not_built(tmp_path: Path) -> None:
    """A read-only open of a DB with no index in it is `IndexNotBuiltError`.

    Only a writable store builds the schema, so a read that went on would
    fail on the first missing table.
    """
    with pytest.raises(IndexNotBuiltError, match="rbtr watch"):
        Index(tmp_path / "index.duckdb")
    assert not (tmp_path / "index.duckdb").exists()


def test_an_index_older_than_migrations_is_replaced_by_an_empty_one(
    tmp_path: Path, log_output: structlog.testing.LogCapture, fake_repo: str, seeded_commit: str
) -> None:
    """An index older than this rbtr can migrate is replaced whole, its files with it, and the open warns.

    Deleting rows does not shrink a DuckDB file, so the registry is a new
    file and the old project files are deleted.  A leftover too large to
    stand for an empty index would mean the old file was kept.  The index
    says what it replaced, for the daemon to record in discovery.
    """
    path = tmp_path / "index.duckdb"
    seed = Index(path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE padding AS SELECT md5(range::VARCHAR) AS x FROM range(1000000)")
        con.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', '2000.1.1')"
        )
    size_before = path.stat().st_size

    index = Index(path, writable=True)  # too old to migrate -> replaced
    try:
        assert index.repos() == []
        assert list((path.parent / "index").iterdir()) == []
        assert index.replaced is not None
        assert index.replaced.stored == "2000.1.1"
    finally:
        index.close()
    assert path.stat().st_size < size_before / 4
    [warning] = [e for e in log_output.entries if e["event"] == "index_replaced"]
    assert warning["log_level"] == "warning"
    assert warning["stored"] == "2000.1.1"


def test_two_read_only_opens_read_the_index_together(
    tmp_path: Path, fake_repo: str, seeded_commit: str
) -> None:
    """Read-only opens share the index's files, as two read commands with no daemon do."""
    db_path = tmp_path / "index.duckdb"
    seed = Index(db_path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    first, second = Index(db_path), Index(db_path)
    try:
        for index in (first, second):
            [repo] = index.repos()
            assert not index.chunks(at=repo.at(seeded_commit)).is_empty()
    finally:
        first.close()
        second.close()


def test_second_open_in_process_is_locked_out(
    tmp_path: Path, fake_repo: str, seeded_commit: str
) -> None:
    """A second index on an open one is refused and the first keeps working.

    DuckDB attaches a file to one instance per process, so the second index
    meets the index held, as one in another process would.
    """
    db_path = tmp_path / "index.duckdb"
    seed = Index(db_path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    index = Index(db_path, writable=True)
    [repo] = index.repos()
    try:
        with pytest.raises(IndexLockedError):
            Index(db_path)
        assert not index.chunks(at=repo.at(seeded_commit)).is_empty()
    finally:
        index.close()


def test_fts_persists_across_reopen(tmp_path: Path, fake_repo: str, seeded_commit: str) -> None:
    """FTS index survives close + reopen without rebuild."""
    db_path = tmp_path / "index.duckdb"
    index1 = Index(db_path, writable=True)
    build_index(fake_repo, seeded_commit, index1)
    ref = index1.repo(fake_repo).at(seeded_commit)
    assert len(index1.fulltext_matches("add", within=[ref], top_k=5)) == 1
    index1.close()

    index2 = Index(db_path, writable=True)
    assert len(index2.fulltext_matches("add", within=[ref], top_k=5)) == 1
    index2.close()


def test_checkouts_of_one_repository_share_a_project_file(
    git_repo: pygit2.Repository,
    linked_worktree: pygit2.Repository,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A linked worktree joins its main checkout's project; other paths do not.

    Keyed by git's common directory, so a new worktree reuses the file its
    main checkout filled.  A path git does not know is a project of its own.
    """
    index = Index(tmp_path_factory.mktemp("data") / "index.duckdb", writable=True)
    projects = Path(str(index.db_path)).parent / "index"
    try:
        index.register(normalise_repo_path(git_repo.workdir))
        index.register(normalise_repo_path(linked_worktree.workdir))
        assert len(list(projects.glob("*.duckdb"))) == 1
        index.register("/not/a/repository")
        assert len(list(projects.glob("*.duckdb"))) == 2
    finally:
        index.close()


def test_opening_deletes_files_the_registry_does_not_name(
    tmp_path: Path, fake_repo: str, seeded_commit: str
) -> None:
    """A build or retirement a crash interrupted leaves files nothing names.

    Opening the index deletes them, and the copies the compaction that once
    renamed `index.duckdb.compact-*` over the index left beside it.
    """
    path = tmp_path / "index.duckdb"
    seed = Index(path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    projects = tmp_path / "index"
    (named,) = projects.iterdir()
    strays = [projects / "stray.duckdb", projects / "stray.duckdb.wal"]
    for stray in strays:
        stray.write_bytes(b"left by a crash")
    old_copy = tmp_path / "index.duckdb.compact-abc"
    old_copy.write_bytes(b"left by the old compaction")
    old_spill = tmp_path / "index.duckdb.compact-abc.tmp"
    old_spill.mkdir()

    index = Index(path, writable=True)
    [repo] = index.repos()
    try:
        assert list(projects.iterdir()) == [named]
        assert not old_copy.exists()
        assert not old_spill.exists()
        assert not index.chunks(at=repo.at(seeded_commit)).is_empty()
    finally:
        index.close()


def test_forgetting_a_projects_last_checkout_deletes_its_file(
    tmp_path: Path, fake_repo: str, seeded_commit: str
) -> None:
    """The project's file is deleted with its last checkout, and the repo is unknown after.

    Other projects stay as they were.
    """
    index = Index(tmp_path / "index.duckdb", writable=True)
    projects = tmp_path / "index"
    kept = index.register("/kept")
    (kept_file,) = {p.name for p in projects.glob("*.duckdb")}
    build_index(fake_repo, seeded_commit, index)
    forgotten = index.repo(fake_repo)
    (forgotten_file,) = {p.name for p in projects.glob("*.duckdb")} - {kept_file}

    index.forget(forgotten)

    assert index.repos() == [kept]
    with pytest.raises(RepoNotFoundError):
        index.repo(fake_repo)
    with pytest.raises(RepoNotFoundError):
        index.has_indexed(at=forgotten.at(seeded_commit))
    index.close()
    files = {p.name for p in (tmp_path / "index").iterdir()}
    assert kept_file in files
    assert forgotten_file not in files


@fixture
@parametrize_with_cases("scenario", cases=".cases_index_versioning", has_tag="migration")
def migration(
    scenario: MigrationScenario,
    tmp_path: Path,
    chains: Path,
    mocker: MockerFixture,
    fake_repo: str,
    seeded_commit: str,
) -> MigrationScenario:
    """The index at `tmp_path / "index.duckdb"`, its files at *scenario*'s stored versions.

    Its migrations are written under `chains`, and this rbtr's schema
    version is *scenario*'s `current`.
    """
    path = tmp_path / "index.duckdb"
    seed = Index(path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    (project_file,) = (tmp_path / "index").glob("*.duckdb")
    with duckdb.connect(str(path)) as con:
        con.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'", [scenario.registry_stored]
        )
    with duckdb.connect(str(project_file)) as con:
        con.execute("DELETE FROM meta WHERE key = 'schema_version'")
        if scenario.project_stored is not None:
            con.execute("INSERT INTO meta VALUES ('schema_version', ?)", [scenario.project_stored])
    # The opinion file is as old as the registry, so it opens whatever `current` is.
    with duckdb.connect(str(path.with_name("opinions.duckdb"))) as con:
        con.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'", [scenario.registry_stored]
        )
    for name, sql in scenario.migrations.items():
        (chains / name).parent.mkdir(exist_ok=True)
        (chains / name).write_text(sql)
    mocker.patch("rbtr.index.store.SCHEMA_VERSION", scenario.current)
    return scenario


def test_opening_brings_each_file_forward_or_leaves_it(
    migration: MigrationScenario, tmp_path: Path, fake_repo: str, seeded_commit: str
) -> None:
    """Opening runs each file's migrations, or refuses and leaves the files where they were.

    Either way each file records the version its schema has, and an
    index that opens still holds its rows.
    """
    path = tmp_path / "index.duckdb"
    (old_file,) = (tmp_path / "index").glob("*.duckdb")
    if migration.raises is not None:
        with pytest.raises(migration.raises):
            Index(path, writable=migration.writable)
    else:
        index = Index(path, writable=migration.writable)
        try:
            [repo] = index.repos()
            assert not index.chunks(at=repo.at(seeded_commit)).is_empty()
            assert not index.fulltext_matches(
                "add", within=[repo.at(seeded_commit)], top_k=5
            ).is_empty()
            assert index.replaced is None
        finally:
            index.close()
    (project_file,) = (tmp_path / "index").glob("*.duckdb")
    assert (project_file != old_file) == migration.copied
    for file, expected in [
        (path, migration.registry_after),
        (project_file, migration.project_after),
    ]:
        with duckdb.connect(str(file), read_only=True) as con:
            version = con.sql("SELECT value FROM meta WHERE key = 'schema_version'").fetchall()
            added = con.sql(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'added_%'"
            ).fetchall()
        assert (
            FileAfter(version[0][0] if version else None, frozenset(r[0] for r in added))
            == expected
        )


@fixture
@parametrize_with_cases("scenario", cases=".cases_index_versioning", has_tag="opinions")
def opinion_migration(
    scenario: OpinionsScenario, tmp_path: Path, chains: Path, mocker: MockerFixture
) -> OpinionsScenario:
    """An index at `tmp_path / "index.duckdb"` at *scenario*'s `current`, its opinion file at `stored`.

    The opinion migrations are written under `chains`, and this rbtr's
    schema version is `current`.
    """
    path = tmp_path / "index.duckdb"
    Index(path, writable=True).close()
    with duckdb.connect(str(path)) as con:
        con.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", [scenario.current])
    with duckdb.connect(str(path.with_name("opinions.duckdb"))) as con:
        con.execute("DELETE FROM meta WHERE key = 'schema_version'")
        if scenario.stored is not None:
            con.execute("INSERT INTO meta VALUES ('schema_version', ?)", [scenario.stored])
    for name, sql in scenario.migrations.items():
        (chains / name).parent.mkdir(exist_ok=True)
        (chains / name).write_text(sql)
    mocker.patch("rbtr.index.store.SCHEMA_VERSION", scenario.current)
    return scenario


def test_opening_brings_the_opinion_file_forward_in_place_or_refuses_it(
    opinion_migration: OpinionsScenario, tmp_path: Path
) -> None:
    """Opening migrates the opinion file in place, or refuses and leaves it as it was."""
    path = tmp_path / "index.duckdb"
    if opinion_migration.raises is not None:
        with pytest.raises(opinion_migration.raises):
            Index(path, writable=opinion_migration.writable)
    else:
        Index(path, writable=opinion_migration.writable).close()
    with duckdb.connect(str(path.with_name("opinions.duckdb")), read_only=True) as con:
        version = con.sql("SELECT value FROM meta WHERE key = 'schema_version'").fetchall()
        added = con.sql(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'added_%'"
        ).fetchall()
    assert (
        FileAfter(version[0][0] if version else None, frozenset(r[0] for r in added))
        == opinion_migration.after
    )


def test_a_deferred_migration_refuses_its_file_until_it_runs(
    tmp_path: Path, chains: Path, mocker: MockerFixture, fake_repo: str, seeded_commit: str
) -> None:
    """`Migrate.LATER` leaves a project file that migrates on a copy unreadable until `migrate`."""
    path = tmp_path / "index.duckdb"
    seed = Index(path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    (chains / "project").mkdir()
    (chains / "project" / f"{SCHEMA_VERSION}__2099.1.0.sql").write_text("SELECT 1;")
    mocker.patch("rbtr.index.store.SCHEMA_VERSION", "2099.1.0")

    index = Index(path, writable=True, migrate=Migrate.LATER)
    try:
        [repo] = index.repos()
        assert index.migrating
        with pytest.raises(IndexMigratingError):
            index.chunks(at=repo.at(seeded_commit))
        index.migrate()
        assert not index.migrating
        assert not index.chunks(at=repo.at(seeded_commit)).is_empty()
    finally:
        index.close()


def test_a_migrated_file_deletes_the_file_it_replaced_at_once(
    tmp_path: Path, chains: Path, mocker: MockerFixture, fake_repo: str, seeded_commit: str
) -> None:
    """No read uses a file waiting to migrate, so its copy replaces it on disk straight away."""
    path = tmp_path / "index.duckdb"
    seed = Index(path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    (old_file,) = (tmp_path / "index").glob("*.duckdb")
    (chains / "project").mkdir()
    (chains / "project" / f"{SCHEMA_VERSION}__2099.1.0.sql").write_text("SELECT 1;")
    mocker.patch("rbtr.index.store.SCHEMA_VERSION", "2099.1.0")

    index = Index(path, writable=True, migrate=Migrate.LATER)
    try:
        index.migrate()
        assert not old_file.exists()
    finally:
        index.close()


@pytest.mark.parametrize(("ratio", "compacted"), [(1000.0, False), (1.0, True)])
def test_a_copy_a_migration_grew_is_copied_again(
    ratio: float,
    compacted: bool,
    tmp_path: Path,
    chains: Path,
    mocker: MockerFixture,
    fake_repo: str,
    seeded_commit: str,
) -> None:
    """A migration that rebuilds a table leaves the old one's space; past the growth ratio the copy is compacted.

    Either way maintenance measures the file's growth from the data, the
    copy before the migration ran or the compacted one, not from the space
    the rebuild left: the uncompacted file is compacted by maintenance.
    """
    path = tmp_path / "index.duckdb"
    seed = Index(path, writable=True)
    build_index(fake_repo, seeded_commit, seed)
    seed.close()
    (old_file,) = (tmp_path / "index").glob("*.duckdb")
    with duckdb.connect(str(old_file)) as con:
        con.execute("CREATE TABLE padding AS SELECT md5(range::VARCHAR) AS x FROM range(200000)")
    old_bytes = old_file.stat().st_size
    (chains / "project").mkdir()
    (chains / "project" / f"{SCHEMA_VERSION}__2099.1.0.sql").write_text("""\
CREATE TABLE rebuilt AS SELECT * FROM padding;
DROP TABLE padding;
ALTER TABLE rebuilt RENAME TO padding;
""")
    mocker.patch("rbtr.index.store.SCHEMA_VERSION", "2099.1.0")
    mocker.patch("rbtr.index.store.config.compact_growth_ratio", ratio)

    Index(path, writable=True).close()

    (new_file,) = (tmp_path / "index").glob("*.duckdb")
    assert (new_file.stat().st_size < 1.5 * old_bytes) == compacted
    index = Index(path, writable=True)
    try:
        assert index.compact_grown(1.5) == (0 if compacted else 1)
    finally:
        index.close()


@pytest.mark.parametrize(
    ("kind", "schema", "file"),
    [
        (FileKind.REGISTRY, "registry.sql", Registry()),
        (FileKind.PROJECT, "schema.sql", Project("migrated.duckdb")),
        (FileKind.OPINIONS, "opinions.sql", Opinions()),
    ],
)
def test_migrating_a_kind_from_its_base_gives_the_schema_of_a_new_file(
    kind: FileKind, schema: str, file: IndexFile
) -> None:
    """A file migrated through every shipped migration has the schema a new file gets.

    The base is the schema as it stood at the oldest migration's start,
    kept beside the chain as `<start>.base.sql`.  With no migrations, the
    base is the kind's schema file itself.
    """
    migrations = chain(kind)
    directory = importlib.resources.files("rbtr.index") / "sql" / "migrations" / kind
    if migrations:
        base_file = directory / f"{migrations[0].start}.base.sql"
        assert base_file.is_file(), (
            f"the {kind} chain starts at {migrations[0].start} \
but ships no {base_file.name}: add it beside the chain, holding {schema} as it stood \
at {migrations[0].start}"
        )
        base = base_file.read_text(encoding="utf-8")
    else:
        base = load_sql(schema)
    with duckdb.connect() as migrated, duckdb.connect() as fresh:
        migrated.execute(base)
        start = migrations[0].start if migrations else SCHEMA_VERSION
        run(
            WriteSession(migrated, file),
            BringForward(start, tuple(migrations)),
            current=SCHEMA_VERSION,
        )
        fresh.execute(load_sql(schema))
        # DuckDB writes each object's `CREATE` statement from its catalog entry.
        migrated_ddl, fresh_ddl = (
            sorted(
                row
                for catalog in ("duckdb_tables", "duckdb_indexes", "duckdb_sequences")
                for row in con.table_function(catalog).select("sql").fetchall()
            )
            for con in (migrated, fresh)
        )
        assert migrated_ddl == fresh_ddl


@pytest.mark.parametrize("stored", ["2026.10.0", "2026.11.0", "2026.11.1"])
def test_a_project_file_from_before_2026_11_2_is_emptied_and_keeps_its_watched_refs(
    tmp_path: Path, git_repo: pygit2.Repository, repo_path: str, stored: str
) -> None:
    """Chunk ids hash byte spans from 2026.11.2: an older file opens with no chunks, edges or snapshots, its repo and watched refs kept."""
    path = tmp_path / "data" / "index.duckdb"
    files = {
        "m.py": b"""\
def fn():
    return 1
""",
        "app.py": b"from m import fn\n",
    }
    sha = str(make_commit(git_repo, files, parents=[git_repo.head.peel(pygit2.Commit).id]))
    seed = Index(path, writable=True)
    build_index(repo_path, sha, seed)
    repo = seed.register(repo_path)
    with seed.session(repo) as ws:
        ws.add_watched_refs(["main"])
    assert not seed.edges(within=[repo.at(sha)]).is_empty()
    seed.close()
    (project_file,) = (tmp_path / "data" / "index").glob("*.duckdb")
    for file in (project_file, path):
        with duckdb.connect(str(file)) as con:
            con.execute("UPDATE meta SET value = $v WHERE key = 'schema_version'", {"v": stored})

    index = Index(path, writable=True)
    try:
        [repo] = index.repos()
        assert index.watched_refs(repo) == ["main"]
        assert not index.has_indexed(at=repo.at(sha))
        assert index.count_file_snapshots(at=repo.at(sha)) == 0
    finally:
        index.close()
    (project_file,) = (tmp_path / "data" / "index").glob("*.duckdb")
    with duckdb.connect(str(project_file), read_only=True) as con:
        counts = con.sql(
            "SELECT (SELECT count(*) FROM chunks), (SELECT count(*) FROM edges)"
        ).fetchall()
    assert counts == [(0, 0)]


@pytest.mark.parametrize(
    ("stored", "older_edges"),
    [
        (
            "2026.11.2",
            """\
CREATE TABLE older_edges (
  repo_id INTEGER NOT NULL,
  source_id TEXT NOT NULL,
  target_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  snapshot_sha TEXT NOT NULL,
  source_path TEXT NOT NULL,
  target_path TEXT NOT NULL,
  PRIMARY KEY (
    repo_id, snapshot_sha, source_id, target_id, kind, source_path, target_path
  )
);
INSERT INTO older_edges BY NAME
SELECT repo_id, source_id, target_id, kind, snapshot_sha, source_path, target_path
FROM edges;
""",
        ),
        (
            "2026.11.3",
            """\
CREATE TABLE older_edges (
  edge_id UHUGEINT NOT NULL,
  repo_id INTEGER NOT NULL,
  source_id TEXT NOT NULL,
  target_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  snapshot_sha TEXT NOT NULL,
  source_path TEXT NOT NULL,
  target_path TEXT NOT NULL,
  PRIMARY KEY (edge_id)
);
INSERT INTO older_edges BY NAME SELECT id AS edge_id, * EXCLUDE (id) FROM edges;
""",
        ),
    ],
    ids=["keyed-by-seven-columns", "keyed-by-edge-id"],
)
def test_an_older_project_file_keeps_its_edges_keyed_by_one_fingerprint(
    stored: str, older_edges: str, tmp_path: Path, git_repo: pygit2.Repository, repo_path: str
) -> None:
    """An edge's only key is `id`, a fingerprint of its columns: a file from before it keeps every edge."""
    path = tmp_path / "data" / "index.duckdb"
    files = {
        "m.py": b"""\
def fn():
    return 1
""",
        "app.py": b"""\
from m import fn


def run():
    return fn()
""",
    }
    sha = str(make_commit(git_repo, files, parents=[git_repo.head.peel(pygit2.Commit).id]))
    seed = Index(path, writable=True)
    build_index(repo_path, sha, seed)
    repo = seed.register(repo_path)
    before = seed.edges(within=[repo.at(sha)]).sort(pl.all())
    seed.close()
    assert not before.is_empty()
    (project_file,) = (tmp_path / "data" / "index").glob("*.duckdb")
    with duckdb.connect(str(project_file)) as con:
        con.execute(older_edges)
        con.execute("DROP TABLE edges")
        con.execute("ALTER TABLE older_edges RENAME TO edges")
    for file in (project_file, path):
        with duckdb.connect(str(file)) as con:
            con.execute("UPDATE meta SET value = $v WHERE key = 'schema_version'", {"v": stored})

    index = Index(path, writable=True)
    try:
        [repo] = index.repos()
        assert index.edges(within=[repo.at(sha)]).sort(pl.all()).equals(before)
    finally:
        index.close()
    (project_file,) = (tmp_path / "data" / "index").glob("*.duckdb")
    with duckdb.connect(str(project_file), read_only=True) as con:
        keys = con.sql("""\
SELECT constraint_column_names FROM duckdb_constraints()
WHERE table_name = 'edges' AND constraint_type = 'PRIMARY KEY'
""").fetchall()
    assert keys == [(["id"],)]


@pytest.mark.parametrize("kind", list(FileKind))
def test_a_shipped_chain_runs_unbroken_to_this_version(kind: FileKind) -> None:
    """Each migration starts where the one before it ends, and none ends past this version."""
    migrations = chain(kind)
    for earlier, later in itertools.pairwise(migrations):
        assert later.start == earlier.end
    for migration in migrations:
        assert parse_calver(migration.start) < parse_calver(migration.end)
        assert parse_calver(migration.end) <= parse_calver(SCHEMA_VERSION)


def test_packaged_sql_leaves_transactions_to_its_caller() -> None:
    """No packaged statement begins, commits or rolls back: reads and write sessions own the transaction."""
    sql = importlib.resources.files("rbtr.index") / "sql"
    files = [
        file
        for directory in (sql, *(sql / "migrations").iterdir())
        for file in directory.iterdir()
        if file.name.endswith(".sql")
    ]
    with duckdb.connect() as connection:
        controlling = [
            file.name
            for file in files
            if any(
                statement.type == duckdb.StatementType.TRANSACTION
                for statement in connection.extract_statements(file.read_text())
            )
        ]
    assert files
    assert controlling == []
