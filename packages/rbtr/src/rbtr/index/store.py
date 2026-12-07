"""The index's files: one DuckDB instance holding the registry, every project's file and the opinions.

Only `Index` uses `Store` (an import-linter contract keeps it
so).  ARCHITECTURE's "Index files" and "Concurrency model" describe how.
"""

from __future__ import annotations

import contextlib
import shutil
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import dataframely as dy
import duckdb
import polars as pl

# duckdb requires this imported before any thread uses a connection.
import pyarrow  # noqa: F401
import structlog

from rbtr.config import config, index_dir_of, own_dir
from rbtr.domain.models import ReplacedIndex, Repo, SnapshotRef
from rbtr.errors import (
    IndexLockedError,
    IndexMigratingError,
    IndexNotBuiltError,
    RepoNotFoundError,
)
from rbtr.git import common_dir
from rbtr.index import load_sql
from rbtr.index.constants import EMBEDDING_FORMAT_VERSION, SCHEMA_VERSION
from rbtr.index.db import ViewData, build_fts, frame_of, registered_views
from rbtr.index.files import IndexFile, Opinions, Project, Registry, WriteSession
from rbtr.index.migrations import (
    BringForward,
    Chains,
    Current,
    FileKind,
    Migrate,
    Replace,
    chain,
    plan,
    run,
)
from rbtr.index.progress import ProgressCallback, _noop_progress

log = structlog.get_logger(__name__)

_REGISTRY_SQL = load_sql("registry.sql")
_OPINIONS_SQL = load_sql("opinions.sql")
_SCHEMA_SQL = load_sql("schema.sql")
_GET_SCHEMA_VERSION_SQL = load_sql("get_schema_version.sql")
_SET_SCHEMA_VERSION_SQL = load_sql("set_schema_version.sql")
_LIST_PROJECTS_SQL = load_sql("list_projects.sql")
_LIST_REPOS_SQL = load_sql("list_repos.sql")
_GET_EMBEDDING_META_SQL = load_sql("get_embedding_meta.sql")
_COUNT_EMBEDDINGS_SQL = load_sql("count_embeddings.sql")
_CLEAR_ALL_EMBEDDINGS_SQL = load_sql("clear_all_embeddings.sql")
_SET_EMBEDDING_VERSION_SQL = load_sql("set_embedding_version.sql")
_SET_EMBEDDING_MODEL_SQL = load_sql("set_embedding_model.sql")
_GET_PROJECT_SQL = load_sql("get_project.sql")
_INSERT_PROJECT_SQL = load_sql("insert_project.sql")
_SET_PROJECT_FILE_SQL = load_sql("set_project_file.sql")
_DELETE_PROJECT_SQL = load_sql("delete_project.sql")
_REGISTER_REPO_SQL = load_sql("register_repo.sql")
_FORGET_REPO_SQL = load_sql("delete_repo.sql")
# A repo's rows in its project's file, deleted when it is forgotten.
_FORGET_ROWS_SQL = [
    load_sql("delete_snapshots_for_repo.sql"),
    load_sql("delete_edges_for_repo.sql"),
    load_sql("delete_indexed_snapshots_for_repo.sql"),
    load_sql("delete_watched_refs_for_repo.sql"),
]
_LIST_MISSING_REPOS_SQL = load_sql("list_missing_repos.sql")
_SET_MISSING_SINCE_SQL = load_sql("set_missing_since.sql")


class SnapshotRefRow(dy.Schema):
    """The `_snapshot_refs` view: the snapshots a read spans in one file.

    `repo_id` is `Int32` to match the column on `file_snapshots`/`edges`.
    """

    repo_id = dy.Int32(nullable=False)
    snapshot_sha = dy.String(nullable=False)


def snapshot_refs_view(refs: list[SnapshotRef]) -> dy.DataFrame[SnapshotRefRow]:
    """*refs* as a `SnapshotRefRow` frame."""
    frame = pl.DataFrame(
        {
            "repo_id": [r.repo.repo_id for r in refs],
            "snapshot_sha": [r.snapshot_sha for r in refs],
        },
        schema={"repo_id": pl.Int32, "snapshot_sha": pl.String},
    )
    return SnapshotRefRow.validate(frame)


@dataclass(frozen=True)
class RegistryCopy:
    """The store's copy of the registry, which registry each repo to its project's file.

    `Store._sync` replaces it whole after each registry transaction.  It is
    one value, assigned in one step, so a read on another thread registry by
    one registry state or the next, never by maps from two.
    """

    file_of: Mapping[int, str]  # project id → its file
    project_of: Mapping[int, int]  # repo id → its project id
    repos: Mapping[str, Repo]  # path → repo


class Store:
    """One in-memory DuckDB instance with the index's files attached.

    The registry (`index.duckdb`) is attached as `registry`, and every
    project's data file (`index/<uuid>.duckdb`), which the registry
    names, under its alias; the opinion file, beside the registry, as
    `opinions`.  Holding the registry is owning the index:
    DuckDB's file lock on it keeps every other process out, and every
    live data file is attached by the same process.  Every change to the
    registry is one of its methods, which reloads the copy that routes
    reads and writes.  Methods may be called from any thread: each thread
    gets its own cursor per file.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        writable: bool = False,
        migrate: Migrate = Migrate.ON_OPEN,
    ) -> None:
        self.db_path: str | None = str(db_path) if db_path else None
        self._writable = writable
        self._local = threading.local()
        self._pool = ThreadPoolExecutor(thread_name_prefix="rbtr-read")
        # A copy of the registry, reloaded by `sync`.
        self._registry_copy = RegistryCopy(file_of={}, project_of={}, repos={})
        self._retired: list[tuple[str, float]] = []
        self._replaced: ReplacedIndex | None = None
        # Project files waiting for `migrate`, which routing refuses.
        # Replaced whole, so a reader on another thread sees one set or the other.
        self._waiting: dict[str, BringForward] = {}
        self._con = self._connect(":memory:")
        self._load_fts(self._con)
        if db_path is None:
            self._con.execute("ATTACH ':memory:' AS registry")
            self._create(Registry(), _REGISTRY_SQL)
            self._con.execute(f"ATTACH ':memory:' AS {Opinions().alias}")
            self._create(Opinions(), _OPINIONS_SQL)
            return
        path = Path(db_path)
        own_dir(path.parent)
        self._projects_dir.mkdir(exist_ok=True)
        # An in-memory instance spills to `.tmp` in the working directory
        # unless told otherwise; this is where a file database would.
        self._con.execute("SET temp_directory = ?", [f"{path}.tmp"])
        if not writable and not path.exists():
            self._con.close()
            msg = f"No index at {self.db_path}; run `rbtr watch` first."
            raise IndexNotBuiltError(msg)
        self._attach_file(str(self.db_path), Registry().alias)
        # Holding the registry, and so DuckDB's lock on it, no other process
        # opens the index while its files are brought forward.
        chains = {kind: chain(kind) for kind in FileKind}
        try:
            opened = self._bring_registry_forward(chains)
            self._sync()
            self._attach_projects()
            self._waiting = self._bring_project_files_forward(chains, opened)
            self._open_opinions(chains)
            if writable:
                self._delete_unnamed_files()
                for file in self._registry_copy.file_of.values():
                    if file not in self._waiting:
                        self._check_embedding_version(self.session(Project(file)))
            if migrate is Migrate.ON_OPEN:
                self.migrate()
        except BaseException:
            self._con.close()
            raise

    def _attach_file(self, target: str, alias: str) -> None:
        """Attach *target* as *alias*, read-only in a read-only store, or close and raise `IndexLockedError`.

        A read-only attach makes DuckDB refuse every write to the file, and
        lets other read-only stores attach it too.  DuckDB's lock error
        means another process holds the file, and with it the index; its
        file-handle conflict means another store in this process does.
        """
        mode = "" if self._writable else " (READ_ONLY)"
        try:
            self._con.execute(f"ATTACH ? AS {alias}{mode}", [target])
        except (duckdb.IOException, duckdb.ResourceInUseException) as exc:
            message = str(exc).lower()
            if "lock" not in message and "file handle conflict" not in message:
                raise
            log.exception("duckdb_lock_conflict")
            self._con.close()
            msg = (
                "Index database is locked by another process. "
                "If the daemon is running, route commands through it "
                "(`rbtr daemon status` to check)."
            )
            raise IndexLockedError(msg) from exc

    def _create(self, file: IndexFile, schema: str) -> None:
        """Create *schema*'s tables in *file* and record this schema version, in one session.

        A crash before the commit leaves the file without tables, which the
        next writable open creates again.
        """
        with self.session(file) as session:
            session.cursor.execute(schema)
            session.cursor.execute(_SET_SCHEMA_VERSION_SQL, {"schema_version": SCHEMA_VERSION})

    def _bring_registry_forward(self, chains: Chains) -> str | None:
        """Create, migrate in place or replace the registry; return the version it had.

        A read-only store refuses a missing registry with `IndexNotBuiltError`.
        """
        try:
            with self._read(Registry()) as cur:
                rows = cur.sql(_GET_SCHEMA_VERSION_SQL).fetchall()
        except duckdb.CatalogException:
            if not self._writable:
                msg = f"No index at {self.db_path}; run `rbtr watch` first."
                raise IndexNotBuiltError(msg) from None
            self._create(Registry(), _REGISTRY_SQL)
            return SCHEMA_VERSION
        opened = str(rows[0][0]) if rows else None
        match plan(
            chains, FileKind.REGISTRY, opened, current=SCHEMA_VERSION, writable=self._writable
        ):
            case Replace(stored=stored):
                self._replace(stored)
            case BringForward() as step:
                run(self.session(Registry()), step, current=SCHEMA_VERSION)
                log.info("index_file_migrated", file="registry", stored=step.stored)
            case Current():
                pass
        return opened

    def _open_opinions(self, chains: Chains) -> None:
        """Attach the opinion file, creating it or bringing it forward in place.

        `plan` never replaces this file: one too old to migrate raises
        `OpinionsTooOldError`.  A read-only store with no opinion file,
        or one holding no tables, attaches an empty one in memory: it has no
        opinions to read, and reads need no case for their absence.
        """
        opinions = Opinions()
        path = Path(str(self.db_path)).with_name(opinions.file)
        if self._writable or path.exists():
            self._attach_file(str(path), opinions.alias)
            try:
                with self._read(opinions) as cur:
                    rows = cur.sql(_GET_SCHEMA_VERSION_SQL).fetchall()
            except duckdb.CatalogException:
                if self._writable:
                    self._create(opinions, _OPINIONS_SQL)
                    return
            else:
                stored = str(rows[0][0]) if rows else None
                step = plan(
                    chains,
                    FileKind.OPINIONS,
                    stored,
                    current=SCHEMA_VERSION,
                    writable=self._writable,
                )
                if isinstance(step, BringForward):
                    run(self.session(opinions), step, current=SCHEMA_VERSION)
                    log.info("index_file_migrated", file=opinions.alias, stored=step.stored)
                return
            self._con.execute(f"DETACH {opinions.alias}")
        self._con.execute(f"ATTACH ':memory:' AS {opinions.alias}")
        self._create(opinions, _OPINIONS_SQL)

    def _bring_project_files_forward(
        self, chains: Chains, opened: str | None
    ) -> dict[str, BringForward]:
        """Record each project file's version, or return the files to migrate on a copy.

        A file recording no version is taken to be at *opened*, the
        registry's.  A file too old to migrate replaces the index, and then
        none is returned.
        """
        waiting: dict[str, BringForward] = {}
        for file in self._registry_copy.file_of.values():
            with self._read(Project(file)) as cur:
                rows = cur.sql(_GET_SCHEMA_VERSION_SQL).fetchall()
            stored = str(rows[0][0]) if rows else opened
            match plan(
                chains, FileKind.PROJECT, stored, current=SCHEMA_VERSION, writable=self._writable
            ):
                case Replace(stored=stored):
                    self._replace(stored)
                    return {}
                case BringForward(migrations=()) as step:
                    run(self.session(Project(file)), step, current=SCHEMA_VERSION)
                case BringForward() as step:
                    waiting[file] = step
                case Current() if not rows and self._writable:
                    with self.session(Project(file)) as session:
                        session.cursor.execute(
                            _SET_SCHEMA_VERSION_SQL, {"schema_version": SCHEMA_VERSION}
                        )
                case Current():
                    pass
        return waiting

    def _replace(self, stored: str | None) -> None:
        """Replace the index with an empty one, since a file records *stored*, too old to migrate.

        The old project files are left unnamed, for `_delete_unnamed_files`.
        """
        log.warning(
            "index_replaced",
            stored=stored or "none",
            current=SCHEMA_VERSION,
            consequence="every repository must be indexed again",
        )
        for file in self._registry_copy.file_of.values():
            self._con.execute(f"DETACH {Project(file).alias}")
        # The registry's path is unlinked while it is still open, so its
        # lock is held until a new file exists at the path: a process
        # that creates one first wins DuckDB's lock on it, and the attach
        # below then raises `IndexLockedError`.
        path = Path(str(self.db_path))
        path.unlink()
        Path(f"{path}.wal").unlink(missing_ok=True)
        self._con.execute("DETACH registry")
        self._local.cursors = {}
        self._attach_file(str(self.db_path), Registry().alias)
        self._create(Registry(), _REGISTRY_SQL)
        self._sync()
        self._replaced = ReplacedIndex(stored=stored, replaced_at=datetime.now(UTC))

    @property
    def replaced(self) -> ReplacedIndex | None:
        """The index this store replaced on open, or `None` if it replaced none."""
        return self._replaced

    @property
    def migrating(self) -> bool:
        """Whether any project file waits for `migrate`, refusing reads and writes until then."""
        return bool(self._waiting)

    def migrate(self, on_progress: ProgressCallback = _noop_progress) -> None:
        """Migrate each waiting project file on a copy that the registry then names.

        A copy grown past `compact_growth_ratio` is compacted first.  The
        registry records as the file's baseline (`compacted_bytes`, the size
        it was last written whole) the copy before its migrations ran, or the
        compacted copy.  Reports `("migrating", done, total)`.  A failure deletes its copy and raises,
        leaving that file and the rest waiting at their old versions.
        """
        waiting = list(self._waiting.items())
        project_of = {file: project_id for project_id, file in self._registry_copy.file_of.items()}
        for done, (file, step) in enumerate(waiting):
            on_progress("migrating", done, len(waiting))
            new = self._copy(file)
            session = self.session(Project(new))
            try:
                copied_bytes = self._file_bytes(new)
                run(session, step, current=SCHEMA_VERSION)
                self._check_embedding_version(session)
                # A migration that replaced a table leaves the FTS index naming the old one.
                with session:
                    build_fts(session)
                self._cursor(session.file).execute("CHECKPOINT")
            except BaseException:
                self._detach(new)
                raise
            baseline = copied_bytes
            if self._file_bytes(new) > config.compact_growth_ratio * copied_bytes:
                migrated = new
                try:
                    new = self._copy(migrated)
                finally:
                    self._detach(migrated)
                baseline = self._file_bytes(new)
            params = {
                "project_id": project_of[file],
                "file": new,
                "compacted_bytes": baseline,
            }
            with self.session(Registry()) as registry:
                registry.cursor.execute(_SET_PROJECT_FILE_SQL, params)
            self._sync()
            # No read uses a waiting file (`project_file`), so the one replaced is
            # deleted now rather than after `retire_delay_s`.
            self._retired = [(f, at) for f, at in self._retired if f != file]
            self._detach(file)
            self._waiting = {f: s for f, s in self._waiting.items() if f != file}
            log.info(
                "index_file_migrated",
                file=new,
                stored=step.stored,
                migrated=done + 1,
                of=len(waiting),
            )
        if waiting:
            on_progress("migrating", len(waiting), len(waiting))

    def _sync(self) -> None:
        """Reload the copy of the registry, and retire every file it stopped naming.

        Run after each registry transaction.  A file is attached before a
        registry row names it (`_new_file`, `_copy`), so this attaches
        nothing.
        """
        with self._read(Registry()) as cur:
            projects = cur.sql(_LIST_PROJECTS_SQL).fetchall()
            repos = cur.sql(_LIST_REPOS_SQL).fetchall()
        registry = RegistryCopy(
            file_of={int(r[0]): str(r[1]) for r in projects},
            project_of={int(r[0]): int(r[2]) for r in repos},
            repos={str(r[1]): Repo(repo_id=int(r[0]), repo_path=str(r[1])) for r in repos},
        )
        dropped = set(self._registry_copy.file_of.values()) - set(registry.file_of.values())
        self._registry_copy = registry
        for file in dropped:
            self._retire(file)

    def _attach_projects(self) -> None:
        """Attach every file the registry names.

        Another process holding one of them owns the index through a
        registry this process can no longer see, so this one backs out
        with `IndexLockedError`.
        """
        for file in self._registry_copy.file_of.values():
            self._attach(file)

    def _delete_unnamed_files(self) -> None:
        """Delete files no registry row names: the residue of a crash.

        Everything under `index/` that is not a live file or its WAL was
        being built or retired when the process stopped.  Copies left by
        the compaction that once renamed `index.duckdb.compact-*` over the
        index go too.
        """
        named = set(self._registry_copy.file_of.values())
        named |= {f"{file}.wal" for file in named}
        for entry in self._projects_dir.iterdir():
            if entry.name not in named:
                log.info("deleted_unnamed_index_file", file=entry.name)
                _delete(entry)
        path = Path(str(self.db_path))
        for entry in path.parent.glob(f"{path.name}.compact-*"):
            log.info("deleted_unnamed_index_file", file=entry.name)
            _delete(entry)

    @property
    def _projects_dir(self) -> Path:
        """The directory holding the project files, beside the registry."""
        return index_dir_of(Path(str(self.db_path)))

    @staticmethod
    def _connect(dsn: str) -> duckdb.DuckDBPyConnection:
        """Open *dsn* with the configured memory limit and thread count.

        The store's one connection opens through here; every file it
        uses is attached to it, so the limit covers them all.
        """
        return duckdb.connect(
            dsn,
            config={
                "memory_limit": f"{int(config.duckdb_memory_limit)} bytes",
                "threads": config.duckdb_threads,
            },
        )

    def _load_fts(self, con: duckdb.DuckDBPyConnection) -> None:
        """Install and load the full-text-search extension on *con*."""
        con.install_extension("fts")
        con.load_extension("fts")

    def _attach(self, file: str) -> None:
        """Attach the project file named *file* under its alias."""
        target = ":memory:" if self.db_path is None else str(self._projects_dir / file)
        self._attach_file(target, Project(file).alias)

    def _new_file(self) -> str:
        """Create, attach and return a fresh project file with the data schema.

        The registry does not name it yet: until a registry transaction
        does, a crash leaves it for `_delete_unnamed_files`.
        """
        file = f"{uuid4().hex}.duckdb"
        self._attach(file)
        project = Project(file)
        self._create(project, _SCHEMA_SQL)
        session = self.session(project)
        self._check_embedding_version(session)
        # Built on the empty table, so a search never meets a file without one.
        with session:
            build_fts(session)
        return file

    def _file_bytes(self, file: str) -> int:
        """Bytes *file* and its WAL take on disk; zero in memory."""
        if self.db_path is None:
            return 0
        path = self._projects_dir / file
        wal = path.with_name(f"{file}.wal")
        return sum(p.stat().st_size for p in (path, wal) if p.exists())

    def register(self, path: str) -> Repo:
        """Register a repo path and return the repo.

        Idempotent — returns the existing repo if already registered.
        *path* must be canonical, since it is what identifies the repo:
        two spellings of one checkout would become two repos.  Pass it
        through `normalise_repo_path` first, as `build_index` does.

        The checkout joins the project of its git common directory, so a
        linked worktree shares its main checkout's file.  A path git does
        not know is a project of its own.  A new project's file is made
        before one registry transaction names it and registers the repo.
        """
        self.require_writable()
        existing = self.repo_at(path)
        if existing is not None:
            return existing
        shared = common_dir(path) or path
        with self._read(Registry()) as cur:
            rows = cur.sql(_GET_PROJECT_SQL, params={"common_dir": shared}).fetchall()
        project = None
        if not rows:
            file = self._new_file()
            project = {
                "common_dir": shared,
                "file": file,
                "compacted_bytes": self._file_bytes(file),
            }
        with self.session(Registry()) as session:
            if project is not None:
                inserted = session.cursor.execute(_INSERT_PROJECT_SQL, project).fetchall()
                project_id = int(inserted[0][0])
            else:
                project_id = int(rows[0][0])
            params = {"path": path, "project_id": project_id}
            repo_id = int(session.cursor.execute(_REGISTER_REPO_SQL, params).fetchall()[0][0])
        self._sync()
        return Repo(repo_id=repo_id, repo_path=path)

    def forget(self, repo: Repo) -> None:
        """Forget a registered repo, and its project with its last checkout.

        A project's last checkout takes the project with it: one registry
        transaction deletes both rows, and the project's file is retired.
        Otherwise the repo's `file_snapshots`, `edges`, `indexed_snapshots`
        and `watched_refs` are deleted from the project's file in one
        transaction, then its registry row.  Its chunks stay: the project's
        other checkouts share them, so reclaiming the ones it orphans is
        gc's job.
        """
        self.require_writable()
        repo_id = repo.repo_id
        registry = self._registry_copy
        project_id = self._project(repo, registry)
        last = sum(p == project_id for p in registry.project_of.values()) == 1
        if last:
            with self.session(Registry()) as session:
                session.cursor.execute(_FORGET_REPO_SQL, {"repo_id": repo_id})
                session.cursor.execute(_DELETE_PROJECT_SQL, {"project_id": project_id})
        else:
            with self.session(self.project_file(repo)) as session:
                for sql in _FORGET_ROWS_SQL:
                    session.cursor.execute(sql, {"repo_id": repo_id})
            with self.session(Registry()) as session:
                session.cursor.execute(_FORGET_REPO_SQL, {"repo_id": repo_id})
        self._sync()

    def compact(self, repo: Repo) -> None:
        """Rewrite *repo*'s project file into a fresh one, live.

        The file is the project's, so its other checkouts' data is
        rewritten with it.

        Deleting rows does not shrink a DuckDB file: the freed space is
        kept inside it for reuse.  Copying the live data into a fresh file
        is the only way to hand that space back.  The copy (search index
        included) is made and checkpointed, then one registry transaction
        names the new file.  Reads that started on the old file finish on
        it; it is retired.  A failure leaves the old file live and the
        index simply not shrunk.
        """
        self.require_writable()
        self._compact_project(self._project(repo, self._registry_copy))

    def compact_all(self) -> None:
        """Rewrite every project file into a fresh one, as `compact` does."""
        self.require_writable()
        for project_id in list(self._registry_copy.file_of):
            self._compact_project(project_id)

    def _compact_project(self, project_id: int) -> None:
        try:
            new = self._copy(self._registry_copy.file_of[project_id])
        except (OSError, duckdb.Error) as exc:
            log.warning("gc_compaction_failed", error=str(exc))
            return
        params = {
            "project_id": project_id,
            "file": new,
            "compacted_bytes": self._file_bytes(new),
        }
        with self.session(Registry()) as session:
            session.cursor.execute(_SET_PROJECT_FILE_SQL, params)
        self._sync()

    def compact_grown(self, ratio: float) -> int:
        """Compact every project file grown past *ratio* times its baseline.

        The baseline is the file's size when it was last written whole
        (`projects.compacted_bytes`).  Returns how many files were
        compacted.
        """
        self.require_writable()
        with self._read(Registry()) as cur:
            rows = cur.sql(_LIST_PROJECTS_SQL).fetchall()
        grown = [int(r[0]) for r in rows if self._file_bytes(str(r[1])) > ratio * int(r[2])]
        for project_id in grown:
            self._compact_project(project_id)
        return len(grown)

    def rebuild_fts(self) -> int:
        """Rebuild every project file's FTS index; return how many were rebuilt.

        A rebuild writes the index in the loaded FTS extension's format.
        """
        self.require_writable()
        for file in self._registry_copy.file_of.values():
            with self.session(Project(file)) as session:
                build_fts(session)
        return len(self._registry_copy.file_of)

    def missing_since(self) -> dict[Repo, datetime]:
        """When each repo whose path was found gone was first found so."""
        with self._read(Registry()) as cur:
            rows = cur.sql(_LIST_MISSING_REPOS_SQL).fetchall()
        # Stored as UTC without a zone: DuckDB needs `pytz` to return one.
        return {
            Repo(repo_id=int(r[0]), repo_path=str(r[1])): r[2].replace(tzinfo=UTC) for r in rows
        }

    def set_missing_since(self, repo: Repo, when: datetime | None) -> None:
        """Record when *repo*'s path was first found gone; `None` clears it."""
        self.require_writable()
        stored = when.astimezone(UTC).replace(tzinfo=None) if when is not None else None
        with self.session(Registry()) as session:
            session.cursor.execute(
                _SET_MISSING_SINCE_SQL, {"repo_id": repo.repo_id, "missing_since": stored}
            )

    def _retire(self, file: str) -> None:
        """Detach and delete *file* once reads that may be using it are done."""
        self._retired.append((file, time.monotonic() + config.retire_delay_s))

    def retire_due(self) -> None:
        """Detach and delete every retired file whose delay has passed.

        A read started before its file was replaced runs on the old file
        to the end; `retire_delay_s` is far longer than any read.
        """
        now = time.monotonic()
        due = [file for file, at in self._retired if at <= now]
        self._retired = [(file, at) for file, at in self._retired if at > now]
        for file in due:
            self._detach(file)

    def _detach(self, file: str) -> None:
        """Detach *file* and delete it with its WAL."""
        self._con.execute(f"DETACH {Project(file).alias}")
        self._unlink(file)

    def _unlink(self, file: str) -> None:
        """Delete *file* and its WAL from disk, if they are there."""
        if self.db_path is not None:
            for name in (file, f"{file}.wal"):
                (self._projects_dir / name).unlink(missing_ok=True)

    def _check_embedding_version(self, session: WriteSession[Project]) -> None:
        """Clear a file's embeddings if the format version or model changed."""
        with self._read(session.file) as cur:
            rows = cur.sql(_GET_EMBEDDING_META_SQL).fetchall()
            count = cur.sql(_COUNT_EMBEDDINGS_SQL).fetchall()[0][0]
        stored: dict[str, str] = {str(r[0]): str(r[1]) for r in rows}

        stored_version = stored.get("embedding_version", "")
        stored_model = stored.get("embedding_model", "")
        current_version = str(EMBEDDING_FORMAT_VERSION)
        current_model = config.embedding_model

        if stored_version == current_version and stored_model == current_model:
            return

        with session:
            if count > 0:
                log.warning(
                    "embedding_config_changed",
                    stored_model=stored_model or "<none>",
                    current_model=current_model,
                    stored_version=stored_version or "<none>",
                    current_version=current_version,
                    cleared=count,
                )
                session.cursor.execute(_CLEAR_ALL_EMBEDDINGS_SQL)
            session.cursor.execute(
                _SET_EMBEDDING_VERSION_SQL, {"embedding_version": current_version}
            )
            session.cursor.execute(_SET_EMBEDDING_MODEL_SQL, {"embedding_model": current_model})

    def session[F: IndexFile](self, file: F) -> WriteSession[F]:
        """A write session on *file*, on this thread's cursor for it."""
        return WriteSession(self._cursor(file), file)

    def project_file(self, repo: Repo) -> Project:
        """The file holding *repo*'s data; `IndexMigratingError` while it waits for `migrate`."""
        registry = self._registry_copy
        file = registry.file_of[self._project(repo, registry)]
        if file in self._waiting:
            raise IndexMigratingError
        return Project(file)

    @contextlib.contextmanager
    def _read(self, file: IndexFile) -> Iterator[duckdb.DuckDBPyConnection]:
        """This thread's read cursor on *file*, in a read-only transaction for the block.

        DuckDB refuses any write in it, even on a writable store.  The
        cursor is not the one write sessions use, so a read during a write
        session on this thread sees committed rows and leaves the session's
        transaction alone.  The rollback at the end also drops views
        registered in the block, so a read materialises its result before
        the block ends.
        """
        cur = self._cursor(file, read_only=True)
        cur.execute("BEGIN TRANSACTION READ ONLY")
        try:
            yield cur
        finally:
            cur.rollback()

    def _cursor(self, file: IndexFile, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
        """This thread's write cursor on *file*, or its read cursor, which has `USE`d it.

        Caches one cursor per thread, file and use to avoid the overhead of
        `connection.cursor()` on every operation (which triggers `getcwd`
        + `stat` syscalls in DuckDB); a fresh cursor and its `USE` cost
        about 60 µs more than a cached one.  A cached cursor is shared by
        every later call on the thread, so a read must leave no result
        open on it.
        """
        cursors: dict[tuple[str, bool], duckdb.DuckDBPyConnection] = (
            self._local.__dict__.setdefault("cursors", {})
        )
        cur = cursors.get((file.alias, read_only))
        if cur is None:
            cur = self._con.cursor()
            cur.execute(f"USE {file.alias}")
            cursors[(file.alias, read_only)] = cur
        return cur

    def sql_in[S: dy.Schema](
        self,
        scope: Repo | Opinions,
        sql: str,
        params: Mapping[str, object],
        schema: type[S],
        **views: ViewData,
    ) -> dy.DataFrame[S]:
        """*sql*'s rows in *scope*'s file, as a frame of *schema*: a repo's project file, or the opinion file.

        *sql* names its tables with no database: it runs through a cursor
        that has `USE`d the file, in a `_read` transaction. *views* are
        registered under their keyword names for the read and dropped when
        it ends. Raises `IndexMigratingError` while a repo's file waits for
        `migrate`. A read at snapshots goes through `sql_within`, which
        provides `_snapshot_refs`.
        """
        file = scope if isinstance(scope, Opinions) else self.project_file(scope)
        with (
            self._read(file) as read,
            registered_views(read, **views) as cur,
        ):
            return frame_of(cur.sql(sql, params=params), schema)

    def sql_within[S: dy.Schema](
        self,
        within: list[SnapshotRef],
        sql: str,
        params: Mapping[str, object],
        schema: type[S],
        **views: ViewData,
    ) -> list[dy.DataFrame[S]]:
        """*sql*'s rows in each project file that holds a ref in *within*, one frame of *schema* each.

        *sql* names its tables with no database: it runs on each file on
        its own, through a cursor that has `USE`d that file, in a `read`
        transaction, so it sees only that project's rows. The refs a file
        holds are registered beside them as the view `_snapshot_refs`, and
        *views* under their keyword names. `_snapshot_refs` is `Store`'s to
        provide: only it knows which refs each file holds, so every read
        whose SQL joins it comes through here, even for one ref. Frames come
        back in the order of each project's first ref in *within*, for the
        caller to merge.

        Several files are read at once, each on a pool thread with its own
        cursor: a statement has a fixed cost on every file, which reading
        them in turn would pay once per file. Refs are grouped by project
        with one registry copy, and each group reads its project's file as
        its read starts: a file a compaction replaced while the group waited
        for a thread is deleted after `retire_delay_s`.
        """
        registry = self._registry_copy
        groups: dict[int, list[SnapshotRef]] = {}
        for ref in within:
            groups.setdefault(self._project(ref.repo, registry), []).append(ref)

        def run(project_id: int, refs: list[SnapshotRef]) -> dy.DataFrame[S]:
            # The project's file as the read starts; a project forgotten
            # since is read from the file it had when the call began.
            file = self._registry_copy.file_of.get(project_id, registry.file_of[project_id])
            if file in self._waiting:
                raise IndexMigratingError
            with (
                self._read(Project(file)) as read,
                registered_views(read, _snapshot_refs=snapshot_refs_view(refs), **views) as cur,
            ):
                return frame_of(cur.sql(sql, params=params), schema)

        if len(groups) <= 1:
            return [run(project_id, refs) for project_id, refs in groups.items()]
        return list(self._pool.map(run, groups.keys(), groups.values()))

    def sql_in_each_project[S: dy.Schema](
        self, sql: str, params: Mapping[str, object], schema: type[S]
    ) -> list[dy.DataFrame[S]]:
        """*sql*'s rows in every live project file, one frame of *schema* each, read at once.

        As `sql_within`, for every project rather than the ones some refs name.
        Raises `IndexMigratingError` while any file waits for `migrate`.
        """
        if self._waiting:
            raise IndexMigratingError
        chosen = dict(self._registry_copy.file_of)

        def run(project_id: int, file: str) -> dy.DataFrame[S]:
            # As in `sql_within`: the project's file as the read starts, or the
            # file it had when the call began if it has been forgotten since.
            current = self._registry_copy.file_of.get(project_id, file)
            with self._read(Project(current)) as cur:
                return frame_of(cur.sql(sql, params=params), schema)

        return list(self._pool.map(run, chosen.keys(), chosen.values()))

    def close(self) -> None:
        """Delete retired files and close the database connection."""
        self._pool.shutdown()
        for file, _at in self._retired:
            self._detach(file)
        self._retired = []
        self._con.close()

    def disk_size_bytes(self) -> int:
        """Total bytes the index occupies on disk: its files and their WALs.

        The registry, every live project file and the opinion file.  A file a compaction
        replaced is not counted: it is deleted once `retire_delay_s` has
        passed.  It counts the actual files, so it is non-zero as soon as
        anything is committed and never depends on whether a write-ahead
        log has been consolidated.  Zero for an in-memory store.
        """
        if self.db_path is None:
            return 0
        registry = Path(self.db_path)
        files = [registry, registry.with_name(f"{registry.name}.wal")]
        files += [
            registry.with_name(Opinions.file),
            registry.with_name(f"{Opinions.file}.wal"),
        ]
        for file in self._registry_copy.file_of.values():
            files += [self._projects_dir / file, self._projects_dir / f"{file}.wal"]
        return sum(p.stat().st_size for p in files if p.exists())

    def require_writable(self) -> None:
        """Raise `RuntimeError` unless this process may change the index."""
        if not self._writable:
            msg = "Writing to the index requires a writable Index (pass writable=True)"
            raise RuntimeError(msg)

    def _project(self, repo: Repo, registry: RegistryCopy) -> int:
        """The project *repo* belongs to in *registry*; `RepoNotFoundError` if none."""
        project_id = registry.project_of.get(repo.repo_id)
        if project_id is None:
            msg = f"Repo not registered: {repo.repo_path}"
            raise RepoNotFoundError(msg)
        return project_id

    def repo_at(self, path: str) -> Repo | None:
        """The repo registered at *path*, matched exactly; `None` if there is none."""
        return self._registry_copy.repos.get(path)

    def repos(self) -> list[Repo]:
        """Every registered repo, in the order they were registered."""
        return sorted(self._registry_copy.repos.values(), key=lambda repo: repo.repo_id)

    def _copy(self, old: str) -> str:
        """Copy the project file *old*, search index included, into a fresh one; return its name.

        Until a registry transaction names the copy, a crash leaves it for
        `_delete_unnamed_files`.  A failure deletes the copy and re-raises.
        """
        new = f"{uuid4().hex}.duckdb"
        try:
            self._attach(new)
            # Both aliases are ones the store made (`Project.alias`).
            with self.session(Project(new)) as session:
                session.cursor.execute(
                    f"COPY FROM DATABASE {Project(old).alias} TO {Project(new).alias}"
                )
            self._cursor(Project(new)).execute("CHECKPOINT")
        except (OSError, duckdb.Error):
            # The attach itself may be what failed.
            with contextlib.suppress(duckdb.Error):
                self._con.execute(f"DETACH {Project(new).alias}")
            self._unlink(new)
            raise
        return new


def _delete(path: Path) -> None:
    """Delete the file or directory at *path*."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
