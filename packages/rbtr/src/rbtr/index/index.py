"""The code index's API: registry changes and every read.

Writes go through the `ProjectSession` that `Index.session` returns.
ARCHITECTURE's "Data model" describes the files and tables.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import datetime
from pathlib import Path

import dataframely as dy
import polars as pl
import structlog

from rbtr.config import config
from rbtr.domain.edge_frames import ModuleFileRow, ModulePathRow
from rbtr.domain.identity import (
    final_name,
    qualifier_scope,
    qualifier_splits,
    request_parts,
    split_module,
    split_scope,
)
from rbtr.domain.models import (
    ChunkKind,
    EdgeKind,
    IndexedSnapshot,
    ReplacedIndex,
    Repo,
    SnapshotCounts,
    SnapshotRange,
    SnapshotRef,
)
from rbtr.domain.opinion import Opinion, OpinionState, Origin
from rbtr.domain.resolution import module_files
from rbtr.domain.tokenise import search_tokens
from rbtr.errors import (
    OpinionConflictError,
    RepoNotFoundError,
)
from rbtr.index import load_sql
from rbtr.index.db import registered_views
from rbtr.index.files import Opinions
from rbtr.index.migrations import Migrate
from rbtr.index.progress import ProgressCallback, _noop_progress
from rbtr.index.results import (
    CandidateRow,
    ChangedSymbolRow,
    ChunkIdRow,
    ChunkPathResultRow,
    ChunkResultRow,
    CountRow,
    EdgeResultRow,
    FileCandidateRow,
    InboundRefResultRow,
    IndexedSnapshotRow,
    LanguageRow,
    NameReadingRow,
    NameTierRow,
    OpinionRow,
    ScoredChunkResultRow,
    SnapshotCountsRow,
    SnapshotFileRow,
    WatchedRefRow,
    best_name_match,
    edge_weights_view,
    frame_to_snapshot_counts,
)
from rbtr.index.store import Store
from rbtr.index.writer import ProjectSession
from rbtr.languages.manager import get_manager

log = structlog.get_logger(__name__)


# Pre-load all SQL at import time so file I/O is not on the hot path.
GET_CHUNKS_SQL = load_sql("get_chunks.sql")
GET_EDGES_SQL = load_sql("get_edges.sql")
INBOUND_REFS_SQL = load_sql("inbound_refs.sql")
CHANGED_SYMBOLS_SQL = load_sql("changed_symbols.sql")
NAME_TIERS_SQL = load_sql("name_tiers.sql")
GET_CHUNKS_AT_PATHS_SQL = load_sql("get_chunks_at_paths.sql")
SEARCH_FULLTEXT_SQL = load_sql("search_fulltext.sql")
SEARCH_CANDIDATES_SQL = load_sql("search_candidates.sql")
COUNT_ORPHAN_CHUNKS_SQL = load_sql("count_orphan_chunks.sql")
COUNT_GC_DROPPED_CHUNKS_SQL = load_sql("count_gc_dropped_chunks.sql")
GET_CHUNK_PATHS_SQL = load_sql("get_chunk_paths.sql")
CHUNK_COUNTS_BY_SNAPSHOT_SQL = load_sql("chunk_counts_by_snapshot.sql")
DISTINCT_CHUNK_LANGUAGES_SQL = load_sql("distinct_chunk_languages.sql")
HAS_INDEXED_SQL = load_sql("has_indexed.sql")
LIST_INDEXED_COMMITS_SQL = load_sql("list_indexed_snapshots.sql")
LIST_WATCHED_REFS_SQL = load_sql("list_watched_refs.sql")
COUNT_FILE_SNAPSHOTS_SQL = load_sql("count_file_snapshots.sql")
COUNT_EDGES_SQL = load_sql("count_edges.sql")
UNEMBEDDED_CHUNK_IDS_SQL = load_sql("unembedded_chunk_ids.sql")
GET_CHUNKS_BY_ID_SQL = load_sql("get_chunks_by_id.sql")
SNAPSHOTS_TO_EMBED_SQL = load_sql("snapshots_to_embed.sql")
SNAPSHOT_FILE_PATHS_SQL = load_sql("snapshot_file_paths.sql")
LIST_OPINIONS_SQL = load_sql("list_opinions.sql")
GET_OPINIONS_BY_ID_SQL = load_sql("get_opinions_by_id.sql")
INSERT_OPINION_SQL = load_sql("insert_opinion.sql")
SUPERSEDE_PROBLEMS_SQL = load_sql("supersede_problems.sql")
SUPERSEDE_OPINIONS_SQL = load_sql("supersede_opinions.sql")
MISSING_OPINIONS_SQL = load_sql("missing_opinions.sql")
RETRACT_OPINIONS_SQL = load_sql("retract_opinions.sql")


class Index:
    """Synchronous storage access for reads, registry changes and write sessions.

    Reads and registry methods use thread-local cursors and may run on different
    threads. Calls block, so keep them off a UI loop. The caller coordinates
    overlapping write workflows; Index methods do not acquire a shared writer
    lock. Create and use each `ProjectSession` on one thread.

    Read-only by default: registry writes and `session` require `writable=True`
    or raise `RuntimeError`. The caller owns the handle and closes it after all
    users finish.

    Opening brings every file to this schema version, or replaces an index
    too old to migrate; a read-only open refuses to change a file.
    `Migrate.LATER` leaves project files that migrate on a copy for
    `migrate`; until then they raise `IndexMigratingError`.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        writable: bool = False,
        migrate: Migrate = Migrate.ON_OPEN,
    ) -> None:
        self._store = Store(db_path, writable=writable, migrate=migrate)

    @property
    def db_path(self) -> str | None:
        """The registry's path; `None` for an in-memory index."""
        return self._store.db_path

    @property
    def replaced(self) -> ReplacedIndex | None:
        """The index replaced when this one was opened; see `Store.replaced`."""
        return self._store.replaced

    @classmethod
    def from_config(cls, *, writable: bool = False, migrate: Migrate = Migrate.ON_OPEN) -> Index:
        """Open the database at the central DB path."""
        return cls(config.db_path, writable=writable, migrate=migrate)

    def session(self, repo: Repo) -> ProjectSession:
        """Return a transaction context manager for rows belonging to `repo`.

        Create and use it on the same thread. Entry begins a transaction; normal
        exit flushes and commits, exceptional exit rolls back that transaction.
        Writes must satisfy `ProjectSession`'s completion rules. Raise `RuntimeError`
        on a read-only Index.
        """
        self._store.require_writable()
        return ProjectSession(self._store.session(self._store.project_file(repo)), repo)

    def close(self) -> None:
        """Delete retired files and close connections after all users have finished."""
        self._store.close()

    def retire_due(self) -> None:
        """Detach and delete every retired file whose delay has passed."""
        self._store.retire_due()

    def disk_size_bytes(self) -> int:
        """Total bytes the index occupies on disk; see `Store.disk_size_bytes`."""
        return self._store.disk_size_bytes()

    def register(self, path: str) -> Repo:
        """Register a repo path and return the repo; see `Store.register`."""
        return self._store.register(path)

    def forget(self, repo: Repo) -> None:
        """Forget a registered repo; see `Store.forget`."""
        self._store.forget(repo)

    def record_opinion(
        self,
        opinion: Opinion,
        *,
        origin: Origin,
        repo_path: str | None,
        supersedes: list[str],
    ) -> str:
        """Record an opinion, supersede the named live opinions and return its id.

        Raises `OpinionConflictError`, recording nothing, when a supersede
        breaks a rule.
        """
        self._store.require_writable()
        params = {**opinion.model_dump(), "origin": origin.value, "repo_path": repo_path}
        with (
            self._store.session(Opinions()) as session,
            registered_views(session.cursor, _opinion_ids=supersedes) as cur,
        ):
            [(recorded,)] = cur.execute(INSERT_OPINION_SQL, params).fetchall()
            checked = {"by": recorded, "language": opinion.language}
            problems = cur.execute(SUPERSEDE_PROBLEMS_SQL, checked).fetchall()
            if problems:
                raise OpinionConflictError(problems=[f"{i} {why}" for i, why in problems])
            cur.execute(SUPERSEDE_OPINIONS_SQL, {"by": recorded})
        return str(recorded)

    def retract_opinions(self, ids: list[str]) -> None:
        """Withdraw the named opinions.

        Raises `OpinionConflictError`, retracting nothing, when one does
        not exist.
        """
        self._store.require_writable()
        with (
            self._store.session(Opinions()) as session,
            registered_views(session.cursor, _opinion_ids=ids) as cur,
        ):
            missing = cur.execute(MISSING_OPINIONS_SQL).fetchall()
            if missing:
                raise OpinionConflictError(problems=[f"{i} does not exist" for (i,) in missing])
            cur.execute(RETRACT_OPINIONS_SQL)

    def opinions(
        self, *, states: Collection[OpinionState], language: str | None = None
    ) -> dy.DataFrame[OpinionRow]:
        """The opinions in one of *states*, of *language* when given, oldest first."""
        return self._store.sql_in(
            Opinions(),
            LIST_OPINIONS_SQL,
            {"language": language},
            OpinionRow,
            _states=[s.value for s in states],
        )

    def opinions_by_id(self, ids: list[str]) -> dy.DataFrame[OpinionRow]:
        """The opinions with these *ids*, whatever their state, oldest first."""
        return self._store.sql_in(
            Opinions(),
            GET_OPINIONS_BY_ID_SQL,
            {},
            OpinionRow,
            _opinion_ids=ids,
        )

    @property
    def migrating(self) -> bool:
        """Whether any project file waits for `migrate`; see `Store.migrating`."""
        return self._store.migrating

    def migrate(self, on_progress: ProgressCallback = _noop_progress) -> None:
        """Migrate the project files `Migrate.LATER` left waiting; see `Store.migrate`."""
        self._store.migrate(on_progress)

    def compact(self, repo: Repo) -> None:
        """Rewrite *repo*'s project file into a fresh one; see `Store.compact`."""
        self._store.compact(repo)

    def compact_all(self) -> None:
        """Rewrite every project file into a fresh one; see `Store.compact`."""
        self._store.compact_all()

    def compact_grown(self, ratio: float) -> int:
        """Compact every project file grown past *ratio*; see `Store.compact_grown`."""
        return self._store.compact_grown(ratio)

    def rebuild_fts(self) -> int:
        """Rebuild every project file's FTS index; see `Store.rebuild_fts`."""
        return self._store.rebuild_fts()

    def missing_since(self) -> dict[Repo, datetime]:
        """When each repo whose path was found gone was first found so."""
        return self._store.missing_since()

    def set_missing_since(self, repo: Repo, when: datetime | None) -> None:
        """Record when *repo*'s path was first found gone; `None` clears it."""
        self._store.set_missing_since(repo, when)

    def find_repo(self, path: str) -> Repo | None:
        """Return the repo registered at *path*, or None if there is none.

        *path* is matched exactly, as stored at registration — it is not
        normalised, so pass a canonical path.  A repo whose checkout has
        since been deleted is still found, which is how it gets forgotten.
        """
        return self._store.repo_at(path)

    def repo(self, path: str) -> Repo:
        """Return the repo registered at *path*, raising if there is none.

        As with `find_repo`, *path* is matched exactly and must already
        be canonical.
        """
        found = self._store.repo_at(path)
        if found is None:
            msg = f"Repo not registered: {path}"
            raise RepoNotFoundError(msg)
        return found

    def repos(self) -> list[Repo]:
        """Return all registered repos, in the order they were registered."""
        return self._store.repos()

    def watched_refs(self, repo: Repo) -> list[str]:
        """Return the repo's watched refs (symbolic names), sorted by name."""
        params = {"repo_id": repo.repo_id}
        return self._store.sql_in(repo, LIST_WATCHED_REFS_SQL, params, WatchedRefRow)[
            "ref"
        ].to_list()

    def has_indexed(self, *, at: SnapshotRef) -> bool:
        """Return whether the snapshot at *at* was fully indexed."""
        params = {"repo_id": at.repo.repo_id, "snapshot_sha": at.snapshot_sha}
        return int(self._store.sql_in(at.repo, HAS_INDEXED_SQL, params, CountRow)["n"].item()) > 0

    def indexed_snapshots(self, repo: Repo) -> list[IndexedSnapshot]:
        """Return the repo's indexed snapshots, newest first."""
        params = {"repo_id": repo.repo_id}
        frame = self._store.sql_in(repo, LIST_INDEXED_COMMITS_SQL, params, IndexedSnapshotRow)
        return [
            IndexedSnapshot(snapshot_sha=snapshot_sha, indexed_at=indexed_at)
            for snapshot_sha, indexed_at in frame.select("snapshot_sha", "indexed_at").iter_rows()
        ]

    def count_file_snapshots(self, *, at: SnapshotRef) -> int:
        """Return the number of `file_snapshots` rows for this commit.

        Read-only. Used by dry-run GC reporting.
        """
        params = {"repo_id": at.repo.repo_id, "snapshot_sha": at.snapshot_sha}
        return int(
            self._store.sql_in(at.repo, COUNT_FILE_SNAPSHOTS_SQL, params, CountRow)["n"].item()
        )

    def count_edges(self, *, at: SnapshotRef) -> int:
        """Return the number of `edges` rows for this commit.

        Read-only. Used by dry-run GC reporting.
        """
        params = {"repo_id": at.repo.repo_id, "snapshot_sha": at.snapshot_sha}
        return int(self._store.sql_in(at.repo, COUNT_EDGES_SQL, params, CountRow)["n"].item())

    def count_orphan_chunks(self) -> int:
        """Count chunks no file snapshot in their project references.

        A project's chunks are content-addressed and shared by its
        checkouts, so a chunk is an orphan iff no snapshot of any of them
        references its `(blob_sha, file_language)`.  Summed over projects.
        """
        counts = self._store.sql_in_each_project(COUNT_ORPHAN_CHUNKS_SQL, {}, CountRow)
        return sum(int(frame["n"].sum()) for frame in counts)

    def count_gc_dropped_chunks(self, repo: Repo, drop_shas: list[str]) -> int:
        """Count the chunks a gc dropping *drop_shas* from *repo* would free.

        A chunk is freed when no ref outside the drop set (another ref of
        this repo, or another checkout of its project) references its
        `(blob_sha, file_language)`.  Read-only: it counts from the
        reference graph without simulating the drop, so dry and real runs
        agree.
        """
        if not drop_shas:
            return 0
        params = {"repo_id": repo.repo_id}
        frame = self._store.sql_in(
            repo, COUNT_GC_DROPPED_CHUNKS_SQL, params, CountRow, _drop_shas=drop_shas
        )
        return int(frame["n"].item())

    def chunk_counts_by_snapshot(
        self, *, repo: Repo | None = None
    ) -> dict[SnapshotRef, SnapshotCounts]:
        """Return chunk and embedded counts per indexed snapshot.

        Spans every repo unless *repo* narrows it.  One grouped pass
        whatever the scope, so the cost does not grow with the number of
        snapshots asked about — which matters because reading
        `chunks.embedding` is most of the work.

        Every snapshot in `indexed_snapshots` gets an entry; one holding no
        chunks counts zero.  Ordered most recently indexed first, ties
        broken by `snapshot_sha`.
        """
        frame = self.chunk_counts_frame(repo)
        return frame_to_snapshot_counts(frame, {r.repo_id: r for r in self._store.repos()})

    def chunk_counts_frame(
        self, scope: Repo | SnapshotRef | None
    ) -> dy.DataFrame[SnapshotCountsRow]:
        """Back the counts readers with one validated frame.

        *scope* narrows the count to one repo or one of its snapshots.
        `None` counts every project file and merges the frames in order.
        """
        repo = scope.repo if isinstance(scope, SnapshotRef) else scope
        snapshot_sha = scope.snapshot_sha if isinstance(scope, SnapshotRef) else None
        repo_id = repo.repo_id if repo is not None else None
        params = {"repo_id": repo_id, "snapshot_sha": snapshot_sha}

        if repo is None:
            frames = self._store.sql_in_each_project(
                CHUNK_COUNTS_BY_SNAPSHOT_SQL, params, SnapshotCountsRow
            )
        else:
            frames = [
                self._store.sql_in(repo, CHUNK_COUNTS_BY_SNAPSHOT_SQL, params, SnapshotCountsRow)
            ]
        if not frames:
            return SnapshotCountsRow.create_empty()
        return (
            pl.concat(frames)
            .sort(["indexed_at", "snapshot_sha"], descending=[True, False])
            .pipe(SnapshotCountsRow.validate, cast=True)
        )

    def snapshots_to_embed(self) -> list[SnapshotRef]:
        """Return every indexed snapshot holding a chunk without a vector, newest first.

        Ties in `indexed_at` fall to `snapshot_sha`, as in
        `chunk_counts_by_snapshot`.  A snapshot of a repo forgotten since
        is left out.
        """
        frame = validated_concat(
            self._store.sql_in_each_project(SNAPSHOTS_TO_EMBED_SQL, {}, IndexedSnapshotRow),
            IndexedSnapshotRow,
        ).sort(["indexed_at", "snapshot_sha"], descending=[True, False])
        repos = {r.repo_id: r for r in self._store.repos()}
        return [
            repo.at(snapshot_sha)
            for repo_id, snapshot_sha in frame.select("repo_id", "snapshot_sha").iter_rows()
            if (repo := repos.get(repo_id)) is not None
        ]

    def chunk_counts_for_snapshot(self, *, at: SnapshotRef) -> SnapshotCounts:
        """Return chunk and embedded counts for one indexed snapshot.

        Counts chunks, so content held at several paths counts once — the
        figure embedding progress is measured against.  A snapshot that
        holds no chunks, or was never marked indexed, reads as zero of
        zero.
        """
        frame = self.chunk_counts_frame(at)
        if frame.is_empty():
            return SnapshotCounts(total=0, embedded=0)
        row = frame.row(0, named=True)
        return SnapshotCounts(total=row["total"], embedded=row["embedded"])

    def unembedded_chunk_ids(self, *, at: SnapshotRef) -> list[str]:
        """Return the id of every chunk at *at* still lacking a vector.

        One id however many paths hold the content, because embedding
        writes the single content-addressed row they share.  The whole
        work list comes back at once: this is the one read on the embed
        path that touches `chunks.embedding`, and the caller fetches the
        chunks themselves by id.
        """
        params = {"repo_id": at.repo.repo_id, "snapshot_sha": at.snapshot_sha}
        return self._store.sql_in(at.repo, UNEMBEDDED_CHUNK_IDS_SQL, params, ChunkIdRow)[
            "id"
        ].to_list()

    def chunks_by_id(
        self, chunk_ids: list[str], *, at: SnapshotRef
    ) -> dy.DataFrame[ChunkResultRow]:
        """Return the named chunks as they are seen at *at*, ordered by id.

        An id that no longer resolves at *at* is left out of the
        result, which shortens the page: a chunk can be collected
        between a work list being drawn up and a page of it being read.
        """
        if not chunk_ids:
            return ChunkResultRow.create_empty()
        params = {"repo_id": at.repo.repo_id, "snapshot_sha": at.snapshot_sha}
        return self._store.sql_in(
            at.repo,
            GET_CHUNKS_BY_ID_SQL,
            params,
            ChunkResultRow,
            _chunk_ids=chunk_ids,
        )

    def distinct_chunk_languages(self) -> set[str]:
        """Return every real language present in any project's file.

        Excludes the raw-chunk fallback pseudo-language (`''`), so the
        result is the set of languages some plugin has actually
        extracted -- a record of the plugin set that built the index.
        """
        frames = self._store.sql_in_each_project(DISTINCT_CHUNK_LANGUAGES_SQL, {}, LanguageRow)
        return {language for frame in frames for language in frame["language"]}

    def chunks(
        self,
        *,
        at: SnapshotRef,
        file_path: str | None = None,
        kind: ChunkKind | None = None,
        name: str | None = None,
    ) -> dy.DataFrame[ChunkResultRow]:
        """Query chunks visible at *at* with optional filters, one row per location.

        Rows come in one order every read: by file path, start line, end
        line, kind, names and id.
        """
        kind_val = kind.value if kind is not None else None
        params = {
            "repo_id": at.repo.repo_id,
            "snapshot_sha": at.snapshot_sha,
            "file_path": file_path,
            "kind": kind_val,
            "name": name,
        }
        return self._store.sql_in(at.repo, GET_CHUNKS_SQL, params, ChunkResultRow)

    def inbound_refs(
        self, target_ids: list[str], *, at: SnapshotRef
    ) -> dy.DataFrame[InboundRefResultRow]:
        """Return referrers of the given target chunks at *at*.

        One row per inbound edge, resolved to the source (referrer)
        chunk's identity plus the edge kind — powers `find-refs`.
        """
        if not target_ids:
            return InboundRefResultRow.create_empty()
        [frame] = self._store.sql_within(
            [at], INBOUND_REFS_SQL, {}, InboundRefResultRow, _chunk_ids=target_ids
        )
        return frame

    def edges(
        self,
        *,
        within: list[SnapshotRef],
        source_id: str | None = None,
        target_id: str | None = None,
        kind: EdgeKind | None = None,
    ) -> dy.DataFrame[EdgeResultRow]:
        """Return edges scoped to *within* as a validated frame."""
        kind_val = kind.value if kind is not None else None
        params = {
            "source_id": source_id,
            "target_id": target_id,
            "kind": kind_val,
        }
        return validated_concat(
            self._store.sql_within(within, GET_EDGES_SQL, params, EdgeResultRow), EdgeResultRow
        )

    def changed_symbols(
        self,
        *,
        between: SnapshotRange,
        file_paths: list[str] | None = None,
    ) -> dy.DataFrame[ChangedSymbolRow]:
        """Symbol-level diff between two indexed commits.

        Returns one row per changed symbol, each labelled
        added/modified/removed in a single SQL pass. Symbol identity
        is `(file_path, name, scope)`; a head symbol is "modified"
        iff that identity exists at base but no base symbol of that
        identity has matching content (content-set membership, so a
        non-unique identity cannot fan out into spurious pairs). A
        side that is not indexed contributes no rows, so the caller
        must check both commits are present to distinguish "no
        changes" from "not indexed".

        When *file_paths* is a non-empty list, the diff is scoped to
        those files via the cursor-registered `_file_paths` semi-join
        in `changed_symbols.sql`; `None` or an empty list diffs every
        file (the `scope_all` flag bypasses the view).
        """
        params = {
            "repo_id": between.repo.repo_id,
            "head_sha": between.head_sha,
            "base_sha": between.base_sha,
            "scope_all": not file_paths,
        }
        return self._store.sql_in(
            between.repo,
            CHANGED_SYMBOLS_SQL,
            params,
            ChangedSymbolRow,
            _file_paths=file_paths or [],
        )

    def name_matches(
        self, pattern: str, *, within: list[SnapshotRef]
    ) -> dy.DataFrame[ChunkResultRow]:
        """The chunks *pattern* names best, as `name_tiers` ranks them, at each path.

        Only the best tier any file *within* spans has is returned, and
        never the every-word tier: a lookup by name does not guess.
        """
        best = self.name_tiers(pattern, within=within).filter(best_name_match())
        if best.is_empty():
            return ChunkResultRow.create_empty()
        frames = self._store.sql_within(
            within, GET_CHUNKS_AT_PATHS_SQL, {}, ChunkResultRow, _chunk_paths=best
        )
        return (
            pl.concat(frames)
            .sort("file_path", "line_start")
            .pipe(ChunkResultRow.validate, cast=True)
        )

    def name_tiers(self, request: str, *, within: list[SnapshotRef]) -> dy.DataFrame[NameTierRow]:
        """Every chunk *request* names, at each path *within* spans, with how well (`NameTier`).

        The request is read whole, as a literal name, and, when `::` or a
        separator in `config.qualifier_separators` splits it, as its last
        part placed by the rest: in a scope ending with it, in a file the
        leading parts name as a module (resolved as an import would be,
        for each language in the snapshot) with the remaining parts as
        the exact scope, or in a base of a class so placed.  A request of
        two or more words also names a chunk whose name holds every word.
        """
        qualified = (
            pl.DataFrame({"request": [request]})
            .with_columns(parts=request_parts(config.qualifier_separators))
            .filter(pl.col("parts").list.len() > 1)
        )
        splits = (
            qualified.with_columns(split=qualifier_splits())
            .explode("split")
            .select(needle=final_name(), module=split_module(), scope=split_scope())
        )
        # The snapshot's files, to resolve modules among, only when a split asks.
        files = (
            SnapshotFileRow.create_empty()
            if splits.is_empty()
            else validated_concat(
                self._store.sql_within(within, SNAPSHOT_FILE_PATHS_SQL, {}, SnapshotFileRow),
                SnapshotFileRow,
            )
        )
        lookups = (
            files.select("repo_id", language="detected_language")
            .unique()
            .join(splits, how="cross")
            .with_row_index("lookup")
        )
        # Registrations only: a read has no manifest text, so Go's `go.mod`
        # substitutions are not applied.  One lookup batch per repository:
        # each resolves among its own paths.
        resolutions = get_manager().resolutions()
        in_modules = pl.concat(
            [
                ModuleFileRow.create_empty(),
                *(
                    module_files(
                        lookups.filter(pl.col("repo_id") == repo_id)
                        .select(
                            "lookup",
                            "language",
                            attempt=pl.lit(0),
                            path="module",
                            importer_path=pl.lit(""),
                            importer_extension=pl.lit(""),
                        )
                        .pipe(ModulePathRow.validate, cast=True),
                        set(repo_files),
                        resolutions,
                    )
                    for repo_id, repo_files in files.group_by("repo_id")
                    .agg("file_path")
                    .iter_rows()
                ),
            ],
            how="vertical",
        )
        readings = (
            pl.concat(
                [
                    NameReadingRow.create_empty(),
                    pl.DataFrame({"needle": [request]}),
                    qualified.select(needle=final_name(), scope=qualifier_scope()),
                    in_modules.join(lookups, on="lookup").select(
                        "needle", "repo_id", "scope", file_path="target_path"
                    ),
                ],
                how="diagonal_relaxed",
            )
            .unique()
            .pipe(NameReadingRow.validate, cast=True)
        )
        frames = self._store.sql_within(
            within,
            NAME_TIERS_SQL,
            {"steps": config.follow_steps, "request": request},
            NameTierRow,
            _readings=readings,
        )
        return validated_concat(frames, NameTierRow)

    def search_candidates(
        self,
        lex_query: str,
        query_embeddings: list[list[float]],
        named_ids: list[str],
        *,
        within: list[SnapshotRef],
        lexical_n: int,
        semantic_n: int,
        edge_weights: Mapping[EdgeKind, float],
    ) -> dy.DataFrame[CandidateRow]:
        """A search's candidates in every file *within* spans, each scored on every channel.

        A candidate is a row (a chunk at a path) among the best *lexical_n*
        by BM25 for *lex_query*, the best *semantic_n* by cosine against
        *query_embeddings* (none without them), or a chunk *named_ids* names.
        Each carries its BM25 and its best cosine whichever channel chose it,
        and its inbound edges weighted by kind (*edge_weights*, 1 for a kind
        not listed), summed over the files.
        """
        tokenised_query = pl.select(search_tokens(pl.lit(lex_query))).item()
        params = {
            "tokenised_query": tokenised_query,
            "lexical_n": lexical_n,
            "semantic_n": semantic_n,
        }
        frames = self._store.sql_within(
            within,
            SEARCH_CANDIDATES_SQL,
            params,
            FileCandidateRow,
            _qvecs=pl.DataFrame({"vec": query_embeddings}, schema={"vec": pl.List(pl.Float32)}),
            _named=named_ids,
            _edge_weights=edge_weights_view(edge_weights),
        )
        if not frames:
            return CandidateRow.create_empty()
        # Each file counts its own edges; a chunk's degree is their sum.
        degree = (
            pl.concat([frame.select("id", "degree").unique("id") for frame in frames])
            .group_by("id")
            .agg(pl.col("degree").sum())
        )
        rows = pl.concat(frames).drop("degree").join(degree, on="id", how="left")
        # Each file kept its best rows per channel; keep the best over all
        # files, ties broken by chunk id then path, as each file broke them.
        keys = ["id", "repo_id", "file_path"]
        kept = pl.concat(
            [
                rows.filter("by_keyword")
                .sort("lexical", "id", "file_path", descending=[True, False, False])
                .head(lexical_n)
                .select(keys),
                rows.filter("by_meaning")
                .sort("semantic", "id", "file_path", descending=[True, False, False])
                .head(semantic_n)
                .select(keys),
                rows.filter("named").select(keys),
            ]
        ).unique()
        return (
            rows.join(kept, on=keys, how="semi")
            .drop("by_keyword", "by_meaning", "named")
            .pipe(CandidateRow.validate, cast=True)
        )

    def fulltext_matches(
        self,
        query: str,
        *,
        within: list[SnapshotRef],
        top_k: int = 10,
    ) -> dy.DataFrame[ScoredChunkResultRow]:
        """Return BM25-matched chunks as a validated scored frame.

        Each file scores against its own statistics and returns its best
        *top_k*; the merge keeps the best *top_k* of those.
        """
        tokenised_query = pl.select(search_tokens(pl.lit(query))).item()
        if not tokenised_query:
            return ScoredChunkResultRow.create_empty()
        params = {"tokenised_query": tokenised_query, "top_k": top_k}
        return best_scored(
            self._store.sql_within(within, SEARCH_FULLTEXT_SQL, params, ScoredChunkResultRow),
            top_k,
        )

    def chunk_paths(
        self, chunk_ids: list[str], *, within: list[SnapshotRef]
    ) -> dy.DataFrame[ChunkPathResultRow]:
        """Return `(id, file_path)` for the given chunk IDs."""
        if not chunk_ids:
            return ChunkPathResultRow.create_empty()
        frames = self._store.sql_within(
            within,
            GET_CHUNK_PATHS_SQL,
            {},
            ChunkPathResultRow,
            _chunk_ids=chunk_ids,
        )
        return validated_concat(frames, ChunkPathResultRow)


def validated_concat[S: dy.Schema](
    frames: list[dy.DataFrame[S]], schema: type[S]
) -> dy.DataFrame[S]:
    """One validated frame of the per-file *frames*."""
    if not frames:
        return schema.create_empty()
    return pl.concat(frames).pipe(schema.validate, cast=True)


def best_scored(
    frames: list[dy.DataFrame[ScoredChunkResultRow]], top_k: int
) -> dy.DataFrame[ScoredChunkResultRow]:
    """The *top_k* best-scored rows of the per-file *frames*."""
    if not frames:
        return ScoredChunkResultRow.create_empty()
    return (
        pl.concat(frames)
        .sort("score", descending=True)
        .head(top_k)
        .pipe(ScoredChunkResultRow.validate, cast=True)
    )
