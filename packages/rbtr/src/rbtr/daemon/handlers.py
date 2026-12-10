"""Request handlers for the daemon server and the CLI.

Each handler is a frozen dataclass: its fields are what it uses, its
`resource` is what the daemon holds while it runs, and calling it with
its request returns the success response. Errors are signalled by
raising `RbtrError` (or subclasses like `IndexNotBuiltError`).

The daemon's `_respond` converts errors to `ErrorResponse` for the
protocol. CLI callers let exceptions propagate to `main()`, which prints
them.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import dataframely as dy
import polars as pl
import structlog

from rbtr import get_version
from rbtr.config import config
from rbtr.daemon.dto import (
    PluginInfo,
    RefOuts,
    ResolvedRef,
    SearchHitOut,
    opinions,
    symbol_refs,
    symbols,
)
from rbtr.daemon.messages import (
    ActiveJob,
    ChangedSymbols,
    ChangedSymbolsRequest,
    ChangedSymbolsResponse,
    CurrentSnapshot,
    DaemonConfigRequest,
    DaemonConfigResponse,
    EveryWorkspace,
    FindRefsRequest,
    FindRefsResponse,
    ForgetRequest,
    ForgetResponse,
    ForgetStaleRequest,
    GcAllRequest,
    GcRequest,
    GcResponse,
    IndexedRef,
    IndexState,
    ListSymbolsRequest,
    ListSymbolsResponse,
    OpinionListRequest,
    OpinionListResponse,
    OpinionRecordRequest,
    OpinionRecordResponse,
    OpinionRetractRequest,
    OpinionRetractResponse,
    ReadSymbolRequest,
    ReadSymbolResponse,
    SearchQuery,
    SearchRequest,
    SearchResponse,
    StatusAllRequest,
    StatusRequest,
    StatusResponse,
    UnwatchRequest,
    UnwatchResponse,
    UnwatchStaleAllRequest,
    UnwatchStaleRequest,
    WatchedRef,
    WatchRequest,
    WatchSetResponse,
)
from rbtr.daemon.rpc import RpcResource
from rbtr.domain.models import (
    BuildWork,
    ChunkKind,
    CollectWork,
    EmbedWork,
    GcCounts,
    QueryKind,
    RefSource,
    Repo,
    SnapshotCounts,
    SnapshotRange,
    SnapshotRef,
)
from rbtr.domain.opinion import Opinion
from rbtr.errors import ForgetRefusedError, RbtrError
from rbtr.git import (
    HEAD_REF,
    names_for_commits,
    resolve_ref,
    untracked_file_count,
)
from rbtr.index.activity import Activity
from rbtr.index.gc import run_gc, run_gc_all
from rbtr.index.refs import ensure_indexed, latest_refs, resolve_read_ref
from rbtr.index.results import ChunkResultRow, SymbolRefRow, reply_imports
from rbtr.index.search import search
from rbtr.index.watch import forget_stale_repos, remove_stale_refs, unwatch_refs
from rbtr.languages.manager import get_manager

if TYPE_CHECKING:
    from rbtr.index.embeddings import Embedder
    from rbtr.index.index import Index
    from rbtr.index.reranker import Reranker

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class SearchHandler:
    """Search the request's workspace for its query.

    The current workspace is read at the request's ref or its latest
    indexed snapshot, every workspace at each repo's latest, each result
    naming its repo.  Propagates `IndexNotBuiltError` from the store; the
    daemon's `_respond` turns it into an "index is building" message when
    a build is active.
    """

    resource: ClassVar[RpcResource] = RpcResource.GPU
    index: Index
    embedder: Embedder | None = None
    reranker: Reranker | None = None

    def __call__(self, request: SearchRequest) -> SearchResponse:
        match request.workspace:
            case CurrentSnapshot(repo_path=path, ref=ref):
                repo = self.index.repo(path)
                read = resolve_read_ref(self.index, repo, ref, require_indexed=True)
                return _search(
                    request,
                    self.index,
                    [read.at],
                    resolved=ResolvedRef(sha=read.at.snapshot_sha, source=read.source),
                    attribute_repos=False,
                    embedder=self.embedder,
                    reranker=self.reranker,
                )
            case EveryWorkspace():
                return _search(
                    request,
                    self.index,
                    latest_refs(self.index),
                    resolved=None,
                    attribute_repos=True,
                    embedder=self.embedder,
                    reranker=self.reranker,
                )


def _search(
    request: SearchQuery,
    index: Index,
    within: list[SnapshotRef],
    *,
    resolved: ResolvedRef | None,
    attribute_repos: bool,
    embedder: Embedder | None,
    reranker: Reranker | None,
) -> SearchResponse:
    """Run *request* over the snapshots *within*."""
    override = QueryKind(request.query_kind) if request.query_kind else None
    results = search(
        index,
        request.query,
        within=within,
        top_k=request.limit,
        embedder=embedder,
        kind=override,
        keywords=request.keywords,
        variants=request.variants,
        weights=request.weights,
        reranker=reranker,
        reranker_pool=request.reranker_pool,
        reranker_blend_weight=request.reranker_blend_weight,
        attribute_repos=attribute_repos,
    )
    query_kind = override or (results[0].query_kind if results else None)
    return SearchResponse(
        results=[
            SearchHitOut.from_scored(
                r, explain=request.explain, preview_lines=request.preview_lines
            )
            for r in results
        ],
        resolved=resolved,
        query_kind=query_kind if request.explain else None,
    )


def _scope_chunks(
    frame: dy.DataFrame[ChunkResultRow], file_paths: list[str] | None
) -> dy.DataFrame[ChunkResultRow]:
    """*frame*'s rows at *file_paths*; all of them when it is empty or `None`."""
    if not file_paths:
        return frame
    return frame.filter(pl.col("file_path").is_in(file_paths)).pipe(
        ChunkResultRow.validate, cast=True
    )


@dataclass(frozen=True)
class ReadSymbolHandler:
    resource: ClassVar[RpcResource] = RpcResource.READ
    index: Index

    def __call__(self, request: ReadSymbolRequest) -> ReadSymbolResponse:
        repo = self.index.repo(request.repo_path)
        read = resolve_read_ref(self.index, repo, request.ref, require_indexed=True)
        named = self.index.name_matches(request.symbol, within=[read.at])
        return ReadSymbolResponse(
            chunks=symbols(_scope_chunks(named, request.file_paths)),
            resolved=ResolvedRef(sha=read.at.snapshot_sha, source=read.source),
            file_paths=request.file_paths,
        )


@dataclass(frozen=True)
class ListSymbolsHandler:
    resource: ClassVar[RpcResource] = RpcResource.READ
    index: Index

    def __call__(self, request: ListSymbolsRequest) -> ListSymbolsResponse:
        repo = self.index.repo(request.repo_path)
        read = resolve_read_ref(self.index, repo, request.ref, require_indexed=True)
        frame = self.index.chunks(at=read.at, file_path=request.file_path)
        kinds = request.kinds
        if kinds is not None:
            admitted = [kind for kind in ChunkKind if kinds.admits(kind)]
            frame = frame.filter(pl.col("kind").is_in(admitted)).pipe(
                ChunkResultRow.validate, cast=True
            )
        return ListSymbolsResponse(
            chunks=symbol_refs(frame),
            resolved=ResolvedRef(sha=read.at.snapshot_sha, source=read.source),
            file_path=request.file_path,
        )


@dataclass(frozen=True)
class FindRefsHandler:
    resource: ClassVar[RpcResource] = RpcResource.READ
    index: Index

    def __call__(self, request: FindRefsRequest) -> FindRefsResponse:
        repo = self.index.repo(request.repo_path)
        read = resolve_read_ref(self.index, repo, request.ref, require_indexed=True)
        named = self.index.name_matches(request.symbol, within=[read.at])
        chunks = _scope_chunks(named, request.file_paths)
        frame = self.index.inbound_refs(chunks["id"].to_list(), at=read.at)
        refs = RefOuts.validate_python(frame.to_dicts())
        return FindRefsResponse(
            refs=refs,
            resolved=ResolvedRef(sha=read.at.snapshot_sha, source=read.source),
            file_paths=request.file_paths,
        )


@dataclass(frozen=True)
class ChangedSymbolsHandler:
    """Diff two indexed refs at the symbol level.

    Both refs must already be indexed; an unindexed side is an
    error rather than an empty diff (the symbol-level comparison
    reads chunks from both commits).
    """

    resource: ClassVar[RpcResource] = RpcResource.READ
    index: Index

    def __call__(self, request: ChangedSymbolsRequest) -> ChangedSymbolsResponse:
        repo = self.index.repo(request.repo_path)
        base = resolve_ref(
            request.repo_path, request.base, max_untracked_files=config.max_untracked_files
        )
        head = resolve_ref(
            request.repo_path, request.head, max_untracked_files=config.max_untracked_files
        )
        ensure_indexed(self.index, repo.at(base), request.base)
        ensure_indexed(self.index, repo.at(head), request.head)
        frame = self.index.changed_symbols(
            between=SnapshotRange(repo=repo, base_sha=base, head_sha=head),
            file_paths=request.file_paths,
        )
        changes = ChangedSymbols.validate_python(
            frame.with_columns(reply_imports())
            .select(
                pl.struct(SymbolRefRow.column_names()).alias("chunk"),
                pl.col("change_kind").alias("change"),
            )
            .to_dicts()
        )
        return ChangedSymbolsResponse(
            changes=changes, base_sha=base, head_sha=head, file_paths=request.file_paths
        )


def _active_jobs(activity: Activity, path: str | None) -> list[ActiveJob]:
    """The work running for the repository at *path*, or every one at `None`, and work naming none.

    Work on a snapshot names its repository; other work concerns every one.
    """
    return [
        ActiveJob(
            work=run.work,
            phase=run.phase,
            current=run.current,
            total=run.total,
            elapsed_seconds=run.elapsed_seconds,
        )
        for run in activity.running()
        if path is None
        or not isinstance(run.work, BuildWork | EmbedWork)
        or run.work.repo_path == path
    ]


def _indexed_refs(counted: Mapping[SnapshotRef, SnapshotCounts]) -> list[IndexedRef]:
    """Build one `IndexedRef` per counted snapshot, in the order given.

    *counted* already carries every indexed snapshot, its two figures and
    its display order, so the work left is resolving each repo's symbolic
    ref names — one git call per repo.
    """
    shas: dict[Repo, list[str]] = {}
    for ref in counted:
        shas.setdefault(ref.repo, []).append(ref.snapshot_sha)
    names = {repo: names_for_commits(repo.repo_path, of_repo) for repo, of_repo in shas.items()}
    return [
        IndexedRef(
            sha=ref.snapshot_sha,
            names=names[ref.repo].get(ref.snapshot_sha, []),
            total=count.total,
            embedded=count.embedded,
            repo_path=ref.repo.repo_path,
        )
        for ref, count in counted.items()
    ]


def _watched_for_repo(index: Index, repo: Repo) -> list[WatchedRef]:
    """Build `WatchedRef`s for one repo's watch set.

    Resolves each watched ref to a SHA (`None` if it no longer
    resolves) and marks it indexed when that SHA is recorded in
    `indexed_snapshots`; otherwise it is pending.
    """
    out: list[WatchedRef] = []
    for ref in index.watched_refs(repo):
        try:
            sha: str | None = resolve_ref(
                repo.repo_path, ref, max_untracked_files=config.max_untracked_files
            )
        except RbtrError:
            sha = None
        out.append(
            WatchedRef(
                ref=ref,
                sha=sha,
                indexed=sha is not None and index.has_indexed(at=repo.at(sha)),
                repo_path=repo.repo_path,
            )
        )
    return out


@dataclass(frozen=True)
class StatusHandler:
    """Report index status for the repo at `request.repo_path`.

    While the index's files are migrated, nothing they hold is read.
    """

    resource: ClassVar[RpcResource] = RpcResource.READ
    index: Index
    activity: Activity

    def __call__(self, request: StatusRequest) -> StatusResponse:
        repos: list[Repo] = []
        counted: Mapping[SnapshotRef, SnapshotCounts] = {}
        if self.index.migrating:
            state = IndexState.MIGRATING
        elif (repo := self.index.find_repo(request.repo_path)) is None:
            state = IndexState.REPO_NOT_INDEXED if self.index.repos() else IndexState.NO_INDEX
        else:
            state = _read_state(self.index, repo)
            repos = [repo]
            counted = self.index.chunk_counts_by_snapshot(repo=repo)
        return _status(
            self.index,
            state,
            request.repo_path,
            repos,
            counted,
            _active_jobs(self.activity, request.repo_path),
        )


@dataclass(frozen=True)
class StatusAllHandler:
    """Report index status for every indexed repo.

    While the index's files are migrated, nothing they hold is read.
    """

    resource: ClassVar[RpcResource] = RpcResource.READ
    index: Index
    activity: Activity

    def __call__(self, _request: StatusAllRequest) -> StatusResponse:
        repos: list[Repo] = []
        counted: Mapping[SnapshotRef, SnapshotCounts] = {}
        if self.index.migrating:
            state = IndexState.MIGRATING
        elif not (repos := self.index.repos()):
            state = IndexState.NO_INDEX
        elif counted := self.index.chunk_counts_by_snapshot():
            state = IndexState.INDEXED
        else:
            state = IndexState.REPO_NOT_INDEXED
        return _status(
            self.index,
            state,
            None,
            repos,
            counted,
            _active_jobs(self.activity, None),
        )


def _read_state(index: Index, repo: Repo) -> IndexState:
    """Whether a read of *repo* without a ref finds the snapshot it asks for (`resolve_read_ref`)."""
    try:
        read = resolve_read_ref(index, repo, None, require_indexed=True)
    except RbtrError:
        return IndexState.REPO_NOT_INDEXED
    if read.source is RefSource.LATEST_INDEXED:
        return IndexState.REF_NOT_INDEXED
    return IndexState.INDEXED


def _status(
    index: Index,
    state: IndexState,
    repo_path: str | None,
    repos: list[Repo],
    counted: Mapping[SnapshotRef, SnapshotCounts],
    active: list[ActiveJob],
) -> StatusResponse:
    """The status of *repos*, given their *counted* snapshots and the *active* jobs."""
    return StatusResponse(
        state=state,
        repo_path=repo_path,
        db_path=index.db_path,
        db_size_bytes=index.disk_size_bytes(),
        indexed_refs=_indexed_refs(counted),
        watched=[watched for repo in repos for watched in _watched_for_repo(index, repo)],
        untracked_not_indexed={
            repo.repo_path: count
            for repo in repos
            if (count := untracked_file_count(repo.repo_path)) > config.max_untracked_files
        },
        active=active,
    )


@dataclass(frozen=True)
class DaemonConfigHandler:
    """Report the daemon's live config and the language plugins it loaded.

    Independent of any repo or index — answers from the daemon process's
    own `config` and `LanguageManager`. Each plugin joins its registration
    (for `extraction_serial`) with its distribution (for package/version).
    """

    resource: ClassVar[RpcResource] = RpcResource.READ

    def __call__(self, _request: DaemonConfigRequest) -> DaemonConfigResponse:
        mgr = get_manager()
        plugins: list[PluginInfo] = []
        for language in sorted(mgr.all_language_ids()):
            dist = mgr.distribution(language)
            reg = mgr.get_registration(language)
            if dist is None or reg is None:
                continue
            package, version = dist
            plugins.append(
                PluginInfo(
                    language=language,
                    package=package,
                    version=version,
                    extraction_serial=reg.extraction_serial,
                )
            )
        return DaemonConfigResponse(
            rbtr_version=get_version(),
            config=config.model_dump(mode="json"),
            plugins=plugins,
        )


@dataclass(frozen=True)
class GcHandler:
    """Reclaim index storage in the repo at `request.repo_path`."""

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index
    activity: Activity

    def __call__(self, request: GcRequest) -> GcResponse:
        with self.activity.track(CollectWork(), "collecting"):
            t0 = time.monotonic()
            size_before = self.index.disk_size_bytes()
            # Compaction switches the repo's project to a rewritten file, which a
            # write committing to the old file meanwhile would miss: the daemon
            # runs this under the writer (`resource`), and the CLI runs it only
            # with no daemon, alone with the index.
            counts = run_gc(
                self.index,
                request.repo_path,
                mode=request.mode,
                refs=request.refs,
                dry_run=request.dry_run,
                compact=request.compact and not request.dry_run,
            )
            return _gc_response(
                request, self.index, counts, repos_collected=1, t0=t0, size_before=size_before
            )


@dataclass(frozen=True)
class GcAllHandler:
    """Reclaim index storage across every indexed repo, reporting each repo collected."""

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index
    activity: Activity

    def __call__(self, request: GcAllRequest) -> GcResponse:
        with self.activity.track(CollectWork(), "collecting") as progress:
            t0 = time.monotonic()
            size_before = self.index.disk_size_bytes()
            counts, repos_collected = run_gc_all(
                self.index,
                mode=request.mode,
                dry_run=request.dry_run,
                compact=request.compact and not request.dry_run,
                on_progress=progress,
            )
            return _gc_response(
                request,
                self.index,
                counts,
                repos_collected=repos_collected,
                t0=t0,
                size_before=size_before,
            )


def _gc_response(
    request: GcRequest | GcAllRequest,
    index: Index,
    counts: GcCounts,
    *,
    repos_collected: int,
    t0: float,
    size_before: int,
) -> GcResponse:
    """Report a gc that collected *counts* from *repos_collected* repos since *t0*."""
    # A real run's `counts.chunks` is the actual reclamation. A dry run only
    # predicts the drop set's freed chunks, so add the pre-existing orphans
    # the global prune would also remove (counted once across all repos).
    chunks_freed = counts.chunks
    if request.dry_run:
        chunks_freed += index.count_orphan_chunks()
    size_after = index.disk_size_bytes()
    elapsed = time.monotonic() - t0
    log.info(
        "gc_complete",
        mode=request.mode,
        dry_run=request.dry_run,
        repos=repos_collected,
        snapshots=counts.snapshots,
        file_snapshots=counts.file_snapshots,
        edges=counts.edges,
        chunks_freed=chunks_freed,
        elapsed_ms=round(elapsed * 1000, 1),
    )
    return GcResponse(
        repos_collected=repos_collected,
        snapshots_dropped=counts.snapshots,
        file_snapshots_dropped=counts.file_snapshots,
        edges_dropped=counts.edges,
        chunks_freed=chunks_freed,
        size_before_bytes=size_before,
        size_after_bytes=size_after,
        elapsed_seconds=elapsed,
        dry_run=request.dry_run,
    )


@dataclass(frozen=True)
class UnwatchHandler:
    """Drop the refs the request names."""

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: UnwatchRequest) -> UnwatchResponse:
        removed = unwatch_refs(
            self.index, repo_path=request.repo_path, refs=request.refs, dry_run=request.dry_run
        )
        log.info(
            "watched_refs_removed",
            repo=request.repo_path,
            refs=request.refs,
            dry_run=request.dry_run,
        )
        return UnwatchResponse(removed=removed, dry_run=request.dry_run)


@dataclass(frozen=True)
class UnwatchStaleHandler:
    """Drop the refs git can no longer resolve in the repo at `request.repo_path`.

    Raises `RbtrError` if that repo was never indexed.
    """

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: UnwatchStaleRequest) -> UnwatchResponse:
        return _unwatch_stale(
            [self.index.repo(request.repo_path)], self.index, dry_run=request.dry_run
        )


@dataclass(frozen=True)
class UnwatchStaleAllHandler:
    """Drop the refs git can no longer resolve in every indexed repo."""

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: UnwatchStaleAllRequest) -> UnwatchResponse:
        return _unwatch_stale(self.index.repos(), self.index, dry_run=request.dry_run)


def _unwatch_stale(repos: list[Repo], index: Index, *, dry_run: bool) -> UnwatchResponse:
    """Drop the refs git can no longer resolve in *repos*."""
    removed = remove_stale_refs(index, repos, dry_run=dry_run)
    log.info(
        "stale_refs_removed",
        dry_run=dry_run,
        repos=len(removed),
        refs=sum(len(refs) for refs in removed.values()),
    )
    return UnwatchResponse(removed=removed, dry_run=dry_run)


@dataclass(frozen=True)
class ForgetStaleHandler:
    """Forget the repos whose checkout is gone."""

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: ForgetStaleRequest) -> ForgetResponse:
        gone = forget_stale_repos(self.index, dry_run=request.dry_run)
        return ForgetResponse(forgotten=[repo.repo_path for repo in gone], dry_run=request.dry_run)


@dataclass(frozen=True)
class ForgetHandler:
    """Forget one repo (metadata-only; GC reclaims the chunks).

    Only when its watch set is exactly `{HEAD}` — trim other refs
    first. `dry_run` reports without deleting.
    """

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: ForgetRequest) -> ForgetResponse:
        target = self.index.find_repo(request.repo_path)
        if target is None:
            return ForgetResponse(forgotten=[], dry_run=request.dry_run)
        # Forget only when nothing beyond HEAD is watched (an empty watch set —
        # e.g. an inline `--no-daemon` index — also qualifies).
        if set(self.index.watched_refs(target)) - {HEAD_REF}:
            msg = "refusing to forget a repo watching refs beyond HEAD; remove them first"
            raise ForgetRefusedError(msg)
        if not request.dry_run:
            self.index.forget(target)
        return ForgetResponse(forgotten=[request.repo_path], dry_run=request.dry_run)


@dataclass(frozen=True)
class WatchHandler:
    """Record the request's refs in the repo's watch set, and return the set.

    The worker derives and runs the actual build from `watched_refs`
    on its next poll.  `HEAD` is always included, so a repo first seen
    here watches it as one seen at startup does.  Dropping refs is
    `UnwatchHandler`.
    """

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: WatchRequest) -> WatchSetResponse:
        repo = self.index.register(request.repo_path)
        with self.index.session(repo) as ws:
            ws.add_watched_refs([HEAD_REF, *request.refs])
        log.info("watched_refs_added", repo=request.repo_path, refs=request.refs)
        return WatchSetResponse(watched=_watched_for_repo(self.index, repo))


@dataclass(frozen=True)
class OpinionRecordHandler:
    """Record the request's opinion, superseding the ones it names.

    Raises `OpinionConflictError` when a supersede breaks a rule.
    """

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: OpinionRecordRequest) -> OpinionRecordResponse:
        opinion = Opinion(
            language=request.language, statement=request.statement, example=request.example
        )
        recorded_id = self.index.record_opinion(
            opinion,
            origin=request.origin,
            repo_path=request.repo_path,
            supersedes=request.supersedes,
        )
        log.info("opinion_recorded", id=recorded_id, superseded=request.supersedes)
        [recorded] = opinions(self.index.opinions_by_id([recorded_id]))
        return OpinionRecordResponse(opinion=recorded, superseded=request.supersedes)


@dataclass(frozen=True)
class OpinionRetractHandler:
    """Retract the opinions the request names.

    Raises `OpinionConflictError` when one does not exist.
    """

    resource: ClassVar[RpcResource] = RpcResource.WRITE
    index: Index

    def __call__(self, request: OpinionRetractRequest) -> OpinionRetractResponse:
        self.index.retract_opinions(request.ids)
        log.info("opinions_retracted", ids=request.ids)
        return OpinionRetractResponse(retracted=request.ids)


@dataclass(frozen=True)
class OpinionListHandler:
    """List the opinions in the request's states and language, oldest first."""

    resource: ClassVar[RpcResource] = RpcResource.READ
    index: Index

    def __call__(self, request: OpinionListRequest) -> OpinionListResponse:
        frame = self.index.opinions(states=request.states, language=request.language)
        return OpinionListResponse(opinions=opinions(frame))
