"""Daemon protocol — pydantic models with discriminated unions.

Three message categories:
- **Requests** (client → server via REQ/REP)
- **Responses** (server → client via REQ/REP)
- **Notifications** (server → clients via PUB)

Each category is a discriminated union on the `kind` field.
Serialisation uses `model_dump_json()` / `TypeAdapter.validate_json()`.
"""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import PurePath
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationInfo,
    field_validator,
)
from pydantic.json_schema import JsonSchemaValue, models_json_schema
from pydantic_core import from_json

from rbtr.config import WeightTriple, config
from rbtr.daemon.dto import (
    OpinionOut,
    PluginInfo,
    RefOut,
    ResolvedRef,
    SearchHitOut,
    SymbolOut,
    SymbolRefOut,
)
from rbtr.daemon.status import DaemonStatusReport
from rbtr.domain.models import (
    ChangeKind,
    ChunkKind,
    EveryRepoGcMode,
    GcMode,
    IndexStats,
    QueryKind,
    RefsByRepo,
    Work,
)
from rbtr.domain.opinion import (
    Example,
    OpinionState,
    Origin,
    Statement,
)
from rbtr.index.progress import EmbedOutcome
from rbtr.languages.manager import get_manager


class ErrorCode(StrEnum):
    """Error codes for the daemon protocol."""

    INVALID_REQUEST = "invalid_request"
    INDEX_NOT_BUILT = "index_not_built"
    INDEX_IN_PROGRESS = "index_in_progress"
    REPO_NOT_FOUND = "repo_not_found"
    INDEX_LOCKED = "index_locked"
    DAEMON_BUSY = "daemon_busy"
    SHUTTING_DOWN = "shutting_down"
    OUT_OF_MEMORY = "out_of_memory"
    INTERNAL = "internal"


_STRICT = ConfigDict(extra="forbid")


@runtime_checkable
class HasRepoPath(Protocol):
    """Any message that carries a repository path."""

    repo_path: str


def _decode_json_array(text: str) -> JsonValue:
    """Return *text* JSON-decoded if it is a JSON array, else *text* itself.

    Uses pydantic-core's JSON parser (the same one pydantic uses for
    `model_validate_json`). Only decodes; the decoded value is validated
    by pydantic as usual, so no type-checking is duplicated here.
    """
    if not text.strip().startswith("["):
        return text
    try:
        decoded: JsonValue = from_json(text)
    except ValueError:
        return text
    return decoded


def _unwrap_json_list(value: JsonValue) -> JsonValue:
    """Decode a list argument delivered as a JSON-encoded string.

    Some tool-call providers send a `list[str]` argument as a JSON
    string — bare (`'["a"]'`) or wrapped in a one-element list
    (`['["a"]']`) by an intermediate validator. Decode the JSON so
    pydantic's normal validation runs against the real list (and reports
    its own error for a genuinely wrong shape). Native lists and
    non-JSON strings pass through untouched.
    """
    if isinstance(value, str):
        return _decode_json_array(value)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], str):
        decoded = _decode_json_array(value[0])
        # Unwrap only when the element really was JSON; a genuine
        # single value (identity unchanged) keeps its one-element list.
        return decoded if decoded is not value[0] else value
    return value


# A list-of-strings request field that tolerates a JSON-encoded-string
# delivery (see `_unwrap_json_list`).
type OptStrList = Annotated[list[str] | None, BeforeValidator(_unwrap_json_list)]

# A git ref is a single non-empty token with no whitespace (git's
# ref-format rules forbid it); full syntax is checked by git when the
# ref is resolved. Applied per element so a list of refs is validated
# item-by-item, while still tolerating the JSON-encoded-string delivery.
type Ref = Annotated[str, StringConstraints(pattern=r"^\S+$")]
type RefList = Annotated[list[Ref], BeforeValidator(_unwrap_json_list)]
type NonEmptyRefList = Annotated[list[Ref], BeforeValidator(_unwrap_json_list), Field(min_length=1)]


def _repo_relative(path: str, info: ValidationInfo[None]) -> str:
    """Normalise a path to repo-root-relative POSIX form.

    Chunk `file_path`s are stored repo-root-relative with POSIX
    separators, so a normalised path matches them exactly. An absolute
    path is made relative to the request's `repo_path`; a leading `./`
    is stripped. A path outside the repo root simply won't match any
    chunk.

    Relies on `repo_path` being declared before the annotated field so
    it is present in `info.data` by the time this runs.
    """
    repo_path = info.data["repo_path"]
    return PurePath(os.path.relpath(path, repo_path) if os.path.isabs(path) else path).as_posix()


def _to_repo_relative(value: list[str] | None, info: ValidationInfo[None]) -> list[str] | None:
    """Normalise each scoping path; `None` or an empty list passes through."""
    if not value:
        return value
    return [_repo_relative(p, info) for p in value]


# A path, and scoping paths, normalised to repo-root-relative POSIX form
# at validation time so handlers can match them against stored chunk
# paths directly.
type RepoRelativePath = Annotated[str, AfterValidator(_repo_relative)]
type RepoRelativePaths = Annotated[
    list[str] | None, BeforeValidator(_unwrap_json_list), AfterValidator(_to_repo_relative)
]


class ShutdownRequest(BaseModel):
    model_config = _STRICT
    kind: Literal["shutdown"] = "shutdown"


class WatchRequest(BaseModel):
    """Watch the given refs and keep them indexed.

    The refs join the repo's watch set; the worker builds them from
    there. Dropping refs is `UnwatchRequest`.
    """

    model_config = _STRICT
    kind: Literal["watch"] = "watch"
    repo_path: str
    refs: RefList = ["HEAD"]


class SearchQuery(BaseModel):
    """What a search looks for and how it ranks, in one repo or in all.

    `weights` overrides the per-`QueryKind` fusion weights for
    the duration of the call.  When `None`, per-kind defaults
    apply.
    """

    model_config = _STRICT
    query: str
    limit: int = Field(
        default=10,
        ge=1,
        description="How many results come back. The candidates a search gathers do not \
depend on it; the reranker scores at least this many.",
    )
    weights: WeightTriple | None = None
    reranker_pool: int | None = None
    reranker_blend_weight: float | None = None
    keywords: OptStrList = None
    variants: OptStrList = None
    explain: bool = False
    preview_lines: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Lines of each hit's body to preview; a longer body is clipped and says so. "
            "None uses `search_preview_lines` from the config."
        ),
    )
    query_kind: str | None = Field(
        default=None,
        description=(
            "Force expansion pipeline. One of concept|identifier|code. None means heuristic."
        ),
    )

    @field_validator("query_kind")
    @classmethod
    def _check_query_kind(cls, v: str | None) -> str | None:
        if v is not None and v not in QueryKind:
            msg = f"query_kind must be one of {list(QueryKind)}; got {v!r}"
            raise ValueError(msg)
        return v

    @field_validator("keywords", "variants")
    @classmethod
    def _strip_empty(cls, v: list[str] | None) -> list[str] | None:
        """Strip whitespace and drop empty strings."""
        if v is None:
            return None
        return [stripped for x in v if (stripped := x.strip())]

    @field_validator("keywords")
    @classmethod
    def _dedup_and_cap(cls, v: list[str] | None) -> list[str] | None:
        """Deduplicate preserving order, cap at `config.max_expansion_keywords`."""
        if v is None:
            return None
        return list(dict.fromkeys(v))[: config.max_expansion_keywords]


class CurrentWorkspace(BaseModel):
    """The repo at `repo_path`."""

    model_config = _STRICT
    kind: Literal["current"] = "current"
    repo_path: str


class CurrentSnapshot(BaseModel):
    """The repo at `repo_path`, at `ref` or its latest indexed snapshot."""

    model_config = _STRICT
    kind: Literal["current"] = "current"
    repo_path: str
    ref: str | None = None


class EveryWorkspace(BaseModel):
    """Every indexed repo, each at its latest indexed snapshot."""

    model_config = _STRICT
    kind: Literal["every"] = "every"


type Workspace = Annotated[CurrentWorkspace | EveryWorkspace, Discriminator("kind")]
"""Which repos a request applies to: the current one, or every indexed one."""

type SearchWorkspace = Annotated[CurrentSnapshot | EveryWorkspace, Discriminator("kind")]
"""Whose code a search looks through."""


class SearchRequest(SearchQuery):
    """Search `workspace`'s code."""

    kind: Literal["search"] = "search"
    workspace: SearchWorkspace


class ReadSymbolRequest(BaseModel):
    model_config = _STRICT
    kind: Literal["read_symbol"] = "read_symbol"
    repo_path: str
    symbol: str
    ref: str | None = None
    file_paths: RepoRelativePaths = None


class IncludeKinds(BaseModel):
    """Keep only symbols of these kinds."""

    model_config = _STRICT
    include: list[ChunkKind] = Field(min_length=1)

    def admits(self, kind: ChunkKind) -> bool:
        return kind in self.include


class ExcludeKinds(BaseModel):
    """Drop symbols of these kinds, and keep the rest."""

    model_config = _STRICT
    exclude: list[ChunkKind] = Field(min_length=1)

    def admits(self, kind: ChunkKind) -> bool:
        return kind not in self.exclude


type KindFilter = IncludeKinds | ExcludeKinds
"""Which kinds of symbol a read returns: one list, kept or dropped.

Two shapes rather than two optional lists, so a request cannot ask to
include and exclude at once."""


class ListSymbolsRequest(BaseModel):
    model_config = _STRICT
    kind: Literal["list_symbols"] = "list_symbols"
    repo_path: str
    file_path: RepoRelativePath
    ref: str | None = None
    kinds: KindFilter | None = None


class FindRefsRequest(BaseModel):
    model_config = _STRICT
    kind: Literal["find_refs"] = "find_refs"
    repo_path: str
    symbol: str
    ref: str | None = None
    file_paths: RepoRelativePaths = None


class ChangedSymbolsRequest(BaseModel):
    model_config = _STRICT
    kind: Literal["changed_symbols"] = "changed_symbols"
    repo_path: str
    base: str
    head: str
    file_paths: RepoRelativePaths = None


class StatusRequest(BaseModel):
    """Report the index for `workspace`."""

    model_config = _STRICT
    kind: Literal["status"] = "status"
    workspace: Workspace


class DaemonConfigRequest(BaseModel):
    """Ask the daemon for its live config and loaded plugins.

    Global, not repo-scoped — carries no `repo_path`, so `_respond`
    skips repo normalisation.
    """

    model_config = _STRICT
    kind: Literal["daemon_config"] = "daemon_config"


class CurrentWorkspaceGc(BaseModel):
    """A gc of the repo at `repo_path`, keeping `mode`'s set; `refs` names it for `GcMode.KEEP`."""

    model_config = _STRICT
    kind: Literal["current"] = "current"
    repo_path: str
    mode: GcMode
    refs: list[str] = []


class EveryWorkspaceGc(BaseModel):
    """A gc of every indexed repo, keeping `mode`'s set.

    Only the retentions each repo states in its own terms apply: its
    HEAD and watch set.
    """

    model_config = _STRICT
    kind: Literal["every"] = "every"
    mode: EveryRepoGcMode


type GcWorkspace = Annotated[CurrentWorkspaceGc | EveryWorkspaceGc, Discriminator("kind")]
"""Which repos a gc collects, and what it keeps in them."""


class GcRequest(BaseModel):
    """Reclaim index storage in `workspace`, keeping what it says."""

    model_config = _STRICT
    kind: Literal["gc"] = "gc"
    workspace: GcWorkspace
    dry_run: bool = False
    compact: bool = True  # rewrite the index to reclaim freed disk space


class UnwatchRequest(BaseModel):
    """Stop watching the named refs in the repo at `repo_path`.

    At least one ref: a request naming none asks for nothing.
    Finding the refs git has lost is `UnwatchStaleRequest`.
    `dry_run` reports without writing.
    """

    model_config = _STRICT
    kind: Literal["unwatch"] = "unwatch"
    repo_path: str
    refs: NonEmptyRefList
    dry_run: bool = False


class UnwatchStaleRequest(BaseModel):
    """Stop watching the refs git can no longer resolve in `workspace`.

    Which refs those are is found here, never named by the caller.
    `dry_run` reports without writing.
    """

    model_config = _STRICT
    kind: Literal["unwatch_stale"] = "unwatch_stale"
    workspace: Workspace
    dry_run: bool = False


class ForgetRequest(BaseModel):
    """Forget the repo at `repo_path` (metadata-only; GC reclaims chunks).

    Only when its sole watched ref is HEAD — trim the others first.
    Forgetting the repos that are gone is `ForgetStaleRequest`.
    `dry_run` reports without deleting.
    """

    model_config = _STRICT
    kind: Literal["forget"] = "forget"
    repo_path: str
    dry_run: bool = False


class ForgetStaleRequest(BaseModel):
    """Forget every repo whose checkout is gone.

    Such a path no longer normalises, so these repos are found by
    enumeration and never named by the caller. `dry_run` reports
    without deleting.
    """

    model_config = _STRICT
    kind: Literal["forget_stale"] = "forget_stale"
    dry_run: bool = False


def _registered_language(language: str) -> str:
    """*language* if a plugin this rbtr loaded reads it; `ValueError` otherwise."""
    if get_manager().get_registration(language) is None:
        known = ", ".join(sorted(get_manager().all_language_ids()))
        msg = f"no loaded plugin reads {language!r}; the languages are: {known}"
        raise ValueError(msg)
    return language


class OpinionRecordRequest(BaseModel):
    """Record an opinion about code in one `language`, and a diff showing it.

    `example`'s `-` lines show the code objected to, its `+` lines the
    code preferred.  Each id in `supersedes` names a live opinion of
    the same language that the new one replaces.  A request about no
    repo: opinions are the user's, across every repo.
    """

    model_config = _STRICT
    kind: Literal["opinion_record"] = "opinion_record"
    language: Annotated[str, AfterValidator(_registered_language)]
    statement: Statement
    example: Example
    origin: Origin = Origin.STATED
    repo_path: str | None = None
    supersedes: list[str] = []


class OpinionRetractRequest(BaseModel):
    """Withdraw the opinions with these `ids`, live or superseded."""

    model_config = _STRICT
    kind: Literal["opinion_retract"] = "opinion_retract"
    ids: Annotated[list[str], BeforeValidator(_unwrap_json_list), Field(min_length=1)]


class OpinionListRequest(BaseModel):
    """List the opinions in one of `states`, of `language` when given, oldest first."""

    model_config = _STRICT
    kind: Literal["opinion_list"] = "opinion_list"
    states: Annotated[list[OpinionState], Field(min_length=1)] = [OpinionState.LIVE]
    language: str | None = None


type Request = Annotated[
    ShutdownRequest
    | WatchRequest
    | SearchRequest
    | ReadSymbolRequest
    | ListSymbolsRequest
    | FindRefsRequest
    | ChangedSymbolsRequest
    | StatusRequest
    | DaemonConfigRequest
    | GcRequest
    | UnwatchRequest
    | UnwatchStaleRequest
    | ForgetRequest
    | ForgetStaleRequest
    | OpinionRecordRequest
    | OpinionRetractRequest
    | OpinionListRequest,
    Discriminator("kind"),
]

request_adapter: TypeAdapter[Request] = TypeAdapter(Request)


def repo_path_holder(request: Request) -> HasRepoPath | None:
    """The part of *request* that names its repo: itself, its current workspace, or `None`."""
    match request:
        case (
            SearchRequest(workspace=CurrentSnapshot() as current)
            | StatusRequest(workspace=CurrentWorkspace() as current)
            | UnwatchStaleRequest(workspace=CurrentWorkspace() as current)
            | GcRequest(workspace=CurrentWorkspaceGc() as current)
        ):
            return current
        case HasRepoPath():
            return request
        case _:
            return None


class ErrorResponse(BaseModel):
    model_config = _STRICT
    kind: Literal["error"] = "error"
    code: ErrorCode
    message: str


class OkResponse(BaseModel):
    model_config = _STRICT
    kind: Literal["ok"] = "ok"


class WatchResponse(BaseModel):
    """What an inline build produced for the refs now watched."""

    model_config = _STRICT
    kind: Literal["watch"] = "watch"
    resolved_refs: list[str]
    stats: IndexStats
    errors: list[str]


class SearchResponse(BaseModel):
    """Search hits, with the snapshot searched.

    `resolved` is `None` unless the search looked through the current
    workspace: a search of every workspace reads each indexed repo at its
    latest indexed commit, and each hit names its repo.
    """

    model_config = _STRICT
    kind: Literal["search"] = "search"
    results: list[SearchHitOut]
    resolved: ResolvedRef | None
    query_kind: QueryKind | None = Field(default=None, exclude_if=lambda v: v is None)


class ReadSymbolResponse(BaseModel):
    """A symbol's definitions, with the snapshot read and the paths scoped to.

    `file_paths` is the request's scoping, repo-relative; `None` when
    the request named none.
    """

    model_config = _STRICT
    kind: Literal["read_symbol"] = "read_symbol"
    chunks: list[SymbolOut]
    resolved: ResolvedRef
    file_paths: list[str] | None


class ListSymbolsResponse(BaseModel):
    """A file's outline, with the snapshot read and the path outlined."""

    model_config = _STRICT
    kind: Literal["list_symbols"] = "list_symbols"
    chunks: list[SymbolRefOut]
    resolved: ResolvedRef
    file_path: str


class FindRefsResponse(BaseModel):
    """References to a symbol, with the snapshot read and the paths scoped to.

    `file_paths` is the request's scoping, repo-relative; `None` when
    the request named none.
    """

    model_config = _STRICT
    kind: Literal["find_refs"] = "find_refs"
    refs: list[RefOut]
    resolved: ResolvedRef
    file_paths: list[str] | None


class ChangedSymbol(BaseModel):
    """One changed symbol: where it is plus how it changed."""

    model_config = _STRICT
    chunk: SymbolRefOut
    change: ChangeKind


ChangedSymbols = TypeAdapter(list[ChangedSymbol])


class ChangedSymbolsResponse(BaseModel):
    """The symbol-level diff, with the commits compared and the paths scoped to.

    `file_paths` is the request's scoping, repo-relative; `None` when
    the request named none.
    """

    model_config = _STRICT
    kind: Literal["changed_symbols"] = "changed_symbols"
    changes: list[ChangedSymbol]
    base_sha: str
    head_sha: str
    file_paths: list[str] | None


class ActiveJob(BaseModel):
    """A piece of background work running in the daemon.

    `phase` is its current stage (`"starting"`, `"parsing"`,
    `"embedding"`, `"collecting"`).  `current` / `total` come from the
    work's progress callbacks; both are 0 until the first callback
    fires.  `elapsed_seconds` is computed when the status is read, so the
    CLI doesn't need to reason about clock boundaries.
    """

    model_config = _STRICT
    work: Work
    phase: str
    current: int
    total: int
    elapsed_seconds: float


class IndexedRef(BaseModel):
    """Per-ref status: symbolic names, chunk count, embed completeness."""

    model_config = _STRICT
    sha: str
    names: list[str] = []
    total: int
    embedded: int
    repo_path: str | None = None


class WatchedRef(BaseModel):
    """A ref the daemon keeps indexed, and whether it is indexed yet.

    `sha` is the ref's current resolution (`None` when it no longer
    resolves, e.g. a deleted branch). `indexed` is true once that SHA
    has an `indexed_snapshots` row; false means *pending* (just added,
    or its tip moved and a rebuild is due).
    """

    model_config = _STRICT
    ref: str
    sha: str | None = None
    indexed: bool = False
    repo_path: str | None = None


class IndexState(StrEnum):
    """What the index holds for a status request.

    `NO_INDEX`         — no index file, or it holds no repository.
    `REPO_NOT_INDEXED` — the index holds other repositories, but not an
                         indexed snapshot of this one; for every
                         repository, none has one.
    `REF_NOT_INDEXED`  — this repository has indexed snapshots, but not
                         the one a read without a ref uses, so reads
                         fall back to the latest indexed commit
                         (`RefSource.LATEST_INDEXED`).
    `INDEXED`          — reads find the snapshot they ask for.
    `MIGRATING`        — the daemon is migrating the index's files, and
                         reads that need them reply `index_in_progress`
                         until it ends.
    """

    NO_INDEX = "no_index"
    REPO_NOT_INDEXED = "repo_not_indexed"
    REF_NOT_INDEXED = "ref_not_indexed"
    INDEXED = "indexed"
    MIGRATING = "migrating"


class StatusResponse(BaseModel):
    """Index status for the workspace a `StatusRequest` names: one
    repository, or every one.

    `repo_path` is the repository's root, normalised, for one
    repository, whether or not anything of it is indexed; a caller in a
    subdirectory learns from it what its paths are relative to. It is
    `None` for every repository.
    """

    model_config = _STRICT
    kind: Literal["status"] = "status"
    state: IndexState
    repo_path: str | None = None
    db_path: str | None = None
    db_size_bytes: int | None = None  # whole index file on disk, a global figure
    indexed_refs: list[IndexedRef] = []
    watched: list[WatchedRef] = []
    # Repo path -> untracked files, for repos over `max_untracked_files`,
    # whose untracked files the working-tree index leaves out.
    untracked_not_indexed: dict[str, int] = {}
    # Work running now: the repository's own, and work that concerns
    # every repository.
    active: list[ActiveJob] = []


class DaemonConfigResponse(BaseModel):
    """The daemon's live config plus the language plugins it loaded.

    `config` is `config.model_dump(mode="json")` transported as data —
    never the `Config` model, whose `BaseSettings` validation would
    re-read the client's own environment. `rbtr_version` is the version
    of the process that answered.
    """

    model_config = _STRICT
    kind: Literal["daemon_config"] = "daemon_config"
    rbtr_version: str
    config: dict[str, JsonValue]
    plugins: list[PluginInfo]


class GcResponse(BaseModel):
    model_config = _STRICT
    kind: Literal["gc"] = "gc"
    repos_collected: int = 1  # 1 for a single repo, N for every workspace
    snapshots_dropped: int
    file_snapshots_dropped: int
    edges_dropped: int
    chunks_freed: int  # chunks actually removed from the projects' files
    size_before_bytes: int = 0  # on-disk footprint before the run
    size_after_bytes: int = 0  # on-disk footprint after the run
    elapsed_seconds: float
    dry_run: bool = False


class WatchSetResponse(BaseModel):
    """The repo's watch set after a watch request.

    Each ref with the SHA it resolves to now and whether that SHA is
    indexed; an unindexed one is built by the worker in the background.
    """

    model_config = _STRICT
    kind: Literal["watch_set"] = "watch_set"
    watched: list[WatchedRef]


class UnwatchResponse(BaseModel):
    """Refs no longer watched, keyed by the repo that watched them.

    Answers both unwatch requests. Empty when nothing matched. Under
    `dry_run` it reports what a real run would remove.
    """

    model_config = _STRICT
    kind: Literal["unwatch"] = "unwatch"
    removed: RefsByRepo = {}
    dry_run: bool = False


class ForgetResponse(BaseModel):
    """Repos forgotten by a `ForgetRequest`.

    Carries only the paths it forgot — forget is metadata-only and reports
    no reclamation statistics (run `rbtr gc` to reclaim and report freed
    space).
    """

    model_config = _STRICT
    kind: Literal["forget"] = "forget"
    forgotten: list[str] = []
    dry_run: bool = False


class OpinionRecordResponse(BaseModel):
    """The opinion a record request stored, and the ids it superseded."""

    model_config = _STRICT
    kind: Literal["opinion_record"] = "opinion_record"
    opinion: OpinionOut
    superseded: list[str] = []


class OpinionRetractResponse(BaseModel):
    """The ids a retract request withdrew."""

    model_config = _STRICT
    kind: Literal["opinion_retract"] = "opinion_retract"
    retracted: list[str]


class OpinionListResponse(BaseModel):
    """The opinions a list request asked for, oldest first."""

    model_config = _STRICT
    kind: Literal["opinion_list"] = "opinion_list"
    opinions: list[OpinionOut]


type Response = Annotated[
    ErrorResponse
    | OkResponse
    | WatchResponse
    | WatchSetResponse
    | SearchResponse
    | ReadSymbolResponse
    | ListSymbolsResponse
    | FindRefsResponse
    | ChangedSymbolsResponse
    | StatusResponse
    | DaemonConfigResponse
    | GcResponse
    | UnwatchResponse
    | ForgetResponse
    | OpinionRecordResponse
    | OpinionRetractResponse
    | OpinionListResponse,
    Discriminator("kind"),
]

response_adapter: TypeAdapter[Response] = TypeAdapter(Response)


class ProgressNotification(BaseModel):
    """Background work has reached *current* of *total* in its *phase*."""

    model_config = _STRICT
    kind: Literal["progress"] = "progress"
    work: Work
    phase: str
    current: int
    total: int


class ReadyNotification(BaseModel):
    model_config = _STRICT
    kind: Literal["ready"] = "ready"
    repo_path: str
    ref: str
    chunks: int
    embedded: int
    edges: int
    elapsed: float


class AutoRebuildNotification(BaseModel):
    model_config = _STRICT
    kind: Literal["auto_rebuild"] = "auto_rebuild"
    repo_path: str
    new_ref: str


class EmbedEndedNotification(BaseModel):
    """An embed run ended, however it ended.

    `chunks` and `embedded` are the snapshot's counts as the run left
    them, so a subscriber can render progress without asking; `outcome`
    says whether more work on this snapshot is still due.
    """

    model_config = _STRICT
    kind: Literal["embed_ended"] = "embed_ended"
    repo_path: str
    ref: str
    chunks: int
    embedded: int
    outcome: EmbedOutcome


class IndexErrorNotification(BaseModel):
    model_config = _STRICT
    kind: Literal["index_error"] = "index_error"
    repo_path: str
    message: str


class GcEndedNotification(BaseModel):
    """gc ended, however it ended."""

    model_config = _STRICT
    kind: Literal["gc_ended"] = "gc_ended"


class MigrationEndedNotification(BaseModel):
    """Migrating the index's files ended, however it ended."""

    model_config = _STRICT
    kind: Literal["migration_ended"] = "migration_ended"


type Notification = Annotated[
    ProgressNotification
    | ReadyNotification
    | EmbedEndedNotification
    | AutoRebuildNotification
    | IndexErrorNotification
    | GcEndedNotification
    | MigrationEndedNotification,
    Discriminator("kind"),
]

notification_adapter: TypeAdapter[Notification] = TypeAdapter(Notification)


class ProtocolSchema(BaseModel):
    """The protocol's top-level types, bundled for one-pass schema gen.

    A single `models_json_schema` pass over this bundle emits every wire
    message union and the CLI-only `DaemonStatusReport` with one shared
    `$defs` — no per-union duplication for the TypeScript codegen to
    reconcile. Used only by `protocol_json_schema`; not a wire message.
    """

    request: Request
    response: Response
    notification: Notification
    daemon_status_report: DaemonStatusReport


def protocol_json_schema() -> JsonSchemaValue:
    """The protocol's JSON Schema (generation only), for codegen.

    One `models_json_schema` pass over `ProtocolSchema` yields a single
    schema document with shared definitions: the three message unions
    under `$defs.ProtocolSchema.properties`, every referenced model and
    `DaemonStatusReport` as shared `$defs` entries. Serialising it is
    the caller's concern.
    """
    _, schema = models_json_schema(
        [(ProtocolSchema, "validation")],
        ref_template="#/$defs/{model}",
    )
    return schema
