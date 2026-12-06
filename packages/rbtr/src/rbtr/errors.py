"""Base exceptions and process exit codes for rbtr."""

from dataclasses import dataclass
from enum import IntEnum


class ExitCode(IntEnum):
    """Status an rbtr process exits with when it does not succeed."""

    FAILED = 1  # a command reported its own failure
    ERROR = 2  # an `RbtrError` or rejected arguments reached `main`
    INDEX_LOCKED = 3  # `daemon serve` found the index locked by another process


class RbtrError(Exception):
    """Top-level error raised by rbtr operations.

    Subclasses may set `error_code` to a daemon `ErrorCode` value
    so that `_respond` maps them to the correct protocol error.
    The default is `"internal"`.
    """

    error_code: str = "internal"


@dataclass(frozen=True, slots=True, kw_only=True)
class MissingSnapshot:
    """The snapshot a read needed, and the ref the caller named it by.

    The repo is named by its path, as clients name it; the values are
    plain because errors sit below the domain layer. Internal-only:
    raised by a handler and read by the server, it never crosses the RPC
    boundary.
    """

    repo_path: str
    snapshot_sha: str
    ref: str


class BuildStopped(Exception):
    """Raised inside a build that was asked to stop.

    Not an `RbtrError`: nothing went wrong, and no caller reports it.
    """


class IndexNotBuiltError(RbtrError):
    """Raised when what a read needs is not indexed.

    `missing` names the snapshot when one snapshot was missing; it is
    `None` when the index's tables are absent, which a build of any repo
    creates.
    """

    error_code: str = "index_not_built"

    def __init__(
        self,
        message: str,
        *,
        missing: MissingSnapshot | None = None,
    ) -> None:
        super().__init__(message)
        self.missing = missing


class RepoNotFoundError(RbtrError):
    """Raised when a path is not a git checkout, or the index has no row for its repo."""

    error_code: str = "repo_not_found"


class IndexSchemaTooNewError(RbtrError):
    """Raised when an index file was written by a newer rbtr than this one.

    Migrations run forward only, so it refuses the file and leaves it unchanged.
    """

    def __init__(self, *, stored: str, code: str) -> None:
        super().__init__(
            f"Index schema {stored} was written by a newer rbtr; this "
            f"install only supports {code}. Upgrade rbtr to open it."
        )


class OpinionConflictError(RbtrError):
    """Raised when a supersede or retract names an opinion it may not change.

    A superseded opinion must exist, be live, share its successor's
    language and differ from it; a retracted one must exist.  The
    transaction rolls back, so nothing the call held is written.
    *problems* names each rule broken, one per opinion.
    """

    error_code: str = "invalid_request"

    def __init__(self, *, problems: list[str]) -> None:
        super().__init__("; ".join(problems))


class OpinionsTooOldError(RbtrError):
    """Raised when the opinion file is older than this rbtr can migrate.

    Opinions are authored and cannot be rebuilt, so the file is never
    replaced: it is refused and left unchanged.  *oldest* is the version
    this rbtr's opinion migrations start from.
    """

    def __init__(self, *, stored: str | None, oldest: str | None) -> None:
        recorded = f"records schema {stored}" if stored is not None else "records no schema"
        start = f" (it migrates from {oldest})" if oldest is not None else ""
        super().__init__(
            f"The opinion file, opinions.duckdb in rbtr's data directory, {recorded}, "
            f"which this rbtr cannot migrate{start}. Open it once with an rbtr release "
            "that still migrates it, then this one; or move it aside to start with no "
            "opinions."
        )


class IndexMigratingError(RbtrError):
    """Raised when a read or write reaches an index file still waiting to be migrated.

    `Index.migrate` brings the file forward; the same call then succeeds.
    """

    error_code: str = "index_in_progress"

    def __init__(self) -> None:
        super().__init__("This project's index file is waiting to be migrated; try again shortly.")


class ForgetRefusedError(RbtrError):
    """Raised when a forget names a repo that watches refs beyond HEAD.

    The request is refused, not failed: dropping those refs first lets the
    same forget succeed.
    """

    error_code: str = "invalid_request"


class IndexLockedError(RbtrError):
    """Raised when another process holds DuckDB's write lock.

    DuckDB takes a process-level lock on the database file, so a
    caller that meets this cannot proceed by opening the file
    itself -- an inline build would contend for the same lock, and
    one that won it would hold the lock for the length of the
    build, keeping the daemon from starting.  Callers must report
    this and stop rather than fall back to inline mode.
    """

    error_code: str = "index_locked"


class MissingLanguagePluginsError(RbtrError):
    """Raised when the index holds languages the running rbtr can't load.

    The index records which languages it was built with (chunk
    `language`).  If the running process has no plugin loaded for one
    of them, a rebuild re-extracts those files as raw line-chunks,
    churning the content-addressed store and its embeddings.  So the
    build/daemon refuses rather than silently degrade -- usually a
    wrong or partially-installed environment.  `--allow-missing-plugins`
    overrides it.
    """

    def __init__(self, *, missing: set[str]) -> None:
        languages = ", ".join(sorted(missing))
        super().__init__(
            f"The index has chunks in languages this rbtr has not loaded: "
            f"{languages}. Rebuilding would re-extract them as raw chunks "
            f"and churn the index and its embeddings, so rbtr refuses to "
            f"run. Check `rbtr config` for loaded plugins and fix the "
            f"environment, or pass --allow-missing-plugins to override."
        )


class QueryCaptureError(RbtrError):
    """Raised when a language's query captures a name no convention reads.

    A capture is a kind core makes chunks of, a metadata capture, or a
    helper starting with `_`; any other would be read as nothing, so a
    misspelt `@statment` would drop what it means to capture.
    """

    def __init__(self, *, language: str, captures: list[str]) -> None:
        names = ", ".join(f"@{capture}" for capture in captures)
        super().__init__(f"The {language} query captures {names}, which name no chunk kind.")


class DaemonBusyError(RbtrError):
    """Raised when the local RPC client cannot obtain a reply.

    Reports discovery, wait-budget or process-liveness failure with
    `daemon_busy`. After sending, this error leaves execution ambiguous:
    the daemon may have performed the operation without returning a reply.
    """

    error_code: str = "daemon_busy"
