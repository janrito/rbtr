"""The index's files, and the one transaction every write to one of them runs in.

A transaction writes one attached file (DuckDB), so a file is the unit a
write is made in.  ARCHITECTURE's "Index files" describes the files.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType

import duckdb


@dataclass(frozen=True)
class Registry:
    """The registry, `index.duckdb`."""

    @property
    def alias(self) -> str:
        """The name the registry is attached under."""
        return "registry"


@dataclass(frozen=True)
class Project:
    """A project's data file, `index/<file>`, which the registry names."""

    file: str

    @property
    def alias(self) -> str:
        """The name the file is attached under: `p_` and its uuid."""
        return f"p_{self.file.removesuffix('.duckdb')}"


type IndexFile = Registry | Project


class WriteSession[F: IndexFile]:
    """One transaction on one file, on this thread's cursor for it.

    Entry begins it; a clean exit commits it; an exit by any exception
    rolls it back and lets the exception through, so the cursor, which its
    thread reuses, is never left in an aborted transaction.  It may be
    entered again once it has exited.  `F` names the file, so a write
    meant for one file cannot be handed a session on another.
    """

    def __init__(self, cursor: duckdb.DuckDBPyConnection, file: F) -> None:
        self.cursor = cursor
        self.file = file

    def __enter__(self) -> WriteSession[F]:
        self.cursor.begin()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self.cursor.rollback()
        else:
            self.cursor.commit()
