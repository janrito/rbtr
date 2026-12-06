"""The index's files, and the one transaction every write to one of them runs in.

A transaction writes one attached file (DuckDB), so a file is the unit a
write is made in.  ARCHITECTURE's "Index files" describes the files.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType
from typing import ClassVar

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


@dataclass(frozen=True)
class Opinions:
    """The opinion file, beside the registry."""

    file: ClassVar[str] = "opinions.duckdb"

    @property
    def alias(self) -> str:
        """The name the opinion file is attached under."""
        return "opinions"


type IndexFile = Registry | Project | Opinions


class WriteSession[F: IndexFile]:
    """One transaction on one file, on this thread's cursor for it.

    Entry begins it; a clean exit commits it; an exit by any exception
    rolls it back and lets the exception through, so the cursor, which its
    thread reuses, is never left in an aborted transaction.  A clean exit
    from a transaction a failed statement aborted rolls back and raises
    DuckDB's `TransactionException`.  It may be entered again once it has
    exited.  Its cursor is given out only inside the `with` block, so no
    write commits outside the transaction.

    `F` is the file `Store.session` chose the cursor for, so a function
    that takes `WriteSession[Project]` is not handed the registry's.  It
    does not limit the SQL: a qualified name can still reach another
    attached file.
    """

    def __init__(self, cursor: duckdb.DuckDBPyConnection, file: F) -> None:
        self._cursor = cursor
        self.file = file
        self._active = False

    def require_active(self) -> None:
        """Raise `RuntimeError` outside the `with` block."""
        if not self._active:
            msg = "No active write session; enter it with 'with'."
            raise RuntimeError(msg)

    @property
    def cursor(self) -> duckdb.DuckDBPyConnection:
        """The transaction's cursor; `RuntimeError` outside the `with` block."""
        self.require_active()
        return self._cursor

    def __enter__(self) -> WriteSession[F]:
        self._cursor.begin()
        self._active = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._active = False
        if exc_type is not None:
            self._cursor.rollback()
            return
        try:
            # DuckDB ends an aborted transaction on `commit()` as a rollback
            # and reports nothing; a statement in it raises instead.
            self._cursor.execute("SELECT 1").fetchall()
        except duckdb.TransactionException:
            self._cursor.rollback()
            raise
        self._cursor.commit()
