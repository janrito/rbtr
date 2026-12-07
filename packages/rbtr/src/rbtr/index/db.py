"""Statements on a cursor over a project's file, shared by the store and its sessions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress

import dataframely as dy
import duckdb
import polars as pl

from rbtr.index import load_sql
from rbtr.index.files import Project, WriteSession

_CREATE_FTS_INDEX_SQL = load_sql("create_fts_index.sql")
_NEUTRALISE_FTS_IDF_SQL = load_sql("neutralise_fts_idf.sql")


def frame_of[S: dy.Schema](relation: duckdb.DuckDBPyRelation, schema: type[S]) -> dy.DataFrame[S]:
    """*relation*'s rows, as a frame of *schema*."""
    # DuckDB types `.pl()` as Any, since it returns a LazyFrame when asked for one.
    frame: pl.DataFrame = relation.pl()
    return schema.validate(frame, cast=True)


def build_fts(session: WriteSession[Project]) -> None:
    """(Re)create the BM25 index of *session*'s file and neutralise IDF, in its open transaction.

    A failure rolls the transaction back, which leaves the previous index in place.
    """
    session.cursor.execute(_CREATE_FTS_INDEX_SQL)
    session.cursor.execute(_NEUTRALISE_FTS_IDF_SQL)


type ViewData = pl.DataFrame | list[str] | set[str]
"""What a view is registered from: a frame, or a set of strings."""


@contextmanager
def registered_views(
    cur: duckdb.DuckDBPyConnection, **views: ViewData
) -> Iterator[duckdb.DuckDBPyConnection]:
    """*cur* with *views* registered as temp views for the block.

    A frame is registered as it is.  A list or set of strings is
    registered as one `String` column named `value`, which SQL matches
    as `IN (SELECT v.value FROM _name AS v)`.  Registering on the cursor
    keeps the views private to it, so threads reading at once never see
    each other's.  The views are dropped when the block exits.  When the
    block raises inside a transaction, the block's exception propagates
    and the owner's rollback drops them.
    """
    for name, data in views.items():
        frame = (
            data
            if isinstance(data, pl.DataFrame)
            else pl.DataFrame({"value": list(data)}, schema={"value": pl.String})
        )
        cur.register(name, frame)
    try:
        yield cur
    except BaseException:
        # A failed statement aborts the transaction, which then refuses
        # `unregister`; the rollback drops the views instead.
        with suppress(duckdb.TransactionException):
            for name in views:
                cur.unregister(name)
        raise
    for name in views:
        cur.unregister(name)
