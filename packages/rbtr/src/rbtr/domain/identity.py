"""Scope addresses, chunk ids, and the parts of a requested qualified name.

Pure, dependency-light helpers in a leaf module, so the `Chunk` model can
use them without importing `chunks.py` (which imports the model) —
avoiding a circular import — and the store can compute ids over columns
of rows the same way.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

import polars as pl

# Separator joining enclosing-scope names into an address path.
# Shared so code extraction and the doc-heading chunkers agree.
SCOPE_SEPARATOR = "::"


def compose_scope(names: Iterable[str]) -> str:
    """Join enclosing-scope *names* (outermost-first) into an address.

    The single place a scope address is formed, used by the `Chunk`
    scope validator (for code extraction's ancestor walk and the
    markdown/rst heading chains alike). Empty names are dropped, so an
    anonymous or unnamed scope contributes no segment.
    """
    return SCOPE_SEPARATOR.join(n for n in names if n)


def chunk_id(blob_sha: str, file_language: str, start_byte: int, end_byte: int) -> str:
    """A hash of where a chunk is: its blob, the language its file was read as, its byte span.

    Byte-identical files share every chunk, so a copy of an indexed file
    resolves to the row already there. `file_language` is part of it
    because the same bytes read as two languages are two extractions. A
    span of a file is one chunk, whatever its kind and name, so two
    chunks of one extraction share an id only if they share a span; bytes,
    not lines, because two chunks can share every line (`kind = 1; kind
    = 2`).
    """
    raw = f"{blob_sha}:{file_language}:{start_byte}:{end_byte}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def request_parts(separators: Iterable[str]) -> pl.Expr:
    """A requested name's parts (`request`), split at `::` and each of *separators*.

    Empty parts are dropped: `Foo..bar` is `Foo` and `bar`.
    """
    pattern = "|".join(re.escape(s) for s in (SCOPE_SEPARATOR, *separators))
    return (
        pl.col("request")
        .str.replace_all(pattern, SCOPE_SEPARATOR)
        .str.split(SCOPE_SEPARATOR)
        .list.filter(pl.element() != "")
    )


def final_name() -> pl.Expr:
    """A qualified request's last part (of `parts`): the name it asks for."""
    return pl.col("parts").list.last()


def qualifier_scope() -> pl.Expr:
    """A qualified request's leading parts, as the scope they place the name in."""
    return pl.col("parts").list.head(pl.col("parts").list.len() - 1).list.join(SCOPE_SEPARATOR)


def qualifier_splits() -> pl.Expr:
    """How many of a qualifier's leading parts name a module, for each way to split it."""
    return pl.int_ranges(1, pl.col("parts").list.len())


def split_module() -> pl.Expr:
    """The module a split names: its leading parts, as a path."""
    return pl.col("parts").list.head(pl.col("split")).list.join("/")


def split_scope() -> pl.Expr:
    """The scope a split leaves within the module: the qualifier's remaining parts."""
    qualifier = pl.col("parts").list.head(pl.col("parts").list.len() - 1)
    return qualifier.list.slice(pl.col("split")).list.join(SCOPE_SEPARATOR)
