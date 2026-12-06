"""Cases for end-to-end `paraphrase_symbols` runs.

Each case returns the query frame targeting one `lib.py` chunk of the
`mixed_kind_repo` corpus, read from the index it was built into.

The anonymous chunk is the case that earns its place: `comment` and
`raw_chunk` carry no name, and the empty string is a substring of every
paraphrase, so an exclusion list admitting it rejects them all.
"""

from __future__ import annotations

import dataframely as dy
import polars as pl
from pytest_cases import case

from rbtr.domain.models import SnapshotRef
from rbtr.index.index import Index
from rbtr_eval.shared_schemas import QueryRow


@case(tags=["named"])
def case_named_function(index: Index, mixed_kind_ref: SnapshotRef) -> dy.DataFrame[QueryRow]:
    """`connect` — the concept row carries the name back."""
    return (
        index.chunks(at=mixed_kind_ref)
        .filter(pl.col("name") == "connect")
        .select(
            "id",
            "name",
            "language",
            symbol_kind="kind",
            slug=pl.lit("test"),
            provenance=pl.lit("body"),
            text=pl.lit("seed"),
        )
        .pipe(QueryRow.validate, cast=True)
    )


def case_anonymous_comment(index: Index, mixed_kind_ref: SnapshotRef) -> dy.DataFrame[QueryRow]:
    """The standalone comment in `lib.py`, which carries no name."""
    return (
        index.chunks(at=mixed_kind_ref)
        .filter((pl.col("file_path") == "lib.py") & (pl.col("kind") == "comment"))
        .select(
            "id",
            "name",
            "language",
            symbol_kind="kind",
            slug=pl.lit("test"),
            provenance=pl.lit("body"),
            text=pl.lit("seed"),
        )
        .pipe(QueryRow.validate, cast=True)
    )
