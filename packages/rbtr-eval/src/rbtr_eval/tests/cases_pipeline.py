"""Cases for the measure polars pipeline.

Each case returns a validated `SearchBatch` for one behaviour of the
scoring and its statistics. Rows are built with the `outcome_row`
builder from `conftest`, so the case bodies stay readable.
"""

from __future__ import annotations

import dataframely as dy
import polars as pl
from pytest_cases import case

from rbtr_eval.measure import SearchBatch

from .conftest import outcome_row


@case(tags=["scoring"])
def case_ranks() -> dy.DataFrame[SearchBatch]:
    """Three queries exercising every ranking behaviour.

    * `foo` is second in its hits, behind `foo_twin`, a chunk a search
      hit cannot otherwise tell from it (two same-named methods on one
      minified line) — rank 2.
    * `absent` is missing from its hits — null rank.
    * `found` sits first in its hits — rank 1.
    """
    return pl.DataFrame(
        [
            outcome_row(slug="r", target="foo", latency_ms=1.0, hits=["foo_twin", "foo"]),
            outcome_row(slug="r", target="absent", latency_ms=1.0, hits=["bar", "baz"]),
            outcome_row(slug="r", target="found", latency_ms=1.0, hits=["found"]),
        ]
    ).pipe(SearchBatch.validate, cast=True)


@case(tags=["metrics"])
def case_known_rank_distribution() -> dy.DataFrame[SearchBatch]:
    """Five queries across two slugs with a known-good rank distribution.

    Slug `r` has ranks 1, 3, null, null and latencies 10/20/30/40;
    slug `r2` contributes one rank-1 query, so the per-repo breakdown has
    more than one row.
    """
    return pl.DataFrame(
        [
            outcome_row(slug="r", target="a", latency_ms=10.0, hits=["a"]),
            outcome_row(slug="r", target="b", latency_ms=20.0, hits=["x", "y", "b"]),
            outcome_row(slug="r", target="c", latency_ms=30.0, hits=["x"]),
            outcome_row(slug="r", target="d", latency_ms=40.0, hits=["x"]),
            outcome_row(slug="r2", target="e", latency_ms=5.0, hits=["e"]),
        ]
    ).pipe(SearchBatch.validate, cast=True)


@case(tags=["kinds"])
def case_two_kinds_two_shapes() -> dy.DataFrame[SearchBatch]:
    """Queries spanning two target kinds and two request shapes."""
    return pl.DataFrame(
        [
            outcome_row(
                slug="r",
                target="a",
                latency_ms=1.0,
                symbol_kind="function",
                query_kind="concept",
                hits=["a"],
            ),
            outcome_row(
                slug="r",
                target="b",
                latency_ms=1.0,
                symbol_kind="config_key",
                query_kind="identifier",
                hits=["x"],
            ),
        ]
    ).pipe(SearchBatch.validate, cast=True)
