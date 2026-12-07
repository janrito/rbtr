"""Behaviour tests for `queries.subsample` and `queries.load_all_queries`.

`subsample(queries, queries_per_cell, seed, strat_keys)` deterministically
subsamples a `QueryRow` frame stratified by `(slug, language,
provenance)`.  The observable behaviours:

- cells already at or below the target pass through unchanged,
- larger cells are capped to the target,
- results are deterministic across calls with the same seed,
- output validates as `QueryRow`.

`load_all_queries` merges extract + concept parquets into one
validated frame.
"""

from __future__ import annotations

from pathlib import Path

import dataframely as dy
import polars as pl
import pytest

from rbtr.errors import RbtrError
from rbtr_eval.queries import load_all_queries, subsample
from rbtr_eval.shared_schemas import QueryRow


@pytest.fixture
def queries() -> dy.DataFrame[QueryRow]:
    """Synthetic QueryRow frame with two repos and three provenances.

    Sizes chosen so name and body are well above a typical cap
    while docstring is naturally scarce.
    """
    rows = []
    for slug, lang in [("repo_a", "python"), ("repo_b", "rust")]:
        for kind, n in [("name", 80), ("body", 60), ("docstring", 10)]:
            for i in range(n):
                rows.append(
                    {
                        "slug": slug,
                        "id": f"{lang}_{kind}_{i}",
                        "name": f"fn_{kind}_{i}",
                        "symbol_kind": "function",
                        "language": lang,
                        "provenance": kind,
                        "text": f"query {slug} {kind} {i}",
                    }
                )
    return pl.DataFrame(rows).pipe(QueryRow.validate, cast=True)


def test_subsample_caps_and_preserves(queries: dy.DataFrame[QueryRow]) -> None:
    """Subsample caps large cells, keeps small cells whole, drops no stratum.

    With a cap of 30 the name (80) and body (60) cells are capped while
    the docstring cells (10 rows) survive intact — guarding scarce data
    against over-dropping — and every input `(slug, language,
    provenance)` stratum is still present.
    """
    cap = 30
    strat_keys = ("slug", "language", "provenance")
    result = subsample(queries, queries_per_cell=cap, seed=0, strat_keys=strat_keys)

    counts = result.group_by(strat_keys).agg(pl.len().alias("n"))
    for row in counts.iter_rows(named=True):
        assert row["n"] <= cap

    docstring = result.filter(pl.col("provenance") == "docstring")
    per_slug = dict(docstring.group_by("slug").agg(pl.len().alias("n")).iter_rows())
    assert per_slug == {"repo_a": 10, "repo_b": 10}

    result_cells = set(result.select(strat_keys).unique().iter_rows())
    input_cells = set(queries.select(strat_keys).unique().iter_rows())
    assert result_cells == input_cells


def test_subsample_is_deterministic(queries: dy.DataFrame[QueryRow]) -> None:
    """Same seed reproduces the sample exactly; a different seed changes it."""
    strat_keys = ("slug", "language", "provenance")
    same_a = subsample(queries, queries_per_cell=30, seed=42, strat_keys=strat_keys)
    same_b = subsample(queries, queries_per_cell=30, seed=42, strat_keys=strat_keys)
    assert same_a.equals(same_b)

    other = subsample(queries, queries_per_cell=30, seed=99, strat_keys=strat_keys)
    assert not same_a.equals(other)


def test_load_all_queries(tmp_path: Path) -> None:
    """Merges extract + concept parquets into one validated frame."""
    per_repo_dir = tmp_path / "per-repo"
    per_repo_dir.mkdir()
    concept_dir = tmp_path / "concept"
    concept_dir.mkdir()

    base_row = {
        "symbol_kind": "function",
        "language": "python",
    }

    # Two extract parquets.
    extract_a = pl.DataFrame(
        [
            {
                **base_row,
                "slug": "repo_a",
                "id": "a",
                "name": "fn_a",
                "provenance": "name",
                "text": "fn_a",
            },
        ]
    )
    extract_b = pl.DataFrame(
        [
            {
                **base_row,
                "slug": "repo_b",
                "id": "b",
                "name": "fn_b",
                "provenance": "docstring",
                "text": "does something",
            },
        ]
    )
    extract_a.write_parquet(per_repo_dir / "repo_a.parquet")
    extract_b.write_parquet(per_repo_dir / "repo_b.parquet")

    # A concept parquet per repo, as `paraphrase` writes them.
    for slug, path, fn in (("repo_a", "a.py", "fn_a"), ("repo_b", "b.py", "fn_b")):
        pl.DataFrame(
            [
                {
                    **base_row,
                    "slug": slug,
                    "id": path,
                    "name": fn,
                    "provenance": "concept",
                    "text": "a concept query",
                },
            ]
        ).write_parquet(concept_dir / f"{slug}.parquet")

    result = load_all_queries(per_repo_dir, concept_dir)

    # Validates as QueryRow (load_all_queries does this internally).
    result.pipe(QueryRow.validate, cast=True)
    # Row count = sum of extract + concept rows.
    assert result.height == 4
    # All provenances present.
    provenances = set(result["provenance"].to_list())
    assert provenances == {"name", "docstring", "concept"}


def test_a_repo_without_concept_queries_is_refused(tmp_path: Path) -> None:
    """A repo missing from the concept directory stops the load.

    `paraphrase` writes one parquet per repo unconditionally, so a
    missing one means the stage did not finish for that repo. Loading
    anyway measures a smaller corpus without saying so — which is how a
    published tuning run came to sit on 1534 queries instead of 1595.
    """
    per_repo_dir = tmp_path / "per-repo"
    per_repo_dir.mkdir()
    concept_dir = tmp_path / "concept"
    concept_dir.mkdir()

    base_row = {
        "name": "fn",
        "symbol_kind": "function",
        "language": "python",
        "text": "a query",
    }

    pl.DataFrame([{**base_row, "slug": "repo_a", "id": "a", "provenance": "name"}]).write_parquet(
        per_repo_dir / "repo_a.parquet"
    )
    pl.DataFrame([{**base_row, "slug": "repo_b", "id": "b", "provenance": "name"}]).write_parquet(
        per_repo_dir / "repo_b.parquet"
    )
    pl.DataFrame(
        [{**base_row, "slug": "repo_a", "id": "a", "provenance": "concept"}]
    ).write_parquet(concept_dir / "repo_a.parquet")

    with pytest.raises(RbtrError, match="repo_b"):
        load_all_queries(per_repo_dir, concept_dir)
