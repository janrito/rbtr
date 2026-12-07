"""Behaviour tests for extract query generation.

Docstring detection is `rbtr.languages.extract.docstrings` on the
chunk content. Tested through the observable output: which
provenances are produced for each symbol.
"""

from __future__ import annotations

import polars as pl
import pytest
from pytest_cases import parametrize_with_cases

from rbtr.domain.models import SnapshotRef
from rbtr.index.index import Index
from rbtr_eval.extract import extract_queries, symbol_queries


@parametrize_with_cases(
    "content, language, name, expected_provenances",
    cases=".cases_extract",
    has_tag="yields_queries",
)
def test_generates_expected_provenances(
    content: str, language: str, name: str, expected_provenances: set[str]
) -> None:
    """Symbol produces the expected set of provenances."""
    symbol = pl.DataFrame(
        {
            "id": ["c1"],
            "scope": [""],
            "name": [name],
            "kind": ["function"],
            "language": [language],
            "content": [content],
        }
    )
    queries = symbol_queries(symbol, "test")
    assert set(queries["provenance"]) == expected_provenances


def test_extract_covers_measurable_kinds_and_excludes_import(
    index: Index, mixed_kind_ref: SnapshotRef
) -> None:
    """Every measurable target kind yields queries; excluded kinds yield none.

    The regression this whole change is about: a searchable kind
    (`comment`, `config_key`, `variable`) must be measured, and an
    excluded one (`import`) must not — so a dropped kind can never
    again pass unnoticed.
    """
    queries, _, _ = extract_queries(
        index,
        "test",
        mixed_kind_ref,
        min_per_language=1,
    )
    kinds = set(queries["symbol_kind"].cast(pl.String).to_list())

    assert {"comment", "config_key", "function", "variable"} <= kinds
    assert "import" not in kinds


def test_generated_queries_target_real_chunks(index: Index, mixed_kind_ref: SnapshotRef) -> None:
    """Every query's target `id` is an indexed chunk, so every query is scoreable."""
    queries, _, _ = extract_queries(
        index,
        "test",
        mixed_kind_ref,
        min_per_language=1,
    )
    unresolved = queries.join(index.chunks(at=mixed_kind_ref), on="id", how="anti")
    assert unresolved.is_empty(), unresolved


def test_a_name_query_is_the_bare_name(index: Index, mixed_kind_ref: SnapshotRef) -> None:
    """A scoped symbol's `name` query is its name alone, as agents search for a name."""
    queries, _, _ = extract_queries(
        index,
        "test",
        mixed_kind_ref,
        min_per_language=1,
    )

    named = queries.filter(pl.col("provenance") == "name").join(
        index.chunks(at=mixed_kind_ref).select("id", "scope").unique("id"), on="id"
    )
    assert (named["scope"] != "").any()
    assert named["text"].to_list() == named["name"].to_list()


@pytest.mark.parametrize(
    ("file_path", "provenance", "expected"),
    [
        ("guide.md", "body", [("comment", ""), ("doc_section", "")]),
        (
            "widgets.js",
            "name",
            [("method", "write"), ("method", "write"), ("variable", "a"), ("variable", "b")],
        ),
    ],
)
def test_chunks_alike_in_every_shown_field_are_separate_targets(
    index: Index,
    mixed_kind_ref: SnapshotRef,
    file_path: str,
    provenance: str,
    expected: list[tuple[str, str]],
) -> None:
    """Chunks a search hit shows alike are each their own target.

    A fenced bash line is both an anonymous `doc_section` (the command)
    and an anonymous `comment` (its trailing comment); a minified line
    holds two methods named `write`. Each is separately searchable, so
    each is a target with its own `id`.
    """
    queries, _, _ = extract_queries(
        index,
        "test",
        mixed_kind_ref,
        min_per_language=1,
    )

    located = (
        queries.filter(pl.col("provenance") == provenance)
        .join(index.chunks(at=mixed_kind_ref).select("id", "file_path"), on="id")
        .filter(pl.col("file_path") == file_path)
    )
    assert (
        sorted(zip(located["symbol_kind"].cast(pl.String), located["name"], strict=True))
        == expected
    )
