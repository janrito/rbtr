"""Behaviour tests for the measure polars pipeline.

Exercises `score_outcomes` and the statistics computed from it against
synthetic `SearchBatch` frames built in `cases_pipeline.py`. No daemon,
no embedding model; the purpose is to catch scoring and aggregation
bugs before the expensive indexing run hits them.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import dataframely as dy
import polars as pl
import pygit2
import pytest
from pytest_cases import parametrize_with_cases
from pytest_mock import MockerFixture

from rbtr.git import normalise_repo_path
from rbtr.index.build import build_index
from rbtr.index.embed import embed_index
from rbtr.index.embeddings import Embedder
from rbtr.index.index import Index
from rbtr.tests.conftest import StubModel, make_commit
from rbtr_eval.corpus import corpus_refs
from rbtr_eval.measure import (
    SearchBatch,
    TruncatedTarget,
    arm_metrics,
    breakdowns,
    metrics_file,
    score_outcomes,
    target_shapes,
    truncated_targets,
)
from rbtr_eval.shared_schemas import RepoHeader
from rbtr_eval.tests.conftest import outcome_row


@parametrize_with_cases("batch", cases=".cases_pipeline", has_tag="scoring")
def test_scoring_assigns_ranks(batch: dy.DataFrame[SearchBatch]) -> None:
    """`score_outcomes` ranks each target by its id and preserves every input row.

    Covers hit position, a hit on another chunk ahead of the target, the
    null rank for a missing target, and the left-join shape (every input
    row appears exactly once).
    """
    scored = score_outcomes(batch, TruncatedTarget.create_empty())

    assert scored.height == batch.height
    assert dict(zip(scored["id"], scored["rank"], strict=True)) == {
        "foo": 2,
        "absent": None,
        "found": 1,
    }


@parametrize_with_cases("batch", cases=".cases_pipeline", has_tag="metrics")
def test_breakdowns_compute_metrics(batch: dy.DataFrame[SearchBatch]) -> None:
    """The per-repo breakdown computes Hit@k / MRR / NDCG and latency.

    Slug `r` has ranks 1, 3, null, null: Hit@1 = 1/4, Hit@3 = Hit@10 =
    2/4, MRR = (1 + 1/3 + 0 + 0) / 4, median over {1, 3} = 2.0, and the
    two null ranks count as misses (not_found = 0.5). Two slugs produce
    a row each.
    """
    by_repo = breakdowns(score_outcomes(batch, TruncatedTarget.create_empty())).filter(
        pl.col("dimension") == "slug"
    )

    per_repo = by_repo.filter(pl.col("value") == "r").row(0, named=True)
    assert per_repo["n_queries"] == 4
    assert per_repo["hit_at_1"] == 0.25
    assert per_repo["hit_at_3"] == 0.5
    assert per_repo["hit_at_10"] == 0.5
    assert per_repo["mrr"] == (1 + 1 / 3) / 4  # null ranks are zero reciprocal
    assert per_repo["ndcg_at_10"] == pytest.approx(0.375)
    assert per_repo["not_found_pct"] == 0.5
    assert per_repo["median_rank"] == 2.0
    assert per_repo["search_p50_ms"] == 30.0
    assert per_repo["search_p95_ms"] == 40.0

    assert by_repo["value"].to_list() == ["r", "r2"]


@parametrize_with_cases("batch", cases=".cases_pipeline", has_tag="kinds")
def test_statistics_break_out_symbol_kind(batch: dy.DataFrame[SearchBatch]) -> None:
    """Each target kind is measured on its own axis and in the cross
    with request shape."""
    outcomes = score_outcomes(batch, TruncatedTarget.create_empty())

    per_kind = breakdowns(outcomes).filter(pl.col("dimension") == "symbol_kind")
    assert set(per_kind["value"].to_list()) == {"function", "config_key"}

    cross = target_shapes(outcomes)
    pairs = set(zip(cross["symbol_kind"].to_list(), cross["query_kind"].to_list(), strict=True))
    assert pairs == {("function", "concept"), ("config_key", "identifier")}


@pytest.fixture
def indexed_copy(tmp_path: Path, mocker: MockerFixture) -> Generator[Index]:
    """An index holding one truncated chunk at two paths, built at its repo's HEAD.

    `q.py` is vendored verbatim to `vendor/q.py`, so both snapshot rows
    carry the blob the chunk was extracted from.  Its function, on
    lines 1-2, is longer than the stub model's context, so embedding
    truncates it.
    """
    q = f"""\
def load():
    return "{"word " * 2000}"
""".encode()
    repo = pygit2.init_repository(str(tmp_path / "alpha"), bare=False, initial_head="main")
    sha = str(make_commit(repo, {"q.py": q, "vendor/q.py": q}))
    mocker.patch("rbtr.index.embeddings._load_model", return_value=StubModel())
    index = Index(str(tmp_path / "index.duckdb"), writable=True)
    path = normalise_repo_path(repo.workdir)
    build_index(path, sha, index)
    embedder = Embedder()
    try:
        embed_index(index, at=index.register(path).at(sha), embedder=embedder)
    finally:
        embedder.close()
    yield index
    index.close()


def test_truncation_marks_the_truncated_chunk(indexed_copy: Index) -> None:
    """A truncated chunk is marked once, however many paths hold it."""
    corpus = corpus_refs(indexed_copy)
    load = indexed_copy.chunks(at=corpus.refs[0]).filter(pl.col("name") == "load")["id"][0]
    batch = pl.DataFrame(
        [
            outcome_row(slug="alpha", target=load, latency_ms=1.0, hits=[load]),
            outcome_row(slug="alpha", target="other", latency_ms=1.0, hits=["other"]),
        ]
    ).pipe(SearchBatch.validate, cast=True)

    annotated = score_outcomes(batch, truncated_targets(indexed_copy, corpus))

    assert dict(zip(annotated["id"], annotated["target_truncated"], strict=True)) == {
        load: True,
        "other": False,
    }


@parametrize_with_cases("batch", cases=".cases_pipeline", has_tag="kinds")
def test_metrics_file_holds_each_arms_figures_overall_and_per_query_kind(
    batch: dy.DataFrame[SearchBatch], headers: dy.DataFrame[RepoHeader]
) -> None:
    """`dvc metrics` reads nested objects, so each figure sits under its arm,
    then `all` or the query kind."""
    outcomes = score_outcomes(batch, TruncatedTarget.create_empty())

    metrics = metrics_file(arm_metrics(outcomes), breakdowns(outcomes), headers, 1.0)

    assert set(metrics.arms) == {"none"}
    assert set(metrics.arms["none"]) == {"all", "concept", "identifier"}
    assert metrics.arms["none"]["all"]["n_queries"] == batch.height
    assert metrics.shas == {"r": "abc123def456"}
