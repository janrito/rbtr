"""Result-row schemas and read transforms for the index query path.

Schemas here validate the columns DuckDB projects back to Python
(`*ResultRow`), the cursor-registered join views (`_snapshot_refs`,
`_file_paths`, `_serial_map`), and the fusion/ranking frames.  The `*_view`
builders produce those join inputs; the `*_to_*` transforms map a validated
frame to domain models.  The write/staging schemas live in `staging.py`; the
two are kept independent (see the import-linter CQRS contracts).

These are pure functions -- they never touch DuckDB directly.
"""

from __future__ import annotations

from collections.abc import Mapping

import dataframely as dy
import polars as pl

from rbtr.domain.models import (
    ChangeKind,
    ChunkKind,
    EdgeKind,
    EmbeddingState,
    NameTier,
    Repo,
    SnapshotCounts,
    SnapshotRef,
)
from rbtr.domain.rules import ChunkRow, binding_list


class SnapshotRefRow(dy.Schema):
    """Backs the cursor-registered `_snapshot_refs` join view.

    Not an insert target: search/edge SQL joins against this view
    to scope rows to one or more `(repo_id, snapshot_sha)` snapshots.
    `repo_id` is `Int32` to match the column on `file_snapshots`/`edges`.
    """

    repo_id = dy.Int32(nullable=False)
    snapshot_sha = dy.String(nullable=False)


class IndexedSnapshotRow(dy.Schema):
    """An indexed snapshot and when it was marked indexed.

    `repo_id` is `Int32` to match the column on `file_snapshots`.
    """

    repo_id = dy.Int32(primary_key=True)
    snapshot_sha = dy.String(primary_key=True)
    indexed_at = dy.Datetime(nullable=False)


class SnapshotCountsRow(dy.Schema):
    """Chunk totals for one indexed snapshot: how many, how many embedded.

    `repo_id` is `Int32` to match the column on `file_snapshots`.
    `total` and `embedded` are `Int64` because DuckDB's `count`
    returns BIGINT.
    """

    repo_id = dy.Int32(primary_key=True)
    snapshot_sha = dy.String(primary_key=True)
    indexed_at = dy.Datetime(nullable=False)
    total = dy.Int64(nullable=False)
    embedded = dy.Int64(nullable=False)

    @dy.rule()
    def embedded_within_total(cls) -> pl.Expr:
        return cls.embedded.col <= cls.total.col


class FilePathRow(dy.Schema):
    """Backs the cursor-registered `_file_paths` join view.

    Not an insert target: the diff SQL inner-joins against this view
    to scope changed symbols to a caller-supplied set of files.
    """

    file_path = dy.String(nullable=False)


class NameReadingRow(dy.Schema):
    """Backs the cursor-registered `_readings` view: one reading of a requested name.

    Not an insert target: `name_tiers.sql` matches `needle` against chunk
    names.  A row with no scope admits a chunk anywhere; one with a scope
    and no file, a chunk whose scope ends with `scope`; one with a file (in
    `repo_id`), a chunk in that file with exactly `scope`.
    """

    needle = dy.String(nullable=False)
    repo_id = dy.Int32(nullable=True)
    file_path = dy.String(nullable=True)
    scope = dy.String(nullable=True)


class SnapshotFileRow(dy.Schema):
    """Projected by `snapshot_file_paths.sql`: a file in a snapshot, and its language."""

    repo_id = dy.Int32(nullable=False)
    file_path = dy.String(nullable=False)
    detected_language = dy.String(nullable=False)


class ChunkIdRow(dy.Schema):
    """Backs the cursor-registered `_chunk_ids` join view.

    Not an insert target: the embed path registers one page of its work
    list here and joins chunks against it by id.  `id` is `String` to
    match the column on `chunks`.
    """

    id = dy.String(nullable=False)


class _ChunkIdentity(dy.Schema):
    """Identity and content columns present in every chunk frame."""

    id = dy.String(nullable=False)
    blob_sha = dy.String(nullable=False)
    file_path = dy.String(nullable=False)
    kind = dy.Enum(k.value for k in ChunkKind)
    name = dy.String(nullable=False)
    scope = dy.String(nullable=False)
    language = dy.String(nullable=False)
    file_language = dy.String(nullable=False)
    content = dy.String(nullable=False)
    line_start = dy.Int32(nullable=False)
    line_end = dy.Int32(nullable=False)
    # Where the chunk is in its blob: `content` is the bytes between.
    start_byte = dy.Int64(nullable=False)
    end_byte = dy.Int64(nullable=False)
    # The role's payload, as `ChunkStagingRow` writes it.
    metadata = ChunkRow.metadata


class _SignalColumns(dy.Schema):
    """Per-candidate retrieval signals, normalised by `fuse_scores`."""

    lexical = dy.Float64(nullable=False)
    semantic = dy.Float64(nullable=False)
    name_match = dy.Float64(nullable=False)
    importance = dy.Float64(nullable=False)
    proximity = dy.Float64(nullable=False)


class EmbedTextRow(dy.Schema):
    """A chunk to embed: its id and the text the model reads."""

    id = dy.String(nullable=False)
    text = dy.String(nullable=False)


class SymbolRefRow(dy.Schema):
    """A chunk as a reply names and places it, without its body.

    The read model behind `list-symbols` and `changed-symbols`; a
    chunk-result frame takes this shape with `reply_imports()`.
    """

    name = dy.String(nullable=False)
    kind = dy.Enum(k.value for k in ChunkKind)
    file_path = dy.String(nullable=False)
    scope = dy.String(nullable=False)
    language = dy.String(nullable=False)
    line_start = dy.Int32(nullable=False)
    line_end = dy.Int32(nullable=False)
    # The imports the chunk makes, empty when it makes none.
    imports = dy.List(
        dy.Struct(
            {
                "module": dy.String(nullable=False),
                "names": dy.String(nullable=False),
                "language_hint": dy.String(nullable=False),
                "bindings": binding_list(nullable=False),
            }
        ),
        nullable=False,
    )


class SymbolRow(SymbolRefRow):
    """A chunk as `read-symbol` returns it: a `SymbolRefRow` with its body."""

    content = dy.String(nullable=False)


class ChunkResultRow(_ChunkIdentity):
    """Columns projected by every chunk-returning SQL file.

    Sources `repo_id` from the `file_snapshots` join (so a chunk
    shared by several repos stays a distinct row in cross-repo search)
    and `embedding_state` — whether the chunk has a stored embedding,
    and whether its text was truncated to make it, so reads need not
    load the full vector.
    """

    repo_id = dy.Int32(nullable=False)
    embedding_state = dy.Enum(s.value for s in EmbeddingState)


class NameTierRow(dy.Schema):
    """Projected by `name_tiers.sql`: how well a request names a chunk at a path.

    Also backs the `_chunk_paths` view `get_chunks_at_paths.sql` reads.
    """

    id = dy.String(primary_key=True)
    repo_id = dy.Int32(primary_key=True)
    file_path = dy.String(primary_key=True)
    name_tier = dy.Int32(nullable=False, min=NameTier.EXACT, max=NameTier.EVERY_WORD)


class ScoredChunkResultRow(ChunkResultRow):
    """Chunk projection plus a `score` float from search_* queries."""

    score = dy.Float64(nullable=False)


class CandidateRow(ChunkResultRow):
    """Returned by `Index.search_candidates`: a search candidate, scored on every channel.

    `lexical` and `semantic` are null for a chunk with none of the query's
    terms, or with no embedding; `degree` is the chunk's inbound edges
    weighted by kind, summed over every project file the search spans.
    """

    lexical = dy.Float64(nullable=True)
    semantic = dy.Float64(nullable=True)
    degree = dy.Float64(nullable=False)


class FileCandidateRow(CandidateRow):
    """Projected by `search_candidates.sql`: one project file's candidate.

    `by_keyword`, `by_meaning` and `named` say which channels chose the
    row among that file's rows; `degree` counts that file's edges only.
    """

    by_keyword = dy.Bool(nullable=False)
    by_meaning = dy.Bool(nullable=False)
    named = dy.Bool(nullable=False)


class EdgeWeightRow(dy.Schema):
    """Backs the cursor-registered `_edge_weights` view: how much an edge of each kind counts."""

    kind = dy.String(primary_key=True)
    weight = dy.Float64(nullable=False)


class ChangedSymbolRow(ChunkResultRow):
    """Chunk projection plus a `change_kind` label from `changed_symbols.sql`.

    Each `UNION ALL` branch of the query selects one side's columns
    as plain references, so the projection matches `ChunkResultRow`
    exactly; validation here fails if that column list drifts. The
    label is `change_kind` (not `change`) because `change` is a SQL
    keyword and cannot be a column alias under the linter.
    """

    change_kind = dy.Enum(k.value for k in ChangeKind)


class EdgeResultRow(dy.Schema):
    """Columns projected by `get_edges.sql`."""

    source_id = dy.String(nullable=False)
    target_id = dy.String(nullable=False)
    kind = dy.Enum(k.value for k in EdgeKind)
    source_path = dy.String(nullable=False)
    target_path = dy.String(nullable=False)


class InboundRefResultRow(dy.Schema):
    """Columns projected by `inbound_refs.sql`: a referrer + edge kind."""

    name = dy.String(nullable=False)
    kind = dy.Enum(k.value for k in ChunkKind)
    file_path = dy.String(nullable=False)
    line_start = dy.Int32(nullable=False)
    edge = dy.Enum(k.value for k in EdgeKind)


class ChunkPathResultRow(dy.Schema):
    """Columns projected by `get_chunk_paths.sql`."""

    id = dy.String(nullable=False)
    file_path = dy.String(nullable=False)


class CountRow(dy.Schema):
    """A count: of one file's orphan chunks, a snapshot's file snapshots or edges, or its completion row."""

    n = dy.Int64(nullable=False)


class WatchedRefRow(dy.Schema):
    """Projected by `list_watched_refs.sql`: a ref a repo watches."""

    ref = dy.String(nullable=False)


class ChunkSplitRow(dy.Schema):
    """Projected by `count_gc_chunk_split.sql`: a drop set's chunks it frees and those another ref keeps."""

    dropped = dy.Int64(nullable=False)
    kept = dy.Int64(nullable=False)


class LanguageRow(dy.Schema):
    """Projected by `distinct_chunk_languages.sql`: a language a file's chunks are in."""

    language = dy.String(nullable=False)


class FusionInputRow(ChunkResultRow, _SignalColumns):
    """Retrieval output: DB chunk columns plus signal scores."""


class FusedRow(_ChunkIdentity, _SignalColumns):
    """Fusion output: identity, signals, and scoring, one row per chunk per repo.

    `file_path` is the chunk's best-scoring path, whose signals the row
    carries; `file_paths` every path it was found at in that repo.
    `embedding_state` says whether the chunk has a stored embedding.
    `repo_id` is carried through so results can be attributed to their
    repo in cross-repo search.
    """

    repo_id = dy.Int32(nullable=False)
    file_paths = dy.List(dy.String(nullable=False), nullable=False, min_length=1)
    embedding_state = dy.Enum(s.value for s in EmbeddingState)
    score = dy.Float64(nullable=False)
    kind_boost = dy.Float64(nullable=False)
    file_penalty = dy.Float64(nullable=False)
    fusion = dy.Float64(nullable=False)
    reranker = dy.Float64(nullable=False)


def snapshot_refs_view(refs: list[SnapshotRef]) -> dy.DataFrame[SnapshotRefRow]:
    """Build the `_snapshot_refs` join view from a list of `SnapshotRef`."""
    if not refs:
        return SnapshotRefRow.create_empty()
    return pl.DataFrame(
        {
            "repo_id": [r.repo.repo_id for r in refs],
            "snapshot_sha": [r.snapshot_sha for r in refs],
        }
    ).pipe(SnapshotRefRow.validate, cast=True)


def file_paths_view(file_paths: list[str]) -> dy.DataFrame[FilePathRow]:
    """Build the `_file_paths` join view from a list of file paths."""
    if not file_paths:
        return FilePathRow.create_empty()
    return pl.DataFrame({"file_path": file_paths}).pipe(FilePathRow.validate, cast=True)


def chunk_ids_view(chunk_ids: list[str]) -> dy.DataFrame[ChunkIdRow]:
    """Build the `_chunk_ids` join view from a page of chunk ids."""
    frame = pl.DataFrame({"id": chunk_ids}, schema={"id": pl.String})
    return ChunkIdRow.validate(frame, cast=True)


def best_name_match() -> pl.Expr:
    """Whether a `NameTierRow` is among the chunks a lookup by name returns.

    Those of the best tier any row has, the every-word tier aside: a
    lookup by name does not guess.
    """
    tier = pl.col("name_tier")
    return tier == tier.filter(tier < NameTier.EVERY_WORD).min()


def edge_weights_view(edge_weights: Mapping[EdgeKind, float]) -> dy.DataFrame[EdgeWeightRow]:
    """Build the `_edge_weights` join view: each edge kind's weight, 1 for a kind not given."""
    return pl.DataFrame(
        {
            "kind": [kind.value for kind in EdgeKind],
            "weight": [edge_weights.get(kind, 1.0) for kind in EdgeKind],
        }
    ).pipe(EdgeWeightRow.validate, cast=True)


def reply_imports() -> pl.Expr:
    """A row's imports with the fields a reply shows (`SymbolRefRow.imports`), any kind of chunk's."""
    fields = ("module", "names", "language_hint", "bindings")
    return (
        pl.col("metadata")
        .struct.field("imports")
        .list.eval(pl.struct(pl.element().struct.field(name) for name in fields))
        .alias("imports")
    )


def frame_to_snapshot_counts(
    frame: dy.DataFrame[SnapshotCountsRow], repos: Mapping[int, Repo]
) -> dict[SnapshotRef, SnapshotCounts]:
    """Key every row's counts by the snapshot it describes, in frame order.

    *repos* names each registered repo by id.  A row of a repo it lacks
    is left out: the repo was forgotten after its rows were counted.
    The frame's order is the query's answer to which snapshot comes
    first, and the dict keeps it.
    """
    return {
        repo.at(row["snapshot_sha"]): SnapshotCounts(total=row["total"], embedded=row["embedded"])
        for row in frame.iter_rows(named=True)
        if (repo := repos.get(row["repo_id"])) is not None
    }
