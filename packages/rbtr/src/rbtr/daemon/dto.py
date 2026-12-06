"""Output DTOs for the read commands.

These are the API/wire shape returned by the daemon and printed by the
CLI's `--json`. They are deliberately distinct from the index's rows:
those carry identity hashes (`id`, `blob_sha`), the embedding flag,
ranking internals and every role's payload, none of which a caller
needs. Each is validated straight from a read's frame rows, which
keeps the public contract flat, minimal and low-noise — agents read
these payloads straight into their context.

Being output-only, a DTO never flows into the write/staging path, so it
is free to omit empty fields.
"""

from __future__ import annotations

from datetime import datetime

import dataframely as dy
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from rbtr.config import config
from rbtr.domain.models import ChunkKind, EdgeKind, ImportMeta, RefSource, ScoredChunk
from rbtr.domain.opinion import OpinionState, Origin
from rbtr.index.results import (
    ChunkResultRow,
    OpinionRow,
    SymbolRefRow,
    SymbolRow,
    reply_imports,
)

_STRICT = ConfigDict(extra="forbid")


class SymbolRefOut(BaseModel):
    """Where a symbol is, without its body.

    What `list-symbols` and `changed-symbols` return: enough to name a
    symbol, place it, and fetch it with `read-symbol` next. It holds no
    `content` field, so an outline cannot carry a file's source however
    it is constructed.
    """

    model_config = _STRICT

    name: str
    kind: ChunkKind
    file_path: str
    scope: str = ""
    language: str = ""
    line_start: int
    line_end: int
    imports: list[ImportMeta] = Field(default_factory=list, exclude_if=lambda v: not v)


class SymbolOut(BaseModel):
    """A symbol and its source, as returned by read-symbol.

    The one read shape that carries a body. `list-symbols` and
    `changed-symbols` return `SymbolRefOut`; a search hit carries a
    capped `Preview`.
    """

    model_config = _STRICT

    name: str
    kind: ChunkKind
    file_path: str
    scope: str = ""
    language: str = ""
    content: str
    line_start: int
    line_end: int
    imports: list[ImportMeta] = Field(default_factory=list, exclude_if=lambda v: not v)


class Preview(BaseModel):
    """As much of a symbol's body as a search hit carries.

    `clipped` says whether `text` is the whole body, and `total_lines`
    how long that body is, so a caller can tell a short symbol from the
    head of a long one and knows to call `read-symbol` for the rest.

    Built only by `from_content`, which derives all three together: a
    preview that reported itself whole while holding clipped text would
    have an agent edit a fragment believing it had the function.
    """

    model_config = _STRICT

    text: str
    clipped: bool
    total_lines: int

    @classmethod
    def from_content(cls, content: str, *, limit: int) -> Preview:
        lines = content.splitlines()
        return cls(
            text="\n".join(lines[:limit]),
            clipped=len(lines) > limit,
            total_lines=len(lines),
        )


class SearchSignals(BaseModel):
    """The per-signal ranking breakdown behind a hit's fused `score`.

    Returned only when a search requests `explain`; the weight and
    reranker tuners re-rank candidates offline from these components.
    Not part of the default payload.
    """

    model_config = _STRICT

    lexical: float
    semantic: float
    name_match: float
    kind_boost: float
    file_penalty: float
    importance: float
    proximity: float
    fusion: float
    reranker: float

    @classmethod
    def from_scored(cls, sc: ScoredChunk) -> SearchSignals:
        return cls(
            lexical=sc.lexical,
            semantic=sc.semantic,
            name_match=sc.name_match,
            kind_boost=sc.kind_boost,
            file_penalty=sc.file_penalty,
            importance=sc.importance,
            proximity=sc.proximity,
            fusion=sc.fusion,
            reranker=sc.reranker,
        )


class SearchHitOut(BaseModel):
    """A search result: a symbol plus its fused score.

    Carries the single final `score`. The ranking-signal breakdown
    (`signals`) is included only when the search requests `explain`,
    keeping the default payload low-noise.

    The body arrives as a `Preview` — enough to judge the hit against
    the query, and a flag when there is more. A result set is a dozen
    hits, so whole bodies here cost an agent more context than the
    answer is worth.

    `id` is the chunk's identity (`rbtr.domain.identity.chunk_id`), so
    a client can tell two hits apart when every other field agrees.
    """

    model_config = _STRICT

    id: str
    name: str
    kind: ChunkKind
    file_paths: list[str]
    scope: str = ""
    language: str = ""
    preview: Preview
    line_start: int
    line_end: int
    match_line_offset: int | None = Field(default=None, exclude_if=lambda v: v is None)
    matched_terms: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    imports: list[ImportMeta] = Field(default_factory=list, exclude_if=lambda v: not v)
    repo_path: str | None = Field(default=None, exclude_if=lambda v: v is None)
    score: float
    signals: SearchSignals | None = Field(default=None, exclude_if=lambda v: v is None)

    @classmethod
    def from_scored(
        cls, sc: ScoredChunk, *, explain: bool = False, preview_lines: int | None = None
    ) -> SearchHitOut:
        """The hit for *sc*, previewing *preview_lines* lines (default: the config's)."""
        limit = config.search_preview_lines if preview_lines is None else preview_lines
        return cls(
            id=sc.id,
            name=sc.name,
            kind=sc.kind,
            file_paths=sc.file_paths,
            scope=sc.scope,
            language=sc.language,
            preview=Preview.from_content(sc.content, limit=limit),
            line_start=sc.line_start,
            line_end=sc.line_end,
            match_line_offset=sc.match_line_offset,
            matched_terms=sc.matched_terms,
            imports=sc.imports,
            repo_path=sc.repo_path,
            score=sc.score,
            signals=SearchSignals.from_scored(sc) if explain else None,
        )


class ResolvedRef(BaseModel):
    """The snapshot a read used: its SHA, and how it was chosen."""

    model_config = _STRICT

    sha: str
    source: RefSource


class RefOut(BaseModel):
    """A reference to the queried symbol, resolved to its referrer.

    `find-refs` answers "what references this symbol"; each edge's target
    is the queried symbol, so the legible part is the source. The source
    chunk's identity is surfaced here (rather than an opaque chunk-id
    hash) along with the relationship `edge` kind.
    """

    model_config = _STRICT

    name: str
    kind: ChunkKind
    file_path: str
    line_start: int
    edge: EdgeKind


RefOuts = TypeAdapter(list[RefOut])
"""Bulk validator for a `find-refs` result frame (one call, not per row)."""
SymbolRefOuts = TypeAdapter(list[SymbolRefOut])
SymbolOuts = TypeAdapter(list[SymbolOut])


def symbol_refs(frame: dy.DataFrame[ChunkResultRow]) -> list[SymbolRefOut]:
    """Each row of a chunk-result frame as a `SymbolRefOut`."""
    rows = frame.with_columns(reply_imports()).pipe(SymbolRefRow.validate, cast=True)
    return SymbolRefOuts.validate_python(rows.to_dicts())


def symbols(frame: dy.DataFrame[ChunkResultRow]) -> list[SymbolOut]:
    """Each row of a chunk-result frame as a `SymbolOut`, body included."""
    rows = frame.with_columns(reply_imports()).pipe(SymbolRow.validate, cast=True)
    return SymbolOuts.validate_python(rows.to_dicts())


class OpinionOut(BaseModel):
    """An opinion as a reply carries it: what it says, its state, what it responded to and where.

    `superseded_by` names the opinion that replaced it, and is present
    only when `state` is `superseded`.
    """

    model_config = _STRICT

    id: str
    language: str
    statement: str
    example: str
    state: OpinionState
    superseded_by: str | None = Field(default=None, exclude_if=lambda v: v is None)
    created_at: datetime
    origin: Origin
    repo_path: str | None


OpinionOuts = TypeAdapter(list[OpinionOut])


def opinions(frame: dy.DataFrame[OpinionRow]) -> list[OpinionOut]:
    """Each row of an opinion frame as an `OpinionOut`."""
    return OpinionOuts.validate_python(frame.to_dicts())


class PluginInfo(BaseModel):
    """One installed language plugin, per language it registers.

    Package and version repeat across a package's languages; the
    `extraction_serial` is the language's own extraction-invalidation
    stamp, so it can differ between registrations of one package.
    """

    model_config = _STRICT

    language: str
    package: str
    version: str
    extraction_serial: int
