"""Configuration for rbtr.

Sources are loaded in order (each overrides the previous):

1. Class defaults — field defaults on the model below
2. User settings  — `{config_dir}/config.toml`
3. Environment    — `RBTR_` prefix (e.g. `RBTR_CHUNK_LINES=100`)

Four independent directory fields default to the platform-
native `platformdirs` paths; each can be overridden via its
`RBTR_*_DIR` env var or `--*-dir` CLI flag:

- `data_dir`   → `user_data_path("rbtr")`   (DuckDB index)
- `config_dir` → `user_config_path("rbtr")` (`config.toml`)
- `log_dir`    → `user_log_path("rbtr")`    (`daemon.log`)
- `cache_dir`  → `user_cache_path("rbtr")`  (embedding models)

Derived paths are exposed as computed fields:

- `runtime_dir`  — `platformdirs.user_runtime_path / hash(data_dir)`,
                   for sockets + status file
- `db_path`      — `data_dir / db_name`, the index's registry
- `index_dir`    — `index/` beside `db_path`, the project files
- `daemon_log`   — `log_dir / "daemon.log"`
- `daemon_stderr` — `log_dir / "daemon.stderr"`
- `daemon_rpc`   — `runtime_dir / "daemon.rpc"`
- `daemon_pub`   — `runtime_dir / "daemon.pub"`

The `config` instance reloads in place via `reload()`; a
direct import is safe — identity never changes::

    from rbtr.config import config

    config.chunk_lines      # read
"""

from __future__ import annotations

import enum
import hashlib
import logging
import os
from pathlib import Path
from typing import Annotated, Self

import platformdirs
from pydantic import (
    BaseModel,
    ByteSize,
    Field,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    CliSuppress,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from rbtr.domain.models import EdgeKind, QueryKind

RBTR_NAME = "rbtr"


class LogFormat(enum.StrEnum):
    """Renderer selection for log output.

    `AUTO` resolves to `CONSOLE` when stderr is a TTY, else `JSON`.
    """

    AUTO = "auto"
    CONSOLE = "console"
    JSON = "json"


class RerankerSettings(BaseModel):
    """Per-query-kind reranker parameters."""

    pool: int = Field(ge=1, description="Candidates passed to reranker.")
    blend_weight: float = Field(
        ge=0.0,
        le=1.0,
        description="score = w * fusion + (1-w) * reranker.",
    )


class WeightTriple(BaseModel):
    """Fusion channel weights (must sum to 1.0).

    `score = alpha * semantic + beta * lexical + gamma * name`
    """

    alpha: float = Field(ge=0.0, le=1.0, description="Semantic: embedding cosine similarity.")
    beta: float = Field(ge=0.0, le=1.0, description="Lexical: BM25 keyword match.")
    gamma: float = Field(ge=0.0, le=1.0, description="Name-match: identifier matching.")

    @model_validator(mode="after")
    def check_sum(self) -> Self:
        total = self.alpha + self.beta + self.gamma
        if abs(total - 1.0) > 1e-3:
            msg = f"alpha + beta + gamma must sum to 1.0; got {total:.6f}"
            raise ValueError(msg)
        return self


class Config(BaseSettings):
    """rbtr configuration — defaults, TOML, env vars."""

    model_config = SettingsConfigDict(
        env_prefix="RBTR_",
        env_nested_delimiter="__",
        populate_by_name=True,
    )

    data_dir: Path = Field(
        default_factory=lambda: platformdirs.user_data_path(RBTR_NAME, ensure_exists=True),
        description="Directory for the DuckDB index.",
    )
    # Set by `RBTR_CONFIG_DIR` only: it chooses the `config.toml` read, before
    # the command line is parsed.
    config_dir: CliSuppress[Path] = Field(
        default_factory=lambda: platformdirs.user_config_path(RBTR_NAME, ensure_exists=True),
        description="Directory for `config.toml`.",
    )
    log_dir: Path = Field(
        default_factory=lambda: platformdirs.user_log_path(RBTR_NAME, ensure_exists=True),
        description="Directory for `daemon.log`.",
    )
    cache_dir: Path = Field(
        default_factory=lambda: platformdirs.user_cache_path(RBTR_NAME, ensure_exists=True),
        description="Directory for regeneratable caches (embedding models).",
    )
    db_name: str = Field(
        default="index.duckdb",
        description="Filename of the index's registry under `data_dir`.",
    )
    max_file_size: ByteSize = Field(
        default=ByteSize(512 * 2**10),
        description="Skip files larger than this (e.g. `512KiB`).",
    )
    max_untracked_files: int = Field(
        default=1000,
        ge=0,
        description="Most untracked files a dirty working tree may hold and \
still have them indexed with it.  Past that, none are, and `rbtr status` \
reports how many there are.",
    )
    chunk_lines: int = Field(default=50, description="Lines per index chunk.")
    chunk_overlap: int = Field(default=5, description="Overlap lines between adjacent chunks.")
    content_sniff_chars: int = Field(
        default=2048,
        ge=1,
        description="Characters at the start of a file read to recognise its language by \
its content, when its path names none.",
    )
    embed: bool = Field(
        default=True,
        description="Compute and use embeddings.  Off: no embedding model is loaded, \
search ranks without the semantic signal, and new chunks are not embedded; stored \
embeddings are kept, unread.",
    )
    embedding_model: str = Field(
        default="Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf",
        description="HuggingFace model ID for embeddings.",
    )
    query_instruction: str = Field(
        default="Instruct: Given a code search query, retrieve relevant code or documentation\nQuery:",
        description="Instruction prefix prepended to queries before embedding.  "
        "Model-specific; must match the model's training format.",
    )
    embedding_pooling_type: int = Field(
        default=3,
        description="Pooling type for the embedding model.  "
        "-1 = auto-detect from GGUF metadata.  "
        "3 = last-token pooling (required for decoder models like Qwen3-Embedding).",
    )
    embedding_n_ctx: int = Field(
        default=2048,
        description="Context window (and batch size) for the embedding model.  "
        "Must be >= the longest chunk in tokens.  Example: a 50-line "
        "Python function tokenises to ~600 tokens, so 2048 is safe.  "
        "If set too low (e.g. 512) and a chunk has 600 tokens, the "
        "embedding is SILENTLY CORRUPTED — the decoder only sees the "
        "last 512 tokens before pooling.  Larger than needed (e.g. "
        "32768) wastes ~1 GiB Metal memory and slows inference ~1.3x.  "
        "Capped at the context the model was trained on.",
    )
    embedding_n_gpu_layers: int = Field(
        default=-1,
        description="Layers to offload to GPU.  "
        "-1 = all (full Metal/CUDA acceleration).  "
        "0 = CPU-only.",
    )
    embedding_verbose: bool = Field(
        default=False,
        description="Enable verbose llama.cpp output during model loading.",
    )
    embedding_batch_size: int = Field(default=32, description="Batch size for embedding inference.")
    embedding_page_size: int = Field(
        default=1000,
        description="Chunks fetched from the index per embedding page. "
        "Caps peak memory while embedding a large snapshot.",
    )
    insert_batch_size: int = Field(
        default=512,
        description="Max chunks buffered before a DuckDB insert flush. "
        "Caps peak memory during indexing.",
    )
    duckdb_memory_limit: ByteSize = Field(
        default=ByteSize(2**30),
        description="Memory DuckDB's buffer manager may use, per open index \
(e.g. `1GiB`).  DuckDB caches index blocks up to this limit and keeps them; \
past it, a query spills to `<index>.tmp` beside the index, or fails with an \
out-of-memory error.  Query results are allocated outside it, so the process \
uses somewhat more.",
    )
    duckdb_threads: int = Field(
        # At most one thread per 128 MiB of the limit, just above DuckDB's
        # documented minimum memory per thread ("Hardware Configuration" in
        # its performance guide).
        default_factory=lambda data: max(
            1,
            min(
                (os.process_cpu_count() or 1) // 2,
                data["duckdb_memory_limit"] // (128 * 2**20),
            ),
        ),
        ge=1,
        description="Threads DuckDB runs a query on.  Defaults to half the \
usable cores, at most one per 128 MiB of `duckdb_memory_limit`, and at least one.",
    )
    reranker_model: str | None = Field(
        default="ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf",
        description="HuggingFace GGUF model ID for cross-encoder reranking.  "
        "Set to empty string or None to disable.",
    )
    reranker_settings: dict[QueryKind, RerankerSettings] = Field(
        default={
            QueryKind.CONCEPT: RerankerSettings(pool=50, blend_weight=0.25),
            QueryKind.IDENTIFIER: RerankerSettings(pool=20, blend_weight=0.5),
            QueryKind.CODE: RerankerSettings(pool=20, blend_weight=0.25),
        },
        description="Per-query-kind reranker pool size and blend weight.  "
        "Every search classifies the query and selects the matching entry.",
    )
    reranker_idle_timeout: int = Field(
        default=300,
        description="Seconds before unloading the reranker model when idle.  "
        "Set to 0 to keep the model loaded.  Only used by the daemon.",
    )
    json_output: bool = Field(default=False, alias="json", description="Force JSON output.")
    log_level: str = Field(
        default="INFO",
        description="Root log level (e.g. DEBUG, INFO, WARNING).",
    )
    log_format: LogFormat = Field(
        default=LogFormat.AUTO,
        description="Log renderer: auto (console on a TTY, else JSON), console, or json.",
    )
    log_max_size: ByteSize = Field(
        default=ByteSize(10 * 2**20),
        description="Max size of `daemon.log` before rotation (e.g. `10MiB`).",
    )
    log_backup_count: int = Field(
        default=5,
        description="Number of rotated `daemon.log` backups to keep.",
    )
    embed_idle_timeout: int = Field(
        default=300,
        description="Seconds before unloading the embedding model when idle.  \
Set to 0 to keep the model loaded.  Only used by the daemon.",
    )
    max_concurrent_reads: int = Field(
        default=2,
        ge=1,
        description="Concurrent daemon RPCs needing neither GPU nor write ownership. Excess requests wait in memory.",
    )
    idle_poll_interval: float = Field(
        default=5.0,
        description="Seconds between watcher polls while the build queue is idle.  \
Only used by the daemon.",
    )
    busy_poll_interval: float = Field(
        default=30.0,
        description="Seconds between watcher polls while a build or an embedding run is in \
progress, and so the longest a new commit waits to interrupt embedding.  Longer than the \
idle interval by default, because each poll scans every registered working tree.  \
Only used by the daemon.",
    )
    retire_delay_s: float = Field(
        default=60.0,
        gt=0,
        description="Seconds a project's old data file stays open after a compaction \
replaces it, so reads already running on it can finish.  It is deleted after that.",
    )
    maintenance_idle_s: float = Field(
        default=600.0,
        gt=0,
        description="Seconds the build and embed queues must have been empty before \
maintenance runs.  Only used by the daemon.",
    )
    maintenance_interval_s: float = Field(
        default=6 * 3600.0,
        gt=0,
        description="Fewest seconds between two maintenance runs.  Only used by the daemon.",
    )
    forget_after_s: float = Field(
        default=3 * 3600.0,
        gt=0,
        description="Seconds a registered checkout's path may be missing before \
maintenance forgets it.  Only used by the daemon.",
    )
    compact_growth_ratio: float = Field(
        default=2.0,
        gt=1.0,
        description="Maintenance compacts a project's file once it is this many times \
its size after it was last written whole.  Only used by the daemon.",
    )
    daemon_wait_budget_s: float = Field(
        default=120.0,
        description="Seconds the daemon client waits for one reply before "
        "giving up.  Covers a cold start (the embedding model loading) and "
        "a search that queues behind indexing; a caller that would rather "
        "fail fast passes its own budget.",
    )
    daemon_start_timeout: float = Field(
        default=60.0,
        description="Backstop seconds to wait for a spawned daemon, or the "
        "process holding the index lock, to bind its sockets before giving "
        "up.  Only trips on a genuine hang or a lock holder that never "
        "serves; a slow cold start under load binds well within this.",
    )
    warmup: bool = Field(
        default=True,
        description="Pre-load GPU models (embedder, reranker) when the daemon starts.  \
Disable in tests or resource-constrained environments.",
    )
    retrieval_candidates_lexical: int = Field(
        default=50,
        ge=1,
        description="Candidates the BM25 channel gathers for every search, whatever its \
limit.",
    )
    retrieval_candidates_semantic: int = Field(
        default=50,
        ge=1,
        description="Candidates the semantic channel gathers for every search, whatever \
its limit.",
    )
    max_expansion_keywords: int = Field(
        default=10,
        ge=1,
        description="Cap on a search request's expansion keywords; the excess is dropped.",
    )
    search_preview_lines: int = Field(
        default=20,
        ge=1,
        description=(
            "Lines of a symbol's body a search hit carries. A hit longer than "
            "this is clipped and says so; read-symbol returns the whole body."
        ),
    )
    qualifier_separators: list[str] = Field(
        default=[".", "#", "/"],
        description=(
            "Separators a caller may write between the parts of a qualified symbol "
            "name (`Foo.bar`, `Foo#bar`, `pkg/mod.bar`), besides `::`, the scope "
            "separator. Each is read as `::`."
        ),
    )
    search_weights: dict[QueryKind, WeightTriple] = Field(
        default={
            QueryKind.CONCEPT: WeightTriple(alpha=0.50, beta=0.40, gamma=0.10),
            QueryKind.IDENTIFIER: WeightTriple(alpha=0.05, beta=0.20, gamma=0.75),
            QueryKind.CODE: WeightTriple(alpha=0.05, beta=0.30, gamma=0.65),
        },
        description="Per-query-kind fusion weights (semantic, lexical, name-match). "
        "Every search classifies the query and selects the matching triple.",
    )
    follow_steps: int = Field(
        default=8,
        ge=1,
        description="How many re-exports, star imports or bases resolving a call or base "
        "follows before it stops; a cycle ends there too.",
    )
    edge_weights: dict[EdgeKind, Annotated[float, Field(ge=0.0)]] = Field(
        default=dict.fromkeys(EdgeKind, 1.0),
        description="How much an edge of each kind counts in search: a chunk's importance "
        "grows with the weighted count of edges reaching it, and an edge to a changed file "
        "lifts proximity by 0.2 times its weight. 0 leaves a kind out; a kind not listed counts 1.",
    )

    # `# type: ignore[prop-decorator]` on every `@computed_field`
    # below is the pydantic-docs-recommended workaround for mypy
    # issue #1362 / #14461: mypy can't follow a decorator sitting
    # on top of `@property`.  Pydantic's alternative (drop the
    # explicit `@property` and let `@computed_field` wrap the
    # function) silently breaks static type-checking on reads.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def runtime_dir(self) -> Path:
        """Per-`data_dir` runtime dir for sockets + status file.

        Keyed on `hash(resolve(data_dir))` so two daemons
        against different data dirs get independent runtime
        dirs.  Lives under `platformdirs.user_runtime_path('rbtr')`.
        """
        base = platformdirs.user_runtime_path(RBTR_NAME, ensure_exists=True)
        key = hashlib.sha256(str(self.data_dir.resolve()).encode()).hexdigest()[:16]
        path = base / key
        path.mkdir(parents=True, exist_ok=True)
        return path

    @computed_field  # type: ignore[prop-decorator]
    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_name

    @computed_field  # type: ignore[prop-decorator]
    @property
    def index_dir(self) -> Path:
        return index_dir_of(self.db_path)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def daemon_log(self) -> Path:
        return self.log_dir / "daemon.log"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def daemon_stderr(self) -> Path:
        return self.log_dir / "daemon.stderr"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def daemon_rpc(self) -> Path:
        return self.runtime_dir / "daemon.rpc"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def daemon_pub(self) -> Path:
        return self.runtime_dir / "daemon.pub"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        override = os.environ.get("RBTR_CONFIG_DIR")
        config_dir = (
            Path(override).expanduser()
            if override
            else platformdirs.user_config_path(RBTR_NAME, ensure_exists=True)
        )
        toml = config_dir / "config.toml"
        return (
            init_settings,
            env_settings,
            TomlConfigSettingsSource(
                settings_cls,
                toml_file=toml if toml.exists() else [],
            ),
        )

    @field_validator("data_dir", "config_dir", "log_dir", "cache_dir", mode="after")
    @classmethod
    def expand_user_tilde(cls, v: Path) -> Path:
        return v.expanduser()

    @field_validator("log_level", mode="after")
    @classmethod
    def known_log_level(cls, v: str) -> str:
        """Take any level name `logging` knows, and hand it over as such.

        `Logger.setLevel` accepts the canonical spelling only, so the
        name is normalised here rather than at every reader.
        """
        levels = logging.getLevelNamesMapping()
        if v.upper() not in levels:
            msg = f"unknown log level; expected one of {', '.join(sorted(levels))}"
            raise ValueError(msg)
        return v.upper()

    def reload(self) -> None:
        """Re-read all sources (env vars, TOML file) in place."""
        self.__init__()  # type: ignore[misc]  # pydantic re-init


config = Config()


def index_dir_of(db_path: Path) -> Path:
    """The directory holding the project files of the index whose registry is *db_path*."""
    return db_path.parent / "index"


def own_dir(path: Path) -> Path:
    """Create *path*, a directory rbtr writes its own files to, and return it.

    The directory holds a `.gitignore` of `*`, so a repository it sits
    inside sees none of rbtr's files: they are not the repository's code,
    and each write would otherwise make the repository due for another
    build.
    """
    path.mkdir(parents=True, exist_ok=True)
    ignore = path / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n")
    return path
