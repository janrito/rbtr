"""Output rendering for the rbtr CLI.

All output flows through `emit()`. In JSON mode (piped or
`--json`) models are serialised with `model_dump_json()`. In
TTY mode, rich renders coloured, syntax-highlighted text.

Both modes present the **same data** — the pydantic output model
is the single source of truth. The human format is a richer
layout of the same fields; it never drops or adds information.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn

from pydantic import BaseModel, ValidationError
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import to_json
from rich.console import Console
from rich.progress import Progress, TaskID
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from rbtr.config import config
from rbtr.daemon.dto import OpinionOut, RefOut, SearchHitOut, SymbolOut, SymbolRefOut
from rbtr.daemon.messages import (
    ActiveJob,
    ChangedSymbol,
    ChangedSymbolsResponse,
    DaemonConfigResponse,
    ErrorCode,
    ErrorResponse,
    FindRefsResponse,
    ForgetResponse,
    GcResponse,
    IndexedRef,
    IndexState,
    ListSymbolsResponse,
    OkResponse,
    OpinionListResponse,
    OpinionRecordResponse,
    OpinionRetractResponse,
    ReadSymbolResponse,
    SearchResponse,
    StatusResponse,
    UnwatchResponse,
    WatchedRef,
    WatchResponse,
    WatchSetResponse,
)
from rbtr.daemon.status import DaemonStatusReport
from rbtr.domain.models import BuildWork, ChangeKind, CollectWork, EmbedWork, MigrateWork
from rbtr.errors import ExitCode, RbtrError
from rbtr.index.activity import ActivityEvent, WorkProgress

# Shared change vocabulary with the pi/TUI renderer: sigil + rich
# style per change kind, and the added→modified→removed order.
_CHANGE_DISPLAY: dict[ChangeKind, tuple[str, str]] = {
    ChangeKind.ADDED: ("+", "green"),
    ChangeKind.MODIFIED: ("~", "yellow"),
    ChangeKind.REMOVED: ("\u2212", "red"),
}
_CHANGE_ORDER: dict[ChangeKind, int] = {
    ChangeKind.ADDED: 0,
    ChangeKind.MODIFIED: 1,
    ChangeKind.REMOVED: 2,
}

type ProgressCallback = Callable[[int, int], None]

_out = Console(highlight=False)
_err = Console(stderr=True, highlight=False)


def _json_output() -> bool:
    """Whether stdout should carry JSON (piped or `--json`).

    Follows the stream `_out` actually writes to (matching the
    `_err.is_terminal` check used for progress), so redirecting
    `_out` is enough to select rendered output in tests.
    """
    return config.json_output or not _out.is_terminal


def emit(model: BaseModel) -> None:
    """Print a response model — the sole output boundary.

    JSON mode serialises the whole model in one `model_dump_json` call;
    TTY mode hands off to `_print_rich`. Callers pass the response and
    never choose the format — this module owns it, dispatching on type.
    """
    if _json_output():
        sys.stdout.write(model.model_dump_json())
        sys.stdout.write("\n")
    else:
        _print_rich(model)


def print_err(msg: str) -> None:
    """Print a rich-formatted message to stderr."""
    _err.print(msg)


def fail(error: ErrorResponse | RbtrError, exit_code: ExitCode = ExitCode.FAILED) -> NoReturn:
    """Report an error and exit with *exit_code*.

    JSON mode writes it to stdout as an `ErrorResponse`, as any response
    is written; TTY mode prints its message in red on stderr.  An
    `RbtrError` carries its own `error_code`.
    """
    match error:
        case ErrorResponse():
            response = error
        case RbtrError():
            response = ErrorResponse(code=ErrorCode(error.error_code), message=str(error))
    if _json_output():
        sys.stdout.write(response.model_dump_json())
        sys.stdout.write("\n")
    else:
        print_err(f"[red]error:[/] {response.message}")
        if response.code is ErrorCode.OUT_OF_MEMORY:
            print_err("Raise duckdb_memory_limit in config.toml or with RBTR_DUCKDB_MEMORY_LIMIT.")
    sys.exit(exit_code)


def reject_arguments(exc: ValidationError) -> NoReturn:
    """Report arguments a command model refused, one each, and exit.

    Names the field as the command line spells it, the rule it broke,
    and the value that broke it, which may have come from a flag, the
    environment, or the config file.  A rule spanning several fields is
    given the whole model's arguments as its input, which is the
    command the user just typed, so that is left unsaid.  JSON mode
    writes one `invalid_request` `ErrorResponse` naming them all.
    """
    rejected: list[tuple[str, str]] = []
    for err in exc.errors():
        where = ".".join(str(part) for part in err["loc"]).replace("_", "-")
        why = err["msg"].removeprefix("Value error, ")
        received = err.get("input")
        value = "" if isinstance(received, Mapping) else f" (received {received!r})"
        rejected.append((f"{where}: {why}" if where else why, value))
    if _json_output():
        message = "; ".join(f"{rule}{value}" for rule, value in rejected)
        fail(ErrorResponse(code=ErrorCode.INVALID_REQUEST, message=message), ExitCode.ERROR)
    for rule, value in rejected:
        print_err(f"[red]error:[/] {rule}[dim]{value}[/]")
    sys.exit(ExitCode.ERROR)


def print_json_schema(schema: JsonSchemaValue) -> None:
    """Serialise a JSON Schema document to stdout as indented JSON.

    Always JSON (no rich rendering) — for the protocol schema dump;
    ordinary responses go through `emit`. Pydantic's writer serialises.
    """
    sys.stdout.write(to_json(schema, indent=2).decode())
    sys.stdout.write("\n")


def print_banner() -> None:
    """Print the rbtr banner to stderr."""
    banner = r"""
            ██        ██
           ░██       ░██
     ██████░██      ██████ ██████
    ░░██░░█░██████ ░░░██░ ░░██░░█
     ░██ ░ ░██░░░██  ░██   ░██ ░
     ░██   ░██  ░██  ░██   ░██
    ░███   ░██████   ░░██ ░███
    ░░░    ░░░░░      ░░  ░░░
"""
    _err.print(banner, end="\n")


def _noop_progress(_done: int, _total: int) -> None:
    """No-op callback used when stderr isn't a TTY."""


def _make_progress_callback(progress: Progress, task_id: TaskID) -> ProgressCallback:
    def on_update(done: int, total: int) -> None:
        progress.update(task_id, completed=done, total=total, visible=True)

    return on_update


@contextmanager
def progress_reporter(*labels: str) -> Iterator[list[ProgressCallback]]:
    """Yield one progress callback per task *label*, in order.

    When stderr is not a TTY every yielded callback is a no-op,
    so callers can invoke them unconditionally. Otherwise the
    callbacks drive a `rich.progress.Progress` on stderr so it
    never interferes with JSON on stdout.

    Tasks start hidden and become visible on their first update.
    """
    if not _err.is_terminal:
        yield [_noop_progress for _ in labels]
        return

    with Progress(console=_err) as progress:
        task_ids = [
            progress.add_task(f"[cyan]{label}[/]", total=None, visible=False) for label in labels
        ]
        yield [_make_progress_callback(progress, tid) for tid in task_ids]


def draw_progress(bar: ProgressCallback, event: ActivityEvent) -> None:
    """Draw *event* on *bar* when it reports the progress of running work."""
    if isinstance(event, WorkProgress):
        bar(event.current, event.total)


def _short_path(file_path: str) -> str:
    """Shorten a file path relative to CWD when possible."""
    try:
        return os.path.relpath(file_path)
    except ValueError:
        return file_path


def _score_style(score: float) -> str:
    """Return a rich style string for a search score."""
    if score >= 1.0:
        return "bold green"
    if score >= 0.5:
        return "yellow"
    return "dim"


def _print_rich(model: BaseModel) -> None:
    """Format a model with rich for interactive terminal output.

    Rule: every field in the model must appear in the output.
    """
    match model:
        case OkResponse():
            _out.print("[green]ok[/]")
        case WatchResponse():
            _render_build_index_response(model)
        case WatchSetResponse():
            _render_watch_set_response(model)
        case SearchResponse():
            _render_search_response(model)
        case ReadSymbolResponse():
            _render_read_symbol_response(model)
        case ListSymbolsResponse():
            _render_list_symbols_response(model)
        case FindRefsResponse():
            _render_find_refs_response(model)
        case ChangedSymbolsResponse():
            _render_changed_symbols_response(model)
        case StatusResponse():
            _render_status_response(model)
        case DaemonStatusReport():
            _render_daemon_status_report(model)
        case DaemonConfigResponse():
            _render_daemon_config_response(model)
        case GcResponse():
            _render_gc_response(model)
        case UnwatchResponse():
            _render_unwatch_response(model)
        case ForgetResponse():
            _render_forget_response(model)
        case OpinionRecordResponse():
            _render_opinion_record_response(model)
        case OpinionRetractResponse():
            _out.print(f"[green]retracted[/]  {', '.join(model.retracted)}")
        case OpinionListResponse():
            _render_opinion_list_response(model)
        case _:
            msg = f"No rich renderer for {type(model).__name__}"
            raise TypeError(msg)


def _render_build_index_response(response: WatchResponse) -> None:
    s = response.stats
    t = Text()
    t.append("refs=", style="dim")
    t.append(", ".join(response.resolved_refs), style="bold")
    t.append(f"  {s.parsed_files}/{s.total_files} files", style="bold")
    t.append(f" ({s.skipped_files} skipped)", style="dim")
    t.append(f"  {s.total_chunks} chunks", style="cyan")
    t.append(f"  {s.total_edges} edges", style="cyan")
    t.append(f"  {s.elapsed_seconds}s", style="dim")
    _out.print(t)
    for e in response.errors:
        print_err(f"  [red]error:[/] {e}")


def _render_search_response(response: SearchResponse) -> None:
    for r in response.results:
        _render_scored_result(r)


def _render_read_symbol_response(response: ReadSymbolResponse) -> None:
    for c in response.chunks:
        _render_chunk(c)


def _render_list_symbols_response(response: ListSymbolsResponse) -> None:
    for c in response.chunks:
        _render_symbol_ref(c)


def _render_find_refs_response(response: FindRefsResponse) -> None:
    for r in response.refs:
        _render_ref(r)


def _render_scored_result(search_hit: SearchHitOut) -> None:
    path = ", ".join(_short_path(p) for p in search_hit.file_paths)
    if search_hit.repo_path is not None:
        path = f"{os.path.basename(search_hit.repo_path.rstrip('/'))}/{path}"

    # Header — same layout as _render_chunk
    t = Text()
    t.append(path, style="bold")
    t.append(f":{search_hit.line_start}-{search_hit.line_end}", style="dim")
    t.append(f"  {search_hit.kind}", style="dim")
    t.append(f"  {search_hit.name}")
    _out.print(t)

    # Score line
    s = Text("  ")
    s.append(f"{search_hit.score:.2f}", style=_score_style(search_hit.score))
    _out.print(s)

    # Code preview — skip for single-line chunks (header is enough).
    # Split on "\n" (not splitlines) so offsets agree with the pi
    # renderer and with `match_line_offset`.
    lines = search_hit.preview.text.split("\n")
    if len(lines) > 1:
        max_preview = 4
        anchor = search_hit.match_line_offset
        # Scroll the window to the anchor only when it falls past the
        # first window; otherwise keep the natural first-N preview.
        start = anchor - 1 if anchor is not None and anchor >= max_preview else 0
        window = lines[start : start + max_preview]
        # `highlight_lines` is 1-based within the rendered window.
        highlight = {anchor - start + 1} if anchor is not None else set()
        if start > 0:
            # Show the chunk's opening line (its signature) for
            # orientation, then the gap down to the matched window.
            _out.print(
                Syntax(
                    lines[0],
                    search_hit.language,
                    theme="monokai",
                    line_numbers=False,
                    padding=(0, 4),
                )
            )
            _out.print(Text("    …", style="dim"))
        _out.print(
            Syntax(
                "\n".join(window),
                search_hit.language,
                theme="monokai",
                line_numbers=False,
                padding=(0, 4),
                highlight_lines=highlight,
            )
        )
        if start + len(window) < len(lines):
            _out.print(Text(f"    … {len(lines)} lines total", style="dim"))

    _out.print()  # blank line between results


def _render_symbol_ref(ref: SymbolRefOut) -> None:
    """One line per symbol — the outline shape."""
    t = Text()
    t.append(f"  {ref.line_start:>4}-{ref.line_end:<4}", style="dim")
    t.append(f"  {ref.kind:<10}", style="cyan")
    t.append(ref.name)
    if ref.scope:
        t.append(f"  ({ref.scope})", style="dim")
    _out.print(t)


def _render_chunk(symbol: SymbolOut) -> None:
    path = _short_path(symbol.file_path)

    # Full view for read-symbol — same header structure as search
    t = Text()
    t.append(path, style="bold")
    t.append(f":{symbol.line_start}-{symbol.line_end}", style="dim")
    t.append(f"  {symbol.kind}", style="dim")
    t.append(f"  {symbol.name}")
    _out.print(t)

    # Detail line — scope and the imports it makes
    if symbol.scope or symbol.imports:
        d = Text("  ")
        if symbol.scope:
            d.append(symbol.scope, style="dim")
        for meta in symbol.imports:
            if d.plain.strip():
                d.append("  ", style="dim")
            if meta.module:
                d.append(meta.module, style="dim")
            if meta.names:
                d.append(f" ({meta.names})", style="dim")
        _out.print(d)

    _out.print(
        Syntax(
            symbol.content,
            symbol.language,
            theme="monokai",
            line_numbers=True,
            start_line=symbol.line_start,
        )
    )
    _out.print()  # blank line between results


def _render_changed_symbol(item: ChangedSymbol) -> None:
    """One labelled symbol row: coloured sigil + kind + name + scope + path.

    No line range — for a removed symbol it would be base-side and
    misleading, so changed-symbols rows omit it (unlike read/list).
    """
    sigil, style = _CHANGE_DISPLAY[item.change]
    c = item.chunk
    t = Text()
    t.append(f"{sigil} ", style=style)
    t.append(f"{c.kind:<10}", style="cyan")
    t.append(c.name)
    if c.scope:
        t.append(f"  ({c.scope})", style="dim")
    t.append(f"  {_short_path(c.file_path)}", style="dim")
    _out.print(t)


def _render_changed_symbols_response(response: ChangedSymbolsResponse) -> None:
    if not response.changes:
        _out.print("[dim]No changed symbols.[/]")
        return
    counts: dict[ChangeKind, int] = dict.fromkeys(ChangeKind, 0)
    for item in sorted(response.changes, key=lambda i: _CHANGE_ORDER[i.change]):
        _render_changed_symbol(item)
        counts[item.change] += 1
    summary = Text("\n")
    summary.append(f"+{counts[ChangeKind.ADDED]}", style="green")
    summary.append(f"  ~{counts[ChangeKind.MODIFIED]}", style="yellow")
    summary.append(f"  \u2212{counts[ChangeKind.REMOVED]}", style="red")
    _out.print(summary)


def _render_ref(ref: RefOut) -> None:
    path = _short_path(ref.file_path)
    t = Text()
    t.append(f"  {path}", style="bold")
    t.append(f":{ref.line_start}", style="dim")
    t.append(f"  {ref.kind}", style="dim")
    t.append(f"  {ref.name}")
    t.append(f"  ({ref.edge})", style="dim")
    _out.print(t)


def _render_daemon_status_report(response: DaemonStatusReport) -> None:
    if not response.running:
        _out.print("[red]✗[/]  Daemon not running")
        return
    t = Text.from_markup("[green]✓[/]  Daemon running")
    t.append(f"  pid={response.pid}", style="dim")
    if response.version is not None:
        t.append(f"  v{response.version}", style="dim")
    if response.uptime_seconds is not None:
        t.append(f"  up {response.uptime_seconds:.1f}s", style="dim")
    _out.print(t)
    if response.rpc is not None:
        _out.print(f"   [dim]rpc:[/] {response.rpc}")
    if response.pub is not None:
        _out.print(f"   [dim]pub:[/] {response.pub}")
    if (replaced := response.replaced) is not None:
        _out.print(
            f"[yellow]![/]  replaced an index from schema {replaced.stored or 'unknown'}, \
too old to migrate, at {replaced.replaced_at.astimezone():%Y-%m-%d %H:%M}: \
every repository must be indexed again"
        )


def _render_daemon_config_response(response: DaemonConfigResponse) -> None:
    settings = Table(title=f"rbtr configuration  (rbtr {response.rbtr_version})")
    settings.add_column("Setting", style="bold")
    settings.add_column("Value")
    for key, value in sorted(response.config.items()):
        settings.add_row(key, str(value))
    _out.print(settings)

    config_dir = response.config.get("config_dir")
    if isinstance(config_dir, str):
        toml_path = Path(config_dir) / "config.toml"
        exists = "(exists)" if toml_path.exists() else "(not found)"
        _out.print(f"[dim]config file:[/] {toml_path} {exists}")

    plugins = Table(title="language plugins")
    plugins.add_column("Language", style="bold")
    plugins.add_column("Package")
    plugins.add_column("Version")
    plugins.add_column("Extraction Serial")
    for p in response.plugins:
        plugins.add_row(p.language, p.package, p.version, str(p.extraction_serial))
    _out.print(plugins)


def _render_status_response(response: StatusResponse) -> None:
    # Output is derived solely from the response model.
    print_banner()
    loc = f"[dim]{response.db_path}[/]"
    if response.db_size_bytes is not None:
        loc = f"[dim]{human_bytes(response.db_size_bytes)} · {response.db_path}[/]"
    match response.state:
        case IndexState.NO_INDEX:
            _out.print("[red]✗[/]  the index does not exist")
        case IndexState.MIGRATING:
            _out.print(
                f"[yellow]![/]  migrating the index's files; reads wait until it ends  {loc}"
            )
        case IndexState.REPO_NOT_INDEXED if response.repo_path is None:
            _out.print(f"[red]✗[/]  no repo is indexed  {loc}")
        case IndexState.REPO_NOT_INDEXED:
            _out.print(f"[red]✗[/]  this repo is not indexed  {loc}")
        case IndexState.REF_NOT_INDEXED:
            _out.print(
                f"[yellow]![/]  this ref is not indexed; "
                f"{len(response.indexed_refs)} other refs of this repo are  {loc}"
            )
            for ref in response.indexed_refs:
                _out.print(f"   {_fmt_ref(ref)}")
        case IndexState.INDEXED if len({ref.repo_path for ref in response.indexed_refs}) > 1:
            # Cross-repo: group refs under their repo.
            _out.print(f"[green]✓[/]  indexed repos  {loc}")
            by_repo: dict[str, list[IndexedRef]] = {}
            for ref in response.indexed_refs:
                by_repo.setdefault(ref.repo_path or "?", []).append(ref)
            for repo_path, refs in by_repo.items():
                _out.print(f"  [bold]{repo_path}[/]")
                for ref in refs:
                    _out.print(f"     {_fmt_ref(ref)}")
        case IndexState.INDEXED:
            total = response.indexed_refs[0].total
            _out.print(f"[green]✓[/]  {_human(total)} chunks  {loc}")
            for ref in response.indexed_refs:
                _out.print(f"   {_fmt_ref(ref)}")
    if response.watched:
        _out.print("[dim]watching:[/]")
        for w in response.watched:
            _out.print(f"   {_fmt_watched(w)}")
    for repo_path, count in response.untracked_not_indexed.items():
        _out.print(
            f"[yellow]![/]  {count} untracked files in {repo_path} not indexed \
(over max_untracked_files): add their directories to .gitignore or .git/info/exclude"
        )
    for job in response.active:
        _out.print(_fmt_active(job))


def _fmt_active(job: ActiveJob) -> str:
    """Render one piece of running work as a single line: what, how far, how long."""
    pct = f" ({100 * job.current / job.total:.0f}%)" if job.total > 0 else ""
    counts = f"{job.current}/{job.total}{pct}"
    elapsed = _format_elapsed(job.elapsed_seconds)
    match job.work:
        case BuildWork():
            return f"[cyan]⟳[/]  Building: {job.work.ref[:12]} — {job.phase} {counts} — {elapsed}"
        case EmbedWork():
            return f"[magenta]↻[/]  Embedding: {job.work.ref[:12]} — {counts} — {elapsed}"
        case CollectWork():
            return f"[cyan]⟳[/]  Collecting: {counts} — {elapsed}"
        case MigrateWork():
            return f"[cyan]⟳[/]  Migrating index files: {counts} — {elapsed}"


def _render_watch_set_response(response: WatchSetResponse) -> None:
    _out.print("[dim]watching:[/]")
    for w in response.watched:
        _out.print(f"   {_fmt_watched(w)}")


def _fmt_watched(w: WatchedRef) -> str:
    """Render one watched ref: indexed (✓), pending (⟳), or unresolvable (✗)."""
    repo = f"{w.repo_path} " if w.repo_path else ""
    if w.sha is None:
        return f"[red]✗[/] {repo}{w.ref} — unresolvable"
    if w.indexed:
        return f"[green]✓[/] {repo}{w.ref} — {w.sha[:12]} indexed"
    return f"[yellow]⟳[/] {repo}{w.ref} — {w.sha[:12]} pending"


def _fmt_ref(ref: IndexedRef) -> str:
    """Render one indexed ref as a single line."""
    short = ref.sha[:12]
    label = f"{short} ({', '.join(ref.names)})" if ref.names else short
    parts = [label, f"{_human(ref.total)} indexed"]
    if ref.embedded >= ref.total:
        parts.append(f"{_human(ref.embedded)} embedded [green]✓[/]")
    elif ref.embedded > 0:
        pct = 100 * ref.embedded / ref.total
        parts.append(f"{_human(ref.embedded)} embedded [yellow]({pct:.0f}%)[/]")
    else:
        parts.append("[yellow]not embedded[/]")
    return "  ".join(parts)


def _human(n: int) -> str:
    """Format a count for humans: `42`, `1.2k`, `11.2k`."""
    if n < 1000:
        return str(n)
    return f"{n / 1000:.1f}k"


def human_bytes(n: int) -> str:
    """Format a byte count for humans: `512 B`, `1.5 MiB`, `2.1 GiB`.

    Binary units, as rbtr's size settings use: each step divides by 1024.
    """
    if n < 2**10:
        return f"{n} B"
    if n < 2**20:
        return f"{n / 2**10:.1f} KiB"
    if n < 2**30:
        return f"{n / 2**20:.1f} MiB"
    return f"{n / 2**30:.1f} GiB"


def _format_elapsed(seconds: float) -> str:
    """Format a monotonic-seconds delta as `1m23s` / `45s`."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s"


def _render_unwatch_response(response: UnwatchResponse) -> None:
    """Refs grouped under the repo they were watched in."""
    if not response.removed:
        _out.print("[dim]nothing to unwatch[/]")
        return
    stopped = "would stop watching" if response.dry_run else "stopped watching"
    for repo_path, refs in response.removed.items():
        # Whole path, as `status` prints it: these are other repos, so a
        # path relative to the cwd names them worse.
        _out.print(f"[green]{stopped}[/]  {', '.join(refs)} [dim]in {repo_path}[/]")


def _render_forget_response(response: ForgetResponse) -> None:
    """One line per repo forgotten, then where the space goes."""
    if not response.forgotten:
        _out.print("[dim]nothing to forget[/]")
        return
    verb = "would forget" if response.dry_run else "forgot"
    for repo_path in response.forgotten:
        _out.print(f"[green]{verb}[/]  {repo_path}")
    if not response.dry_run:
        _out.print("[dim]   run `rbtr gc` to reclaim the freed space[/]")


def _render_opinion(opinion: OpinionOut) -> None:
    """A header of what identifies it, the statement, then the example."""
    t = Text()
    t.append(opinion.id, style="bold")
    t.append(f"  {opinion.language}  {opinion.state}", style="dim")
    if opinion.superseded_by is not None:
        t.append(f"  superseded by {opinion.superseded_by}", style="yellow")
    t.append(f"  {opinion.created_at:%Y-%m-%d %H:%M}", style="dim")
    t.append(f"  {opinion.origin}", style="dim")
    if opinion.repo_path is not None:
        t.append(f"  {opinion.repo_path}", style="dim")
    _out.print(t)
    _out.print(f"  {opinion.statement}")
    _out.print(Syntax(opinion.example, "diff", theme="monokai"))
    _out.print()  # blank line between opinions


def _render_opinion_record_response(response: OpinionRecordResponse) -> None:
    _out.print("[green]recorded[/]")
    _render_opinion(response.opinion)
    for id_ in response.superseded:
        _out.print(f"[yellow]superseded[/] {id_}")


def _render_opinion_list_response(response: OpinionListResponse) -> None:
    if not response.opinions:
        _out.print("[dim]no opinions[/]")
        return
    for opinion in response.opinions:
        _render_opinion(opinion)


def _render_gc_response(response: GcResponse) -> None:
    drop = "would remove" if response.dry_run else "removed"
    free = "would free" if response.dry_run else "freed"
    repos = "1 repo" if response.repos_collected == 1 else f"{response.repos_collected} repos"
    t = Text.from_markup(
        f"[green]{drop}[/]  {response.snapshots_dropped} snapshots, "
        f"{response.file_snapshots_dropped} file snapshots, "
        f"{response.edges_dropped} edges; "
        f"{free} {response.chunks_freed} chunks "
        f"(across {repos})"
    )
    t.append(f"  ({response.elapsed_seconds:.2f}s)", style="dim")
    _out.print(t)
    before, after = response.size_before_bytes, response.size_after_bytes
    delta = after - before
    if delta:
        sign = "-" if delta < 0 else "+"
        _out.print(
            f"   index {human_bytes(before)} → {human_bytes(after)} "
            f"[dim]({sign}{human_bytes(abs(delta))})[/]"
        )
    else:
        _out.print(f"   index {human_bytes(after)}")
