/**
 * Renderers and text formatters for rbtr tools.
 *
 * Each tool gets a compact renderCall (one-liner) and a
 * renderResult (collapsed/expanded views).
 *
 * Two sources of payload:
 *   - details.response — the typed rbtr response the tool packed
 *                        (preferred; no parsing).
 *   - content[].text   — the same response serialised, for results
 *                        that carry no `details.response`.
 */

import type { AgentToolResult, Theme } from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";

import { decodeStringList } from "./args.js";
import type {
  ActiveJob,
  ChangedSymbol,
  ChangedSymbolsResponse,
  ErrorResponse,
  FindRefsResponse,
  IndexedRef,
  ListSymbolsResponse,
  ReadSymbolResponse,
  RefOut,
  Response,
  SearchHitOut,
  SearchResponse,
  StatusResponse,
  SymbolOut,
  WatchedRef,
} from "./generated/protocol.js";

type ToolResult = AgentToolResult<unknown>;

/**
 * Render the watch set as status lines (mirrors the Python
 * `_render_status_response` “watching:” section): ✓ indexed,
 * ⟳ pending (resolved but not yet indexed), ✗ unresolvable.
 * Returns no lines when nothing is watched.
 */
export function formatWatched(watched: WatchedRef[]): string[] {
  if (watched.length === 0) return [];
  const lines = ["Watching:"];
  for (const w of watched) {
    const repo = w.repo_path ? `${w.repo_path} ` : "";
    if (!w.sha) {
      lines.push(`  ✗ ${repo}${w.ref} — unresolvable`);
    } else if (w.indexed) {
      lines.push(`  ✓ ${repo}${w.ref} — ${shortSha(w.sha)} indexed`);
    } else {
      lines.push(`  ⟳ ${repo}${w.ref} — ${shortSha(w.sha)} pending`);
    }
  }
  return lines;
}

/** A running read's row: what it reported, such as a wait for a build, or *doing*. */
function partialRow(result: ToolResult, doing: string, theme: Theme): Text {
  return new Text(theme.fg("warning", getContentText(result) || doing), 0, 0);
}

function getContentText(result: ToolResult): string {
  for (const part of result.content) {
    if (part.type === "text" && "text" in part) return part.text;
  }
  return "";
}

function tryParseResponse(text: string): Response | undefined {
  try {
    return JSON.parse(text) as Response;
  } catch {
    return undefined;
  }
}

/** The rbtr response a tool result carries, packed or serialised. */
function responseOf(result: ToolResult): Response | undefined {
  const details = result.details as { response?: Response } | undefined;
  return details?.response ?? tryParseResponse(getContentText(result));
}

/**
 * Return the ``payloadKey`` array of the response for *responseKind*.
 *
 * A tool result carries one JSON response object: on
 * ``result.details.response`` when the tool packed it there, otherwise
 * as the content text. Either way we narrow the same generated
 * ``Response`` union and read its list field.
 */
export function extractPayload<T>(result: ToolResult, responseKind: Response["kind"], payloadKey: string): T[] {
  const response = responseOf(result);
  if (response?.kind !== responseKind) return [];
  const value = (response as unknown as Record<string, unknown>)[payloadKey];
  return Array.isArray(value) ? (value as T[]) : [];
}

/**
 * Dim suffix describing a call's `file_paths` scoping, or `""` when the
 * call is unscoped.  Lets the call line distinguish a single-path lookup
 * from an everywhere lookup — otherwise the scoping argument is invisible.
 */
export function fileScopeSuffix(args: Record<string, unknown>, theme: Theme): string {
  const paths = decodeStringList(args.file_paths);
  if (paths.length === 0) return "";
  const label = paths.length === 1 ? paths[0] : `${paths.length} files`;
  return theme.fg("dim", ` in ${label}`);
}

/** Dim `@ref` suffix when the call targets a specific indexed snapshot. */
function refSuffix(args: Record<string, unknown>, theme: Theme): string {
  const ref = str(args.ref);
  if (!ref) return "";
  return theme.fg("dim", ` @${ref}`);
}

function scoreStyle(theme: Theme, score: number): string {
  if (score >= 1.0) return theme.fg("success", score.toFixed(2));
  if (score >= 0.5) return theme.fg("warning", score.toFixed(2));
  return theme.fg("dim", score.toFixed(2));
}

function str(value: unknown): string | null {
  if (typeof value === "string") return value;
  if (value == null) return "";
  return null;
}

function invalidArg(theme: Theme): string {
  return theme.fg("error", "[invalid arg]");
}

// Matched-query highlight reuses the `accent` role so the bit the
// user searched for stands out from the dim preview context.
const MATCH_STYLE = "accent" as const;

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Render *text* with *terms* highlighted; non-matches stay dim. */
function highlightTerms(theme: Theme, text: string, terms: string[]): string {
  if (terms.length === 0) return theme.fg("dim", text);
  // Longest-first so `agentdeps` wins over `agent` at the same index.
  const alts = [...terms].sort((a, b) => b.length - a.length).map(escapeRegExp);
  const re = new RegExp(`(${alts.join("|")})`, "gi");
  let out = "";
  let last = 0;
  for (const m of text.matchAll(re)) {
    const i = m.index ?? last;
    if (i > last) out += theme.fg("dim", text.slice(last, i));
    out += theme.fg(MATCH_STYLE, m[0]);
    last = i + m[0].length;
  }
  if (last < text.length) out += theme.fg("dim", text.slice(last));
  return out;
}

/**
 * Slice a preview window of up to *max* lines from *content*, scrolled
 * to *offset* only when it falls past the first window (mirrors the CLI
 * renderer).
 */
function previewWindow(
  content: string,
  offset: number | null | undefined,
  max: number,
): { window: string[]; start: number } {
  const all = content.split("\n");
  const start = offset != null && offset >= max ? offset - 1 : 0;
  return { window: all.slice(start, start + max), start };
}

export function renderSearchCall(args: Record<string, unknown>, theme: Theme): Text {
  const query = str(args.query);
  let text = theme.fg("toolTitle", theme.bold("rbtr_search "));
  text += query === null ? invalidArg(theme) : query ? theme.fg("accent", `"${query}"`) : theme.fg("toolOutput", "...");
  text += refSuffix(args, theme);
  const extras: string[] = [];
  if (args.limit) extras.push(`limit: ${args.limit}`);
  const keywords = decodeStringList(args.keywords);
  if (keywords.length > 0) extras.push(`+${keywords.length} kw`);
  const variants = decodeStringList(args.variants);
  if (variants.length > 0) extras.push(`+${variants.length} var`);
  if (typeof args.workspace === "string" && args.workspace !== "current") extras.push(`workspace: ${args.workspace}`);
  if (extras.length > 0) text += theme.fg("dim", ` (${extras.join(", ")})`);
  return new Text(text, 0, 0);
}

export function renderSearchResult(
  result: ToolResult,
  options: { expanded: boolean; isPartial: boolean },
  theme: Theme,
): Text {
  if (options.isPartial) return partialRow(result, "Searching…", theme);

  const results = extractPayload<SearchHitOut>(result, "search", "results") satisfies SearchResponse["results"];
  if (results.length === 0) {
    return new Text(theme.fg("dim", "No results found."), 0, 0);
  }

  const lines: string[] = [];
  const show = options.expanded ? results : results.slice(0, 5);

  for (const r of show) {
    // One result, every location it was found at: identical content is
    // one chunk reachable through each of its paths.
    let path = r.file_paths.join(", ");
    if (r.repo_path) {
      const repoName = r.repo_path.replace(/\/+$/, "").split("/").pop() ?? r.repo_path;
      path = `${repoName}/${path}`;
    }
    let line = `${scoreStyle(theme, r.score)}  ${theme.fg("accent", path)}`;
    line += theme.fg("dim", `:${r.line_start}`);
    line += `  ${theme.fg("muted", r.kind)}  ${r.name}`;
    if (r.scope) line += theme.fg("dim", ` (${r.scope})`);
    lines.push(line);

    const terms = r.matched_terms ?? [];
    if (options.expanded) {
      const { window, start } = previewWindow(r.preview.text, r.match_line_offset, 4);
      if (start > 0) {
        // Show the chunk's signature line for orientation, then the gap.
        const signature = r.preview.text.split("\n")[0] ?? "";
        lines.push(`  ${highlightTerms(theme, signature, terms)}`);
        lines.push(theme.fg("dim", "  …"));
      }
      for (const pl of window) {
        lines.push(`  ${highlightTerms(theme, pl, terms)}`);
      }
      lines.push("");
    } else if (r.match_line_offset != null) {
      // Surface the matched line so the collapsed view shows “that
      // bit” without expanding.
      const anchorLine = r.preview.text.split("\n")[r.match_line_offset] ?? "";
      lines.push(`  ${highlightTerms(theme, anchorLine, terms)}`);
    }
  }

  if (!options.expanded && results.length > 5) {
    lines.push(theme.fg("muted", `… ${results.length - 5} more results`));
  }

  lines.push(theme.fg("dim", `${results.length} result(s)`));
  return new Text(lines.join("\n"), 0, 0);
}

export function renderReadSymbolCall(args: Record<string, unknown>, theme: Theme): Text {
  const symbol = str(args.symbol);
  const label =
    symbol === null ? invalidArg(theme) : symbol ? theme.fg("accent", symbol) : theme.fg("toolOutput", "...");
  return new Text(
    theme.fg("toolTitle", theme.bold("rbtr_read_symbol ")) +
      label +
      refSuffix(args, theme) +
      fileScopeSuffix(args, theme),
    0,
    0,
  );
}

export function renderReadSymbolResult(
  result: ToolResult,
  options: { expanded: boolean; isPartial: boolean },
  theme: Theme,
): Text {
  if (options.isPartial) return partialRow(result, "Reading…", theme);

  const chunks = extractPayload<SymbolOut>(result, "read_symbol", "chunks") satisfies ReadSymbolResponse["chunks"];
  const symbol = (result.details as { symbol?: string } | undefined)?.symbol;
  if (chunks.length === 0) {
    return new Text(theme.fg("error", `Symbol not found${symbol ? `: ${symbol}` : ""}`), 0, 0);
  }

  const lines: string[] = [];
  for (const c of chunks) {
    const path = c.file_path;
    lines.push(
      `${theme.fg("accent", path)}${theme.fg("dim", `:${c.line_start}-${c.line_end}`)}  ${theme.fg("muted", c.kind)}  ${c.name}`,
    );

    if (options.expanded) {
      for (const cl of c.content.split("\n")) {
        lines.push(`  ${theme.fg("dim", cl)}`);
      }
      lines.push("");
    }
  }

  if (!options.expanded && chunks.length > 0) {
    const first = chunks[0];
    const lineCount = first.content.split("\n").length;
    lines.push(theme.fg("dim", `${lineCount} lines`));
  }

  return new Text(lines.join("\n"), 0, 0);
}

export function renderListSymbolsCall(args: Record<string, unknown>, theme: Theme): Text {
  const file = str(args.file);
  const label = file === null ? invalidArg(theme) : file ? theme.fg("accent", file) : theme.fg("toolOutput", "...");
  return new Text(theme.fg("toolTitle", theme.bold("rbtr_list_symbols ")) + label + refSuffix(args, theme), 0, 0);
}

export function renderListSymbolsResult(result: ToolResult, options: { isPartial: boolean }, theme: Theme): Text {
  if (options.isPartial) return partialRow(result, "Listing…", theme);

  const chunks = extractPayload<SymbolOut>(result, "list_symbols", "chunks") satisfies ListSymbolsResponse["chunks"];
  if (chunks.length === 0) {
    return new Text(theme.fg("dim", "No symbols found."), 0, 0);
  }

  const lines: string[] = [];
  for (const c of chunks) {
    const range = `${String(c.line_start).padStart(4)}-${String(c.line_end).padEnd(4)}`;
    lines.push(`${theme.fg("dim", range)}  ${theme.fg("muted", c.kind.padEnd(15))}${c.name}`);
  }
  lines.push(theme.fg("dim", `${chunks.length} symbol(s)`));
  return new Text(lines.join("\n"), 0, 0);
}

export function renderFindRefsCall(args: Record<string, unknown>, theme: Theme): Text {
  const symbol = str(args.symbol);
  const label =
    symbol === null ? invalidArg(theme) : symbol ? theme.fg("accent", symbol) : theme.fg("toolOutput", "...");
  return new Text(
    theme.fg("toolTitle", theme.bold("rbtr_find_refs ")) +
      label +
      refSuffix(args, theme) +
      fileScopeSuffix(args, theme),
    0,
    0,
  );
}

export function renderFindRefsResult(result: ToolResult, options: { isPartial: boolean }, theme: Theme): Text {
  if (options.isPartial) return partialRow(result, "Finding…", theme);

  const refs = extractPayload<RefOut>(result, "find_refs", "refs") satisfies FindRefsResponse["refs"];
  if (refs.length === 0) {
    return new Text(theme.fg("dim", "No references found."), 0, 0);
  }

  const lines: string[] = [];
  for (const r of refs) {
    const path = r.file_path;
    lines.push(
      `${theme.fg("accent", path)}${theme.fg("dim", `:${r.line_start}`)}  ${theme.fg("muted", r.kind)}  ${r.name}  ${theme.fg("dim", `(${r.edge})`)}`,
    );
  }
  lines.push(theme.fg("dim", `${refs.length} reference(s)`));
  return new Text(lines.join("\n"), 0, 0);
}

export function renderChangedSymbolsCall(args: Record<string, unknown>, theme: Theme): Text {
  const base = str(args.base);
  const head = str(args.head);
  const label = base && head ? theme.fg("accent", `${base}..${head}`) : invalidArg(theme);
  return new Text(
    theme.fg("toolTitle", theme.bold("rbtr_changed_symbols ")) + label + fileScopeSuffix(args, theme),
    0,
    0,
  );
}

export function renderChangedSymbolsResult(result: ToolResult, options: { isPartial: boolean }, theme: Theme): Text {
  if (options.isPartial) return partialRow(result, "Comparing…", theme);

  const changes = extractPayload<ChangedSymbol>(
    result,
    "changed_symbols",
    "changes",
  ) satisfies ChangedSymbolsResponse["changes"];
  if (changes.length === 0) {
    return new Text(theme.fg("dim", "No changed symbols."), 0, 0);
  }

  // Shared vocabulary with the CLI: sigils + ordering + summary.
  const sigil = { added: "+", modified: "~", removed: "\u2212" } as const;
  const colour = { added: "toolDiffAdded", modified: "warning", removed: "toolDiffRemoved" } as const;
  const order = { added: 0, modified: 1, removed: 2 } as const;

  const counts = { added: 0, modified: 0, removed: 0 };
  for (const ch of changes) counts[ch.change]++;

  const sorted = [...changes].sort((a, b) => order[a.change] - order[b.change]);
  const cap = 8;
  const shown = sorted.slice(0, cap);

  const lines: string[] = [];
  for (const ch of shown) {
    const c = ch.chunk;
    const path = c.file_path;
    lines.push(
      `${theme.fg(colour[ch.change], sigil[ch.change])} ${theme.fg("muted", c.kind.padEnd(10))}${c.name}  ${theme.fg("dim", path)}`,
    );
  }
  if (sorted.length > cap) {
    lines.push(theme.fg("muted", `\u2026 ${sorted.length - cap} more`));
  }
  lines.push(
    `${theme.fg("toolDiffAdded", `+${counts.added}`)}  ${theme.fg("warning", `~${counts.modified}`)}  ${theme.fg("toolDiffRemoved", `\u2212${counts.removed}`)}`,
  );
  return new Text(lines.join("\n"), 0, 0);
}

export function renderIndexCall(args: Record<string, unknown>, theme: Theme): Text {
  const refs = decodeStringList(args.refs);
  const label = refs.length > 0 ? refs.join(", ") : "HEAD";
  return new Text(theme.fg("toolTitle", theme.bold("rbtr_watch ")) + theme.fg("accent", label), 0, 0);
}

export function renderIndexResult(result: ToolResult, options: { isPartial: boolean }, theme: Theme): Text {
  if (options.isPartial) return new Text(theme.fg("muted", "Indexing…"), 0, 0);

  const response = responseOf(result);
  switch (response?.kind) {
    case "watch_set":
      return new Text(formatWatched(response.watched).join("\n"), 0, 0);
    case "watch":
      return new Text(theme.fg("success", `✓ Indexed ${response.resolved_refs.map(shortSha).join(", ")}`), 0, 0);
    case "unwatch": {
      const refs = Object.values(response.removed ?? {}).flat();
      const text = refs.length > 0 ? `✓ Stopped watching ${refs.join(", ")}` : "No watched refs removed";
      return new Text(theme.fg("success", text), 0, 0);
    }
  }
  return new Text(theme.fg("dim", getContentText(result)), 0, 0);
}

export function renderOpinionCall(args: Record<string, unknown>, theme: Theme): Text {
  const action = typeof args.action === "string" ? args.action : "";
  const subject =
    action === "record" && typeof args.statement === "string"
      ? args.statement
      : action === "retract"
        ? decodeStringList(args.ids).join(", ")
        : typeof args.language === "string"
          ? args.language
          : "";
  return new Text(theme.fg("toolTitle", theme.bold(`rbtr_opinion ${action} `)) + theme.fg("accent", subject), 0, 0);
}

/** One line saying what was recorded, retracted or listed: the user's announcement. */
export function renderOpinionResult(result: ToolResult, options: { isPartial: boolean }, theme: Theme): Text {
  if (options.isPartial) return new Text(theme.fg("muted", "Recording…"), 0, 0);

  const response = responseOf(result);
  switch (response?.kind) {
    case "opinion_record": {
      const superseded = response.superseded ?? [];
      const replaced = superseded.length > 0 ? `, replacing ${superseded.join(", ")}` : "";
      return new Text(
        theme.fg("success", `✓ opinion recorded: ${response.opinion.statement}`) + theme.fg("dim", replaced),
        0,
        0,
      );
    }
    case "opinion_retract":
      return new Text(theme.fg("success", `✓ opinions retracted: ${response.retracted.join(", ")}`), 0, 0);
    case "opinion_list": {
      const lines = [`${response.opinions.length} opinions`];
      for (const opinion of response.opinions) {
        lines.push(theme.fg("muted", `  ${opinion.id}  ${opinion.language}  ${opinion.state}  ${opinion.statement}`));
      }
      return new Text(lines.join("\n"), 0, 0);
    }
  }
  return new Text(theme.fg("dim", getContentText(result)), 0, 0);
}

export function renderStatusCall(_args: Record<string, unknown>, theme: Theme): Text {
  return new Text(theme.fg("toolTitle", theme.bold("rbtr_status")), 0, 0);
}

export function renderStatusResult(result: ToolResult, options: { isPartial: boolean }, theme: Theme): Text {
  if (options.isPartial) return new Text(theme.fg("muted", "Checking…"), 0, 0);

  const packed = responseOf(result);
  const response = packed?.kind === "status" ? packed : undefined;

  const lines: string[] = [];
  const indexed = response?.indexed_refs ?? [];
  const crossRepo = new Set(indexed.map((ref) => ref.repo_path)).size > 1;
  if (response?.state === undefined || response.state === "no_index") {
    lines.push(theme.fg("error", "✗ the index does not exist"));
  } else if (response.state === "migrating") {
    lines.push(
      theme.fg("warning", `! migrating the index's files; reads wait until it ends${formatSizeSuffix(response)}`),
    );
  } else if (response.state === "repo_not_indexed") {
    const subject = response.repo_path == null ? "no repo is" : "this repo is not";
    lines.push(theme.fg("error", `✗ ${subject} indexed${formatSizeSuffix(response)}`));
  } else if (response.state === "ref_not_indexed") {
    lines.push(
      theme.fg(
        "warning",
        `! this ref is not indexed; ${indexed.length} other refs of this repo are${formatSizeSuffix(response)}`,
      ),
    );
    for (const ref of indexed) {
      lines.push(theme.fg("muted", formatIndexedRef(ref)));
    }
  } else if (crossRepo) {
    lines.push(theme.fg("success", `✓ indexed repos${formatSizeSuffix(response)}`));
    const byRepo = new Map<string, typeof indexed>();
    for (const ref of indexed) {
      const key = ref.repo_path ?? "?";
      const group = byRepo.get(key) ?? [];
      group.push(ref);
      byRepo.set(key, group);
    }
    for (const [repoPath, refs] of byRepo) {
      lines.push(theme.fg("accent", repoPath));
      for (const ref of refs) {
        lines.push(`  ${theme.fg("muted", formatIndexedRef(ref))}`);
      }
    }
  } else {
    const total = indexed[0].total;
    lines.push(theme.fg("success", `✓ ${humanCount(total)} symbols${formatSizeSuffix(response)}`));
    for (const ref of indexed) {
      lines.push(theme.fg("muted", formatIndexedRef(ref)));
    }
  }

  for (const [repoPath, count] of Object.entries(response?.untracked_not_indexed ?? {})) {
    lines.push(
      theme.fg(
        "warning",
        `! ${count} untracked files in ${repoPath} not indexed (over max_untracked_files): ` +
          "add their directories to .gitignore or .git/info/exclude",
      ),
    );
  }

  for (const job of response?.active ?? []) {
    lines.push(theme.fg("muted", formatActiveJob(job)));
  }

  return new Text(lines.join("\n"), 0, 0);
}

/** Progress as `3/10 (30%)`, without the percentage until the total is known. */
export function formatJobCounts(job: ActiveJob): string {
  const pct = job.total > 0 ? ` (${Math.round((100 * job.current) / job.total)}%)` : "";
  return `${job.current}/${job.total}${pct}`;
}

/** Render one piece of running work as one line: what, progress, elapsed. */
function formatActiveJob(job: ActiveJob): string {
  const elapsed = formatElapsed(job.elapsed_seconds);
  switch (job.work.kind) {
    case "build":
      return `⟳ Building: ${shortSha(job.work.ref)} — ${job.phase} ${formatJobCounts(job)} — ${elapsed}`;
    case "embed":
      return `\u21BB Embedding: ${shortSha(job.work.ref)} — ${formatJobCounts(job)} — ${elapsed}`;
    case "collect":
      return `⟳ Collecting: ${formatJobCounts(job)} — ${elapsed}`;
    case "migrate":
      return `⟳ Migrating index files: ${formatJobCounts(job)} — ${elapsed}`;
  }
}

/** Format a duration for humans: `45s`, `1m05s`. */
export function formatElapsed(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return `${m}m${String(s).padStart(2, "0")}s`;
}

/** The two figures that decide embed completeness, as the wire sends them. */
export type EmbedCounts = { total: number; embedded: number };

/** Whether every chunk in the snapshot carries an embedding. */
export function isFullyEmbedded(counts: EmbedCounts): boolean {
  return counts.embedded >= counts.total;
}

/** Abbreviate a sha to the 12 characters every rbtr surface shows. */
export function shortSha(sha: string): string {
  return sha.slice(0, 12);
}

/**
 * Format the footer label for an indexed repo.
 *
 * Glyph reflects index + embedding completeness:
 *   ● — fully indexed and fully embedded
 *   ○ — indexed but not (fully) embedded
 *
 * Suffixes after ` · ` for additional state:
 *   rbtr: ● 3.5k symbols
 *   rbtr: ○ 3.5k symbols · not embedded
 *   rbtr: ○ 3.5k symbols · 42% embedded
 *   rbtr: ● 3.5k symbols · not running
 *   rbtr: ○ 3.5k symbols · not running · not embedded
 */
export function footerLabel(counts: EmbedCounts, daemon: boolean): string {
  const { total, embedded } = counts;
  const glyph = isFullyEmbedded(counts) ? "●" : "○";
  const parts = [`rbtr: ${glyph} ${humanCount(total)} symbols`];
  if (!daemon) parts.push("not running");
  if (!isFullyEmbedded(counts)) {
    parts.push(embedded > 0 ? `${Math.round((100 * embedded) / total)}% embedded` : "not embedded");
  }
  return parts.join(" · ");
}

/**
 * The footer for *status*, what the index holds for the session's
 * repository, or rbtr's error reading it; *daemon* says whether a daemon
 * answered. An indexed repo shows its symbols whether or not the daemon
 * runs.
 */
export function statusFooter(
  status: StatusResponse | ErrorResponse | null,
  daemon: boolean,
): { color: "success" | "warning" | "muted"; text: string } {
  if (status?.kind === "error") {
    return status.code === "repo_not_found"
      ? { color: "muted", text: "rbtr: not a git repository" }
      : statusFooter(null, daemon);
  }
  const top = status?.indexed_refs?.[0];
  if (top && (status?.state === "indexed" || !daemon)) return { color: "success", text: footerLabel(top, daemon) };
  if (!daemon) return { color: "muted", text: "rbtr: not running" };
  switch (status?.state) {
    case "migrating":
      return { color: "muted", text: "rbtr: migrating index files…" };
    case "ref_not_indexed":
      return { color: "warning", text: "rbtr: ref not indexed" };
    case "repo_not_indexed":
      return { color: "muted", text: "rbtr: repo not indexed — /rbtr-index" };
    default:
      return { color: "muted", text: "rbtr: no index — /rbtr-index" };
  }
}

/** Format a count for humans: 42, 1.2k, 11.2k. */
export function humanCount(n: number): string {
  if (n < 1000) return String(n);
  return `${(n / 1000).toFixed(1)}k`;
}

/** Database size as ` · 1.5 MiB` in binary units, as the CLI's `human_bytes`; nothing when the daemon sends no size. */
function formatSizeSuffix(response: StatusResponse | undefined): string {
  const bytes = response?.db_size_bytes;
  if (bytes == null) return "";
  let size = bytes;
  for (const unit of ["B", "KiB", "MiB"]) {
    if (size < 1024) return unit === "B" ? ` · ${Math.round(size)} ${unit}` : ` · ${size.toFixed(1)} ${unit}`;
    size /= 1024;
  }
  return ` · ${size.toFixed(1)} GiB`;
}

/** Render one indexed ref as a single line: sha, names, indexed count, embed state. */
function formatIndexedRef(ref: IndexedRef): string {
  const label =
    (ref.names ?? []).length > 0 ? `${shortSha(ref.sha)} (${(ref.names ?? []).join(", ")})` : shortSha(ref.sha);
  const embedPart = isFullyEmbedded(ref)
    ? `${humanCount(ref.embedded)} embedded \u2713`
    : ref.embedded > 0
      ? `${humanCount(ref.embedded)} embedded (${Math.round((100 * ref.embedded) / ref.total)}%)`
      : "not embedded";
  return `${label}  ${humanCount(ref.total)} indexed  ${embedPart}`;
}
