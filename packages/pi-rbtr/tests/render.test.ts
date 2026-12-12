/**
 * Tests for ``extractPayload`` — the single chokepoint both transports
 * pass through.  The daemon path carries the response on
 * ``details.response``; the CLI fallback prints one JSON response object
 * to stdout, captured as the tool content text.  Both must yield the
 * same list items, so the renderers don't care which transport ran.
 */

import { stripVTControlCharacters as plain } from "node:util";

import type { Theme } from "@earendil-works/pi-coding-agent";
import { describe, expect } from "vitest";

import type { ErrorResponse, SearchHitOut, StatusResponse } from "../extensions/rbtr/generated/protocol.js";
import {
  extractPayload,
  fileScopeSuffix,
  footerLabel,
  formatWatched,
  renderChangedSymbolsResult,
  renderFindRefsResult,
  renderIndexResult,
  renderListSymbolsResult,
  renderOpinionResult,
  renderReadSymbolResult,
  renderSearchResult,
  renderStatusResult,
  statusFooter,
} from "../extensions/rbtr/render.js";
import { test } from "./session.fixtures.js";

type ToolResult = Parameters<typeof extractPayload>[0];

const hit: SearchHitOut = {
  id: "c33",
  name: "load_config",
  kind: "function",
  file_paths: ["src/config.py"],
  preview: { text: "def load_config(): ...", clipped: false, total_lines: 1 },
  line_start: 1,
  line_end: 3,
  score: 0.9,
};

function daemonResult(response: unknown): ToolResult {
  return { content: [], details: { fromDaemon: true, response } };
}

function cliResult(stdout: string): ToolResult {
  return {
    content: [{ type: "text", text: stdout }],
    details: { fromCli: true },
  };
}

describe("extractPayload", () => {
  test("reads the list field off the daemon response", () => {
    const result = daemonResult({ kind: "search", results: [hit] });
    expect(extractPayload<SearchHitOut>(result, "search", "results")).toEqual([hit]);
  });

  test("parses the CLI fallback's single response object", () => {
    const result = cliResult(JSON.stringify({ kind: "search", results: [hit] }));
    expect(extractPayload<SearchHitOut>(result, "search", "results")).toEqual([hit]);
  });

  test("returns empty when the response kind does not match", () => {
    const result = cliResult(JSON.stringify({ kind: "read_symbol", chunks: [], results: [hit] }));
    expect(extractPayload<SearchHitOut>(result, "search", "results")).toEqual([]);
  });

  test("returns empty for unparseable content", () => {
    expect(extractPayload<SearchHitOut>(cliResult("not json"), "search", "results")).toEqual([]);
  });
});

describe("fileScopeSuffix", () => {
  test("is empty when no file_paths are given", ({ theme }) => {
    expect(plain(fileScopeSuffix({ symbol: "x" }, theme))).toBe("");
    expect(plain(fileScopeSuffix({ file_paths: [] }, theme))).toBe("");
  });

  test("names the single scoped path as given", ({ theme }) => {
    expect(plain(fileScopeSuffix({ file_paths: ["packages/rbtr/src/rbtr/index/search.py"] }, theme))).toBe(
      " in packages/rbtr/src/rbtr/index/search.py",
    );
  });

  test("counts multiple scoped paths", ({ theme }) => {
    expect(plain(fileScopeSuffix({ file_paths: ["a.py", "b.py", "c.py"] }, theme))).toBe(" in 3 files");
  });

  test("ignores non-string entries", ({ theme }) => {
    expect(plain(fileScopeSuffix({ file_paths: [42, null] }, theme))).toBe("");
  });

  test("decodes a bare JSON-string file_paths (provider double-encoding)", ({ theme }) => {
    expect(plain(fileScopeSuffix({ file_paths: '["packages/rbtr/src/rbtr/index/search.py"]' }, theme))).toBe(
      " in packages/rbtr/src/rbtr/index/search.py",
    );
  });

  test("decodes a one-element list wrapping a JSON string", ({ theme }) => {
    expect(plain(fileScopeSuffix({ file_paths: ['["a.py", "b.py"]'] }, theme))).toBe(" in 2 files");
  });
});

describe("renderIndexResult", () => {
  test.for([
    [
      "the watch set",
      { kind: "watch_set", watched: [{ ref: "main", sha: "b".repeat(40), indexed: false }] },
      `⟳ main — ${"b".repeat(12)} pending`,
    ],
    ["the refs removed", { kind: "unwatch", removed: { "/repo": ["main"] }, dry_run: false }, "Stopped watching main"],
  ] as const)("shows %s", ([_name, response, expected], { theme }) => {
    const text = renderIndexResult(daemonResult(response), { isPartial: false }, theme).render(200).join("\n");
    expect(plain(text)).toContain(expected);
  });
});

describe("renderOpinionResult", () => {
  const opinion = {
    id: "a1e90b2efa2eff04",
    language: "python",
    statement: "Return early rather than nest.",
    example: "-    if user:\n+    if not user:\n",
    state: "live",
    created_at: "2026-12-02T10:00:00Z",
    origin: "feedback",
    repo_path: "/work/rbtr",
  };
  test.for([
    [
      "what was recorded, and what it replaced",
      { kind: "opinion_record", opinion, superseded: ["0f0e0d0c0b0a0908"] },
      "✓ opinion recorded: Return early rather than nest., replacing 0f0e0d0c0b0a0908",
    ],
    [
      "what was retracted",
      { kind: "opinion_retract", retracted: ["a1e90b2efa2eff04"] },
      "✓ opinions retracted: a1e90b2efa2eff04",
    ],
    [
      "each opinion listed",
      { kind: "opinion_list", opinions: [opinion] },
      "1 opinions\n  a1e90b2efa2eff04  python  live  Return early rather than nest.",
    ],
  ] as const)("shows %s", ([_name, response, expected], { theme }) => {
    const text = renderOpinionResult(daemonResult(response), { isPartial: false }, theme).render(200).join("\n");
    const lines = plain(text)
      .split("\n")
      .map((line) => line.trimEnd());
    expect(lines.join("\n")).toBe(expected);
  });
});

describe("formatWatched", () => {
  test("renders indexed / pending / unresolvable markers", () => {
    const out = formatWatched([
      { ref: "main", sha: "a".repeat(40), indexed: true },
      { ref: "feature", sha: "b".repeat(40), indexed: false },
      { ref: "deleted", sha: null, indexed: false },
    ]).join("\n");
    expect(out).toContain("Watching:");
    expect(out).toContain("✓ main");
    expect(out).toContain("⟳ feature");
    expect(out).toContain("✗ deleted");
    expect(out).toContain("unresolvable");
  });

  test("empty watch set renders nothing", () => {
    expect(formatWatched([])).toEqual([]);
  });
});

describe("renderStatusResult", () => {
  function statusLines(response: StatusResponse, theme: Theme): string[] {
    return renderStatusResult(daemonResult(response), { isPartial: false }, theme)
      .render(1000)
      .map((line) => plain(line).trimEnd());
  }

  // One response covering every embed state a ref can be in: fully
  // embedded, partly, not at all, and an empty snapshot.
  const status: StatusResponse = {
    kind: "status",
    state: "indexed",
    db_path: "/db",
    indexed_refs: [
      { sha: "a".repeat(40), names: ["HEAD", "main"], total: 1200, embedded: 1200 },
      { sha: "b".repeat(40), names: [], total: 1200, embedded: 512 },
      { sha: "c".repeat(40), names: [], total: 1200, embedded: 0 },
      { sha: "d".repeat(40), names: [], total: 0, embedded: 0 },
    ],
    active: [
      {
        work: { kind: "build", repo_path: "/repo", ref: "e".repeat(40) },
        phase: "chunking",
        current: 3,
        total: 10,
        elapsed_seconds: 65,
      },
      {
        work: { kind: "embed", repo_path: "/repo", ref: "e".repeat(40) },
        phase: "embedding",
        current: 5,
        total: 20,
        elapsed_seconds: 12,
      },
      { work: { kind: "collect" }, phase: "collecting", current: 1, total: 4, elapsed_seconds: 3 },
      { work: { kind: "migrate" }, phase: "migrating", current: 2, total: 4, elapsed_seconds: 5 },
    ],
  };

  test("renders one line per ref, in the shape the TUI uses", ({ theme }) => {
    const lines = statusLines(status, theme);
    expect(lines).toContain("aaaaaaaaaaaa (HEAD, main)  1.2k indexed  1.2k embedded ✓");
    expect(lines).toContain("bbbbbbbbbbbb  1.2k indexed  512 embedded (43%)");
    expect(lines).toContain("cccccccccccc  1.2k indexed  not embedded");
    expect(lines).toContain("dddddddddddd  0 indexed  0 embedded ✓");
  });

  test("reports the running build, embed pass and gc", ({ theme }) => {
    const lines = statusLines(status, theme);
    expect(lines).toContain("⟳ Building: eeeeeeeeeeee — chunking 3/10 (30%) — 1m05s");
    expect(lines).toContain("\u21BB Embedding: eeeeeeeeeeee — 5/20 (25%) — 12s");
    expect(lines).toContain("⟳ Collecting: 1/4 (25%) — 3s");
    expect(lines).toContain("⟳ Migrating index files: 2/4 (50%) — 5s");
  });

  test("suppresses the percentage when the job has no total yet", ({ theme }) => {
    const starting: StatusResponse = {
      kind: "status",
      state: "repo_not_indexed",
      active: [
        {
          work: { kind: "build", repo_path: "/repo", ref: "f".repeat(40) },
          phase: "walking",
          current: 0,
          total: 0,
          elapsed_seconds: 2,
        },
      ],
    };
    expect(statusLines(starting, theme)).toContain("⟳ Building: ffffffffffff — walking 0/0 — 2s");
  });

  test.for<{ response: StatusResponse; line: string }>([
    { response: { kind: "status", state: "no_index" }, line: "✗ the index does not exist" },
    {
      response: { kind: "status", state: "migrating" },
      line: "! migrating the index's files; reads wait until it ends",
    },
    {
      response: { kind: "status", state: "repo_not_indexed", repo_path: "/repo", db_size_bytes: 2 ** 20 },
      line: "✗ this repo is not indexed · 1.0 MiB",
    },
    { response: { kind: "status", state: "repo_not_indexed" }, line: "✗ no repo is indexed" },
    {
      response: {
        kind: "status",
        state: "ref_not_indexed",
        repo_path: "/repo",
        indexed_refs: [{ sha: "a".repeat(40), names: ["main"], total: 3, embedded: 3 }],
      },
      line: "! this ref is not indexed; 1 other refs of this repo are",
    },
  ])("says what is missing: $line", ({ response, line }, { theme }) => {
    expect(statusLines(response, theme)).toContain(line);
  });

  test("names each repo whose untracked files are not indexed", ({ theme }) => {
    const over: StatusResponse = {
      kind: "status",
      state: "repo_not_indexed",
      untracked_not_indexed: { "/repo": 6489 },
    };
    expect(statusLines(over, theme)).toContain(
      "! 6489 untracked files in /repo not indexed (over max_untracked_files): add their directories to .gitignore or .git/info/exclude",
    );
  });

  test("pads the seconds on the minute boundary", ({ theme }) => {
    const justOverAMinute: StatusResponse = {
      kind: "status",
      state: "repo_not_indexed",
      active: [
        {
          work: { kind: "embed", repo_path: "/repo", ref: "f".repeat(40) },
          phase: "embedding",
          current: 1,
          total: 2,
          elapsed_seconds: 60,
        },
      ],
    };
    expect(statusLines(justOverAMinute, theme)).toContain("\u21BB Embedding: ffffffffffff — 1/2 (50%) — 1m00s");
  });
});

describe("renderStatusResult size suffix", () => {
  function sizeLine(bytes: number | null, theme: Theme): string {
    const response = {
      kind: "status",
      state: "indexed",
      indexed_refs: [{ sha: "a".repeat(40), names: [], total: 10, embedded: 10 }],
      db_size_bytes: bytes,
    } satisfies StatusResponse;
    // render() pads each line to the given width.
    return plain(renderStatusResult(daemonResult(response), { isPartial: false }, theme).render(1000)[0]).trimEnd();
  }

  test("climbs binary units as the CLI does, rounding bytes and fixing one decimal above", ({ theme }) => {
    expect(sizeLine(512, theme)).toContain(" · 512 B");
    expect(sizeLine(2048, theme)).toContain(" · 2.0 KiB");
    expect(sizeLine(3 * 2 ** 19, theme)).toContain(" · 1.5 MiB");
    expect(sizeLine(3 * 2 ** 30, theme)).toContain(" · 3.0 GiB");
  });

  test("omits the suffix when the daemon sends no size", ({ theme }) => {
    expect(sizeLine(null, theme)).toBe("✓ 10 symbols");
  });
});

describe("footerLabel", () => {
  test("marks a fully embedded index with a filled glyph and no suffix", () => {
    expect(footerLabel({ total: 3500, embedded: 3500 }, true)).toBe("rbtr: ● 3.5k symbols");
  });

  test("reports the percentage while embedding is under way", () => {
    expect(footerLabel({ total: 3500, embedded: 1470 }, true)).toBe("rbtr: ○ 3.5k symbols · 42% embedded");
  });

  test("says so when nothing is embedded", () => {
    expect(footerLabel({ total: 3500, embedded: 0 }, true)).toBe("rbtr: ○ 3.5k symbols · not embedded");
  });

  test("names a missing daemon before the embed state", () => {
    expect(footerLabel({ total: 3500, embedded: 3500 }, false)).toBe("rbtr: ● 3.5k symbols · not running");
    expect(footerLabel({ total: 3500, embedded: 0 }, false)).toBe("rbtr: ○ 3.5k symbols · not running · not embedded");
  });
});

describe("statusFooter", () => {
  const ref = { sha: "a".repeat(40), names: ["main"], total: 3500, embedded: 3500 };
  const notARepo = { kind: "error", code: "repo_not_found", message: "Not a git repository: ." } as const;
  test.for<{ status: StatusResponse | ErrorResponse | null; daemon: boolean; text: string }>([
    { status: null, daemon: false, text: "rbtr: not running" },
    { status: notARepo, daemon: false, text: "rbtr: not a git repository" },
    { status: notARepo, daemon: true, text: "rbtr: not a git repository" },
    { status: { kind: "status", state: "no_index" }, daemon: false, text: "rbtr: not running" },
    {
      status: { kind: "status", state: "indexed", indexed_refs: [ref] },
      daemon: false,
      text: "rbtr: ● 3.5k symbols · not running",
    },
    { status: { kind: "status", state: "no_index" }, daemon: true, text: "rbtr: no index — /rbtr-index" },
    {
      status: { kind: "status", state: "repo_not_indexed" },
      daemon: true,
      text: "rbtr: repo not indexed — /rbtr-index",
    },
    {
      status: { kind: "status", state: "ref_not_indexed", indexed_refs: [ref] },
      daemon: true,
      text: "rbtr: ref not indexed",
    },
    { status: { kind: "status", state: "indexed", indexed_refs: [ref] }, daemon: true, text: "rbtr: ● 3.5k symbols" },
  ])("$text", ({ status, daemon, text }) => {
    expect(statusFooter(status, daemon).text).toBe(text);
  });
});

function renderText(result: ToolResult, expanded: boolean, theme: Theme): string {
  return renderSearchResult(result, { expanded, isPartial: false }, theme).render(1000).join("\n");
}

describe("a running read's row", () => {
  const waiting = cliResult("waiting for the build: parsing 3/10");
  const running = { expanded: false, isPartial: true };
  // Each read's renderer, what it shows before anything is reported, and
  // that it shows a wait for a build instead.
  test.for([
    ["rbtr_search", (r: ToolResult, t: Theme) => renderSearchResult(r, running, t), "Searching…"],
    ["rbtr_read_symbol", (r: ToolResult, t: Theme) => renderReadSymbolResult(r, running, t), "Reading…"],
    ["rbtr_list_symbols", (r: ToolResult, t: Theme) => renderListSymbolsResult(r, running, t), "Listing…"],
    ["rbtr_find_refs", (r: ToolResult, t: Theme) => renderFindRefsResult(r, running, t), "Finding…"],
    ["rbtr_changed_symbols", (r: ToolResult, t: Theme) => renderChangedSymbolsResult(r, running, t), "Comparing…"],
  ] as const)("%s shows what it is doing, then the build it waits for", ([, render, doing], { theme }) => {
    const row = (partial: ToolResult) => plain(render(partial, theme).render(200).join("\n")).trim();
    expect(row(cliResult(""))).toBe(doing);
    expect(row(waiting)).toBe("waiting for the build: parsing 3/10");
  });
});

describe("renderSearchResult", () => {
  const previewHit: SearchHitOut = {
    id: "c360",
    name: "load_config",
    kind: "function",
    file_paths: ["src/config.py"],
    preview: { text: "def load_config(path):\n    return read(path)", clipped: false, total_lines: 2 },
    line_start: 1,
    line_end: 2,
    score: 0.9,
    match_line_offset: 0,
    matched_terms: ["load_config", "config", "load"],
  };

  const plainHit: SearchHitOut = {
    id: "c372",
    name: "helper",
    kind: "function",
    file_paths: ["src/util.py"],
    preview: { text: "def helper():\n    return UNIQUE_BODY", clipped: false, total_lines: 2 },
    line_start: 1,
    line_end: 2,
    score: 0.5,
  };

  const windowHit: SearchHitOut = {
    id: "c382",
    name: "big",
    kind: "function",
    file_paths: ["src/big.py"],
    preview: {
      text: "def big():\na = 1\nGAP = 2\nc = 3\nd = 4\nNEEDLE = 5\ne = 6\nf = 7",
      clipped: false,
      total_lines: 8,
    },
    line_start: 1,
    line_end: 8,
    score: 0.9,
    match_line_offset: 5,
    matched_terms: ["needle"],
  };

  test("collapsed view surfaces the matched line, highlighted", ({ theme }) => {
    const out = renderText(daemonResult({ kind: "search", results: [previewHit] }), false, theme);
    expect(out).toContain(theme.fg("accent", "load_config"));
  });

  test("collapsed view stays header-only without a match offset", ({ theme }) => {
    const out = renderText(daemonResult({ kind: "search", results: [plainHit] }), false, theme);
    expect(out).not.toContain("UNIQUE_BODY");
  });

  test("expanded view shows the signature, then scrolls to the highlighted match", ({ theme }) => {
    const out = renderText(daemonResult({ kind: "search", results: [windowHit] }), true, theme);
    expect(out).toContain("def big()");
    expect(out).toContain(theme.fg("accent", "NEEDLE"));
    expect(out).toContain("…");
    expect(out).not.toContain("GAP");
  });
});
