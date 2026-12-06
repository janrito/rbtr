/**
 * A search for code like what the agent just wrote: for code that already
 * does its job, to reuse, or that has its form, to align with.
 *
 * After a `write` or `edit`, the decider judges whether the code is worth
 * searching for (`WORTH_SEARCHING`); if so, a chat model picks the lines
 * that show what it does (`pickQuery`); those go to rbtr's search as they
 * are; and the hits become the note (`similarFacts`), but for the written
 * file's old versions of what the code defines.
 */

import type { Model, Usage } from "@earendil-works/pi-ai";

import { type DeciderModels, type Question, replyText } from "./decider.js";
import type { SearchResponse } from "./generated/protocol.js";
import { located, qualifiedName } from "./model-text.js";

/** How long the write's result waits for its note before going back without one. */
export const WRITE_NOTE_MS = 15_000;

/** The most tokens the lines picked to search with may take. */
export const PICK_MAX_TOKENS = 400;

/** The most hits a note lists. */
export const SIMILAR_HITS = 3;

/** The decider's question about written code. */
export const WORTH_SEARCHING: Question = {
  instructions:
    "An agent just wrote this code into a repository. Judge whether searching the repository for existing code " +
    "that does the same job, which it could reuse, or that has the same form, which it should match, would help.",
  yes: "it adds or changes behaviour: a function, method, class, handler, query, test, or a block of logic",
  no: "it is configuration, documentation, data, imports, a rename, formatting, or a change too small to compare",
};

/**
 * The code a `write` or `edit` put in the file: a write's whole content, an
 * edit's new texts. pi gives a result's input untyped; `null` for one that
 * holds neither.
 */
export function writtenCode(input: Record<string, unknown>): string | null {
  if (typeof input.content === "string") return input.content;
  if (!Array.isArray(input.edits)) return null;
  const texts = input.edits.map((edit: unknown) =>
    typeof edit === "object" && edit !== null && "newText" in edit && typeof edit.newText === "string"
      ? edit.newText
      : null,
  );
  return texts.every((text) => text !== null) ? texts.join("\n\n") : null;
}

/** What the two model calls cost, together; `undefined` when neither reported. */
export function totalUsage(usages: (Usage | undefined)[]): Usage | undefined {
  const known = usages.filter((usage) => usage !== undefined);
  if (known.length === 0) return undefined;
  const sum = (pick: (usage: Usage) => number) => known.reduce((total, usage) => total + pick(usage), 0);
  return {
    input: sum((u) => u.input),
    output: sum((u) => u.output),
    cacheRead: sum((u) => u.cacheRead),
    cacheWrite: sum((u) => u.cacheWrite),
    totalTokens: sum((u) => u.totalTokens),
    cost: {
      input: sum((u) => u.cost.input),
      output: sum((u) => u.cost.output),
      cacheRead: sum((u) => u.cost.cacheRead),
      cacheWrite: sum((u) => u.cost.cacheWrite),
      total: sum((u) => u.cost.total),
    },
  };
}

/**
 * The lines of *code* that show what it does, for a search of the
 * repository, as *model* picks them; `null` when it picks none.
 */
export async function pickQuery(
  models: DeciderModels,
  model: Model<string>,
  code: string,
  signal: AbortSignal,
): Promise<{ query: string; usage: Usage } | null> {
  // No `reasoning`: the model copies lines without thinking first.
  const reply = await models
    .streamSimple(
      model,
      {
        systemPrompt:
          "From the code the user gives, copy the few lines that best show what it does, to search a codebase for " +
          "existing code that does the same job or has the same form. Reply with only those lines, copied exactly.",
        messages: [{ role: "user", content: code, timestamp: Date.now() }],
      },
      { signal, maxTokens: PICK_MAX_TOKENS },
    )
    .result();
  const query = replyText(reply).trim();
  return reply.stopReason === "stop" && query !== "" ? { query, usage: reply.usage } : null;
}

/** Whether *name* is in *code* as a whole word. */
function namedIn(code: string, name: string): boolean {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`(?<![\\w$])${escaped}(?![\\w$])`).test(code);
}

/**
 * The note's lines: the hits, but for those in *writtenPath* that *code*,
 * the code written there, names. The index holds that file as it was
 * before the write, so such a hit is the old version of what the code
 * rewrites; another definition in the file is shown.
 */
export function similarFacts(response: SearchResponse, writtenPath: string, code: string): string[] {
  return response.results
    .filter((hit) => !(hit.file_paths.includes(writtenPath) && namedIn(code, hit.name)))
    .slice(0, SIMILAR_HITS)
    .map((hit) => `similar: ${located(hit.file_paths[0], hit.line_start, hit.kind, qualifiedName(hit))}`);
}
