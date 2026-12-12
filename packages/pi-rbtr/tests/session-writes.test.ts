/**
 * How pi-rbtr notes code like what the agent's `write` or `edit` wrote: the
 * decider judges whether to search, a model picks the lines to search with,
 * and rbtr's search finds the code. The fixtures' fake judge answers the
 * decider, as each test scripts it (`judge.next`), and the faux model picks
 * the lines (`Call.replies`); the decider itself is tested in
 * `decider.test.ts`.
 *
 * Each test writes in a repository of its own (`writableRepo`), which holds
 * the subject's file; the session indexes it at start.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect } from "vitest";

import { HEADER } from "../extensions/rbtr/annotate.js";
import { type ToolEnd, test, textOf } from "./session.fixtures.js";

/** The lines of the note on *end*'s result, or null when it has none. */
function note(end: ToolEnd): string[] | null {
  const text = textOf(end.result);
  const at = text.indexOf(HEADER);
  return at === -1
    ? null
    : text
        .slice(at + HEADER.length)
        .trim()
        .split("\n");
}

describe("in a repository of the test's own", () => {
  test.override("cwd", ({ writableRepo }) => writableRepo);

  test("write: code worth searching gets the code its picked lines find, outside the written file", async ({
    corpus,
    writableRepo,
    judge,
    piReady: pi,
  }) => {
    judge.next = { probability: 1 };
    const { subject } = corpus;
    const source = readFileSync(join(writableRepo, subject.file), "utf8");
    const definition = source.slice(source.indexOf(`def ${subject.name}(`)).split("\n\n\n")[0];
    const copy = definition.replace(`def ${subject.name}(`, `def ${subject.name}_copy(`);
    const [end] = await pi.run({
      name: "write",
      args: { path: "copy.py", content: `${copy}\n` },
      replies: [definition],
    });
    expect(end.isError).toBe(false);
    expect(note(end)).toContainEqual(
      expect.stringMatching(new RegExp(`^similar: ${subject.file}:\\d+ function ${subject.name}$`)),
    );
  });

  test.for<[string, number, string[]]>([
    ["code the decider says is not worth searching gets none", 0, []],
    ["code the model picks no lines from gets none", 1, [""]],
  ])("write: %s", async ([, probability, replies], { judge, piReady: pi }) => {
    judge.next = { probability };
    const [end] = await pi.run({ name: "write", args: { path: "notes.py", content: "x = 1\n" }, replies });
    expect(end.isError).toBe(false);
    expect(note(end)).toBeNull();
    expect(pi.faux.getPendingResponseCount()).toBe(0);
  });

  test("edit: a failed edit asks no model and gets none", async ({ piReady: pi }) => {
    const [end] = await pi.run({ name: "edit", args: { path: "missing.py", edits: [{ oldText: "a", newText: "b" }] } });
    expect(end.isError).toBe(true);
    expect(note(end)).toBeNull();
  });
});
