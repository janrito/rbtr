/**
 * Tests for `similarFacts`: which of a search's hits a note after a write
 * shows. The index holds the written file as it was before the write, so a
 * hit there that the written code names is its old version; which hits a
 * search returns is search's, tested through sessions in
 * `session-writes.test.ts`.
 */

import { describe, expect, test } from "vitest";

import type { SearchHitOut, SearchResponse } from "../extensions/rbtr/generated/protocol.js";
import { similarFacts } from "../extensions/rbtr/post-write.js";

/** A search hit for function *name* at *path*. */
function hit(name: string, path: string): SearchHitOut {
  return {
    id: `${path}:${name}`,
    name,
    kind: "function",
    file_paths: [path],
    preview: { text: `def ${name}():`, clipped: false, total_lines: 1 },
    line_start: 1,
    line_end: 2,
    score: 1,
  };
}

const response: SearchResponse = {
  kind: "search",
  results: [hit("total", "app/money.py"), hit("subtotal", "app/money.py"), hit("total", "app/cart.py")],
  resolved: null,
};

describe("similarFacts", () => {
  test.for<[string, string, string[]]>([
    [
      "a copy under another name keeps the original, in the written file",
      "def total_with_tax(items):\n    return sum(items) * 1.2\n",
      ["app/money.py:1 function total", "app/money.py:1 function subtotal", "app/cart.py:1 function total"],
    ],
    [
      "a rewrite drops its own old version, and keeps the same name in another file",
      "def total(items):\n    return sum(items)\n",
      ["app/money.py:1 function subtotal", "app/cart.py:1 function total"],
    ],
  ])("%s", ([, code, expected]) => {
    expect(similarFacts(response, "app/money.py", code)).toEqual(expected.map((line) => `similar: ${line}`));
  });
});
