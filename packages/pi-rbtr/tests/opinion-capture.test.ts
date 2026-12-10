/**
 * Opinion capture: the decider judges the user's message and edits between
 * turns separately. Feedback leaves the agent a hint the TUI does not show.
 * The decider is the fixtures' fake judge.
 */

import { appendFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { CustomMessageEntry, SessionEntry } from "@earendil-works/pi-coding-agent";
import { describe, expect } from "vitest";

import { HINT, HINT_TYPE } from "../extensions/rbtr/feedback.js";
import { type PiSession, test } from "./session.fixtures.js";

/** The hints on the session's branch. */
function hints(pi: PiSession): CustomMessageEntry[] {
  return pi.runtime.session.sessionManager
    .getBranch()
    .filter(
      (entry: SessionEntry): entry is CustomMessageEntry =>
        entry.type === "custom_message" && entry.customType === HINT_TYPE,
    );
}

test("a first message is not judged: there is no reply to give feedback on", async ({ judge, pi }) => {
  await pi.start();
  await pi.run();
  expect(judge.asked).toEqual([]);
  expect(hints(pi)).toEqual([]);
});

test("a message judged feedback leaves the agent a hidden hint", async ({ judge, pi }) => {
  await pi.start();
  await pi.run();
  judge.next = { probability: 0.9 };
  await pi.run();
  expect(judge.asked.map((context) => context.state)).toEqual([{ message: "go", last_reply: "done" }]);
  expect(hints(pi).map(({ content, display }) => ({ content, display }))).toEqual([{ content: HINT, display: false }]);
});

test("a message judged not feedback leaves nothing", async ({ judge, pi }) => {
  await pi.start();
  await pi.run();
  judge.next = { probability: 0.2 };
  await pi.run();
  expect(judge.asked).toHaveLength(1);
  expect(hints(pi)).toEqual([]);
});

describe("in a writable repository", () => {
  test.override("cwd", ({ writableRepo }) => writableRepo);

  test("changes between turns reach the decider and, on yes, the agent", async ({
    corpus,
    judge,
    pi,
    writableRepo,
  }) => {
    const note = "note.py";
    await pi.start();
    await pi.run({ name: "write", args: { path: note, content: "value = 1\n" } });
    judge.asked.length = 0;

    writeFileSync(join(writableRepo, note), "value = 2\n");
    appendFileSync(join(writableRepo, corpus.subject.file), "\n# Added between turns.\n");
    judge.next = ({ state }) => ({ probability: state?.diff === undefined ? 0 : 1 });
    await pi.run();

    const expected = `--- note.py
+++ note.py
@@ -1,1 +1,1 @@
-value = 1
+value = 2`;
    const edits = judge.asked.map(({ state }) => state?.diff).filter((diff) => diff !== undefined);
    expect(edits).toEqual([expect.stringContaining(expected)]);
    expect(edits[0]).toContain("+# Added between turns.");
    expect(hints(pi)).toEqual([
      expect.objectContaining({ content: expect.stringContaining(expected), display: false }),
    ]);
  });

  test("message feedback does not show a diff judged unrelated", async ({ judge, pi, writableRepo }) => {
    await pi.start();
    await pi.run();
    writeFileSync(join(writableRepo, "notes.py"), "value = 1\n");
    judge.next = ({ state }) => ({ probability: state?.diff === undefined ? 1 : 0 });

    await pi.run();

    expect(judge.asked).toHaveLength(2);
    expect(hints(pi).map(({ content }) => content)).toEqual([HINT]);
  });

  test("a long diff is clipped before it reaches either model", async ({ judge, pi, writableRepo }) => {
    await pi.start();
    await pi.run();
    const lines = Array.from({ length: 100 }, (_, i) => `value_${i} = ${i}`);
    writeFileSync(join(writableRepo, "notes.py"), `${lines.join("\n")}\n`);
    judge.next = ({ state }) => ({ probability: state?.diff === undefined ? 0 : 1 });

    await pi.run();

    const diff = judge.asked.find(({ state }) => state?.diff !== undefined)?.state?.diff;
    expect(diff).toEqual(expect.stringContaining("+value_0 = 0"));
    expect(diff).toEqual(expect.stringContaining("… (diff clipped)"));
    expect(diff).not.toContain("value_99");
    expect(hints(pi).map(({ content }) => content)).toEqual([expect.stringContaining("… (diff clipped)")]);
  });

  test("an agent's write is already in the baseline", async ({ judge, pi }) => {
    await pi.start();
    await pi.run({ name: "write", args: { path: "note.py", content: "value = 1\n" } });
    judge.asked.length = 0;

    await pi.run();

    expect(judge.asked.map(({ state }) => state)).toEqual([{ message: "go", last_reply: "done" }]);
    expect(hints(pi)).toEqual([]);
  });

  describe("with opinion capture disabled in project settings", () => {
    test.override({ projectSettings: { captureOpinions: false } });

    test("neither the message nor the working-tree edit is sent to the decider", async ({
      judge,
      pi,
      writableRepo,
    }) => {
      await pi.start();
      await pi.run();
      writeFileSync(join(writableRepo, "notes.py"), "value = 1\n");
      judge.next = { probability: 1 };

      await pi.run();

      expect(judge.asked).toEqual([]);
      expect(hints(pi)).toEqual([]);
    });
  });
});
