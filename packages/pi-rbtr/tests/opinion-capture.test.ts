/**
 * Opinion capture: the decider judges each message the user writes after
 * the agent has replied, and one it judges feedback on the agent's work
 * leaves the agent a hint, which the model reads and the TUI does not
 * show. The decider is the fixtures' fake judge.
 */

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

describe("with opinion capture disabled in project settings", () => {
  test.override("cwd", ({ writableRepo }) => writableRepo);
  test.override({ projectSettings: { captureOpinions: false } });

  test("the message is not sent to the decider", async ({ judge, pi }) => {
    await pi.start();
    await pi.run();
    judge.next = { probability: 1 };

    await pi.run();

    expect(judge.asked).toEqual([]);
    expect(hints(pi)).toEqual([]);
  });
});
