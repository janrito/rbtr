/**
 * Feedback on the agent's work: the question the decider is asked about
 * each of the user's messages, and the hint the agent gets when the answer
 * is yes. The agent, not pi-rbtr, decides whether the feedback holds an
 * opinion worth recording with `rbtr_opinion`.
 */

import type { SessionEntry } from "@earendil-works/pi-coding-agent";

import { type Question, replyText } from "./decider.js";

/** Whether the user's `message`, written after the agent's `last_reply`, gives feedback on its work. */
export const FEEDBACK: Question = {
  instructions:
    "The user wrote `message` after the coding agent's `last_reply`. Does `message` give feedback on, or correct, the agent's work or the way it wrote code?",
  yes: "An objection, a correction, a stated preference, or a request to change how something was done",
  no: "A new request, a question, a report of a bug in behaviour, or approval",
};

/** The custom type of the hint, a message the model reads and the TUI does not show. */
export const HINT_TYPE = "rbtr-feedback-hint";

/** What the agent is told when the user's message reads as feedback on its work. */
export const HINT =
  "The user's last message reads as feedback on your work. If it states a preference about code that holds beyond this task, record it with rbtr_opinion (origin `feedback`, or `review` when you are reviewing code) and say so in one line; otherwise carry on and say nothing about it.";

/** The text of the agent's last reply on *branch*, or `undefined` before it has replied. */
export function lastReply(branch: readonly SessionEntry[]): string | undefined {
  for (const entry of branch.toReversed()) {
    if (entry.type === "message" && entry.message.role === "assistant") return replyText(entry.message);
  }
  return undefined;
}
