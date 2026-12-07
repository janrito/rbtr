/**
 * Yes-or-no decisions pi-rbtr asks a model to make about the session:
 * whether a write is worth searching for similar code, for one.
 *
 * Each feature asks its own question about its own state; the `decider`
 * setting chooses which model answers. A chat model answers in a word,
 * through `streamSimple`; a decision model answers with a probability,
 * through `classify`. No decision, from a missing model, an error or the
 * time limit, is `null`, and the feature does nothing. A model the setting
 * names that cannot be called is reported, through *report*.
 */

import type { AssistantMessage, JsonObject, JsonValue, Model, Usage } from "@earendil-works/pi-ai";
import type { ModelRegistry } from "@earendil-works/pi-coding-agent";

import type { Decider } from "./settings.js";

/** How long a decision may take before the feature asking goes on without one. */
export const DECIDE_TIMEOUT_MS = 5_000;

/** A decision model's probability at or above which its answer is yes. */
export const YES_FROM = 0.5;

/** The longest a string in a decision's state is sent; a longer one is cut. */
export const STATE_STRING_LIMIT = 16_000;

/** A yes-or-no question about a JSON state: what to judge, and what each answer means. */
export interface Question {
  instructions: string;
  yes: string;
  no: string;
}

/** A model's answer: yes or no, how likely yes is, and what the call cost. */
export interface Decision {
  yes: boolean;
  probability: number;
  usage?: Usage;
}

/** The model calls and lookups a decision needs, as `ctx.modelRegistry` provides them. */
export type DeciderModels = Pick<
  ModelRegistry,
  "find" | "findOfType" | "getAvailableOfType" | "streamSimple" | "classify"
>;

/** Says that a model the `decider` setting names cannot be called. */
export type Report = (message: string) => void;

/** A `Report` that passes each message on to *notify* once, however often it is reported. */
export function onceEach(notify: (message: string) => void): Report {
  const told = new Set<string>();
  return (message) => {
    if (told.has(message)) return;
    told.add(message);
    notify(message);
  };
}

/** The model named `provider/id`, split at its first `/`. */
function split(name: string): { provider: string; id: string } {
  const at = name.indexOf("/");
  return { provider: name.slice(0, at), id: name.slice(at + 1) };
}

/** Whether pi can call *model*: its provider has working credentials. */
async function callable(
  models: DeciderModels,
  type: "chat" | "classifier",
  provider: string,
  id: string,
): Promise<boolean> {
  return (await models.getAvailableOfType(type, provider)).some((model) => model.id === id);
}

/**
 * The chat model pi-rbtr's model calls use: the one the `llm` decider
 * names, else the session's. A named one that cannot be called is
 * reported, and there is none.
 */
export async function chatModel(
  models: DeciderModels,
  decider: Decider,
  sessionModel: Model<string> | undefined,
  report: Report,
): Promise<Model<string> | undefined> {
  if (decider.kind !== "llm" || decider.model === undefined) return sessionModel;
  const { provider, id } = split(decider.model);
  const model = models.find(provider, id);
  if (model === undefined || !(await callable(models, "chat", provider, id))) {
    report(
      `rbtr: the decider's model ${decider.model} ${model === undefined ? "is not in pi's catalog" : "has no credentials"}.`,
    );
    return undefined;
  }
  return model;
}

/** The text of an assistant message, its text parts joined. */
export function replyText(message: AssistantMessage): string {
  return message.content.map((part) => (part.type === "text" ? part.text : "")).join("");
}

/** Whether *value* is a JSON array; `Array.isArray` does not narrow a read-only one. */
function isList(value: JsonValue): value is readonly JsonValue[] {
  return Array.isArray(value);
}

/** *value* with every string longer than `STATE_STRING_LIMIT` cut to it. */
function cut(value: JsonValue): JsonValue {
  if (typeof value === "string") return value.slice(0, STATE_STRING_LIMIT);
  if (value === null || typeof value !== "object") return value;
  return isList(value) ? value.map(cut) : cutObject(value);
}

function cutObject(value: JsonObject): JsonObject {
  return Object.fromEntries(Object.entries(value).map(([key, inner]) => [key, cut(inner)]));
}

/**
 * Ask *question* about *state* of the model *decider* names, within
 * `DECIDE_TIMEOUT_MS` or until *signal* aborts. `null` when there is no
 * model, or the call fails, runs out of time or gives an answer that is
 * neither yes nor no. Never throws.
 */
export async function decide(
  models: DeciderModels,
  decider: Decider,
  sessionModel: Model<string> | undefined,
  question: Question,
  state: JsonObject,
  report: Report,
  signal?: AbortSignal,
): Promise<Decision | null> {
  const limit = AbortSignal.timeout(DECIDE_TIMEOUT_MS);
  const within = signal ? AbortSignal.any([signal, limit]) : limit;
  const sent = cutObject(state);
  try {
    if (decider.kind === "classifier") {
      const { provider, id } = split(decider.model);
      const model = models.findOfType("classifier", provider, id);
      if (model === undefined || !(await callable(models, "classifier", provider, id))) {
        report(
          `rbtr: the decider's model ${decider.model} ${model === undefined ? "is not a decision model in pi's catalog" : "has no credentials"}.`,
        );
        return null;
      }
      const result = await models.classify(
        model,
        {
          state: sent,
          questions: {
            answer: {
              type: "bool",
              instructions: question.instructions,
              criteria: { true: question.yes, false: question.no },
            },
          },
        },
        { signal: within },
      );
      const answer = result.answers.answer;
      if (result.stopReason !== "stop" || answer?.type !== "bool") return null;
      return { yes: answer.probability >= YES_FROM, probability: answer.probability, usage: result.usage };
    }
    const model = await chatModel(models, decider, sessionModel, report);
    if (model === undefined) return null;
    // No `reasoning`: the model answers without thinking first, in a few tokens.
    const reply = await models
      .streamSimple(
        model,
        {
          systemPrompt: "Answer with one word: yes or no.",
          messages: [
            {
              role: "user",
              content: `${question.instructions}\nYes: ${question.yes}\nNo: ${question.no}\n\n${JSON.stringify(sent)}`,
              timestamp: Date.now(),
            },
          ],
        },
        { signal: within, maxTokens: 8 },
      )
      .result();
    if (reply.stopReason !== "stop" && reply.stopReason !== "length") return null;
    const word = replyText(reply).trim().toLowerCase().split(/\W/)[0];
    if (word === "yes") return { yes: true, probability: 1, usage: reply.usage };
    if (word === "no") return { yes: false, probability: 0, usage: reply.usage };
    return null;
  } catch {
    return null;
  }
}
