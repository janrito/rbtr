/**
 * Tests for the decider: which model the `decider` setting asks, how each
 * kind of model's answer becomes yes or no, when there is no decision, and
 * how the setting is read. The models are pi's own registry over fakes: the
 * session's model and a named one are pi-ai's faux chat models, and a
 * decision model is a provider pi-ai's `createProvider` makes, with a
 * `classify` that answers as each test scripts it.
 */

import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  type ClassifierContext,
  type ClassifierModel,
  type ClassifierResult,
  createProvider,
  type FauxProviderHandle,
  fauxAssistantMessage,
  fauxProvider,
  type JsonObject,
} from "@earendil-works/pi-ai";
import { ModelRegistry, ModelRuntime } from "@earendil-works/pi-coding-agent";
import { test as base, beforeEach, describe, expect, vi } from "vitest";

import { DECIDE_TIMEOUT_MS, decide, onceEach, STATE_STRING_LIMIT } from "../extensions/rbtr/decider.js";
import { type Decider, loadSettings, parseDecider } from "../extensions/rbtr/settings.js";

const question = { instructions: "Is it worth it?", yes: "it is", no: "it is not" };

/** How the fake decision model answers: a probability of yes, an error, or no answer before an abort. */
type Judgement = { probability: number } | "error" | "silent";

const test = base.extend<{
  session: FauxProviderHandle;
  named: FauxProviderHandle;
  judgement: { next: Judgement; asked: ClassifierContext[]; aborted: boolean };
  registry: ModelRegistry;
  reports: string[];
}>({
  session: async ({ task: _ }, use) => use(fauxProvider({ provider: "session", models: [{ id: "chat" }] })),
  named: async ({ task: _ }, use) => use(fauxProvider({ provider: "named", models: [{ id: "chat" }] })),
  judgement: async ({ task: _ }, use) => use({ next: { probability: 1 }, asked: [], aborted: false }),
  registry: async ({ session, named, judgement }, use) => {
    const dir = mkdtempSync(join(tmpdir(), "rbtr-decider-"));
    const runtime = await ModelRuntime.create({
      authPath: join(dir, "auth.json"),
      modelsPath: join(dir, "models.json"),
    });
    runtime.registerNativeProvider(session.provider);
    runtime.registerNativeProvider(named.provider);
    const judge: ClassifierModel<"judge-api"> = {
      id: "judge",
      name: "judge",
      api: "judge-api",
      provider: "judges",
      baseUrl: "",
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      type: "classifier",
      contextWindow: 100_000,
    };
    runtime.registerNativeProvider(
      createProvider({
        id: "judges",
        auth: { apiKey: { name: "Judges", resolve: async () => ({ auth: {} }) } },
        models: [judge],
        classifiers: {
          "judge-api": {
            classify: async (model, context, options): Promise<ClassifierResult> => {
              judgement.asked.push(context);
              const result = { api: model.api, provider: model.provider, model: model.id, timestamp: Date.now() };
              if (judgement.next === "error") return { ...result, answers: {}, stopReason: "error" };
              if (judgement.next === "silent") {
                await new Promise<void>((resolve) => options?.signal?.addEventListener("abort", () => resolve()));
                judgement.aborted = true;
                return { ...result, answers: {}, stopReason: "aborted" };
              }
              const answer = { type: "bool" as const, probability: judgement.next.probability };
              return { ...result, answers: { answer }, stopReason: "stop" };
            },
          },
        },
      }),
    );
    await use(new ModelRegistry(runtime));
  },
  reports: async ({ task: _ }, use) => use([]),
});

const state: JsonObject = { code: "def f(): pass" };
const classifier: Decider = { kind: "classifier", model: "judges/judge" };

describe("with a decision model", () => {
  test.for<[string, number, boolean]>([
    ["a probability at or above the threshold is yes", 0.7, true],
    ["one under it is no", 0.3, false],
  ])("%s", async ([, probability, yes], { registry, judgement, reports }) => {
    judgement.next = { probability };
    const decision = await decide(registry, classifier, undefined, question, state, (m) => reports.push(m));
    expect(decision).toMatchObject({ yes, probability });
    expect(judgement.asked).toEqual([
      {
        state,
        questions: {
          answer: { type: "bool", instructions: "Is it worth it?", criteria: { true: "it is", false: "it is not" } },
        },
      },
    ]);
    expect(reports).toEqual([]);
  });

  test("an error is no decision", async ({ registry, judgement }) => {
    judgement.next = "error";
    expect(await decide(registry, classifier, undefined, question, state, () => {})).toBeNull();
  });

  test("a model slower than the time limit is no decision, and its call is aborted", {
    timeout: DECIDE_TIMEOUT_MS + 5_000,
  }, async ({ registry, judgement }) => {
    judgement.next = "silent";
    expect(await decide(registry, classifier, undefined, question, state, () => {})).toBeNull();
    expect(judgement.aborted).toBe(true);
  });

  test("a model not in the catalog is no decision, reported once for two calls", async ({ registry, reports }) => {
    const report = onceEach((message) => reports.push(message));
    const missing: Decider = { kind: "classifier", model: "judges/none" };
    expect(await decide(registry, missing, undefined, question, state, report)).toBeNull();
    expect(await decide(registry, missing, undefined, question, state, report)).toBeNull();
    expect(reports).toEqual(["rbtr: the decider's model judges/none is not a decision model in pi's catalog."]);
  });

  test("a long string in the state is cut", async ({ registry, judgement }) => {
    await decide(registry, classifier, undefined, question, { diff: "x".repeat(STATE_STRING_LIMIT + 1) }, () => {});
    expect(judgement.asked[0].state).toEqual({ diff: "x".repeat(STATE_STRING_LIMIT) });
  });
});

describe("with a chat model", () => {
  test.for<[string, string, boolean | null]>([
    ["yes is yes", "Yes.", true],
    ["no is no", "no", false],
    ["anything else is no decision", "maybe", null],
  ])("%s, from the model the setting names", async ([, reply, expected], { registry, named, session }) => {
    named.setResponses([fauxAssistantMessage(reply)]);
    const decision = await decide(
      registry,
      { kind: "llm", model: "named/chat" },
      session.getModel(),
      question,
      state,
      () => {},
    );
    expect(decision?.yes ?? null).toBe(expected);
    expect(session.state.callCount).toBe(0);
  });

  test("with no model named, the session's model answers", async ({ registry, session }) => {
    session.setResponses([fauxAssistantMessage("yes")]);
    const decision = await decide(registry, { kind: "llm" }, session.getModel(), question, state, () => {});
    expect(decision?.yes).toBe(true);
  });

  test("a named model not in the catalog is no decision, and reported", async ({ registry, session, reports }) => {
    const decider: Decider = { kind: "llm", model: "named/none" };
    expect(await decide(registry, decider, session.getModel(), question, state, (m) => reports.push(m))).toBeNull();
    expect(reports).toEqual(["rbtr: the decider's model named/none is not in pi's catalog."]);
  });
});

describe("the decider setting", () => {
  // The settings files read are the test's own, not the user's.
  beforeEach(() => {
    vi.stubEnv("PI_CODING_AGENT_DIR", mkdtempSync(join(tmpdir(), "rbtr-agent-")));
    return () => vi.unstubAllEnvs();
  });

  test.for<[string, unknown, Decider, boolean]>([
    ["absent is the session's model", undefined, { kind: "llm" }, false],
    ["a named chat model", { kind: "llm", model: "a/b" }, { kind: "llm", model: "a/b" }, false],
    ["a named decision model", { kind: "classifier", model: "a/b" }, { kind: "classifier", model: "a/b" }, false],
    ["a string is malformed", "llm", { kind: "llm" }, true],
    ["an unknown kind is malformed", { kind: "none" }, { kind: "llm" }, true],
    ["a decision model with no model is malformed", { kind: "classifier" }, { kind: "llm" }, true],
    ["a model not provider/id is malformed", { kind: "llm", model: "gpt" }, { kind: "llm" }, true],
  ])("%s", ([, value, decider, problem]) => {
    const parsed = parseDecider(value);
    expect(parsed.decider).toEqual(decider);
    expect(parsed.problem !== undefined).toBe(problem);
  });

  test("a malformed setting in the project file is reported, and the others are read", () => {
    const cwd = mkdtempSync(join(tmpdir(), "rbtr-settings-"));
    mkdirSync(join(cwd, ".pi"));
    writeFileSync(join(cwd, ".pi", "pi-rbtr.json"), JSON.stringify({ autoIndex: false, decider: { kind: "none" } }));
    const { settings, problems } = loadSettings(cwd, true);
    expect(settings).toMatchObject({ autoIndex: false, decider: { kind: "llm" } });
    expect(problems).toHaveLength(1);
  });

  test.for<[string, string[], boolean, RegExp[]]>([
    [
      "a file under the old name alone is not read, and is reported",
      ["rbtr-index.json"],
      true,
      [/rename it to pi-rbtr\.json/],
    ],
    ["a file under the old name beside the new one is ignored", ["rbtr-index.json", "pi-rbtr.json"], true, []],
  ])("%s", ([, files, autoIndex, expected]) => {
    const cwd = mkdtempSync(join(tmpdir(), "rbtr-settings-"));
    mkdirSync(join(cwd, ".pi"));
    for (const file of files) {
      const autoIndex = file === "pi-rbtr.json";
      writeFileSync(join(cwd, ".pi", file), JSON.stringify({ autoIndex }));
    }
    const { settings, problems } = loadSettings(cwd, true);
    expect(settings.autoIndex).toBe(autoIndex);
    expect(problems).toHaveLength(expected.length);
    for (const [i, pattern] of expected.entries()) expect(problems[i]).toMatch(pattern);
  });
});
