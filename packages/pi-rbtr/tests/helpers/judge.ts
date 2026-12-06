/**
 * A fake decision model, `judges/judge`: a provider pi-ai's `createProvider`
 * makes, whose `classify` answers as a test scripts it. pi has no faux
 * decision model, so the tests register this one in pi's real model runtime.
 */

import {
  type ClassifierContext,
  type ClassifierModel,
  type ClassifierResult,
  createProvider,
  type Provider,
} from "@earendil-works/pi-ai";

import type { Decider } from "../../extensions/rbtr/settings.js";

/** How the judge answers: a probability of yes, an error, or no answer until it is aborted. */
export type Judgement = { probability: number } | "error" | "silent";

/** The judge's script and what it saw: its next answer, each context it was asked, and whether a call was aborted. */
export interface Judge {
  next: Judgement | ((context: ClassifierContext) => Judgement);
  asked: ClassifierContext[];
  aborted: boolean;
}

/** The `decider` setting that names the judge. */
export const JUDGE: Decider = { kind: "classifier", model: "judges/judge" };

/** A judge that answers no until a test says otherwise. */
export function judge(): Judge {
  return { next: { probability: 0 }, asked: [], aborted: false };
}

/** The provider serving *script*'s judge, keyless, to register in a model runtime. */
export function judgeProvider(script: Judge): Provider {
  const model: ClassifierModel<"judge-api"> = {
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
  return createProvider({
    id: "judges",
    auth: { apiKey: { name: "Judges", resolve: async () => ({ auth: {} }) } },
    models: [model],
    classifiers: {
      "judge-api": {
        classify: async (asked, context, options): Promise<ClassifierResult> => {
          script.asked.push(context);
          const next = typeof script.next === "function" ? script.next(context) : script.next;
          const result = { api: asked.api, provider: asked.provider, model: asked.id, timestamp: Date.now() };
          if (next === "error") return { ...result, answers: {}, stopReason: "error" };
          if (next === "silent") {
            await new Promise<void>((resolve) => options?.signal?.addEventListener("abort", () => resolve()));
            script.aborted = true;
            return { ...result, answers: {}, stopReason: "aborted" };
          }
          const answer = { type: "bool" as const, probability: next.probability };
          return { ...result, answers: { answer }, stopReason: "stop" };
        },
      },
    },
  });
}
