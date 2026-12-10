/**
 * Settings for the rbtr extension.
 *
 * Config files (project overrides global):
 * - ~/.pi/agent/pi-rbtr.json
 * - <cwd>/.pi/pi-rbtr.json, read only when pi trusts the project
 *
 * A file under the old name, `rbtr-index.json`, is not read; a problem asks
 * for it to be renamed.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { getAgentDir } from "@earendil-works/pi-coding-agent";

/** A model in pi's catalog, as `provider/id`. */
export type ModelName = `${string}/${string}`;

/** Who answers pi-rbtr's yes-or-no questions: a chat model, the session's unless named, or a named decision model. */
export type Decider = { kind: "llm"; model?: ModelName } | { kind: "classifier"; model: ModelName };

export interface RbtrIndexSettings {
  command: string;
  autoIndex: boolean;
  /** Append index facts to `bash` searches and large-file reads. */
  annotate: boolean;
  /** Ask whether messages or edits between turns give feedback worth noticing. */
  captureOpinions: boolean;
  decider: Decider;
}

export const DEFAULTS: RbtrIndexSettings = {
  command: "rbtr",
  autoIndex: true,
  annotate: true,
  captureOpinions: true,
  decider: { kind: "llm" },
};

const CONFIG_FILENAME = "pi-rbtr.json";
const OLD_CONFIG_FILENAME = "rbtr-index.json";

/** A settings file as read: every setting but `decider` as the file has it, `decider` still to parse. */
type SettingsFile = Partial<Omit<RbtrIndexSettings, "decider">> & { decider?: unknown };

function loadJsonFile(path: string): SettingsFile {
  if (!existsSync(path)) return {};
  try {
    return JSON.parse(readFileSync(path, "utf-8"));
  } catch {
    return {};
  }
}

/** Whether *value* is a `provider/id` model name. */
function isModelName(value: unknown): value is ModelName {
  return typeof value === "string" && /^[^/]+\/.+$/.test(value);
}

/**
 * *value*, a `decider` setting as read from JSON, as a `Decider`; the
 * default when it is absent, and the default and what is wrong with it when
 * it is malformed.
 */
export function parseDecider(value: unknown): { decider: Decider; problem?: string } {
  if (value === undefined) return { decider: DEFAULTS.decider };
  const wrong = (why: string) => ({
    decider: DEFAULTS.decider,
    problem: `${CONFIG_FILENAME}: decider ${why}; using the session's model.`,
  });
  if (typeof value !== "object" || value === null || !("kind" in value)) return wrong("is not an object with a kind");
  const model = "model" in value && isModelName(value.model) ? value.model : undefined;
  if ("model" in value && model === undefined) return wrong(`model ${JSON.stringify(value.model)} is not provider/id`);
  if (value.kind === "llm") return { decider: model === undefined ? { kind: "llm" } : { kind: "llm", model } };
  if (value.kind === "classifier") {
    return model === undefined ? wrong("classifier names no model") : { decider: { kind: "classifier", model } };
  }
  return wrong(`kind ${JSON.stringify(value.kind)} is neither llm nor classifier`);
}

/**
 * The settings for *cwd*: defaults, then the global file, then the
 * project file when *projectTrusted*; and what is wrong with them, each
 * setting that is wrong left at its default, and each file under the old
 * name with none under the new one beside it.
 */
export function loadSettings(
  cwd: string,
  projectTrusted: boolean,
): { settings: RbtrIndexSettings; problems: string[] } {
  const dirs = projectTrusted ? [getAgentDir(), join(cwd, ".pi")] : [getAgentDir()];
  const [global = {}, project = {}] = dirs.map((dir) => loadJsonFile(join(dir, CONFIG_FILENAME)));
  const { decider: rawDecider, ...rest } = { ...global, ...project };
  const { decider, problem } = parseDecider(rawDecider);
  const renames = dirs
    .filter((dir) => existsSync(join(dir, OLD_CONFIG_FILENAME)) && !existsSync(join(dir, CONFIG_FILENAME)))
    .map((dir) => `${join(dir, OLD_CONFIG_FILENAME)} is no longer read; rename it to ${CONFIG_FILENAME}.`);

  return { settings: { ...DEFAULTS, ...rest, decider }, problems: [...renames, ...(problem ? [problem] : [])] };
}

export function saveProjectSettings(cwd: string, settings: Partial<RbtrIndexSettings>): void {
  const projectDir = join(cwd, ".pi");
  const projectPath = join(projectDir, CONFIG_FILENAME);

  const existing = loadJsonFile(projectPath);
  const merged = { ...existing, ...settings };

  mkdirSync(projectDir, { recursive: true });
  writeFileSync(projectPath, `${JSON.stringify(merged, null, 2)}\n`, "utf-8");
}
