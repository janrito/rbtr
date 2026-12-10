import { constants } from "node:fs";
import { open, realpath } from "node:fs/promises";
import { join } from "node:path";

import { type ExtensionAPI, generateUnifiedPatch } from "@earendil-works/pi-coding-agent";

import { STATE_STRING_LIMIT } from "./decider.js";

const WORKTREE_TIMEOUT_MS = 1_500;
const MAX_PATHS = 64;
const MAX_FILE_BYTES = 32_768;
const MAX_FILE_LINES = 1_000;
const MAX_DIFF_LINES = 80;

// null means absent; undefined means skipped or unreadable, not an empty file.
type FileText = string | null | undefined;
type Git = Pick<ExtensionAPI, "exec">;

interface ChangedPaths {
  root: string;
  head: string;
  paths: Map<string, "tracked" | "added">;
}

/** The contents differing from HEAD when the agent settled. Clean paths come from HEAD. */
export interface WorkingTree {
  root: string;
  head: string;
  files: ReadonlyMap<string, FileText>;
}

/** Find staged, unstaged and non-ignored untracked paths from the repository root. */
async function changedPaths(pi: Git, cwd: string, signal: AbortSignal): Promise<ChangedPaths | undefined> {
  const options = { cwd, signal, maxBuffer: MAX_FILE_BYTES };
  const command = ["--no-optional-locks", "-c", "core.fsmonitor=false"];
  const ref = await pi.exec("git", [...command, "rev-parse", "--show-toplevel", "HEAD"], options);
  if (ref.code !== 0) return;
  const lines = ref.stdout.trimEnd().split("\n");
  const head = lines.pop();
  if (!head || lines.length === 0) return;
  const root = lines.join("\n");
  const [tracked, untracked] = await Promise.all([
    pi.exec(
      "git",
      [
        ...command,
        "diff",
        "--name-status",
        "-z",
        "--no-renames",
        "--no-ext-diff",
        "--no-textconv",
        "--ignore-submodules=all",
        head,
        "--",
      ],
      { ...options, cwd: root },
    ),
    pi.exec("git", [...command, "ls-files", "-z", "--others", "--exclude-standard"], { ...options, cwd: root }),
  ]);
  if (tracked.code !== 0 || untracked.code !== 0) return;
  const paths: ChangedPaths["paths"] = new Map();
  const fields = tracked.stdout.split("\0");
  for (let i = 0; i + 1 < fields.length; i += 2) {
    paths.set(fields[i + 1], fields[i] === "A" ? "added" : "tracked");
  }
  for (const path of untracked.stdout.split("\0")) {
    if (path && !path.endsWith("/") && !paths.has(path)) paths.set(path, "added");
  }
  if (paths.size <= MAX_PATHS) return { root, head, paths };
}

/** Text small enough to compare without holding the UI on a large line diff. */
function boundedText(text: string): string | undefined {
  if (text.includes("\0") || text.includes("\uFFFD") || text.split("\n", MAX_FILE_LINES + 1).length > MAX_FILE_LINES) {
    return undefined;
  }
  return text;
}

/** Read one small regular file. A symlink (including in its parent path) is not followed. */
async function fileText(root: string, path: string): Promise<FileText> {
  const filename = join(root, path);
  try {
    if ((await realpath(filename)) !== filename) return undefined;
    await using file = await open(filename, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
    const stat = await file.stat();
    if (!stat.isFile() || stat.size > MAX_FILE_BYTES) return undefined;
    const bytes = Buffer.alloc(stat.size + 1);
    const { bytesRead } = await file.read(bytes, 0, bytes.length, 0);
    return bytesRead === stat.size ? boundedText(bytes.toString("utf8", 0, bytesRead)) : undefined;
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ENOENT") return null;
    return undefined;
  }
}

/** Keep a bounded, in-memory baseline; Git's staging area and objects are left alone. */
export async function workingTree(pi: Git, cwd: string): Promise<WorkingTree | undefined> {
  const signal = AbortSignal.timeout(WORKTREE_TIMEOUT_MS);
  const tree = await changedPaths(pi, cwd, signal);
  if (!tree) return;
  const { root, head, paths } = tree;
  const files = await Promise.all([...paths.keys()].map(async (path) => [path, await fileText(root, path)] as const));
  if (!signal.aborted) return { root, head, files: new Map(files) };
}

/** Bounded unified patches for changes since *before*, or empty when the trees cannot be compared. */
export async function workingTreeDiff(
  pi: Git,
  cwd: string,
  before: WorkingTree,
  signal?: AbortSignal,
): Promise<string> {
  const deadline = AbortSignal.timeout(WORKTREE_TIMEOUT_MS);
  const within = signal ? AbortSignal.any([signal, deadline]) : deadline;
  const tree = await changedPaths(pi, cwd, within);
  if (!tree || tree.root !== before.root || tree.head !== before.head) return "";

  let diff = "";
  let lineCount = 0;
  for (const path of new Set([...before.files.keys(), ...tree.paths.keys()])) {
    if (within.aborted) return "";
    const now = await fileText(tree.root, path);
    let old: FileText = before.files.get(path);
    if (!before.files.has(path)) {
      if (tree.paths.get(path) === "added") old = null;
      else {
        const blob = await pi.exec("git", ["cat-file", "blob", `${tree.head}:${path}`], {
          cwd: tree.root,
          signal: within,
          maxBuffer: MAX_FILE_BYTES,
        });
        if (blob.code === 0) old = boundedText(blob.stdout);
      }
    }
    if (old === undefined || now === undefined || (old ?? "") === (now ?? "")) continue;
    const patch = generateUnifiedPatch(path, old ?? "", now ?? "");
    diff += patch;
    lineCount += patch.split("\n").length - 1;
    if (lineCount > MAX_DIFF_LINES || diff.length > STATE_STRING_LIMIT) {
      const clipped = "\n… (diff clipped)";
      return (
        diff
          .split("\n", MAX_DIFF_LINES - 1)
          .join("\n")
          .slice(0, STATE_STRING_LIMIT - clipped.length) + clipped
      );
    }
  }
  return within.aborted ? "" : diff.replace(/\n$/, "");
}
