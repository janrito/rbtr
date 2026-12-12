/**
 * rbtr — pi extension for the rbtr structural code index.
 *
 * Gives the LLM access to rbtr's code index via registered tools.
 * Tries the ZMQ daemon first; falls back to shelling the CLI on
 * transport errors.  Protocol types come from the generated
 * `./generated/protocol.ts` — Python is the source of truth.
 */

import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { isAbsolute, join, relative, resolve } from "node:path";

import type { Usage } from "@earendil-works/pi-ai";
import type {
  AgentToolResult,
  AgentToolUpdateCallback,
  ExtensionAPI,
  ExtensionContext,
  ToolAnnotations,
  ToolNamespace,
} from "@earendil-works/pi-coding-agent";
import {
  getSettingsListTheme,
  isBashToolResult,
  isEditToolResult,
  isReadToolResult,
  isWriteToolResult,
} from "@earendil-works/pi-coding-agent";
import { Container, type SettingItem, SettingsList } from "@earendil-works/pi-tui";
import { Type } from "typebox";

import { classifyDaemonFailure, decideStartupDecision, notificationRepo } from "./classify.js";
import type { HandledRequest, ResponseFor } from "./daemon-client.js";
import { DaemonSession, DaemonUnavailableError, type ReconcileResult } from "./daemon-session.js";
import {
  errorReply,
  PROBE_TIMEOUT_MS,
  type ResolvedCommand,
  resolveCommand,
  runRbtrJson,
  statusReport,
} from "./exec.js";
import { Footer } from "./footer.js";
import type {
  ChangedSymbolsResponse,
  ErrorResponse,
  FindRefsResponse,
  GcMode,
  GcResponse,
  ListSymbolsResponse,
  OpinionListResponse,
  OpinionRecordResponse,
  OpinionRetractResponse,
  OpinionState,
  Origin,
  ProgressNotification,
  ReadSymbolResponse,
  Response,
  SearchRequest,
  SearchResponse,
  StatusResponse,
  UnwatchResponse,
  WatchResponse,
  WatchSetResponse,
} from "./generated/protocol.js";
import { RbtrReplyError } from "./reply-error.js";

const require = createRequire(import.meta.url);
const { version: EXTENSION_VERSION } = require("../../package.json") as { version: string };

/**
 * How long a CLI fallback may take for a read tool.
 *
 * Must exceed the CLI client's own wait budget: the daemon it
 * talks to may be indexing, and killing the process at a shorter
 * deadline means the waiting the client would have done never
 * happens.
 */
const READ_CLI_TIMEOUT_MS = 150_000;

/** How long a status asked of the CLI may take, as long as starting or stopping the daemon. */
const STATUS_CLI_TIMEOUT_MS = 15_000;

/** How long a read waits for a build of what it asks for before giving rbtr's "in progress" reply. */
const BUILD_WAIT_MS = 30_000;

/** A read's partial result while it waits for a build: the build's phase, once one is reported. */
function waitingFor(progress: ProgressNotification | null): AgentToolResult<unknown> {
  const text =
    progress === null
      ? "waiting for the build"
      : `waiting for the build: ${progress.phase} ${progress.current}/${progress.total}`;
  return { content: [{ type: "text", text }], details: { waiting: progress } };
}

/** How often the health check looks for a daemon that died or came back. */
export const HEALTH_CHECK_MS = 30_000;

import { block, type IndexLookups, outlinedIn, readFacts, searchesOutside, searchFacts } from "./annotate.js";
import { commandRefs, prepareStringLists } from "./args.js";
import { chatModel, decide, onceEach, type Report } from "./decider.js";
import { EDIT_FEEDBACK, editHint, FEEDBACK, HINT, HINT_TYPE, lastReply } from "./feedback.js";
import { modelText, OUTLINE_EXCLUDES, SEARCH_PREVIEW_LINES } from "./model-text.js";
import { replySchema } from "./output-schema.js";
import { pickQuery, similarFacts, totalUsage, WORTH_SEARCHING, WRITE_NOTE_MS, writtenCode } from "./post-write.js";
import {
  footerLabel,
  formatElapsed,
  renderChangedSymbolsCall,
  renderChangedSymbolsResult,
  renderFindRefsCall,
  renderFindRefsResult,
  renderIndexCall,
  renderIndexResult,
  renderListSymbolsCall,
  renderListSymbolsResult,
  renderOpinionCall,
  renderOpinionResult,
  renderReadSymbolCall,
  renderReadSymbolResult,
  renderSearchCall,
  renderSearchResult,
  renderStatusCall,
  renderStatusResult,
  statusFooter,
} from "./render.js";
import { DEFAULTS, loadSettings, type RbtrIndexSettings, saveProjectSettings } from "./settings.js";
import { LOADER, ON_REQUEST, withOnRequest } from "./tool-set.js";
import { type WorkingTree, workingTree, workingTreeDiff } from "./worktree.js";

type ToolReturn = AgentToolResult<Record<string, unknown>>;

/**
 * Pack an rbtr response: its text for the model (`modelText`), the
 * response as the structured result for scripts, and the response for
 * the renderer.
 */
function toolResult(response: Response): ToolReturn {
  return {
    content: [{ type: "text", text: modelText(response) }],
    structuredContent: JSON.parse(JSON.stringify(response)),
    details: { response },
  };
}

/** The group every rbtr tool belongs to, for codemode listings and tool search. */
const NAMESPACE: ToolNamespace = {
  name: "rbtr",
  description:
    "rbtr's structural code index of this repository: search by meaning, read symbols, outlines, dependency edges, symbol diffs.",
};

// Hints with the meaning of MCP tool annotations, for permission
// extensions deciding which calls to confirm. Every rbtr tool talks
// to the local index only.
const READS: ToolAnnotations = { readOnlyHint: true, openWorldHint: false };
/** Changes what the daemon indexes; deletes no data; repeating it changes nothing more. */
const WATCHES: ToolAnnotations = {
  readOnlyHint: false,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
};
/** Writes the user's opinions; deletes none; recording one twice changes nothing more. */
const RECORDS: ToolAnnotations = {
  readOnlyHint: false,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
};
const DELETES: ToolAnnotations = {
  readOnlyHint: false,
  destructiveHint: true,
  idempotentHint: false,
  openWorldHint: false,
};

/**
 * Surface reconcile outcomes to the user.  `up_to_date` and
 * `older_client` are silent — they're the common/boring cases.
 * `started`, `restarted`, and `failed` deserve a notification so
 * the user understands what just happened (especially "newer
 * extension restarted your daemon; an in-flight build was
 * killed", which is the intended semantics of the restart path).
 */
function notifyReconcile(ctx: ExtensionContext, result: ReconcileResult): void {
  switch (result.outcome) {
    case "started":
      ctx.ui.notify(`rbtr daemon started (v${result.newVersion ?? "?"})`, "info");
      break;
    case "restarted":
      ctx.ui.notify(
        `rbtr daemon restarted: v${result.previousVersion ?? "?"} → v${result.newVersion ?? "?"}. ` +
          `Any in-flight build was killed; the watcher will re-queue it.`,
        "info",
      );
      break;
    case "failed": {
      const why = result.detail ? `: ${result.detail}` : "";
      ctx.ui.notify(`rbtr daemon start/restart failed${why}. Falling back to CLI mode.`, "warning");
      break;
    }
    case "older_client":
    case "up_to_date":
      // silent — normal operation
      break;
  }
}

export default function rbtrIndexExtension(pi: ExtensionAPI) {
  const session = new DaemonSession();
  let resolved: ResolvedCommand | null = null;
  let settings: RbtrIndexSettings = DEFAULTS;
  // Warns, once each per session, of a model the `decider` setting names that cannot be called.
  let reportDecider: Report = () => {};
  let feedbackBaseline: WorkingTree | undefined;
  // What startup found out about the CLI; "unknown" until it has.
  let cli: "unknown" | "available" | "missing" = "unknown";
  let footer: Footer | null = null;
  let healthTimer: ReturnType<typeof setInterval> | null = null;
  // The repository's root as rbtr names it, from its status and watch
  // replies (ARCHITECTURE: "The repository root comes from rbtr").
  let repoRoot: string | null = null;
  // Whether the session runs in a git repository; true until startup
  // finds that it does not.
  let inRepository = true;
  // Whether the daemon last said it was migrating; the health check then
  // asks again, in case this session missed `migration_ended`.
  let migrating = false;
  // Bumped on every session start and shutdown, so a startup that
  // finishes after its session ended changes nothing.
  let generation = 0;
  // Settles when this session's startup has decided how tools reach
  // rbtr. Never rejects.
  let startup: Promise<void> = Promise.resolve();
  // The files a read of this turn outlines. pi runs a turn's calls in
  // parallel, so no read's result is in the context while another's is
  // noted; by the next turn's start they all are.
  const outlinedThisTurn = new Set<string>();

  /** Wait for startup, unless *signal* aborts first. */
  async function untilStarted(signal: AbortSignal | undefined): Promise<void> {
    if (signal === undefined) return startup;
    signal.throwIfAborted();
    await new Promise<void>((resolve, reject) => {
      const onAbort = () => reject(signal.reason);
      signal.addEventListener("abort", onAbort, { once: true });
      void startup.then(() => {
        signal.removeEventListener("abort", onAbort);
        resolve();
      });
    });
  }

  /**
   * Wait for startup, then try the daemon path, falling back to the
   * CLI callback on transport failure.  Propagates
   * ``RbtrReplyError`` from the daemon untouched — that is an
   * actionable reply, not a transport problem.
   */
  /**
   * Send a read to the daemon. When rbtr replies that the index is building
   * what the read asks for, wait for the build to end, at most
   * `BUILD_WAIT_MS`, showing its progress through *onUpdate*, then ask once
   * more; a second such reply, or no end in time, is rbtr's reply as given.
   * The listener goes on before the request, so a build that ends between
   * the reply and the wait is not missed.
   */
  async function sendWaitingOutBuild<R extends HandledRequest>(
    request: R,
    signal: AbortSignal | undefined,
    onUpdate: AgentToolUpdateCallback | undefined,
  ): Promise<ResponseFor<R["kind"]>> {
    let waiting = false;
    let ended = false;
    let wake = () => {};
    const stop = session.onNotification((notification) => {
      // Reads reply `index_in_progress` while the daemon migrates, too.
      if (notification.kind === "migration_ended") {
        ended = true;
        wake();
      }
      if (notificationRepo(notification) !== repoRoot) return;
      if (notification.kind === "progress" && waiting) onUpdate?.(waitingFor(notification));
      if (notification.kind === "ready" || notification.kind === "index_error") {
        ended = true;
        wake();
      }
    });
    try {
      return await session.send(request, signal);
    } catch (err) {
      if (!(err instanceof RbtrReplyError) || err.code !== "index_in_progress") throw err;
      waiting = true;
      onUpdate?.(waitingFor(null));
      const buildEnded = await new Promise<boolean>((resolve, reject) => {
        if (ended) return resolve(true);
        const timer = setTimeout(() => resolve(false), BUILD_WAIT_MS);
        wake = () => {
          clearTimeout(timer);
          resolve(true);
        };
        signal?.addEventListener(
          "abort",
          () => {
            clearTimeout(timer);
            reject(signal.reason);
          },
          { once: true },
        );
      });
      if (!buildEnded) throw err;
      return await session.send(request, signal);
    } finally {
      stop();
    }
  }

  async function withFallback<T>(
    fromDaemon: () => Promise<T>,
    fromCli: () => Promise<T>,
    signal?: AbortSignal,
  ): Promise<T> {
    await untilStarted(signal);
    if (session.available) {
      try {
        return await fromDaemon();
      } catch (err) {
        if (err instanceof DaemonUnavailableError) {
          // Transport failure — fall through to CLI.
        } else {
          throw err;
        }
      }
    }
    if (!resolved || cli !== "available") {
      throw new Error("rbtr CLI not available. Install with: uv tool install rbtr");
    }
    return fromCli();
  }

  function mapDaemonError(err: unknown): ToolReturn {
    if (err instanceof RbtrReplyError) {
      return { ...toolResult({ kind: "error", code: err.code, message: err.message }), isError: true };
    }
    throw err;
  }

  async function queryIndexStatus(repo: string): Promise<StatusResponse | ErrorResponse | null> {
    const status = await indexStatus(repo);
    if (status?.kind === "status") learnRepoRoot(status);
    return status;
  }

  /** The index status of *repo*: rbtr's error when it answered with one, `null` when it did not answer. */
  async function indexStatus(repo: string): Promise<StatusResponse | ErrorResponse | null> {
    if (session.available) {
      try {
        return await session.send({ kind: "status", workspace: { kind: "current", repo_path: repo } });
      } catch (err) {
        if (err instanceof RbtrReplyError) return { kind: "error", code: err.code, message: err.message };
        // transport — fall through to CLI
      }
    }
    if (!resolved) return null;
    try {
      return await runRbtrJson(pi, resolved, ["status"], ["status"], { timeout: STATUS_CLI_TIMEOUT_MS });
    } catch (err) {
      if (err instanceof RbtrReplyError) return { kind: "error", code: err.code, message: err.message };
      return null;
    }
  }

  /** Take the repository's root from a reply: a status states it; a watch reply names it on each ref. */
  function learnRepoRoot(reply: StatusResponse | WatchSetResponse | WatchResponse): void {
    const named =
      reply.kind === "status"
        ? reply.repo_path
        : "watched" in reply
          ? reply.watched?.find((entry) => entry.repo_path)?.repo_path
          : null;
    repoRoot = named ?? repoRoot;
  }

  function lookups(cwd: string, signal: AbortSignal | undefined): IndexLookups {
    return {
      readSymbol: (symbol) => session.send({ kind: "read_symbol", repo_path: cwd, symbol }, signal),
      findRefs: (symbol) => session.send({ kind: "find_refs", repo_path: cwd, symbol }, signal),
      search: (query) =>
        session.send({ kind: "search", workspace: { kind: "current", repo_path: cwd }, query, limit: 3 }, signal),
      listSymbols: (file_path) => session.send({ kind: "list_symbols", repo_path: cwd, file_path }, signal),
    };
  }

  // Daemon only: a CLI fallback would start a process per annotated call.
  // Any failure leaves the tool's output as it was.
  pi.on("tool_result", async (event, ctx) => {
    // A call another tool made (a codemode script) returns to that tool,
    // not to the model.
    if (!settings.annotate || event.isError || event.parentToolCallId) return;
    let lines: string[] = [];
    let usage: Usage | undefined;
    try {
      await untilStarted(ctx.signal);
      if (!session.available) return;
      // Real paths, as rbtr names the root; the working directory until
      // rbtr has named it.
      const cwd = await realpath(ctx.cwd);
      const root = repoRoot ?? cwd;
      const { command, path, offset } = event.input;
      if (isBashToolResult(event) && typeof command === "string") {
        // The index knows this repository only.
        if (searchesOutside(command, cwd, root)) return;
        const output = event.content.map((part) => (part.type === "text" ? part.text : "")).join("");
        lines = await searchFacts(lookups(ctx.cwd, ctx.signal), command, output);
      } else if (isReadToolResult(event) && typeof path === "string" && offset === undefined) {
        const absolute = await realpath(resolve(cwd, path));
        const filePath = relative(root, absolute);
        if (filePath.startsWith("..") || isAbsolute(filePath)) return;
        // The model still has an outline that is in its context, or gets
        // one from another read of this turn.
        if (outlinedThisTurn.has(filePath) || outlinedIn(ctx.sessionManager.buildContextEntries(), filePath)) return;
        outlinedThisTurn.add(filePath);
        const lineCount =
          event.details?.truncation?.totalLines ?? (await readFile(absolute, "utf8")).split("\n").length;
        lines = await readFacts(lookups(ctx.cwd, ctx.signal), filePath, lineCount);
      } else if ((isWriteToolResult(event) || isEditToolResult(event)) && typeof path === "string") {
        const absolute = await realpath(resolve(cwd, path));
        const filePath = relative(root, absolute);
        if (filePath.startsWith("..") || isAbsolute(filePath)) return;
        // The write's result waits for its note; past `WRITE_NOTE_MS` it goes back without one.
        const limit = AbortSignal.timeout(WRITE_NOTE_MS);
        const signal = ctx.signal ? AbortSignal.any([ctx.signal, limit]) : limit;
        const code = writtenCode(event.input);
        if (code === null) return;
        const decision = await decide(
          ctx.modelRegistry,
          settings.decider,
          ctx.model,
          WORTH_SEARCHING,
          { path: filePath, code },
          reportDecider,
          signal,
        );
        if (!decision?.yes) return decision ? { usage: decision.usage } : undefined;
        const model = await chatModel(ctx.modelRegistry, settings.decider, ctx.model, reportDecider);
        const picked = model ? await pickQuery(ctx.modelRegistry, model, code, signal) : null;
        usage = totalUsage([decision.usage, picked?.usage]);
        if (picked !== null) {
          const hits = await session.send(
            { kind: "search", workspace: { kind: "current", repo_path: ctx.cwd }, query: picked.query, limit: 6 },
            signal,
          );
          lines = similarFacts(hits, filePath, code);
        }
      }
    } catch {
      return;
    }
    const text = block(lines);
    if (text === null) return usage ? { usage } : undefined;
    // pi drops a tool's details and structured result unless the handler returns them.
    return {
      content: [...event.content, { type: "text", text: `\n\n${text}` }],
      details: event.details,
      structuredContent: event.structuredContent,
      ...(usage ? { usage } : {}),
    };
  });

  pi.on("turn_start", () => {
    outlinedThisTurn.clear();
  });

  // Session lifecycle

  pi.on("session_start", (_event, ctx) => {
    const loaded = loadSettings(ctx.cwd, ctx.isProjectTrusted());
    settings = loaded.settings;
    for (const problem of loaded.problems) ctx.ui.notify(problem, "warning");
    reportDecider = onceEach((message) => ctx.ui.notify(message, "warning"));
    feedbackBaseline = undefined;
    repoRoot = null;
    inRepository = true;
    migrating = false;
    footer = new Footer(ctx);
    footer.setSpinner("muted", (frame) => `rbtr: ${frame} starting…`);
    const current = ++generation;
    // Startup runs in the background; tools wait for `startup` themselves.
    startup = start(ctx, () => current === generation).catch((err) => {
      if (current !== generation) return;
      footer?.setStatic("error", "rbtr: ✗ error");
      ctx.ui.notify(`rbtr failed to start: ${err instanceof Error ? err.message : String(err)}`, "error");
    });
  });

  /**
   * Find, start and probe the daemon, then index if the repository
   * has no index.  *isCurrent* turns false once the session has
   * ended; nothing past that point touches the session.
   */
  async function start(ctx: ExtensionContext, isCurrent: () => boolean): Promise<void> {
    // Finding rbtr also reads its daemon's status. Without a daemon, the
    // tools run the CLI.
    const found = await resolveCommand(pi, settings.command);
    if (!isCurrent()) return;
    if (found.kind !== "found") {
      cli = "missing";
      footer?.setStatic("error", "rbtr: cannot run");
      // Why rbtr did not run is unknown here; not being installed is the
      // likeliest cause, so the hint says so.
      ctx.ui.notify(
        found.kind === "silent"
          ? `rbtr did not answer within ${PROBE_TIMEOUT_MS / 1000} s (${found.command.description}).`
          : `rbtr could not be run (${found.command.description}: ${found.reason}). ` +
              "It may not be installed: uv tool install rbtr\n" +
              'Or set command in .pi/pi-rbtr.json to "uvx" or "uvx --from <path>"',
        "warning",
      );
      return;
    }
    resolved = found.command;
    session.useCommand(found.command, found.daemon);

    // Reconcile daemon version with the extension: start if
    // missing, restart if we're newer, yield if older.  See
    // DaemonSession.reconcile for the full rule set.
    if (resolved) {
      const { executable, baseArgs } = found.command;
      const execDaemon = async (sub: "start" | "stop"): Promise<string> => {
        const result = await pi.exec(executable, [...baseArgs, "daemon", sub], { timeout: 15_000 });
        if (result.code !== 0) {
          // Under --json rbtr prints its error on stdout; a crash leaves only stderr.
          const failure = classifyDaemonFailure(result.code, errorReply(result.stdout), result.stderr ?? "");
          throw new Error(failure.message);
        }
        return result.stdout;
      };
      const reconcileResult = await session.reconcile(EXTENSION_VERSION, {
        startDaemon: async () => {
          footer?.setSpinner("muted", (frame) => `rbtr: ${frame} starting daemon…`);
          return statusReport(await execDaemon("start"));
        },
        stopDaemon: async () => {
          footer?.setSpinner("muted", (frame) => `rbtr: ${frame} restarting daemon…`);
          await execDaemon("stop");
        },
      });
      if (!isCurrent()) return;
      notifyReconcile(ctx, reconcileResult);
    }

    if (session.available) {
      startSubscription(ctx);
    }

    healthTimer = setInterval(() => {
      void checkDaemonHealth(ctx, isCurrent);
    }, HEALTH_CHECK_MS);

    const status = await queryIndexStatus(ctx.cwd);
    if (!isCurrent()) return;
    const decision = decideStartupDecision(status, settings.autoIndex);

    cli = "available";

    if (decision.kind === "no-repo") inRepository = false;
    migrating = decision.kind === "migrating";
    // While the daemon migrates, the footer says so; its end decides on indexing.
    if (decision.kind === "indexed" || decision.kind === "no-repo" || decision.kind === "migrating") {
      const shown = statusFooter(status, session.available);
      footer?.setStatic(shown.color, shown.text);
      return;
    }

    if (decision.kind === "transient") {
      ctx.ui.notify(decision.message, "warning");
    }

    // empty or transient: index if enabled (the CLI auto-starts /
    // falls back), else leave a hint in the footer.  Startup does not
    // wait for the build: the footer reports it.
    if (decision.index) {
      void triggerIndex(ctx);
    } else if (decision.kind === "transient") {
      footer?.setStatic("muted", "rbtr: index unavailable");
    } else {
      const shown = statusFooter(status, session.available);
      footer?.setStatic(shown.color, shown.text);
    }
  }

  pi.on("session_shutdown", async () => {
    feedbackBaseline = undefined;
    generation++;
    if (healthTimer !== null) {
      clearInterval(healthTimer);
      healthTimer = null;
    }
    session.stopSubscribing();
    footer?.dispose();
    footer = null;
  });

  /**
   * Periodic health check: detect daemon death/return, update the
   * footer accordingly, and index this repository when a returned
   * daemon lacks it and autoIndex is on.  The ZMQ SUB socket auto-reconnects
   * on the transport layer; this function handles the UI gap.
   * *isCurrent* turns false once the session has ended; nothing past
   * that point touches the session.
   */
  async function checkDaemonHealth(ctx: ExtensionContext, isCurrent: () => boolean): Promise<void> {
    const transition = await session.detectTransition();
    if (!isCurrent()) return;
    switch (transition.kind) {
      case "died": {
        const shown = statusFooter(await queryIndexStatus(ctx.cwd), false);
        footer?.setStatic(shown.color, shown.text);
        break;
      }
      case "returned": {
        const status = await queryIndexStatus(ctx.cwd);
        if (!isCurrent()) return;
        const shown = statusFooter(status, true);
        footer?.setStatic(shown.color, shown.text);
        startSubscription(ctx);
        // A daemon back without this repository, as after replacing an index
        // too old to migrate, indexes it as session start does.
        const decision = decideStartupDecision(status, settings.autoIndex);
        if (decision.kind === "empty" && decision.index) void triggerIndex(ctx);
        break;
      }
      case "unchanged":
        if (migrating) await afterMigration(ctx, isCurrent);
        break;
    }
  }

  /**
   * Once the daemon's migration has ended, show the index and, with
   * autoIndex on, index this repository if it has none.
   */
  async function afterMigration(ctx: ExtensionContext, isCurrent: () => boolean): Promise<void> {
    const status = await queryIndexStatus(ctx.cwd);
    if (!isCurrent() || (status?.kind === "status" && status.state === "migrating")) return;
    migrating = false;
    const shown = statusFooter(status, true);
    footer?.setStatic(shown.color, shown.text);
    const decision = decideStartupDecision(status, settings.autoIndex);
    if (decision.kind === "empty" && decision.index) void triggerIndex(ctx);
  }

  /**
   * Subscribe to daemon notifications and drive the footer off
   * them.  Keeps only those for this session's repository, by the
   * root rbtr named in its replies (`repoRoot`), so traffic for
   * other repos the daemon watches is ignored.
   */
  function startSubscription(ctx: ExtensionContext): void {
    let buildStartedAt: number | null = null;
    const subscribedIn = generation;

    const elapsedSuffix = (): string => {
      if (buildStartedAt === null) return "";
      return ` · ${formatElapsed(Math.floor((Date.now() - buildStartedAt) / 1000))}`;
    };

    try {
      session.subscribe((notification) => {
        if (!footer) return;
        // A gc or a migration covers every repo the daemon watches, so its notifications name none.
        if (notification.kind === "progress" && notificationRepo(notification) === null) {
          const { current, total } = notification;
          if (notification.work.kind === "migrate") migrating = true;
          const doing = notification.work.kind === "migrate" ? "migrating index files" : "collecting";
          footer.setSpinner("muted", (frame) =>
            total > 0 ? `rbtr: ${frame} ${doing} ${current}/${total}…` : `rbtr: ${frame} ${doing}…`,
          );
          return;
        }
        if (notification.kind === "migration_ended") {
          void afterMigration(ctx, () => subscribedIn === generation);
          return;
        }
        if (notification.kind === "gc_ended") {
          void queryIndexStatus(ctx.cwd).then((status) => {
            const shown = statusFooter(status, true);
            footer?.setStatic(shown.color, shown.text);
          });
          return;
        }
        if (notificationRepo(notification) !== repoRoot) return;
        switch (notification.kind) {
          case "progress": {
            const { phase, current, total } = notification;
            if (buildStartedAt === null) buildStartedAt = Date.now();
            footer.setSpinner("muted", (frame) =>
              total > 0
                ? `rbtr: ${frame} ${phase} ${current}/${total}${elapsedSuffix()}…`
                : `rbtr: ${frame} ${phase}${elapsedSuffix()}…`,
            );
            break;
          }
          case "ready":
            buildStartedAt = null;
            footer.setStatic(
              "success",
              footerLabel({ total: notification.chunks, embedded: notification.embedded }, true),
            );
            break;
          case "embed_ended":
            // An embed run that stood aside for a build, or stopped on
            // shutdown, leaves chunks unembedded and will run again —
            // only a finished one has nothing left to do.
            buildStartedAt = null;
            footer.setStatic(
              notification.outcome === "finished" ? "success" : "muted",
              footerLabel({ total: notification.chunks, embedded: notification.embedded }, true),
            );
            break;
          case "auto_rebuild":
            buildStartedAt = Date.now();
            footer.setSpinner("muted", (frame) => `rbtr: ${frame} rebuilding${elapsedSuffix()}…`);
            break;
          case "index_error":
            buildStartedAt = null;
            footer.setStatic("error", "rbtr: ✗ error");
            ctx.ui.notify(notification.message, "error");
            break;
        }
      });
    } catch {
      // PUB subscription is best-effort; a failure here doesn't
      // make the extension non-functional, just means the
      // footer won't update on its own.
    }
  }

  // pi's `rbtr` prompt section (ARCHITECTURE: "What the model reads first").
  pi.on("before_agent_start", async (event) => {
    const { sections } = event.systemPromptOptions;
    if (cli === "missing" || !inRepository) {
      delete sections.rbtr;
      return;
    }
    sections.rbtr =
      "This repository has an rbtr code index. Use the rbtr_* tools to find code by meaning, structure or name; use grep for exact strings.";
  });

  pi.on("agent_settled", async (_event, ctx) => {
    feedbackBaseline = settings.captureOpinions && inRepository ? await workingTree(pi, ctx.cwd) : undefined;
  });

  pi.on("session_tree", () => {
    feedbackBaseline = undefined;
  });

  // Judge the message and any edits made since the agent settled separately.
  // Only a yes about the edits puts their diff in the same-turn hint.
  pi.on("before_agent_start", async (event, ctx) => {
    if (!settings.captureOpinions || event.messageType !== "user") return;
    const reply = lastReply(ctx.sessionManager.getBranch());
    if (reply === undefined) return;
    const state = { message: event.prompt, last_reply: reply };
    const messageDecision = decide(
      ctx.modelRegistry,
      settings.decider,
      ctx.model,
      FEEDBACK,
      state,
      reportDecider,
      ctx.signal,
    );
    const diff = feedbackBaseline ? await workingTreeDiff(pi, ctx.cwd, feedbackBaseline, ctx.signal) : "";
    const editDecision = diff
      ? await decide(
          ctx.modelRegistry,
          settings.decider,
          ctx.model,
          EDIT_FEEDBACK,
          { ...state, diff },
          reportDecider,
          ctx.signal,
        )
      : null;
    const message = await messageDecision;
    const content = editDecision?.yes ? editHint(diff) : message?.yes ? HINT : undefined;
    if (content) return { message: { customType: HINT_TYPE, content, display: false } };
  });

  /**
   * Watch refs (daemon first, CLI fallback) and return rbtr's reply.
   *
   * The daemon replies with the watch set at once and builds in the
   * background; progress arrives via PUB notifications.  The CLI's
   * inline build replies with what it built.  A failure marks the
   * footer and propagates.
   */
  async function watchRefs(
    ctx: ExtensionContext,
    refs: readonly string[],
    signal?: AbortSignal,
  ): Promise<WatchSetResponse | WatchResponse> {
    const targetRefs = refs.length > 0 ? [...refs] : ["HEAD"];
    footer?.setSpinner("muted", (frame) => `rbtr: ${frame} indexing…`);
    try {
      const reply = await withFallback<WatchSetResponse | WatchResponse>(
        // The extension always builds the 'full' variant (the default).
        // The 'stripped' variant is benchmark-only, driven by rbtr-eval.
        () => session.send({ kind: "watch", repo_path: ctx.cwd, refs: targetRefs }, signal),
        () => {
          if (!resolved) throw new Error("rbtr CLI not available");
          return runRbtrJson(pi, resolved, ["watch", ...targetRefs], ["watch_set", "watch"], {
            signal,
            timeout: 600_000,
          });
        },
        signal,
      );
      learnRepoRoot(reply);
      return reply;
    } catch (err) {
      footer?.setStatic("error", "rbtr: indexing failed");
      throw err;
    }
  }

  /**
   * Watch refs for the session start and `/rbtr-index`, telling the user
   * if it fails while the session lasts: a build outlives its session.
   */
  async function triggerIndex(ctx: ExtensionContext, ...refs: string[]): Promise<void> {
    const current = generation;
    try {
      await watchRefs(ctx, refs);
    } catch (err) {
      if (current !== generation) return;
      ctx.ui.notify(`Indexing failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  }

  // Stop watching the given refs (daemon path, CLI fallback).  The
  // protocol takes at least one ref: unwatching nothing is a mis-shaped
  // call, and finding the stale ones is `removeStale`.  rbtr refuses HEAD.
  function unwatch(ctx: ExtensionContext, refs: [string, ...string[]], signal?: AbortSignal): Promise<UnwatchResponse> {
    return withFallback<UnwatchResponse>(
      () => session.send({ kind: "unwatch", repo_path: ctx.cwd, refs }, signal),
      () => {
        if (!resolved) throw new Error("rbtr CLI not available");
        return runRbtrJson(pi, resolved, ["unwatch", ...refs], ["unwatch"], { signal, timeout: 60_000 });
      },
      signal,
    );
  }

  /** An opinion to record: what it says, what it responded to, and what it replaces. */
  type OpinionRecord = {
    language: string;
    statement: string;
    example: string;
    origin: Origin;
    supersedes: string[];
  };

  // Recorded in the repository rbtr named for the session, or in none
  // outside one; the CLI takes it from its working directory.
  function recordOpinion(record: OpinionRecord, signal?: AbortSignal): Promise<OpinionRecordResponse> {
    return withFallback<OpinionRecordResponse>(
      () => session.send({ kind: "opinion_record", ...record, repo_path: repoRoot }, signal),
      async () => {
        if (!resolved) throw new Error("rbtr CLI not available");
        // pi runs a command without stdin, so the CLI reads the example from a file.
        const dir = await mkdtemp(join(tmpdir(), "rbtr-opinion-"));
        try {
          const example = join(dir, "example.diff");
          await writeFile(example, record.example);
          const args = [
            "opinion",
            "record",
            "--language",
            record.language,
            "--statement",
            record.statement,
            "--example-file",
            example,
            "--origin",
            record.origin,
          ];
          if (record.supersedes.length > 0) args.push("--supersedes", record.supersedes.join(","));
          return await runRbtrJson(pi, resolved, args, ["opinion_record"], { signal, timeout: 60_000 });
        } finally {
          await rm(dir, { recursive: true, force: true });
        }
      },
      signal,
    );
  }

  function retractOpinions(ids: [string, ...string[]], signal?: AbortSignal): Promise<OpinionRetractResponse> {
    return withFallback<OpinionRetractResponse>(
      () => session.send({ kind: "opinion_retract", ids }, signal),
      () => {
        if (!resolved) throw new Error("rbtr CLI not available");
        return runRbtrJson(pi, resolved, ["opinion", "retract", ...ids], ["opinion_retract"], {
          signal,
          timeout: 60_000,
        });
      },
      signal,
    );
  }

  function listOpinions(
    states: [OpinionState, ...OpinionState[]],
    language: string | undefined,
    signal?: AbortSignal,
  ): Promise<OpinionListResponse> {
    return withFallback<OpinionListResponse>(
      () => session.send({ kind: "opinion_list", states, ...(language !== undefined ? { language } : {}) }, signal),
      () => {
        if (!resolved) throw new Error("rbtr CLI not available");
        const args = ["opinion", "list", "--states", states.join(",")];
        if (language !== undefined) args.push("--language", language);
        return runRbtrJson(pi, resolved, args, ["opinion_list"], { signal, timeout: READ_CLI_TIMEOUT_MS });
      },
      signal,
    );
  }

  // Drop watched refs that no longer resolve (e.g. deleted branches).
  // Which refs those are is rbtr's to decide, so this asks rather than
  // working it out here; HEAD is never removed.
  function removeStale(ctx: ExtensionContext, signal?: AbortSignal): Promise<UnwatchResponse> {
    return withFallback<UnwatchResponse>(
      () => session.send({ kind: "unwatch_stale", workspace: { kind: "current", repo_path: ctx.cwd } }, signal),
      () => {
        if (!resolved) throw new Error("rbtr CLI not available");
        return runRbtrJson(pi, resolved, ["unwatch", "--stale"], ["unwatch"], { signal, timeout: 60_000 });
      },
      signal,
    );
  }

  async function triggerGc(
    ctx: ExtensionContext,
    opts: { watchedOnly: boolean; dryRun: boolean },
    signal?: AbortSignal,
  ): Promise<GcResponse> {
    const mode: GcMode = opts.watchedOnly ? "watched_only" : "watched";
    return withFallback(
      async () =>
        session.send(
          { kind: "gc", workspace: { kind: "current", repo_path: ctx.cwd, mode }, dry_run: opts.dryRun },
          signal,
        ),
      async () => {
        if (!resolved) throw new Error("rbtr CLI not available");
        const args = ["gc"];
        if (opts.watchedOnly) args.push("--keep", "watched-only");
        if (opts.dryRun) args.push("--dry-run");
        return runRbtrJson(pi, resolved, args, ["gc"], { signal, timeout: 120_000 });
      },
      signal,
    );
  }

  // Commands

  pi.registerCommand("rbtr-status", {
    description: "Show rbtr index status",
    handler: async (_args, ctx) => {
      await startup;
      if (cli !== "available") {
        ctx.ui.notify("rbtr CLI not available", "error");
        return;
      }
      const status = await queryIndexStatus(ctx.cwd);
      if (status?.kind !== "status") {
        ctx.ui.notify(status?.message ?? "Failed to get index status", "error");
        return;
      }
      const refs = status.indexed_refs ?? [];
      if (refs.length > 0) {
        ctx.ui.notify(`Index: ${refs[0].total} symbols\nPath: ${status.db_path}`, "info");
      } else {
        ctx.ui.notify("No index found. Use /rbtr-index to create one.", "warning");
      }
    },
  });

  pi.registerCommand("rbtr-index", {
    description: "Index the repository, or the given refs: /rbtr-index main feature-x",
    handler: async (args, ctx) => {
      await startup;
      if (cli !== "available") {
        ctx.ui.notify("rbtr CLI not available", "error");
        return;
      }
      const refs = commandRefs(args);
      // A CLI build runs inline for minutes; the command does not wait for it.
      void triggerIndex(ctx, ...refs);
      ctx.ui.notify(`Indexing ${refs.length > 0 ? refs.join(", ") : "HEAD"}. Progress in the footer.`, "info");
    },
  });

  pi.registerCommand("rbtr-settings", {
    description: "View and toggle rbtr index settings",
    handler: async (_args, ctx) => {
      // A custom component needs pi's terminal UI; RPC has dialogs but no `custom()`.
      if (ctx.mode !== "tui") {
        ctx.ui.notify("/rbtr-settings requires the interactive terminal UI", "error");
        return;
      }
      if (!ctx.isProjectTrusted()) {
        ctx.ui.notify("Project settings are ignored until the project is trusted (/trust).", "warning");
        return;
      }

      await ctx.ui.custom((tui, theme, _kb, done) => {
        const items: SettingItem[] = [
          {
            id: "autoIndex",
            label: "Auto-index on session start",
            currentValue: settings.autoIndex ? "on" : "off",
            values: ["on", "off"],
          },
          {
            id: "captureOpinions",
            label: "Suggest opinions from feedback",
            currentValue: settings.captureOpinions ? "on" : "off",
            values: ["on", "off"],
          },
        ];

        const container = new Container();

        container.addChild({
          render(_width: number) {
            const desc = resolved ? resolved.description : "not resolved";
            const daemonMode = session.available ? "daemon" : "cli fallback";
            return [
              theme.fg("accent", theme.bold("rbtr Index Settings")),
              "",
              `${theme.fg("muted", "Command:")} ${settings.command}`,
              `${theme.fg("muted", "Resolved:")} ${theme.fg("dim", desc)}`,
              `${theme.fg("muted", "CLI available:")} ${cli === "available" ? theme.fg("success", "yes") : theme.fg("error", cli === "missing" ? "no" : "checking…")}`,
              `${theme.fg("muted", "Transport:")} ${theme.fg(session.available ? "success" : "warning", daemonMode)}`,
              `${theme.fg("muted", "Decider:")} ${settings.decider.kind} · ${settings.decider.model ?? "the session's model"}`,
              "",
            ];
          },
          invalidate() {},
        });

        const settingsList = new SettingsList(
          items,
          Math.min(items.length + 2, 15),
          getSettingsListTheme(),
          (id, newValue) => {
            if (id === "autoIndex") {
              settings.autoIndex = newValue === "on";
              saveProjectSettings(ctx.cwd, { autoIndex: settings.autoIndex });
            } else if (id === "captureOpinions") {
              settings.captureOpinions = newValue === "on";
              if (!settings.captureOpinions) feedbackBaseline = undefined;
              saveProjectSettings(ctx.cwd, { captureOpinions: settings.captureOpinions });
            }
          },
          () => done(undefined),
        );

        container.addChild(settingsList);

        return {
          render(width: number) {
            return container.render(width);
          },
          invalidate() {
            container.invalidate();
          },
          handleInput(data: string) {
            settingsList.handleInput?.(data);
            tui.requestRender();
          },
        };
      });
    },
  });

  // Tools

  pi.registerTool({
    name: "rbtr_search",
    label: "rbtr search",
    namespace: NAMESPACE,
    annotations: READS,
    description:
      "Find code by what it does or by name ('where are retries handled', 'the function that parses the config'): use it instead of grep when you don't know the exact text. It matches meaning: 'retry logic' also finds 'backoff' and 'reconnect'. Returns ranked functions, classes and methods with file, line and the first lines of the source; a hit ending in '… N more lines' is longer, and rbtr_read_symbol returns it whole. Pass `keywords` (synonyms) and, for a question in words, `variants` (rephrasings) to widen the match.",
    promptSnippet: "Find code by meaning or by name, when you don't know the exact text to grep for",
    promptGuidelines: [
      "Use rbtr_search instead of grep to find where something is handled or implemented; keep grep for exact strings such as error messages and config keys.",
      "Pass a hit's `name` to rbtr_read_symbol for its full source, and to rbtr_find_refs for what uses it.",
    ],
    parameters: Type.Object({
      query: Type.String({ description: "Search query" }),
      ref: Type.Optional(
        Type.String({
          description:
            "Git ref to read from (branch, tag, or SHA). Must be indexed. Defaults to the working tree if dirty, HEAD if clean.",
        }),
      ),
      limit: Type.Optional(Type.Number({ description: "Maximum results to return (default: 10)" })),
      keywords: Type.Optional(
        Type.Array(Type.String(), {
          description:
            "3-5 keyword synonyms or alternative search terms to widen lexical matching. Omit for code fragments or exact identifiers.",
        }),
      ),
      variants: Type.Optional(
        Type.Array(Type.String(), {
          description:
            "1-2 semantically diverse rephrases of the query for concept searches. Omit for identifiers and code.",
        }),
      ),
      workspace: Type.Optional(
        Type.Union([Type.Literal("current"), Type.Literal("every")], {
          description: "Whose code to search: 'current' (this repo, default) or 'every' (every indexed repo).",
        }),
      ),
    }),
    prepareArguments: prepareStringLists("keywords", "variants"),
    outputSchema: replySchema("SearchResponse", "ErrorResponse"),
    renderCall: (args, theme) => renderSearchCall(args, theme),
    renderResult: (result, options, theme) => renderSearchResult(result, options, theme),

    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      if (!params.query) throw new Error("Missing required parameter `query`. Example: {query: 'retry logic'}");
      const workspace = params.workspace ?? "current";
      if (workspace !== "current" && params.ref !== undefined) {
        throw new Error("`ref` names one repository's snapshot; only `workspace: 'current'` reads one.");
      }
      const request: SearchRequest = {
        kind: "search",
        workspace:
          workspace === "current"
            ? { kind: "current", repo_path: ctx.cwd, ...(params.ref !== undefined ? { ref: params.ref } : {}) }
            : { kind: workspace },
        query: params.query,
        preview_lines: SEARCH_PREVIEW_LINES,
        ...(params.limit !== undefined ? { limit: params.limit } : {}),
        ...(params.keywords !== undefined ? { keywords: params.keywords } : {}),
        ...(params.variants !== undefined ? { variants: params.variants } : {}),
      };
      try {
        const resp = await withFallback<SearchResponse>(
          () =>
            // Only a search of this repository's code waits for its build.
            workspace === "current" ? sendWaitingOutBuild(request, signal, onUpdate) : session.send(request, signal),
          () => {
            if (!resolved) throw new Error("rbtr CLI not available");
            const args = ["search", params.query, "--preview-lines", String(SEARCH_PREVIEW_LINES)];
            if (params.ref !== undefined) args.push("--ref", params.ref);
            if (params.limit !== undefined) args.push("--limit", String(params.limit));
            args.push("--workspace", workspace);
            return runRbtrJson(pi, resolved, args, ["search"], { signal, timeout: READ_CLI_TIMEOUT_MS });
          },
          signal,
        );
        return toolResult(resp);
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: "rbtr_read_symbol",
    label: "rbtr read-symbol",
    namespace: NAMESPACE,
    annotations: READS,
    description:
      "Read the full source of a function, class, method or constant by name, with no file path or line numbers: 'fuse_scores', 'HttpClient.retry'. Use it instead of grep then read whenever you know the name. Try the plain name first; qualify it ('module.Class.method') or pass `file_paths` when several symbols share it. 'Symbol not found' means the index has no such name at that ref: fall back to grep.",
    promptSnippet: "Read a function, class or method's source by name, instead of grep then read",
    promptGuidelines: [
      "Use rbtr_read_symbol instead of grep and read whenever you know the name of the function, class or method you want to see.",
    ],
    parameters: Type.Object({
      symbol: Type.String({
        description:
          "Symbol name as stored in the index. Examples: 'fuse_scores', 'HttpClient.retry', 'rbtr.index.search.fuse_scores'.",
      }),
      ref: Type.Optional(
        Type.String({
          description:
            "Git ref to read from (branch, tag, or SHA). Must be indexed. Defaults to the working tree if dirty, HEAD if clean.",
        }),
      ),
      file_paths: Type.Optional(
        Type.Array(Type.String(), {
          description:
            "Restrict to symbols defined in these files. Use to disambiguate a name that collides across files.",
        }),
      ),
    }),
    prepareArguments: prepareStringLists("file_paths"),
    outputSchema: replySchema("ReadSymbolResponse", "ErrorResponse"),
    renderCall: (args, theme) => renderReadSymbolCall(args, theme),
    renderResult: (result, options, theme) => renderReadSymbolResult(result, options, theme),

    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      if (!params.symbol) throw new Error("Missing required parameter `symbol`. Example: {symbol: 'MyClass.method'}");
      try {
        const resp = await withFallback<ReadSymbolResponse>(
          () =>
            sendWaitingOutBuild(
              {
                kind: "read_symbol",
                repo_path: ctx.cwd,
                symbol: params.symbol,
                ...(params.ref !== undefined ? { ref: params.ref } : {}),
                ...(params.file_paths !== undefined ? { file_paths: params.file_paths } : {}),
              },
              signal,
              onUpdate,
            ),
          () => {
            if (!resolved) throw new Error("rbtr CLI not available");
            const readArgs = ["read-symbol", params.symbol];
            if (params.ref !== undefined) readArgs.push("--ref", params.ref);
            for (const fp of params.file_paths ?? []) readArgs.push("--file-path", fp);
            return runRbtrJson(pi, resolved, readArgs, ["read_symbol"], { signal, timeout: READ_CLI_TIMEOUT_MS });
          },
          signal,
        );
        return toolResult(resp);
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: "rbtr_find_refs",
    label: "rbtr find-refs",
    namespace: NAMESPACE,
    annotations: READS,
    description:
      "Find what calls, extends, imports or documents a symbol, from the index's dependency graph: the code that depends on it. Use it instead of grepping for a name when you need to know what a change would affect. Returns edges (source, target, kind `calls`, `inherits`, `imports` or `documents`), not text matches; grep finds occurrences inside strings and comments. Calls are resolved by name: a call on a value (`obj.save()`) has no edge. A class-qualified name finds a member the class inherits. A reply lists at most 50 references, grouped by kind, and counts the rest.",
    promptSnippet: "Find what calls, extends, imports or documents a symbol, to see what a change would affect",
    promptGuidelines: [
      "Use rbtr_find_refs instead of grep before changing a function or class, to find the code that depends on it.",
    ],
    parameters: Type.Object({
      symbol: Type.String({
        description: "Symbol name (same format as rbtr_read_symbol: bare / class-qualified / module-qualified).",
      }),
      ref: Type.Optional(
        Type.String({
          description:
            "Git ref to read from (branch, tag, or SHA). Must be indexed. Defaults to the working tree if dirty, HEAD if clean.",
        }),
      ),
      file_paths: Type.Optional(
        Type.Array(Type.String(), {
          description:
            "Restrict name resolution to symbols defined in these files. Use to disambiguate a name that collides across files.",
        }),
      ),
    }),
    prepareArguments: prepareStringLists("file_paths"),
    outputSchema: replySchema("FindRefsResponse", "ErrorResponse"),
    renderCall: (args, theme) => renderFindRefsCall(args, theme),
    renderResult: (result, options, theme) => renderFindRefsResult(result, options, theme),

    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      if (!params.symbol) throw new Error("Missing required parameter `symbol`. Example: {symbol: 'MyClass.method'}");
      try {
        const resp = await withFallback<FindRefsResponse>(
          () =>
            sendWaitingOutBuild(
              {
                kind: "find_refs",
                repo_path: ctx.cwd,
                symbol: params.symbol,
                ...(params.ref !== undefined ? { ref: params.ref } : {}),
                ...(params.file_paths !== undefined ? { file_paths: params.file_paths } : {}),
              },
              signal,
              onUpdate,
            ),
          () => {
            if (!resolved) throw new Error("rbtr CLI not available");
            const findArgs = ["find-refs", params.symbol];
            if (params.ref !== undefined) findArgs.push("--ref", params.ref);
            for (const fp of params.file_paths ?? []) findArgs.push("--file-path", fp);
            return runRbtrJson(pi, resolved, findArgs, ["find_refs"], { signal, timeout: READ_CLI_TIMEOUT_MS });
          },
          signal,
        );
        return toolResult(resp);
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: "rbtr_changed_symbols",
    label: "rbtr changed-symbols",
    namespace: NAMESPACE,
    annotations: READS,
    description:
      "Diff two refs by symbol: which functions, classes and methods a branch added, changed or removed. Use it to review or summarise a branch instead of reading the whole line diff; use git diff for exact lines and for files that are not code. Both refs must be indexed: watch them first with rbtr_watch.",
    promptSnippet: "Which functions, classes and methods a branch added, changed or removed",
    promptGuidelines: [
      "Use rbtr_changed_symbols to review a branch or PR: call rbtr_watch with the branch and its base first, then diff them.",
    ],
    parameters: Type.Object({
      base: Type.String({ description: "Base ref (branch name, tag, or SHA). Must be indexed." }),
      head: Type.String({ description: "Head ref (branch name, tag, or SHA). Must be indexed." }),
      file_paths: Type.Optional(
        Type.Array(Type.String(), {
          description: "Scope the diff to these files. Only changes in the listed files are reported.",
        }),
      ),
    }),
    prepareArguments: prepareStringLists("file_paths"),
    outputSchema: replySchema("ChangedSymbolsResponse", "ErrorResponse"),
    renderCall: (args, theme) => renderChangedSymbolsCall(args, theme),
    renderResult: (result, options, theme) => renderChangedSymbolsResult(result, options, theme),

    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      if (!params.base || !params.head) {
        throw new Error(
          "Missing required parameters `base` and `head`. Example: {base: 'main', head: 'feature-branch'}",
        );
      }
      try {
        const resp = await withFallback<ChangedSymbolsResponse>(
          () =>
            sendWaitingOutBuild(
              {
                kind: "changed_symbols",
                repo_path: ctx.cwd,
                base: params.base,
                head: params.head,
                ...(params.file_paths !== undefined ? { file_paths: params.file_paths } : {}),
              },
              signal,
              onUpdate,
            ),
          () => {
            if (!resolved) throw new Error("rbtr CLI not available");
            const changedArgs = ["changed-symbols", params.base, params.head];
            for (const fp of params.file_paths ?? []) changedArgs.push("--file-path", fp);
            return runRbtrJson(pi, resolved, changedArgs, ["changed_symbols"], {
              signal,
              timeout: READ_CLI_TIMEOUT_MS,
            });
          },
          signal,
        );
        return toolResult(resp);
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: "rbtr_list_symbols",
    label: "rbtr list-symbols",
    namespace: NAMESPACE,
    annotations: READS,
    description:
      "Outline one file: every function, class and method with its line range, without the source. Use it instead of reading a large file end to end to find the part you need, then read that range or call rbtr_read_symbol. Takes a `file` path relative to the repository root.",
    promptSnippet: "Outline a file's functions, classes and methods with their line ranges",
    promptGuidelines: ["Use rbtr_list_symbols on a large file before reading it, to find which part to read."],
    parameters: Type.Object({
      file: Type.String({ description: "File path relative to the repo root (e.g. 'src/rbtr/index/search.py')." }),
      ref: Type.Optional(
        Type.String({
          description:
            "Git ref to read from (branch, tag, or SHA). Must be indexed. Defaults to the working tree if dirty, HEAD if clean.",
        }),
      ),
    }),
    outputSchema: replySchema("ListSymbolsResponse", "ErrorResponse"),
    renderCall: (args, theme) => renderListSymbolsCall(args, theme),
    renderResult: (result, options, theme) => renderListSymbolsResult(result, options, theme),

    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      if (!params.file)
        throw new Error("Missing required parameter `file`. Example: {file: 'src/rbtr/index/search.py'}");
      try {
        const resp = await withFallback<ListSymbolsResponse>(
          () =>
            sendWaitingOutBuild(
              {
                kind: "list_symbols",
                repo_path: ctx.cwd,
                file_path: params.file,
                kinds: { exclude: OUTLINE_EXCLUDES },
                ...(params.ref !== undefined ? { ref: params.ref } : {}),
              },
              signal,
              onUpdate,
            ),
          () => {
            if (!resolved) throw new Error("rbtr CLI not available");
            const listArgs = [
              "list-symbols",
              params.file,
              ...OUTLINE_EXCLUDES.flatMap((kind) => ["--exclude-kind", kind]),
            ];
            if (params.ref !== undefined) listArgs.push("--ref", params.ref);
            return runRbtrJson(pi, resolved, listArgs, ["list_symbols"], {
              signal,
              timeout: READ_CLI_TIMEOUT_MS,
            });
          },
          signal,
        );
        return toolResult(resp);
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: "rbtr_watch",
    label: "rbtr watch",
    namespace: NAMESPACE,
    annotations: WATCHES,
    description:
      "Index refs so the other rbtr tools can read them: a branch, tag or SHA, such as a PR branch and its base before a review. HEAD and the working tree are indexed automatically. Returns at once; indexing continues in the background, and rbtr_status (loaded by rbtr_index_tools) shows its progress. `remove` stops watching refs; `remove_stale` drops refs that no longer resolve. Safe to call repeatedly.",
    promptSnippet: "Index refs, such as a PR branch and its base, so the rbtr tools can read them",
    promptGuidelines: [
      "Use rbtr_watch when the user asks for refs to be indexed, or when an rbtr tool replies that a ref is not indexed.",
    ],
    parameters: Type.Object({
      refs: Type.Optional(
        Type.Array(Type.String(), {
          description:
            "Refs to watch and index (default: ['HEAD']). Each ref is an independent watch target: " +
            'pass every ref as a separate array element, e.g. ["main", "HEAD"] — never a single ' +
            'space-joined string like "main HEAD".',
        }),
      ),
      remove: Type.Optional(Type.Boolean({ description: "Stop watching the given refs (HEAD cannot be removed)." })),
      remove_stale: Type.Optional(
        Type.Boolean({ description: "Stop watching refs that no longer resolve (e.g. deleted branches)." }),
      ),
    }),
    prepareArguments: prepareStringLists("refs"),
    outputSchema: replySchema("WatchSetResponse", "WatchResponse", "UnwatchResponse", "ErrorResponse"),
    renderCall: (args, theme) => renderIndexCall(args, theme),
    renderResult: (result, options, theme) => renderIndexResult(result, options, theme),

    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      // `prepareArguments` has already decoded a JSON-encoded list.
      const given = params.refs ?? [];
      const refs: [string, ...string[]] = given.length > 0 ? [given[0], ...given.slice(1)] : ["HEAD"];
      try {
        if (params.remove_stale) return toolResult(await removeStale(ctx, signal));
        if (params.remove) return toolResult(await unwatch(ctx, refs, signal));
        return toolResult(await watchRefs(ctx, refs, signal));
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: "rbtr_opinion",
    label: "rbtr opinion",
    namespace: NAMESPACE,
    annotations: RECORDS,
    description:
      'Keep the user\'s opinions about code, across every repository: a statement in the user\'s words and an example diff whose `-` lines show code they objected to and whose `+` lines the code they prefer. `record` keeps one, replacing the live opinions named in `supersedes`; `retract` withdraws opinions by id; `list` shows them, the live ones by default. Record only what the user said holds beyond the task in hand ("I\'d rather", "never", "always", or a reason they gave), not a bug fix or a changed requirement. Keep the conditions they stated. Take the example from the real code, trimmed to the lines that carry the opinion, and rename nothing. Before recording, list the language\'s opinions: supersede one that says the same thing rather than adding another. Recording the same statement and example twice changes nothing.',
    promptSnippet: "Record, supersede, retract and list the user's opinions about code",
    promptGuidelines: [
      "Use rbtr_opinion to record an opinion when the user states a preference about code that holds beyond the task in hand, or asks you to remember one; say in one line what you recorded.",
      "Use rbtr_opinion with `retract`, or `record` with `supersedes`, when the user says a recorded opinion is wrong or has changed.",
    ],
    parameters: Type.Object({
      action: Type.Union([Type.Literal("record"), Type.Literal("retract"), Type.Literal("list")], {
        description: "`record` an opinion, `retract` opinions by id, or `list` them.",
      }),
      language: Type.Optional(
        Type.String({
          description: "record: the language the opinion is about (required). list: only this language's opinions.",
        }),
      ),
      statement: Type.Optional(
        Type.String({ description: "record: the opinion in the user's words, with the conditions they stated." }),
      ),
      example: Type.Optional(
        Type.String({
          description:
            "record: a diff body; `-` lines show the code objected to, `+` lines the code preferred, lines starting with a space are context. At least one `-` line.",
        }),
      ),
      origin: Type.Optional(
        Type.Union([Type.Literal("feedback"), Type.Literal("review"), Type.Literal("stated")], {
          description:
            "record: what the opinion responded to: `feedback` on or a correction of your work, a `review` of code, or `stated` directly (default).",
        }),
      ),
      supersedes: Type.Optional(
        Type.Array(Type.String(), {
          description: "record: ids of live opinions of the same language this one replaces.",
        }),
      ),
      ids: Type.Optional(Type.Array(Type.String(), { description: "retract: ids of the opinions to withdraw." })),
      states: Type.Optional(
        Type.Array(Type.Union([Type.Literal("live"), Type.Literal("superseded"), Type.Literal("retracted")]), {
          description: "list: the states to list (default: live).",
        }),
      ),
    }),
    prepareArguments: prepareStringLists("supersedes", "ids", "states"),
    outputSchema: replySchema(
      "OpinionRecordResponse",
      "OpinionRetractResponse",
      "OpinionListResponse",
      "ErrorResponse",
    ),
    renderCall: (args, theme) => renderOpinionCall(args, theme),
    renderResult: (result, options, theme) => renderOpinionResult(result, options, theme),

    async execute(_toolCallId, params, signal) {
      try {
        switch (params.action) {
          case "record": {
            const { language, statement, example } = params;
            if (language === undefined || statement === undefined || example === undefined) {
              throw new Error(
                "`record` needs `language`, `statement` and `example`. Example: {action: 'record', language: 'python', statement: 'Return early rather than nest.', example: '-    if user:\\n+    if not user:\\n'}",
              );
            }
            const origin = params.origin ?? "stated";
            const supersedes = params.supersedes ?? [];
            return toolResult(await recordOpinion({ language, statement, example, origin, supersedes }, signal));
          }
          case "retract": {
            const ids = params.ids ?? [];
            if (ids.length === 0)
              throw new Error("`retract` needs `ids`. Example: {action: 'retract', ids: ['a1e90b2efa2eff04']}");
            return toolResult(await retractOpinions([ids[0], ...ids.slice(1)], signal));
          }
          case "list": {
            const given = params.states ?? [];
            const states: [OpinionState, ...OpinionState[]] =
              given.length > 0 ? [given[0], ...given.slice(1)] : ["live"];
            return toolResult(await listOpinions(states, params.language, signal));
          }
        }
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: LOADER,
    label: "rbtr index tools",
    namespace: NAMESPACE,
    // It changes which tools the model has: the model's to call, not a script's.
    exposure: "model-only",
    annotations: READS,
    description:
      "Load the tools that inspect and clean up the rbtr index: rbtr_status (what is indexed, and whether a build is still running) and rbtr_gc (reclaim disk space; destructive, only on the user's request).",
    promptSnippet: "Load rbtr_status and rbtr_gc, to inspect the index or reclaim its disk space",
    promptGuidelines: [
      "Call rbtr_index_tools when you need to check whether indexing has finished, or the user asks to reclaim index space.",
    ],
    parameters: Type.Object({}),
    outputSchema: Type.Object(
      { kind: Type.Literal("tools_loaded"), tools: Type.Array(Type.String()) },
      { additionalProperties: false },
    ),

    async execute() {
      pi.setActiveTools(withOnRequest(pi.getActiveTools()));
      const loaded = { kind: "tools_loaded", tools: [...ON_REQUEST] };
      return { content: [{ type: "text", text: JSON.stringify(loaded) }], structuredContent: loaded, details: loaded };
    },
  });

  pi.registerTool({
    name: "rbtr_status",
    defaultActive: false,
    label: "rbtr status",
    namespace: NAMESPACE,
    annotations: READS,
    description:
      "Report the rbtr index for this repository: symbol totals, which commits are indexed, the build running now with its progress, and queued work. `workspace: 'every'` covers every indexed repository.",
    promptSnippet: "Check what the rbtr index holds, and whether a build is still running",
    promptGuidelines: ["Use rbtr_status to check whether a ref you asked rbtr_watch to index has finished."],
    parameters: Type.Object({
      workspace: Type.Optional(
        Type.Union([Type.Literal("current"), Type.Literal("every")], {
          description: "Whose index to report: 'current' (this repo, default) or 'every' (every indexed repo).",
        }),
      ),
    }),
    outputSchema: replySchema("StatusResponse", "ErrorResponse"),
    renderCall: (args, theme) => renderStatusCall(args, theme),
    renderResult: (result, options, theme) => renderStatusResult(result, options, theme),

    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const workspace = params.workspace ?? "current";
      try {
        const status = await withFallback<StatusResponse>(
          () =>
            session.send(
              {
                kind: "status",
                workspace: workspace === "current" ? { kind: "current", repo_path: ctx.cwd } : { kind: "every" },
              },
              signal,
            ),
          () => {
            if (!resolved) throw new Error("rbtr CLI not available");
            const args = workspace === "every" ? ["status", "--workspace", "every"] : ["status"];
            return runRbtrJson(pi, resolved, args, ["status"], { timeout: STATUS_CLI_TIMEOUT_MS });
          },
          signal,
        );
        return toolResult(status);
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });

  pi.registerTool({
    name: "rbtr_gc",
    label: "rbtr gc",
    namespace: NAMESPACE,
    defaultActive: false,
    // It asks the user before deleting: the model's to call, not a script's.
    exposure: "model-only",
    annotations: DELETES,
    description:
      "⚠ DESTRUCTIVE, IRREVERSIBLE. Permanently deletes indexed data (commits, chunks, embeddings) from the rbtr index; there is no undo. Only for when the user has explicitly asked to reclaim index space. Runs as a dry-run preview by default; with dry_run=false it shows the user what it would drop and deletes only if they confirm. By default keeps HEAD, all local branches and tags, and the watch set, dropping only unreferenced commits; watched_only also drops unwatched branches and tags. The daemon never deletes anything unless this is called.",
    promptSnippet: "Delete unreferenced index data to reclaim disk space (destructive; only on the user's request)",
    promptGuidelines: ["Use rbtr_gc only when the user explicitly asks to reclaim index space."],
    parameters: Type.Object({
      watched_only: Type.Optional(
        Type.Boolean({ description: "Keep only HEAD and watched refs (drop unwatched branches/tags)." }),
      ),
      dry_run: Type.Optional(
        Type.Boolean({
          description:
            "Preview without deleting. Defaults to true (safe); false asks the user to confirm, then deletes.",
        }),
      ),
    }),
    outputSchema: replySchema("GcResponse", "ErrorResponse"),

    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      // Dry-run by default: a careless call previews. Deleting asks the
      // user, with what a dry run would drop; without a UI it refuses.
      const watchedOnly = params.watched_only ?? false;
      const dryRun = params.dry_run ?? true;
      try {
        if (!dryRun) {
          if (!ctx.hasUI) {
            throw new Error("Deleting index data needs the user's confirmation; run `rbtr gc` in a terminal.");
          }
          const preview = await triggerGc(ctx, { watchedOnly, dryRun: true }, signal);
          const what = `${preview.snapshots_dropped} commits and ${preview.chunks_freed} chunks would be deleted, with no undo.`;
          if (!(await ctx.ui.confirm("Delete rbtr index data?", what, { signal }))) {
            throw new Error("The user declined deleting index data.");
          }
        }
        return toolResult(await triggerGc(ctx, { watchedOnly, dryRun }, signal));
      } catch (err) {
        return mapDaemonError(err);
      }
    },
  });
}
