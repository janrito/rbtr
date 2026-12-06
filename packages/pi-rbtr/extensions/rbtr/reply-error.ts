/**
 * Checking an rbtr reply: an `ErrorResponse`, a reply of another kind, or
 * one that does not match its protocol schema, each thrown as an error.
 */

import { Check } from "typebox/schema";

import type { ErrorCode, ErrorResponse, Response } from "./generated/protocol.js";
import { PROTOCOL_DEFS, RESPONSE_MODELS } from "./generated/schemas.js";

/**
 * Thrown when rbtr answers with an ``ErrorResponse``, from the daemon
 * or from the CLI's JSON output.
 *
 * Carrying the typed ``code`` lets callers branch on it without
 * string-matching the message.  Running out of memory adds how to raise
 * the limit, which DuckDB's own message does not name.
 */
export class RbtrReplyError extends Error {
  readonly code: ErrorCode;

  constructor(response: ErrorResponse) {
    super(
      response.code === "out_of_memory"
        ? `${response.message}\nRaise duckdb_memory_limit in config.toml or with RBTR_DUCKDB_MEMORY_LIMIT.`
        : response.message,
    );
    this.name = "RbtrReplyError";
    this.code = response.code;
  }
}

/**
 * Thrown when rbtr answers with a reply its request does not get: another
 * kind, or a reply missing or mistyping a field.
 */
export class UnexpectedReplyError extends Error {
  constructor(asked: string, expected: readonly string[], received: string) {
    super(`rbtr answered ${asked} with ${received.slice(0, 200)}, not a ${expected.join(" or ")} reply.`);
    this.name = "UnexpectedReplyError";
  }
}

/** Whether *value* matches the protocol model of reply *kind*. */
function matches(kind: Response["kind"], value: unknown): boolean {
  return Check({ $defs: PROTOCOL_DEFS, $ref: `#/$defs/${RESPONSE_MODELS[kind]}` }, value);
}

/**
 * *value*, the JSON rbtr printed as *raw* for *asked*, as one of the reply
 * *kinds*. Throws `RbtrReplyError` for an `ErrorResponse` and
 * `UnexpectedReplyError` for any other reply.
 */
export function expectReply<const K extends Response["kind"]>(
  asked: string,
  kinds: readonly K[],
  value: unknown,
  raw: string,
): Extract<Response, { kind: K }> {
  if (matches("error", value)) throw new RbtrReplyError(value as ErrorResponse);
  if (kinds.some((kind) => matches(kind, value))) return value as Extract<Response, { kind: K }>;
  throw new UnexpectedReplyError(asked, kinds, raw);
}
