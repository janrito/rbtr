# AGENTS.md

## Project

- The project is **rbtr** — always lowercase.
- rbtr is a **language-agnostic** code review tool.
  Never hard-code behaviour for a single language when a
  general mechanism exists.

## Extraction is comprehensive (the core principle)

**Anything an engineer might search for or navigate to must be
extracted. Never drop a construct.** Bias to over-capture. If a
construct can't be cleanly named, extract it as an **anonymous
chunk** — its definition text is still searchable. Dropping a
searchable construct is always the wrong answer; a chunk with a
weak name beats no chunk. "Skip" means only "this is not a
definition / has no searchable identity", never "naming it is
awkward".

## Architecture

- Components must be independent, communicating through
  defined APIs. Don't mix concerns.
- Data must be saved transactionally. Design for recovery
  from failure at any point.
- Never block the UI. Use threads for all workloads.
- Every running process must be visible to the user.
  Never hide background work.
- Configuration lives in a central, transparent location.
  No hidden state scattered across the codebase.
- Styling is defined centrally. No ad-hoc formatting.
- **rbtr is independent of any agent platform.** Its
  requests, replies and stored data name nothing of pi or
  any other harness. A platform's plugin (pi-rbtr, and
  later others, such as one for Claude Code) adapts that
  platform to rbtr; what only one platform can supply, such
  as its session ids, stays in its plugin.
- **Language plugins never touch polars or dataframely**, in
  their code or their tests. A plugin speaks core's domain
  types and registration helpers; frames, row schemas and
  rules are core's own. See the **`rbtr-languages`** skill.

## Style

- Target **Python 3.13+**. Use modern features directly.
- Everything is type-checked and fully annotated.
- Run `just check` after **every** meaningful change.
  Do not batch multiple changes before checking.
- No hacks. Match existing style.
- Never transliterate JS/TS patterns. Rewrite idiomatically.
- Fix the root cause first.

### Types & annotations

- **Make invalid states unrepresentable.** Use the type system to
  exclude bad states, don't guard against them at runtime. Bundle
  fields that must agree into one type instead of threading them as
  correlated parameters (e.g. `SnapshotRef` carries `repo_id` +
  `snapshot_sha` together, so they can't be mismatched). Prefer an
  enum or a sum type over a bag of bool flags or a magic sentinel.
  Give a value a type that can only hold valid instances — parse at
  the boundary, don't re-validate downstream. If a combination
  shouldn't exist, make it impossible to construct, not merely
  something you assert against.
- `type` aliases for complex annotations.
- `TypedDict` or `BaseModel` for fixed-key dicts.
  No `NamedTuple`.
- **Enums for finite sets.** `Literal` only when an enum
  would be impractical.
- **No `Any` or `object` as lazy type escapes.** Use the
  real type. `Any` only at genuinely untyped boundaries.
  `object` only for Python protocol signatures.
  Never use `cast()` — fix the source.
- **`# type: ignore` is a last resort.** Fix the type first.
  Only suppress when the type system genuinely cannot express
  the situation. Every suppression must include the error code
  and a reason: `# type: ignore[code]  # why`.

### Names

- **A plain word that is both a noun and a verb is the noun.**
  For the verb, use a conjugated form: `import` is an import,
  `imported` the verb; `reference` is a reference, `referenced`
  the verb. This holds for every name: functions, variables,
  columns, types and prose.

### Design

- Composition over inheritance. Functions over methods
  when in doubt.
- `Protocol` for interfaces. Subclassing only for strict is-a.
- Start with duplication — extract when the pattern is clear.

### Imports & strings

- **All imports at module level.** Deferred imports only for
  heavy native libraries (`tree_sitter`, `llama_cpp`) or
  genuine circular imports. Each must have a
  `# deferred: <reason>` comment.
- **No re-exports.** Never write `from x import y` then
  expose `y` from a different module. Each symbol has one
  home. Consumers import from the source.
- Never embed multi-line code in another language as string
  literals. Write it to its own file and load at runtime.
- **No implicit string concatenation.** Use `\` line
  continuation or triple-quoted strings.
- **Markdown-style backticks in docs.** Single backticks
  (`` ` ``), never rST double-backtick.
- **Reference-style links for long URLs.**
- **No block comments duplicating a docstring.**

### Documentation split

Three layers, each with a distinct audience and purpose.
Every piece of prose belongs in exactly one.

- **README** — for users and adopters. What this is,
  how to install it, how to use it. Show, don't tell:
  examples with realistic output. No implementation
  detail. Self-contained — a reader landing from a
  search engine shouldn't need another file first.
- **ARCHITECTURE.md** — for contributors changing the
  system. How components connect, why decisions were
  made, data flows, concurrency models. Cross-module
  interactions and design rationale live here.
- **Docstrings** — for callers of this specific symbol.
  What it accepts, what it returns, what invariants it
  maintains. Contract, not narrative.

Boundary rules:

- **Algorithms** belong in the function's docstring if
  they affect how callers use it. They belong in
  ARCHITECTURE if they're about system-level
  coordination.
- **Cross-module interactions** belong in ARCHITECTURE.
  A docstring should not narrate its own call chain.
- **Design rationale** belongs in ARCHITECTURE's
  design-decisions section, not in docstrings or README.
- **Historical context** belongs in none of the three.
  Describe the present. History lives in git.
- **Rejected approaches** are the exception, and are not
  history: an approach that was tried and lost is a
  boundary on the current design. Record it where the
  decision lives — present tense, no dates, no
  chronology — naming what was tried, why it lost (with
  the figure, if it was measured), and what would justify
  revisiting. "We used to do X" is history; "X does not
  work here, because…" is rationale.
- **A figure has two places, and no others.** A
  measurement the project keeps alongside its code, which
  reruns it (the eval packages). Or the argument against an
  approach that was dismissed, stated as the comparison
  that dismissed it: what was measured, on what, and how
  each approach fared ("on home-assistant's calls, polars
  and recursive SQL gave the same edges, in 0.22 s against
  4–6 s"). A figure about the current system ("resolution
  takes 0.05 s", "3 of 2,413 imports differ") is neither:
  it stops holding after the next change, and commits the
  docs to re-measuring it.
- **State what a thing does, not what it is not.**
  Negative definitions ("no shell commands, no file
  paths, no…") and vague honorifics ("the full gate",
  "first-class support") name nothing a reader can act
  on. Describe the behaviour.
- **Edge-case caveats** about implementation limits
  belong as inline `#` comments, not in docstrings.
- **Each concept once.** Other mentions cross-reference
  with a link. Never duplicate an explanation across
  README, ARCHITECTURE, and docstrings.

### Library usage

- **Check the library before writing a util.** `rbtr`, the
  stdlib, and already-imported libraries likely have what you
  need. Private helpers are a cost — don't add one you don't
  need.
- **Use `platformdirs` via `Config.*_path`.** Never hardcode
  `~/.foo` or `$HOME/.foo`. See `rbtr.config` module docstring
  for the full directory layout.

### Data & testing

Data handling conventions are in the **`rbtr-data`** skill.
Testing conventions are in the **`rbtr-testing`** skill.
Language-plugin conventions (queries, chunkers, captures,
`tags.scm` policy) are in the **`rbtr-languages`** skill.

## Git

- **Commit messages are short.** One summary sentence;
  optional body of ≤ 5 sentences. Describe _what_ changed
  and _why_. Never reference TODO files or plan content.
- **Check a rebase only at its breakpoints.** Never run
  `just ci` on each rebased commit. Run it once where it
  means something: the tip of each rebased branch and the
  final head.

## Dependencies & tooling

- Prefer maintained libraries over reimplementing.
- Don't install unused dependencies.
- **Read a dependency's concurrency documentation before
  threading against it.** Record each constraint it imposes at
  the code that satisfies it, and cover it with a test.
- **Use `just` recipes for all CI tasks.**
  `just fmt` / `just lint` (or `fmt-py`, `fmt-sql`, `fmt-md`
  and `lint-*`). `just test` for the full suite;
  `just typecheck` for types; `just check` for the complete
  gate. Never run tools directly.
- **Don't lint TODO files.** They are planning documents.
- **Never `git add -f` gitignored paths.**
