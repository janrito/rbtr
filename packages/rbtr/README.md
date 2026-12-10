# rbtr

A language-agnostic structural code index. rbtr decomposes
source files into functions, classes, methods, variables, and
imports, connects them with a dependency graph, and makes them
searchable through name matching, keyword search, and
semantic similarity — fused into a single ranked result.

## Quick start

```bash
uv tool install rbtr         # install the CLI

cd /path/to/your/repo
rbtr watch                   # watch HEAD and index it
rbtr search "retry logic"    # search it
```

A background daemon starts automatically and keeps every
watched ref current (`HEAD` by default; add more with
`rbtr watch <ref>`). Subsequent builds are incremental —
unchanged files (by blob SHA) are skipped.

## How it works

One background daemon per data directory does the work: it watches the
refs you ask it to, indexes and embeds them, and answers the CLI and the
pi extension from the same index. It starts on the first command that
needs it.

![rbtr in context: you and your agents ask one daemon, which reads your
checkouts, runs local models and owns the index](docs/diagrams/context.png)

## Walkthrough

Index a repository, then explore it. The transcripts below
come from rbtr's own source; line numbers and scores move as
the code does.

```text
rbtr watch
Watching: HEAD
Indexing in background; run `rbtr status` to track.

rbtr search "search fusion"
ARCHITECTURE.md:447-468  doc_section  Search fusion
  0.49
    Three channels fused into one ranked list:
    …

src/rbtr/index/search.py:96-127  function  classify_query
  0.33
    def classify_query(query: str) -> QueryKind:
    …
```

Read the top hit's source:

```text
rbtr read-symbol fuse_scores
src/rbtr/index/search.py:298-380  function  fuse_scores
 298 def fuse_scores(
 299     scored: dy.DataFrame[FusionInputRow],
 300     query: str,
 301     ...
```

See what changed between two refs:

```text
rbtr changed-symbols HEAD~3 HEAD
+ doc_section CLI integration  ARCHITECTURE.md
~ function   fuse_scores  src/rbtr/index/search.py
− function   resolveCommand  exec.ts

+1  ~1  −1
```

List symbols in a file:

```text
rbtr list-symbols src/shop/orders.py
     4-4     variable    TAX_RATE
     7-19    class       Order
    22-28    function    load_order
    31-35    function    cancel_order
```

## Commands

The read commands — `search`, `read-symbol`, `list-symbols`,
`find-refs` — share a `--ref`. Left out, it reads your working
tree when it is dirty and `HEAD` when it is clean, so results
reflect uncommitted edits without being asked to. Given
explicitly, that ref must be indexed: an unindexed ref you
named is an error rather than a quiet answer from a different
one.

### `rbtr watch`

Watch refs and keep them indexed. Each positional ref is an
independent watch target the daemon keeps current; with no
arguments it watches `HEAD`.

```bash
rbtr watch                    # watch HEAD (the default)
rbtr watch main               # watch main, even from another branch
rbtr watch main release       # watch several refs independently
```

A moving ref (branch) tracks its tip; a bare SHA settles after
one build. It prints the watch set: each ref, the SHA it
resolves to, and whether that is indexed or pending.

What you watch and what is stored are separate things, and so are
the commands that change them: `rbtr unwatch` and `rbtr forget`
both edit bookkeeping only, and leave the indexed data where it
is. `rbtr gc` is what reclaims the space.

### `rbtr unwatch`

Stop watching refs — the ones you name, or the ones git has lost.

```bash
rbtr unwatch main             # stop watching main (HEAD can't be removed)
rbtr unwatch --stale          # ...and the deleted branches, found for you
rbtr unwatch --stale --workspace every   # ...in every indexed repo
rbtr unwatch --stale --dry-run     # report, change nothing
```

The index those refs built is reclaimed by `rbtr gc --keep
watched-only`; a plain `rbtr gc` keeps every branch and tag
regardless. A repo whose path is merely unreachable for now is
left alone: git cannot answer for it, so every ref it watches
would look stale.

### `rbtr forget`

Forget a repo's index: its watch set, indexed commits, and
references.

```bash
rbtr forget                   # this repo (only when HEAD is all it watches)
rbtr forget --stale           # every repo whose checkout is gone
rbtr forget --stale --dry-run # report, change nothing
```

Run `--stale` from anywhere, including outside a git repo: a
deleted worktree or clone can no longer be named, only found. The
daemon also forgets a checkout on its own once it has been gone for
three hours (see [When it runs](#rbtr-gc)). Forgetting a repo's last
checkout deletes its file and hands the space back at once.

### `rbtr search <query>`

Search the code index.

```bash
rbtr search "Index"          # name match
rbtr search "retry timeout"       # keyword search
rbtr search "how does auth work"  # semantic search
```

Combines name, keyword, and semantic search into a
single ranked result. See
[ARCHITECTURE.md][arch-search-fusion]
for the fusion algorithm.

A hit carries the first 20 lines of the symbol, enough to
judge it against the query. A longer symbol is marked as
clipped and reports its full length; `rbtr read-symbol`
fetches the whole body. Set `RBTR_SEARCH_PREVIEW_LINES`
to change the cap, or `--preview-lines` for one search.

[arch-search-fusion]: https://github.com/janrito/rbtr/blob/main/packages/rbtr/ARCHITECTURE.md#search-fusion

Supply `--keywords` and `--variants` (both repeatable) to
widen retrieval — keywords extend the lexical query,
variants add semantic rephrasings:

```bash
rbtr search "load config" \
  --keywords settings --keywords env \
  --variants "read configuration from file"
```

Pass `--workspace every` to search every indexed repo in the
shared store, not just the current one. Results from all
repos merge into one ranked list, each prefixed with its
repo name:

```bash
$ rbtr search "connection pool" --workspace every
ukf/deploy/pgbouncer/settings.env:1-9  config  pgbouncer
  0.84
rbtr/packages/rbtr/src/rbtr/index/index.py:118-140  method  Index.close
  0.23
```

`--workspace` defaults to `current`, the current repo only. Each has
short forms: `1` or `this` for `current`, and `*` or `all` for `every`
(quote `'*'` in a shell).

### `rbtr read-symbol <name>`

Full source of a symbol by name.

```bash
rbtr read-symbol fuse_scores
```

The exact name wins. Only when nothing has it does rbtr try the name
ignoring case, then names starting with it, then names containing it:

```bash
rbtr read-symbol fuse_scores     # exactly fuse_scores
rbtr read-symbol FUSE_SCORES     # fuse_scores, ignoring case
rbtr read-symbol fuse_sc         # names starting with fuse_sc
rbtr read-symbol 'load%config'   # % stands for any run of characters
```

`_` stands for any one character, so `tally_votes` also finds a
`tally-votes` when nothing is named exactly `tally_votes`. `find-refs`
finds a symbol the same way.

Qualify a name to pick one of several: by class, by module, or
both, separating the parts with `::`, `.`, `#` or `/`:

```bash
rbtr read-symbol EngineArgs.add_cli_args
rbtr read-symbol vllm.engine.arg_utils.EngineArgs.add_cli_args
```

When a name lives in several files, narrow it with
`--file-path` (repeatable):

```bash
rbtr read-symbol Config --file-path src/auth/config.py
```

### `rbtr list-symbols <file>`

Table of contents for a file — one line per symbol. A declaration
of several names (`low, high = 1, 9`) is one symbol, listed as
`low, high`.

```bash
rbtr list-symbols src/rbtr/index/search.py
```

Keep only some kinds of symbol with `--kind`, or drop some
with `--exclude-kind` (each repeatable, not both at once):

```bash
rbtr list-symbols src/rbtr/index/search.py --exclude-kind import
rbtr list-symbols src/rbtr/index/search.py --kind class --kind method
```

### `rbtr find-refs <symbol>`

Symbols that reference a given symbol via the dependency
graph: what calls it, extends it, imports it or documents it.
Calls are resolved by the names they are written with, without
types, so:

- a call on a value (`order.save()`) is followed only through a type
  written beside the local (`order: Order`, `order = Order()`);
- a name a file imports twice reaches both imports;
- an import of several modules (`import os, sys`) reaches each, but an
  import of one name of a declaration of several (`from config import
  high` for `low, high = 1, 9`) reaches nothing: the declaration is one
  symbol, named `low, high`;
- through several bases, every match is listed, not the one the
  language would pick.

[ARCHITECTURE][arch] lists each, with the test that pins it.

```bash
rbtr find-refs Index
```

A class-qualified name reaches the members its bases define:
`rbtr find-refs Order.save`, where only `Order`'s base defines
`save`, finds the references to the base's `save`. Where a class
overrides a base's member, both are returned. The same holds for
`read-symbol`.

Disambiguate a colliding name by restricting resolution to
certain files with `--file-path` (repeatable):

```bash
rbtr find-refs Config --file-path src/auth/config.py
```

### `rbtr changed-symbols <base> <head>`

Symbols in files that changed between two refs.

```bash
rbtr changed-symbols HEAD~5 HEAD
```

Scope the diff to specific files with `--file-path`
(repeatable):

```bash
rbtr changed-symbols HEAD~5 HEAD --file-path src/rbtr/index/index.py
```

### `rbtr status`

Index status: indexed refs, chunk counts, the on-disk index
size, and active builds.

```bash
$ rbtr status
✓  5.8k chunks  1.2 GiB · ~/.local/share/rbtr/index.duckdb
   aa2ecc4bbefb (HEAD, main)  5.8k indexed  5.8k embedded ✓
```

The chunk count is this repo's. The size covers the registry at
the path shown, every project file and the [opinion store](#rbtr-opinion).
Embeddings account for most of the index size. `--workspace every` breaks
the counts down by repo.

When the repo's index is not ready, status says which part is
missing:

```bash
✗  the index does not exist
✗  this repo is not indexed  1.2 GiB · ~/.local/share/rbtr/index.duckdb
!  this ref is not indexed; 2 other refs of this repo are  1.2 GiB · ~/.local/share/rbtr/index.duckdb
```

The first means the index holds no repo yet; the second, that
it holds others but not this one; the third, that reads fall back to the
latest indexed commit until the current one is built. With no
daemon running, status reads the index itself and adds
`rbtr is not running` on stderr.

A dirty working tree is indexed together with its untracked
files, so new work is searchable before `git add`. When git lists
more untracked files than `max_untracked_files` (1,000 by
default), usually data, caches or nested checkouts, none of them
are indexed, and status says so:

```bash
!  6489 untracked files in /home/me/projects/rbtr not indexed (over max_untracked_files): add their directories to .gitignore or .git/info/exclude
```

Pass `--workspace every` to list every indexed repo in the
shared store, grouped by repo. `--workspace` takes the short forms
[search](#rbtr-search-query) does, and so do `gc` and `unwatch --stale`:

```bash
$ rbtr status --workspace every
✓  indexed repos  1.2 GiB · ~/.local/share/rbtr/index.duckdb
  /home/me/projects/ukf
     a4aa7830ad87 (HEAD, main)  68.8k indexed  68.8k embedded ✓
  /home/me/projects/rbtr
     aa2ecc4bbefb (HEAD)  5.8k indexed  5.8k embedded ✓
```

### `rbtr config`

The configuration in force and the language plugins loaded.
Reports the running daemon's live config when one is up,
otherwise what a daemon would load from this directory,
noting which on stderr.

```bash
rbtr config
```

### `rbtr daemon`

```bash
rbtr daemon start     # start the daemon
rbtr daemon stop      # stop it
rbtr daemon status    # show daemon process and connection details
```

Starts automatically on first `rbtr watch` or `rbtr search`.
Use [`rbtr status`](#rbtr-status) for the index and current background job.
A running daemon can still be indexing a snapshot or computing its embeddings.

### `rbtr gc`

Garbage-collect old index data. **Destructive and not undoable** —
it permanently deletes indexed commits/chunks. Always preview with
`--dry-run` first. The daemon also runs a gc of its own when idle
(see **When it runs** below).

```bash
rbtr gc                           # this repo (keeps branches/tags + watch set)
rbtr gc --workspace every         # every indexed repo
rbtr gc --keep watched-only       # keep only HEAD and watched refs
rbtr gc --keep head-only          # keep only HEAD
rbtr gc --keep-refs main,release  # keep only HEAD plus these refs
rbtr gc --no-compact              # skip the disk-reclaiming rewrite
rbtr gc --dry-run                 # preview what would be dropped
```

`rbtr gc` collects the current repo by default. `--workspace every` reclaims
across **every** indexed repo at once, keeping `watched` or
`watched-only`. `head-only` and `--keep-refs` name one repo's refs, so
scope those with `--repo-path`. A repo and its linked worktrees share
their chunks, so a plain `rbtr gc` frees the chunks no checkout of the
repo references any more.

By default it keeps HEAD, every local branch and tag, and
every watched ref (plus the current worktree), dropping only
genuinely unreferenced commits — so a routine gc never
discards anything still reachable. `--keep watched-only` keeps
just HEAD and the watch set, dropping unwatched branches and
tags (the way to reclaim refs you no longer index).

The rest: `--keep head-only` keeps only HEAD; `--keep-refs`
keeps HEAD plus the refs you name. A run
keeps one set, so naming a second is refused.

If the daemon is mid-build or mid-embed when you run it, gc waits
for that work to commit before it starts — usually a second or two,
longer if a large repo is building.

After deleting, gc rewrites the repo's index file to hand the freed
disk space back to the operating system — deleting alone keeps that
space inside the file, so it never shrinks on its own. Searches keep
running throughout. The rewrite reports the size change
(`index 2.0 GiB → 1.2 GiB (-819.2 MiB)`). Pass `--no-compact` to skip
it.

**When it runs.** The daemon keeps the index tidy on its own. Once it
has had nothing to build or embed for ten minutes, and at most every
six hours, it stops watching refs that no longer exist, forgets
checkouts gone for three hours, collects every repo as
`rbtr gc --workspace every` does, and rewrites each repo's file that has
grown to twice its size since it was last rewritten. pi's footer shows
it as `collecting`. Run gc by hand for more than that: when you have
stopped indexing refs and want the space back (`--keep watched-only`,
after `rbtr unwatch --stale --workspace every` has dropped the branches that
no longer exist), or to rewrite the files now.

Growth is driven by embeddings, one vector per chunk, so the
size tracks how many distinct chunks every indexed repo holds
between them — not how many repos there are. Branches sharing
most of their content cost little; a long-lived branch that
diverges widely, or a second unrelated repo, costs
proportionally. `rbtr status --workspace every` shows the split.

### `rbtr opinion`

Keep a coding preference in your own words, with a diff showing what
you would change. All your repositories share the same opinion store,
`opinions.duckdb` beside the index. Rebuilding or cleaning the index
leaves it alone.

For example, save a change to an early return in `early-return.diff`:

```bash
rbtr opinion record --language python \
  --statement "Return early rather than nest the success path." \
  --example-file early-return.diff
```

List your live opinions, oldest first, then retract one by its ID:

```text
$ rbtr opinion list
38439d5ba8c43578  python  live  2026-12-05 00:28  stated  /work/shop
  Return early rather than nest the success path.
-    if user:
-        return user.name
-    return None
+    if not user:
+        return None
+    return user.name
$ rbtr opinion retract 38439d5ba8c43578
retracted  38439d5ba8c43578
```

Use `--example-file -` to read the diff from stdin. The record keeps
the current repo's path as provenance, when there is one, and its
`--origin`: `stated` by default, `feedback` on an agent's work, or
`review`. Use `--supersedes` with the ID of a live opinion in the
same language to replace it. To find withdrawn or replaced opinions,
use `rbtr opinion list --states retracted,superseded`; add `--language`
to narrow the list.

## Output modes

- **TTY**: rich-formatted text with syntax highlighting.
- **Piped / `--json`**: a single JSON object — the full response
  model, serialised in one pass (the same shape the daemon returns).
  An error is one too: `{"kind":"error","code":…,"message":…}` on
  stdout, with a non-zero exit code.

Example from `rbtr search --json`:

```json
{"kind":"search","results":[{"name":"fuse_scores","kind":"function","file_paths":["src/rbtr/index/search.py"],"score":0.49,...}],"resolved":{"sha":"4a6a6ffc…","source":"head"}}
```

A read names the snapshot it read as `resolved`: its SHA, and
how it was chosen — the ref you named (`requested`), `head`,
the dirty working tree (`worktree`), or the latest indexed
commit when the one asked for is not indexed yet
(`latest_indexed`). Reads scoped with `--file-path` echo the
paths they used, repo-relative.

See [Daemon protocol][arch-daemon-protocol]
for the full response models.

[arch-daemon-protocol]: https://github.com/janrito/rbtr/blob/main/packages/rbtr/ARCHITECTURE.md#daemon-protocol

## Logs

The daemon writes structured logs — one JSON object per line — to
`daemon.log` in the log directory, rotating at 10 MiB and keeping five
backups. CLI commands log to stderr: coloured on a terminal, JSON when
piped. stdout is reserved for command output, so logs never pollute a
`--json` result.

Raise verbosity with `--log-level` or the `RBTR_LOG_LEVEL`
environment variable:

```bash
rbtr --log-level debug search "retry logic"   # DEBUG to stderr
RBTR_LOG_LEVEL=debug rbtr status              # same, via env
```

`rbtr config` shows the log directory (`log_dir`); tail the daemon log
with any JSON-aware tool:

```bash
tail -f <log_dir>/daemon.log
```

See [ARCHITECTURE.md][arch-observability] for the logging
pipeline and how requests are correlated.

[arch-observability]: https://github.com/janrito/rbtr/blob/main/packages/rbtr/ARCHITECTURE.md#observability

## Configuration

`{config_dir}/config.toml`. Environment variables with
`RBTR_` prefix override file values. Run `rbtr config` to
see the full rendered config with all defaults.

Notable settings:

- `embed` — compute and use embeddings (on by default). With
  `RBTR_EMBED=false` no model runs: search ranks by the
  lexical and name signals, and new chunks are not embedded.
  Embeddings already stored are kept. A daemon reads it when
  it starts.
- `embedding_model` — HuggingFace GGUF model ID.
- `search_weights` — per-query-kind fusion weights
  `(alpha, beta, gamma)` for the semantic, lexical, and
  name-match channels.
- `follow_steps` — how many re-exports, star imports or bases
  resolving a call follows before it stops (8).
- `edge_weights` — how much an edge of each kind (`imports`,
  `calls`, `inherits`, `documents`, `configures`) counts towards a
  result's importance and its closeness to the diff; 1 each by
  default, 0 to leave a kind out.
- `reranker_model` — cross-encoder GGUF model ID. Set to
  `""` to disable reranking.
- `reranker_settings` — per-query-kind reranker pool size
  and blend weight.
- `duckdb_memory_limit` — memory the index database may use
  (1 GiB by default). Past it, a query spills to disk beside the
  index, or fails with an error that names this setting.
- `duckdb_threads` — threads the index database runs a query on;
  by default half the cores, at most one per 128 MiB of
  `duckdb_memory_limit`.
- `max_untracked_files` — the most untracked files a dirty working
  tree may hold and still have them indexed (1,000 by default).
- `maintenance_idle_s` / `maintenance_interval_s` — how long the
  daemon must have been idle before it maintains the index (600 s),
  and the least time between two passes (6 h).
- `forget_after_s` — how long a checkout may be gone before the
  daemon forgets it (3 h).
- `compact_growth_ratio` — how many times its size after the last
  rewrite a repo's file may grow before the daemon rewrites it (2).
- `retire_delay_s` — how long a rewritten file's old copy stays, so
  searches already running finish on it (60 s).
- `log_level` — root log level (`DEBUG`, `INFO`, …).
- `log_format` — `auto` (console on a TTY, else JSON), `console`,
  or `json`.
- `log_max_size` / `log_backup_count` — `daemon.log` rotation size
  and backup count.

Run `rbtr config` to see every field with its current
value.

Query expansion (keywords and variant rephrases) is
client-supplied: the caller passes `keywords` and `variants`
on `SearchRequest`. In pi sessions the LLM generates these
automatically via tool-call parameters.

Directories are resolved via [platformdirs]. Four are
independently overridable: `--data-dir`, `--log-dir` and
`--cache-dir`, and `RBTR_CONFIG_DIR` for the directory
holding `config.toml`. `runtime_dir` is derived from
`hash(data_dir)` — never overridable. rbtr writes a
`.gitignore` of `*` into the data, log and cache
directories, so one placed inside a repository leaves
that repository's working tree unchanged.

[platformdirs]: https://platformdirs.readthedocs.io/

## Hardware acceleration

The default installation builds `llama-cpp-python` from PyPI for the local
machine. To use a prebuilt accelerator backend, select one of the upstream
indexes. Their URLs follow
`https://abetlen.github.io/llama-cpp-python/whl/<backend>`.

For example, install the CUDA 12.4 wheel:

```bash
uv tool install \
  --index https://abetlen.github.io/llama-cpp-python/whl/cu124 \
  "rbtr[languages]"
```

Or install the Vulkan wheel:

```bash
uv tool install \
  --index https://abetlen.github.io/llama-cpp-python/whl/vulkan \
  "rbtr[languages]"
```

Choose a backend compatible with the machine's drivers and platform. See the
[llama-cpp-python installation documentation][llama-install] for the current
backend names and requirements.

[llama-install]: https://github.com/abetlen/llama-cpp-python#installation

## Supported languages

Languages with tree-sitter grammars get structural
extraction (symbol-level chunks, imports, scope
detection). Everything else gets line-based chunking, so it
stays searchable without structure.

Each language is a separate package. `rbtr config` lists the
ones this install loaded; the [repository
README][repo-languages] has the full set with the
extra to install for each.

[repo-languages]: https://github.com/janrito/rbtr/blob/main/README.md#languages

Comments are indexed too. A comment block above a definition
becomes part of that definition's chunk; one standing on its
own — a banner, a licence header, a note between functions —
becomes its own searchable chunk.

Code embedded in another file is indexed in its own
language. A fenced code block in Markdown is extracted as
chunks of that language at its real line numbers, so a
Python example in a README is searchable as Python.
HTML and single-file components (Svelte, Vue) extract
inline `<script>` / `<style>` the same way; an SFC's markup
template is indexed too, named after the component file.

See [ARCHITECTURE.md][arch-language-plugins]
for how the plugin system works.

[arch-language-plugins]: https://github.com/janrito/rbtr/blob/main/packages/rbtr/ARCHITECTURE.md#language-plugins

## Writing a language plugin

rbtr's core ships no languages of its own — each is a separate,
installable package, `rbtr-lang-<lang>`, that registers with rbtr
through a `rbtr.languages` entry point. Installing the package is what
registers it; nothing else does.

Most of a plugin is optional. Only `id` is required, and for most
languages a query and a grammar are all you add on top.

### The smallest plugin that works

Two files and an entry point. The query says which nodes to capture:

```scm
; src/rbtr_lang_swift/swift.scm
(function_declaration
  name: (identifier) @_fn_name) @function
(class_declaration
  name: (type_identifier) @_cls_name) @class
(import_declaration
  (identifier) @_import_module) @import
(source_file
  (comment) @comment)
```

The registration names the language and points at that query:

```python
# src/rbtr_lang_swift/plugin.py
from __future__ import annotations
from rbtr.languages.registration import (
    LanguageRegistration,
    QueryExtraction,
    load_query,
)

swift = LanguageRegistration(
    id="swift",
    extensions=frozenset({".swift"}),
    grammar_module="tree_sitter_swift",
    extraction=QueryExtraction(
        query=load_query(__package__, "swift"),
        scope_types=frozenset({"class_declaration"}),
    ),
)
```

And the entry point tells rbtr where to find it:

```toml
[project.entry-points."rbtr.languages"]
swift = "rbtr_lang_swift.plugin:swift"
```

That is a complete plugin. The generic extraction does the rest:
parsing, capture matching, scope detection, chunk construction, and
comment grouping. Everything below is for languages
that need more than this.

### The package

Lay the package out as a standard `src` distribution:

```text
rbtr-lang-swift/
  pyproject.toml
  README.md
  src/rbtr_lang_swift/
    __init__.py
    plugin.py
    swift.scm       # tree-sitter query, shipped as package data
    py.typed
```

```toml
# pyproject.toml
[build-system]
requires = ["uv_build>=0.11.26,<1"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-name = "rbtr_lang_swift"

[project]
name = "rbtr-lang-swift"
version = "0.1.0"
requires-python = ">=3.13"
dependencies = ["rbtr", "tree-sitter-swift"]

# How rbtr discovers the plugin: the value points at a module-level
# `LanguageRegistration`, named by its language id.
[project.entry-points."rbtr.languages"]
swift = "rbtr_lang_swift.plugin:swift"

[dependency-groups]
dev = ["rbtr[test]"]   # the test harness (syrupy + pytest-cases)
```

### Capture conventions

A capture's name decides the chunk kind. Ten produce chunks:

| Capture          | Name capture      | Produces                                                                             |
| ---------------- | ----------------- | ------------------------------------------------------------------------------------ |
| `@function`      | `@_fn_name`       | a function                                                                           |
| `@method`        | `@_method_name`   | a method (a `@function` whose nearest scope is class-like is promoted automatically) |
| `@class`         | `@_cls_name`      | a class, struct, enum, trait, or other named collection of declarations              |
| `@variable`      | `@_var_name`      | a module-level variable or constant                                                  |
| `@test_function` | `@_test_name`     | a test, named by its description (RSpec's `describe` and `it`); no call reaches it   |
| `@import`        | `@_import_module` | an import for the edge graph; a statement of several modules is one import of each   |
| `@doc_section`   | `@_section_name`  | a prose section                                                                      |
| `@config_key`    | `@_section_name`  | a config or data key — JSON object keys, TOML tables, YAML mappings, HCL blocks      |
| `@comment`       | —                 | a comment; see below                                                                 |
| `@statement`     | —                 | a statement the file runs (an `if __name__` block), one chunk holding what is in it  |

Helper captures do not produce chunks of their own: `@_scope`
contributes a scope segment that lexical nesting cannot reach (a Go
method's receiver type), and `@_docstring` marks an interior docstring.
Any capture starting with `_` is read but never becomes a chunk. Any
other name must be one in the table, or the build fails naming it
(`QueryCaptureError`): a misspelt `@statment` would capture nothing.

**One node, one chunk.** Two patterns capturing one node make one chunk
with every import they make, named by their names joined: a JSON `$ref`
captured as `@config_key` and `@import` is one key that imports, and
`low, high = 1, 9` one variable named `low, high`. The narrower kind names it: a
`@test_function` over a `@function` or `@method`, and any kind over
`@import` or `@statement`. Any other pair of kinds on one node is a
defect the build reports (`kind_overlap` in the log,
`IndexResult.kind_overlaps`); keep such patterns apart with predicates.
Ruby's query reads a `require` and an RSpec `describe`, two calls of
one shape, by the name called: `(#eq? @_call_name "require")` makes an
import, `(#any-of? @_call_name "describe" "context" "feature")` a test.

**Top-level statements.** Declare as `@statement` the compound statements
a file runs at its root: an `if`, `try` or `with` block, a loop, a call
that takes a callback or spans lines. A one-line statement needs no
declaration: it is a fragment, and adjacent ones join into one. Capture a
test or route on the statement node itself, so the statement and the
named capture share a span and make one chunk. Capture comments where
definitions sit (the root, a class body), not inside function bodies or
callbacks, where they would cut the statement around them into
fragments. Several fragments on one statement's lines in a sample's
outline mean a capture inside it, or a statement to declare.

**Headings a grammar leaves flat.** Where a grammar gives a heading no
node holding its text, state the heading's level and the engine nests it:
`(#set! level "2")` gives its level as a number (Markdown's `##`, or a
`-` underline), and an `@_level` capture gives it as a style, ranked by
the order in which each style is first used in the file (rST's
adornments). The heading then holds its text up to the next one and is
scoped under the nearest earlier one of a higher level.

**Calls and bases.** Capture a call's callee as `@_call` and each of a
class's bases as `@_base`; the engine records them on the innermost
chunk around them (a call in a method is the method's, a module-level
call a fragment's, a base the class's), for the edge graph. The callee's
text becomes a path, split on `.`, `?.`, `::` and `->` and kept only
when every part is a name, so `models.CharField(…)` records `models` →
`CharField` and `x[0].m()` records nothing. Capture the names that reach
the enclosing class as `@_self` (its instance) and `@_super` (its bases):
a path starting where one starts reads from it. Capture a call to the
bases' method of the caller's own name, as Ruby's bare `super`, as
`@_super_call`. Capture a function's
locals (parameters, assignment targets) as `@_local`, with their written
type, an annotation or the callee assigned to them, as `@_local_type` in
the same match: a call through a local is on a value, recorded with the
local's type and making no edge, so `def run(f): f()` makes no edge to a
module-level `f`.

```scheme
(call function: (_) @_call)
(class_definition superclasses: (argument_list [(identifier) (attribute)] @_base))
((identifier) @_self (#any-of? @_self "self" "cls"))
((identifier) @_super (#eq? @_super "super"))
```

**Shaping a capture.** Where the grammar leaves syntax inside one leaf,
strip it in the query with tree-sitter's `#strip!` directive, which the
engine applies to the name and import values a capture gives:
`` (#strip! @_import_names "^`~[^`]*\\.|^`|`$") `` names the rST role
`` :func:`~pkg.greet` `` `greet`, and `(#strip! @_section_name "^_|:$")`
the rST label `.. _intro:` `intro`. Put `#set!` before a pattern's
predicates (py-tree-sitter 0.26.1 crashes otherwise).

**Imports.** Each import a chunk makes is an entry of its `metadata.imports`: its
module, names, bindings and language hint. `@_import_module` gives the module straight
from the query, stripping `<>` and `"` delimiters, and `@_import_names` its names, every
captured node in order. A query states what an import binds in the importing file:
`@_bind_name` and `@_bind_local` of one match bind a name under a local
(`from m import a as b`), a name alone binds it under itself, and a local alone binds
the module (`import numpy as np`). Every match on one statement and module counts, so a
pattern per alias adds up to one import, and matches on one statement with different
modules are the imports of one chunk (`import os, sys`). `(#set! import.names "*")`
imports every name, `(#set! import.prefix "./")` writes `./` before the module, reading
it from the file's directory (Ruby's `require_relative`; Rust's `mod util;` writes
`self::`), and `import.language_hint` directs resolution when the target is a different
language — an HTML `<script src>` pointing at JavaScript, say. `#strip!` cuts what is
written but not part of the module: Go binds an unaliased import under its path's last
segment by stripping the rest, and JavaScript drops a written extension. The query
states the whole import; there is no Python hook for one.

**Comments.** Capture your grammar's comment nodes as `@comment`,
scoped to the file root, plus the module docstring where the language
has one. A block directly above a definition folds into that
definition's chunk; a block standing on its own becomes a `comment`
chunk; a comment trailing code stays with that statement. The engine
does this identically for every language — see
[ARCHITECTURE][arch] for the rules.

[arch]: https://github.com/janrito/rbtr/blob/main/packages/rbtr/ARCHITECTURE.md

### When a query is not enough

Three overrides handle what captures cannot express. Each attaches to
the registration as a decorator, or as a plain call to reuse an
existing function:

| Override           | For                                                                                                   |
| ------------------ | ----------------------------------------------------------------------------------------------------- |
| `name_extractor`   | a display name the query cannot capture — an HCL block named by its type and labels                   |
| `scope_extractor`  | a scope tree ancestry cannot reach — a CSS nested rule under its parent selector, a TOML dotted table |
| `chunker`          | a whole language whose structure captures cannot express                                              |

The first two are **wrap-style**, like pydantic's `WrapValidator`:
the first argument is the built-in resolver, so you delegate to it and
refine the result rather than importing the default.

```python
@swift.name_extractor  # fresh, inline
def swift_name(
    resolver: NameResolver, capture_name: str, node: Node, caps: dict[str, list[Node]]
) -> str:
    return resolver(capture_name, node, caps).removesuffix("!")  # delegate, then tweak


swift.name_extractor(shared_swift_name)  # or reuse an existing function
```

An override that does not delegate simply ignores its `resolver`.
Unset ones fall back to the engine defaults.

### How your language's references resolve

An `@import` capture gives the edge graph a module string. The registration
declares how that string names files for its language:

| Field                    | Says                                                                                                                                                                |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `module_style`           | whether an import is a path (`./b`, `../b`, `b.css`) or a dotted name (`pkg.b`, `..pkg.b` one level up)                                                             |
| `source_roots`           | directory prefixes tried in turn, for a language whose imports are written from a `src` root                                                                        |
| `path_substitutions`     | prefix rewrites, for an alias that is not a directory — Rust's `crate::` under `src/`                                                                               |
| `index_files`            | the file that stands for a directory: `__init__.py`, `index.js`, `mod.rs`, `Cargo.toml`                                                                             |
| `package_directory`      | that a directory *is* a unit, so a reference to one reaches every file in it                                                                                        |
| `manifest`               | a repository file whose text supplies further substitutions, read per repository                                                                                    |
| `section_names`          | how a link's fragment compares with a section's name: as written, or folded like a heading's anchor                                                                 |
| `parent_module`          | the word a module path starts with to climb one level, as Rust's `super`                                                                                            |
| `current_module`         | the word a module path starts with to name the importing module itself, as Rust's `self`                                                                            |
| `directory_module_files` | the file names that are their directory's module, as Rust's `mod.rs`, `lib.rs` and `main.rs`; any other file's child modules sit in the directory named by its stem |
| `members_in_scope`       | that a method's unqualified names reach its class's members, as Java's and Ruby's implicit `this`                                                                   |
| `directory_scope`        | that a directory's files see each other's top-level names without imports, as a Java or Go package                                                                  |
| `linked_functions`       | that a function is one across files by its scope and name, as C's prototype and definition, so a call reaching one reaches each                                     |
| `member_order`           | the order a class's bases are searched for a member it lacks: as written (`listed`), last written first (`reversed`, Ruby), or shallowest first (`nearest`, Go)     |

Import `ModuleStyle`, `SectionNames` and `MemberOrder` from `rbtr.domain.models`.
Record a module as the language writes it: `./b` and `../lib/b` for a
path, Python's `..core` for a dotted module, Rust's `super::b` with its
parent word. Resolution reads the prefix as a depth from the file, by the
language's `module_style` and module words.

A path-style reference is tried beside its source after root lookup, so
`@import "b.css"` in `css/a.css` reaches `css/b.css` when root lookup finds
nothing. Set
`package_directory` only where the language means the whole directory — a
Go package, a Terraform module — since it otherwise makes a link to a
directory reach every file inside.

`manifest` is for a prefix written down in the repository rather than in
the language. Go declares one:

```python
go = LanguageRegistration(..., manifest="go.mod", package_directory=True)


@go.manifest_reader
def go_module_prefix(text: str) -> tuple[tuple[str, str], ...]:
    """`module example.com/m` makes `example.com/m/b` the directory `b`."""
    match = re.search(r"^\s*module\s+(\S+)", text, re.MULTILINE)
    return ((f"{match.group(1)}/", ""),) if match else ()
```

A link's fragment, or a role such as rST's `:ref:`, reaches a section
by its name. Make whatever a reference can name a section of that name,
a label as well as a heading. If your renderers turn a heading into an
anchor (`Getting Started` → `#getting-started`), declare
`section_names=SectionNames.FOLDED`. A role that names something and no
file says where it lives with `(#set! import.language_hint "<language>")`.

Put a file in the plugin's sample that references a sibling inside a
subdirectory, so the sample's edge snapshot records the edge a build
infers. Nested because two files at the repository root cannot tell a
reference to a sibling from a reference from the root.

### Chunker-based plugin

Use a custom chunker when extraction must combine syntax nodes into
units a query cannot describe, such as a component's markup template.
The chunker receives the grammar from the manager:

```python
# src/rbtr_lang_example/plugin.py
from __future__ import annotations
from collections.abc import Iterator
from typing import TYPE_CHECKING
from tree_sitter import Parser
from rbtr.domain.models import Chunk, ChunkKind, Section, Span
from rbtr.languages.registration import LanguageRegistration, last_line

if TYPE_CHECKING:
    from tree_sitter import Language, Range

example = LanguageRegistration(
    id="example",
    extensions=frozenset({".ex"}),
    grammar_module="tree_sitter_example",
)


@example.chunker
def chunk_example(
    file_path: str,
    blob_sha: str,
    content: str,
    grammar: Language,
    ranges: list[Range] | None = None,
) -> Iterator[Chunk]:
    parser = Parser(grammar)
    if ranges is not None:
        parser.included_ranges = ranges  # serve as an injection target
    tree = parser.parse(content.encode())
    for node in tree.root_node.children:
        yield Chunk(
            blob_sha=blob_sha,
            file_path=file_path,
            role=Section(kind=ChunkKind.DOC_SECTION, name=""),
            content=node.text.decode(),
            span=Span(
                start=node.start_point[0] + 1,
                end=last_line(node),
                start_byte=node.start_byte,
                end_byte=node.end_byte,
            ),
        )
```

A span's lines are 1-based and inclusive; its bytes are the node's
offsets, the end exclusive, and the chunk's content is exactly those
bytes. Take the last line from `last_line`: tree-sitter rows are
0-based, and a node that consumes its trailing newline ends at column 0
of a row it does not occupy, so adding one to the end row overshoots
such a node by a line. Core makes a chunk's id from its blob, file
language and bytes.

A file whose name claims no language, such as `notes.txt`, can still
be read as yours by its content. List patterns that mark your
language in `content_signals`; the language whose signals match most
often in the file's first `content_sniff_chars` characters is chosen:

```python
example = LanguageRegistration(
    id="example",
    extensions=frozenset({".ex"}),
    content_signals=(re.compile(r"^@@ ", re.MULTILINE),),
)
```

Content also decides an extension two languages claim. C and C++ both
claim `.h`, so a `.h` file is read as whichever of the two its content's
signals favour, and as the first of them by name when none match: a
header declaring a class with a body is C++, a plain C header stays C.

### Testing the plugin

A plugin's tests build source files as rbtr builds a repository, read back
what an agent would ask, and check it. The `rbtr[test]` extra (in your
`dev` group) provides `syrupy` and `pytest-cases`, and its pytest plugin
provides the fixtures, so no `conftest.py` is needed. Lay the tests out
beside the code:

```text
src/rbtr_lang_swift/tests/
  __init__.py
  cases_extraction.py
  test_extraction.py
  test_detection.py
  test_samples.py
  test_imports.py
  samples/swift/...
  samples/imports/<scenario>/...
  __snapshots__/
```

Everything a test needs is in `rbtr.testing`:

| Name                                       | From                      | What it does                                                                                                                                 |
| ------------------------------------------ | ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `indexed`                                  | fixture                   | `with indexed(files) as build:` builds `{path: text}`, or a sample directory, and yields the build: its `index` and `build_index`'s `result` |
| `outline(build)`                           | `rbtr.testing.reads`      | the symbols of every committed file (or of the paths given), as `list-symbols` gives them                                                    |
| `read(build, symbol)`                      | `rbtr.testing.reads`      | a symbol's definitions with their text, as `read-symbol` gives them                                                                          |
| `assert_reached(build, reached)`           | `rbtr.testing.assertions` | each target is reached by exactly the chunks listed                                                                                          |
| `assert_every_line_in_a_chunk(build)`      | `rbtr.testing.assertions` | no non-blank line of a committed file falls outside a symbol                                                                                 |
| `assert_no_undecided_kind_overlaps(build)` | `rbtr.testing.assertions` | no node is captured as two kinds neither narrows                                                                                             |
| `snapshot_json`                            | fixture                   | snapshots a value as JSON                                                                                                                    |

A case returns its files and what they should give. A file of more than
one line is a `"""\` block, never a string of escaped newlines:

```python
# cases_extraction.py
from pytest_cases import case

type SymbolCase = tuple[dict[str, str], list[tuple[str, str, str]]]


@case(tags=["symbol"])
def case_function() -> SymbolCase:
    return {"greet.swift": "func greet() {}\n"}, [("function", "greet", "")]


# test_extraction.py
from pytest_cases import parametrize_with_cases
from rbtr.testing import Indexed
from rbtr.testing.reads import outline


@parametrize_with_cases("files, expected", cases=".cases_extraction", has_tag="symbol")
def test_extracts_expected_symbols(indexed: Indexed, files: dict[str, str], expected: list) -> None:
    with indexed(files) as build:
        symbols = [(s.kind, s.name, s.scope) for s in outline(build)]
    assert symbols == expected
```

A call, a base or an import is checked as what reaches its target. A
case for one is a small project and, for each target `(path, symbol)`,
the chunks that reach it, `(path, name, edge)`:

```python
# test_imports.py
import pytest
from rbtr.testing import Indexed
from rbtr.testing.assertions import Referrer, Target, assert_reached


@pytest.mark.parametrize(
    ("files", "reached"),
    [
        (
            {
                "app.swift": """\
import Util

func run() { log() }
""",
                "Util/log.swift": "func log() {}\n",
            },
            {
                ("Util/log.swift", "log"): {
                    ("app.swift", "import Util", "imports"),
                    ("app.swift", "run", "calls"),
                },
            },
        ),
    ],
)
def test_each_target_is_reached_by_exactly_the_chunks_named(
    indexed: Indexed, files: dict[str, str], reached: dict[Target, set[Referrer]]
) -> None:
    with indexed(files) as build:
        assert_reached(build, reached)
```

A target that no symbol of its path names fails the check, so a
misspelt target expected to be reached by nothing cannot pass. List the
definitions a wrong lookup would reach, with no referrers, as well as the
ones a right lookup reaches.

A sample is an example project in `samples/`, which `indexed` builds
from its directory, and its outline is snapshotted. Two rules hold over
every sample project: every non-blank line sits in a chunk, and every
span of a file is one chunk, so no node is captured as two kinds neither
narrows. Core checks both over each installed plugin's `tests/samples/`
(each project directory, each under `imports/` and `calls/`, each loose
file), and fails a plugin with no samples; a plugin outside this
repository calls the two checks on its own sample projects:

```python
# test_samples.py
from pathlib import Path

from rbtr.testing import Indexed
from rbtr.testing.assertions import (
    assert_every_line_in_a_chunk,
    assert_no_undecided_kind_overlaps,
)
from rbtr.testing.reads import outline
from syrupy.assertion import SnapshotAssertion


def test_extraction_matches_snapshot(indexed: Indexed, snapshot_json: SnapshotAssertion) -> None:
    with indexed(Path(__file__).parent / "samples" / "swift") as build:
        assert outline(build) == snapshot_json
        assert_every_line_in_a_chunk(build)
        assert_no_undecided_kind_overlaps(build)
```

A failing check is reported at the test's line, with pytest's diff.

Read a change in the snapshot as a change in what a user sees. A symbol
of kind `fragment` is code no query names: one holding a definition is a
capture the query is missing. A new uncovered line is syntax no chunk
reaches. Regenerate the golden files after an intended change with
`pytest --snapshot-update`, and read the diff before committing it.

The files the plugin claims are its own facts, tested the same way, as
the language rbtr reads a file as:

```python
# test_detection.py
import pytest
from rbtr.testing import Indexed
from rbtr.testing.reads import outline


@pytest.mark.parametrize(("path", "language"), [("App.swift", "swift")])
def test_claims_its_files(indexed: Indexed, path: str, language: str) -> None:
    with indexed({path: ""}) as build:
        assert {symbol.language for symbol in outline(build)} == {language}
```

A plugin's tests import from rbtr only `rbtr.testing` and its `reads`
and `assertions`, and `rbtr.domain.models`.

### Installing the plugin

Installing the package is all it takes — the entry point auto-registers.
(Two packages claiming the same language id is a conflict and raises.)

- **Any third-party language:** `pip install rbtr-lang-swift` (it
  depends on `rbtr`).
- **A language rbtr blesses as an extra:** rbtr lists
  `swift = ["rbtr-lang-swift"]` in its own `[project.optional-dependencies]`,
  so `pip install rbtr[swift]` works.
- **A default language:** rbtr lists the package in its own
  `[project.dependencies]`, so plain `pip install rbtr` pulls it.

### Re-indexing after a plugin change

When you change a plugin's extraction logic — its query, chunker, or
anything that shapes the chunks it emits — bump
`extraction_serial` on the registration. Each stored chunk records its
own language's serial. On the next build, a file whose chunks carry an
different contributor serial needs re-extraction; leaving the serial
unchanged keeps the existing chunks. A chunk whose span is unchanged
keeps its id, and its embedding while its name and content are
unchanged. That build also brings up to date
what every other indexed commit sharing those files knows of them: their
references are worked out again from the new chunks, so `find-refs` at an
older commit answers from what the plugin extracts now. It is independent
of the package version —
bump it whenever extraction output changes, including during development
before a release. See
[ARCHITECTURE.md][arch-dedup]
for the dedup mechanism.

[arch-dedup]: https://github.com/janrito/rbtr/blob/main/packages/rbtr/ARCHITECTURE.md#content-addressed-chunks-and-blob-dedup

## Graceful degradation

- **No grammar** → line-based plaintext chunking.
- **No embedding model** → structural index works, semantic
  search skipped.
- **No client-supplied expansion** → search runs on the
  original query only (no keyword or variant widening).
- **No reranker model** → search returns fusion-ranked
  results without cross-encoder reranking.
- **No index yet** (a read before the first build) → error
  with guidance to run `rbtr watch`.

## Development

Development requires Python 3.13, uv, Node.js 22.19 or later,
npm, and just.

```bash
git clone <repo-url>
cd rbtr
just setup    # uv sync + npm install
just check    # lint, typecheck, and every test suite
```

`just setup` builds `llama-cpp-python` from PyPI; on macOS that build
already uses Metal. On Linux or Windows, add an extra to sync a prebuilt
backend instead, one of `cpu`, `vulkan` or `cuda` (CUDA 12.4):

```bash
uv sync --all-packages --extra cuda
```

See [ARCHITECTURE.md][arch] for internals.

## License

MIT
