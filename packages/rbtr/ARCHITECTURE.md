# Architecture

Technical reference for contributors. For usage, see
[README.md](README.md).

## Overview

rbtr decomposes source files into named chunks (functions,
classes, methods, imports), connects them with a dependency
graph, and makes them searchable through three fused
retrieval channels.

![rbtr in context: you and your agents ask one daemon, which reads your
checkouts, runs local models and owns the index](docs/diagrams/context.png)

The diagrams in this file are draw.io sources in `docs/diagrams/`;
after editing one, `just diagrams` renders the PNGs beside them.

### The path a file takes

A build walks a git tree. Each file is matched to a language
and, unless its extraction is already current, read using that
language's plugin. The result is chunks: spans of source, each with
a kind, a scope, and a line range. The
chunks go into the project's DuckDB file; an edge pass infers imports and
doc links between them; a later, lower-priority pass embeds
them.

A query runs three channels over that table — name matching,
BM25, and vector similarity — fuses them into one score,
reranks the top candidates with a cross-encoder, and returns
the winners.

The daemon runs all of it in the background. It watches refs,
rebuilds when they move, and answers queries over ZMQ, so the
CLI and the pi extension read one index rather than each
keeping their own.

### Where things live

Modules only import from layers below them — no upward
dependencies. Top to bottom: `cli` → `daemon` → `index`
→ `languages` → `domain` (the pure kernel: data models,
extraction rules, identity and tokenisation). `config` sits just above the
kernel; `git` and `errors` are foundations below. The
layering is a DAG enforced by import-linter (run in
`just lint`), so boundary drift fails the build instead
of relying on convention. The runtime binds RPC and indexing together;
[import contracts](../../pyproject.toml) require their module independence
and keep RPC below its runtime owner.

![The layers: cli, daemon, index, languages and domain, each importing
only from those below it](docs/diagrams/components.png)

Inside `index` the imports point one way too, and import-linter
checks that as well. `Indexer` (`indexer.py`) uses that API for
[background indexing](#daemon); `watcher.py` derives work from Git and stored
intent. Neither imports daemon code. `Index` (`index.py`) is the index's API: the
reads, and the sessions that write. It owns a `Store` (`store.py`),
which holds the connection, the registry and every change to it, the
attached files, the routing and the per-thread cursors, and which
nothing else imports; `Index` hands registry changes to it.
`ProjectSession` writes a repo's rows. `refs.py` decides which
snapshot a read means, and `search` takes an index and ranks what
it returns. An index created with `writable=False` (the default)
rejects `session`, `register`, `forget` and `compact`.

![Indexer and finite operations use Index; Index owns Store and creates
finite write sessions](docs/diagrams/index-code.png)

### Chunk and symbol

The two words name the same thing from either side of the
API boundary. Internally it is a **chunk**: a source span shared
by snapshots that refer to the same extraction. On the wire it is a **symbol**,
because that is what a caller navigates by — in one of several
shapes, according to how much of it the command returns.
`rbtr.daemon.dto` is where one becomes the other, dropping the
persistence detail on the way out — see
[Storage models vs API DTOs](#storage-models-vs-api-dtos).

### Design priorities

1. **Language-agnostic.** Every file gets indexed. Languages
   with tree-sitter grammars get structural extraction;
   everything else gets line-based chunking.
2. **Local and offline.** Embeddings run on-device (GGUF on
   Metal/CPU). The index is a set of DuckDB files. No API calls.
3. **Incremental.** Builds are keyed by git blob SHA, and a
   chunk is a span of a blob: only changed files are
   re-extracted, embeddings persist, and byte-identical files
   share their chunks across a project's checkouts. Clones have separate
   project files and extract their own copies.

## Indexing

### Index pipeline

`build_index` turns a commit or working-tree snapshot into searchable
chunks and edges. It reads files from git, resolves their languages and
reuses extractions that are already current. The remaining files pass
through [extraction](#extraction) a hundred at a time.

A build is one transaction of three steps, so a failure or a stop leaves
the index as it was:

1. **Extract:** write any new chunks and the snapshot's file list.
2. **Edges:** connect the snapshot's full chunk set, including reused
   chunks, through imports, calls and documentation references; and
   again for every other indexed snapshot that lists a blob this build
   extracted again.
3. **Finish:** mark the snapshot indexed and delete what no snapshot
   claims.

![How a build indexes a snapshot: one transaction of three steps, for
extraction, edges and finishing, and the tables each writes](docs/diagrams/build.png)

Embedding runs afterwards as a lower-priority job. Name and keyword
search work as soon as indexing finishes; semantic search uses the
vectors as they become available. With `embed` off, the daemon creates
no embedder and retains existing vectors without using them.

![How chunks get vectors: a job after the build reads the chunks still
without one, embeds them in batches and stores each batch](docs/diagrams/embed.png)

### Language detection

Each git entry carries its path, blob SHA and bytes. The language
manager first matches a registered filename or extension. If neither
claims the file, the build uses the language recorded for that path in
an earlier snapshot, while that language is still installed: a file
whose plugin was removed is read as no language claims it. For a new
or changed file still unclaimed, it
checks the content signals plugins declare, within
`content_sniff_chars`. The fallback language is `plaintext`.

The build stores that choice as `file_snapshots.detected_language`, so
an extension-less file detected by content can reuse its language on
the next build. The selected plugin determines the file's extraction
strategy; see [Dispatch chain](#dispatch-chain).

### Content-addressed chunks and blob dedup

Snapshots share chunks within one project: a main checkout and its
linked worktrees use the same data file. A clone has its own project
file and extracts its own copy. [Index files](#index-files) describes
that boundary; [Record identity](#record-identity) defines the keys.

![How files become chunks once: two snapshots name the same blob for an
unchanged file, so they share its chunks](docs/diagrams/content-addressing.png)

A chunk's id hashes its blob, the language its file was read as, and
its byte span (`start_byte`, `end_byte`), so one span of a blob is one
chunk, whatever its kind and name. Bytes, not lines: several chunks can
share a line, as `kind = 1; kind = 2` does, or a JSON `},` that closes
an object and goes on with an array. Kind and name are not part of it:
a re-extraction that keeps a span keeps its id, and a renamed chunk is
the same row updated.

For each batch, `session.current_blobs` returns the current
`(blob_sha, file_language)` extractions. A pair is current when it has
stored chunks and every contributing language's extraction serial
matches the registry. The build reuses it only when its host language
matches the file's detected language. Reused files still receive a
snapshot row, which makes their existing chunks visible in the new
snapshot.

For example, `Panel.svelte` may contain Svelte markup, TypeScript and
CSS. Every chunk carries Svelte as its `file_language` and its own
language's extraction serial:

| Change                                                                | Build action                                                       |
| --------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Same blob, host language and contributor serials in a linked worktree | Reuse the extraction                                               |
| File content changes                                                  | Extract the new blob                                               |
| A newly installed plugin changes the detected host language           | Extract under that language                                        |
| TypeScript's extraction serial changes                                | Replace the whole Svelte extraction, including its embedded chunks |

Every file leaves at least one chunk in its host language. When it has
none naturally, such as an empty `__init__.py` or a script-only
component, extraction adds a content-less presence chunk. The stored
host chunk records that the file has been read even when its useful
content is entirely in embedded languages.

When re-extracting, `ProjectSession.replace_chunks` deletes the old
chunks for that `(blob_sha, file_language)` that the new extraction
does not produce, then upserts the new ones. A chunk produced again keeps
its embedding while its name and content are unchanged: the model reads
both, and neither is part of its id. So a serial bump re-embeds only the
chunks it changes. Other host-language extractions of the same bytes are
retained.

Every indexed snapshot that lists the blob, in any checkout of the
project, now reads the new chunks, so its stored edges are inferred again
from them, in the same transaction: an edge names chunk ids, and a
chunk that changed may have changed its id or what it imports and calls.
A stop between the chunks and those edges would leave a snapshot whose
edges name chunks it no longer reads. This happens when an extraction
serial changes; an ordinary edit makes a new blob, which no older
snapshot lists.

### Extraction

The service in `rbtr.languages.extract` coordinates the adapter and
domain rules. They exchange typed frames rather than retaining parse
trees across the batch:

```text
FileRow (path, blob, detected language, bytes)
  → adapter: parse files and embedded blocks
CaptureRow (names, scopes, spans), plus custom chunks and fallback files
  → domain rules: fold comments, materialise text, classify and order
PlacedChunkRow (chunk columns, file number and order)
  → staging: add identity, search tokens and extraction serial
ChunkStagingRow → ProjectSession
```

![A batch of files to its chunks: the adapter reads the files into
rows, the rules make and order the chunks, staging gives them ids and
tokens, and the write session stores them](docs/diagrams/extraction.png)

The adapter (`rbtr.languages.treesitter`) owns tree-dependent work:
query matching, plugin resolvers, scope ancestry and capture spans. It
also finds fragments for code no query names. Each tree is needed only
while its source is read; the rows retain the facts later rules need.
A custom chunker returns `Chunk` values, which the adapter converts to
the same chunk columns.

The domain rules (`rbtr.domain.rules`) work over the batch's values. They end each
capture before the whitespace its grammar folds into it (a Markdown paragraph's line
break), fold comments into definitions, slice source text by byte offset, promote
functions whose nearest scope is class-like to methods, and build plaintext windows.
Assembly combines the results, adds any required
[host-presence chunks](#content-addressed-chunks-and-blob-dedup), and orders each file's
chunks. `PlacedChunkRow` adds file and order to the shared `ChunkRow` columns; those
placement fields last only as long as assembly and grouping need them. The input bytes
preserve offsets even when invalid UTF-8 bytes must be replaced. Each rule is one lazy
plan, its schema checks part of the plan, collected before the next rule reads it
([why](#git-and-extraction)).

For example, this `client.py`:

```python
from time import sleep


class Client:
    # Wait before trying again.
    def retry(self):
        sleep(1)
```

produces:

| Kind   | Name                     | Scope    | Lines |
| ------ | ------------------------ | -------- | ----- |
| import | `from time import sleep` | —        | 1–1   |
| class  | `Client`                 | —        | 4–7   |
| method | `retry`                  | `Client` | 5–7   |

The query identifies a function and its enclosing class; the rules
make `retry` a method and fold its leading comment into both its span
and its documentation. The class still contains its body. Comments
inside definitions remain in their text; standalone comment blocks
become searchable `COMMENT` chunks. A top-level statement a language
declares (`@statement`, Python's `if __name__ == "__main__":`) is one
chunk, and what is captured inside it nests in it, as `retry` nests in
`Client` ([Declared statements](#git-and-extraction)). Scope paths join enclosing names
with `::`, so a nested class would give a method a scope such as
`Outer::Client`.

**Where a scope comes from.** A container the syntax tree does not nest is
still one container: its pieces share an address, and every reader treats
chunks of that address as its members. The address has three sources:

| Source                                        | Example                                                                        | Stated by                                                          |
| --------------------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| The enclosing node                            | Rust's `impl Order { fn save }`, a Ruby `class Order` reopened in another file | `scope_types`, read by the adapter                                 |
| A name the match states                       | Go's `func (o *Order) Save()`, C++'s `void Order::save()`                      | an `@_scope` capture, read by the adapter                          |
| The nearest earlier capture of a higher level | a Markdown or rST heading, which its grammar leaves flat                       | the query's level (`#set! level`, or `@_level`), decided by a rule |

The first two are facts the tree holds. The third follows from the order
and level of many rows, so the adapter records each capture's stated level
(or `@_level` style) and its source's end, and `rules.levelled` decides:
it ranks each levelled capture (its stated level, or its style's first
use in its source), ends its text at the next one or its source's end,
scopes it under the earlier ones of a lower rank still open, and drops
the fragments that start in its text: a fragment never spans a captured
node, so none crosses into the next heading's.

Staging (`staged_chunks`) adds the stable [chunk id](#record-identity),
[search tokens](#fts-index-lifecycle) and each chunk's extraction serial. A chunk's
content is exactly its file's bytes from `start_byte` to `end_byte`: trimming whitespace
moves the span's end, not the text, and the last line is the line of the span's last
byte, so a span never ends in whitespace. The chunks of one span are one
(`one_chunk_per_span`, in `assemble`): its imports are every capture's, in order, and
its kind the one that narrows every other there (`narrows`), so a JSON `$ref` key
is one `config_key` that imports, and `import os, sys` one import of two modules. A pair
of kinds neither narrows takes the first in `ChunkKind` order and is reported as a kind
overlap (`IndexResult.kind_overlaps`, logged `kind_overlap`): a defect of the language's
patterns. Staging keeps the stored chunk columns, leaving documentation and placement in
the extraction frames. The store receives a validated `ChunkStagingRow` frame.

If a batch raises during extraction, `extract_files` halves it and
retries until it isolates the failing file. That file is logged and
keeps only its presence chunk, so it remains reachable by its snapshot.

### Write path

Every write runs in a `WriteSession` (`index/files.py`): one transaction
on one file, on this thread's cursor for it. Entry begins it, a clean
exit commits it, and any exception rolls it back, so the cursor, which
the thread reuses, is never left in an aborted transaction.
`Store.session(file)` binds the cursor to the file named by `Registry()`,
`Project(file)` or `Opinions()`. The store's own writes
(registry rows, a new file's tables, migration steps, the embedding
check, the FTS rebuild) use it too, and no other code begins, commits
or rolls back.

A repo's rows are written through a `ProjectSession`, obtained via
`Index.session(repo)`, which wraps the write session on the repo's
project file. It buffers chunk writes and flushes them before the commit,
refuses chunks no file list claims, and when it changed chunks rebuilds
the file's FTS index before the commit; see [FTS index lifecycle](#fts-index-lifecycle).

![A write session: writes and the reads inside a write go through
one session, which holds one cursor and one repo](docs/diagrams/write-session.png)

The session also owns reads the transaction depends on, including
current-blob checks and stored-language lookups. They see changes made
on that cursor. A build registers its repo before opening the first
session, and its session ends by deleting what no snapshot claims.
[Repo registration](#repo-registration) and
[Garbage collection](#garbage-collection) describe those lifetimes.

## Language plugins

Each language is an installable `rbtr-lang-*` package exposing a
`LanguageRegistration` and its queries or chunker. The registration
supplies language-specific facts; the shared engine applies the
[extraction process](#extraction).

For the plugin author's API, examples and capture conventions, see
[Writing a language plugin](README.md#writing-a-language-plugin).

### Dispatch chain

A registration's `extraction` field selects one primary strategy:

| Registration       | Extraction                                                                                   |
| ------------------ | -------------------------------------------------------------------------------------------- |
| `QueryExtraction`  | Match a tree-sitter query for definitions, sections, imports and other searchable constructs |
| `ChunkExtraction`  | Run a custom chunker for structure a query cannot express, such as an SFC's markup template  |
| Plaintext fallback | Build overlapping line windows when no language reads the file                               |

![Which extraction a file gets: a tree-sitter query, a plugin's chunker,
or line-based raw chunks](docs/diagrams/plugin-routing.png)

Embedded-language extraction runs in addition to the primary strategy.
The host's `injection_query` marks block ranges with
`@injection.content`. A static `#set! injection.language` names the
target directly, or an `@injection.language` capture supplies a hint
resolved through the registry's id and extension maps. Priority picks
between overlapping matches. rbtr authors these queries because a
grammar's generic fallback can match blocks intended for another
language.

Each block runs the target's primary extraction within its original
byte range, so its chunks retain the file's line numbers. An HTML
`<script>` uses JavaScript's query; a Svelte block uses its chunker.
Targets can have injections of their own: HTML inside a Markdown fence
can contain another JavaScript block. A depth cap bounds that recursion.
The host and embedded chunks join the same batch for materialisation.

### External plugins

Every language registers through the `rbtr.languages` entry-point group, and every
language is a separate `rbtr-lang-*` distribution — core declares none of its own.
Default plugins are dependencies of `rbtr`; the rest are extras. See the README for a
step-by-step guide to writing a plugin.

The entry-point *value* resolves to a module-level
`LanguageRegistration`, named by its language id
(`my_pkg.plugin:swift`, where `swift = LanguageRegistration(...)`).
The manager (`rbtr.languages.manager.LanguageManager`) collects them via
`importlib.metadata.entry_points`; a duplicate language id raises,
and a plugin whose module fails to import is logged and skipped.

### Plugin → core contract

A plugin (built-in or external `rbtr-lang-*` package) depends
on a small, stable surface of core symbols. This is the
contract that survives packaging each language as its own
distribution:

- `rbtr.languages.registration` — `LanguageRegistration`, the wrap-override resolver
  type aliases (`NameResolver` / `ScopeResolver`), and the capture
  helpers `enclosing_nodes_of_type`, `load_query` (loads a plugin's co-located `.scm`
  query as package data) and `last_line`, which turns a tree-sitter end
  point into the 1-based last line a node occupies; the query engine and
  every chunker share it, so a span means the same thing in every
  language. (Overrides receive the built-in resolver as their wrap
  `resolver` argument and delegate to it, so plugins never import the built-ins; those
  built-ins live in `rbtr.languages.resolvers`.)
- `rbtr.domain.models` — `Chunk`, its roles (`Definition`, `Section`,
  `Import`, `Comment`, `RawSlice`, `Fragment`), `Span`, `ChunkKind`,
  `ImportMeta`, `Lookup`, where a reference's path is looked up, and
  the declared resolution policies `ModuleStyle`, `SectionNames` and
  `MemberOrder`. A chunk's references and imports are read from its
  row, in `metadata.refs` and `metadata.imports`; an `Import` role is one
  import, and a chunk of several is a query's (one span, several
  captures). `@statement` is a query capture only: the chunker roles
  have none.

None of these modules loads polars or dataframely, and a plugin imports
nothing else from core: the frames, rows and rules are core's own.
  A chunk's `id` is a property over its own fields, so a plugin yields
  chunks and never computes an identity.

One dependency crosses *between* plugins rather than to core:
scss and less import `css_nesting_scope` from the css plugin
(CSS-family nesting behaviour). That is a legitimate
plugin-to-plugin dependency, not part of the core contract.

### Sample fixtures

Each plugin owns its samples, beside its code:
`src/rbtr_lang_<id>/tests/samples/` holds a small example project
exercising the constructs that plugin extracts. They are both
worked examples of extraction and golden-tested fixtures.

A plugin's `test_samples.py` commits the sample and builds it as rbtr
builds a repository (`indexed`, from core's pytest plugin
`rbtr.testing`), then reads it as an agent does (`rbtr.testing.reads`,
over the daemon's handlers): its outline is compared against committed
snapshots under `__snapshots__/`, and its edges are checked as what
reaches each target (`rbtr.testing.assertions`), the same checks every
language test makes. Core's conformance test
(`test_plugin_conformance.py`) builds every sample project of every
installed plugin (each directory, each under `imports/` and `calls/`,
each loose file) and checks the rules extraction holds for any
language: every non-blank line is in a chunk, no kind overlap is left
undecided, and each chunk is the text of its byte span, one per span. A
plugin with no samples fails it. A plugin's tests import from rbtr only
`rbtr.testing` and its `reads` and `assertions`, and the models, held by
an import-linter allow-list, so they reach neither the
index, its frames nor the daemon's messages.

`rbtr.testing.assertions` is registered for pytest's assertion
rewriting in `rbtr.testing`'s `__init__`, so a failing check reports
pytest's diff at the test's line: pytest finds an entry-point plugin's
modules through its installed files, and an editable install lists
none. How to write them is described for
plugin authors in the README's
[Testing the plugin](README.md#testing-the-plugin).

A language's behaviour is tested in its plugin, and core's rules are
tested without one: core pins module resolution's steps on literal
rows, builds its call cases in neutral test languages over a default
plugin's grammar, and builds its other tests in languages `rbtr`
installs by default. So core's suite passes with
any set of optional plugins installed, and a change to a plugin fails a
test in that plugin.

The snapshots record the reply shape, not the write model (`Chunk`), so a change to how
chunks are written or stored changes no snapshot unless what a user reads changes too. A
sample test does not extract each file and infer edges itself: that repeats the build
and drifts from it, as a file no plugin claims is plaintext only in a build. Nor do the
build and the tests share a pure files-to-chunks-and-edges function: the build is
incremental, extracting only blobs the store lacks and inferring edges from everything
the store holds for the snapshot, so such a function would be a path production never
takes. Each sample test builds the sample itself with `indexed`, so a plugin builds its
sample twice (for the snapshot and the edges), and the conformance test once more: the
55 sample tests take 30.7 s in one process, the slowest 2.18 s, and the 86 conformance
cases 21.1 s. Revisit that if the builds grow too slow; one build per module needs a
module-scoped fixture that builds files, which `indexed`, a factory a test calls, does
not give.

The samples are exempt from the repo's linters and
type-checker — they are fixtures, validated by their own
tests rather than held to product-code standards.

## Dependency graph

Edge inference (`domain/edges.py`) records what each import, call and
base reaches:

- **Import edges** - from an import to the symbols it names in
  the files its module resolves to, or to every chunk of those
  files for a bare import or one naming `*` (`from lib import *`); an
  import whose extractor recorded
  nothing usable reaches files whose stem is a word of its text.
- **Doc edges** - prose (a Markdown link, an rST role) documents
  the file, section or symbol it references.
- **Data references** - a JSON Schema or OpenAPI `$ref`, a
  tsconfig `extends`, a local Actions `uses`, a Cargo or Poetry
  `path` dependency. A `$ref`'s pointer names a key inside the
  document it reaches, as a Markdown link's fragment names a
  heading, so a data language's keys are in the symbol index.
- **Call and inherits edges** - from a chunk to each definition its
  calls name, and from a class to each base it names
  ([Calls and bases](#calls-and-bases)).

File resolution (`domain/resolution.py`) maps a module string to repo files, by the
rules each language plugin declares on its registration. A relative import is anchored
to the importing file and has one place to look. The query captures a module as written,
with any prefix its pattern states (`import.prefix`: Ruby's `require_relative` writes
`./`, Rust's `mod util;` writes `self::`). Each import's module is then read once, by
its writing language's style, into the levels it climbs (`ImportRow.depth`) and the
rest: a path starts `./` or `../`, or is `.` or `..` alone; a dotted module starts with
one dot per level (Python's `..core`). A language's module words read from the importing
module: the current word (`current_module`, Rust's `self::`) stays in it, and each
parent word (`parent_module`, Rust's `super::`) climbs one level. A file named in
`directory_module_files` (Rust's `mod.rs`, `lib.rs`, `main.rs`) is its directory's
module; any other file is a module of its own, its children in the directory named by
its stem. Anything else is looked for from the repository root: under each source root,
then as a *suffix* of a candidate file path (so `rbtr.index.index` →
`…/rbtr/index/index.py`, which lets a single index span a monorepo), then as a package
directory. A `ModuleStyle.PATH` reference found nowhere from the root is tried beside
the importing file: `@import "b.css"` in `css/a.css` means `css/b.css`, and the root
comes first so a reference that already resolves keeps the file it resolved to. Source
roots are tried in the order the plugin declares them. A dotted language also derives
roots from the repository's files: a directory holding one of its index files (Python's
`__init__.py`) is a package, and the parent of each outermost package is a root, tried
for a module that starts with one of its packages' names. The roots above the importing
file come first, nearest first, as a test runner or a `src` layout puts them on the
import path; another root is used only when it alone holds the module, so two fixtures
each holding a `pkg` reach their own from inside and neither from elsewhere. When two
candidates differ only by extension, the importer's own extension wins, then another of
its language's, then the first in the language's compiled extension list. A suffix that
matches files in different directories is ambiguous and resolves to nothing. A file
resolves to itself only for a reference that names that file and something in it
(`#usage`, or `guide.md#usage` in `guide.md`): `from . import x` in an `__init__.py`
reaches it through its directory's stand-in, which names the directory, not the file.

Some references name a directory rather than a file. Where the
language names a directory's stand-in — `__init__.py`,
`index.js`, `mod.rs`, a crate's `Cargo.toml` — `index_files`
resolves it to that one file. Where every file in the directory
belongs to the unit instead, the language says `package_directory`
and the reference reaches all of them: a Go package is its
directory, a Terraform module is a directory of `.tf` files. A
Markdown link to a directory reaches nothing, which is why this
is declared rather than assumed.

A prefix a language's imports carry may be written down in the
repository rather than in the language: `go.mod` states `module
example.com/m`, which makes `example.com/m/b` the directory `b`.
A registration names such a file as its `manifest`, the
extraction loop reads it while the content is in hand, and
`language_resolutions` turns it into path substitutions — the
edge pass itself reads no files.

References reach sections by their names. Queries capture explicit HTML
ids and rST labels as sections; headings keep their title. A plugin
chooses `SectionNames.EXACT` for names such as HTML ids, or `FOLDED` to
compare a heading with a renderer's fragment. For example,
`guide.md#getting-started` reaches Markdown's `Getting Started` heading.
Core applies the declared comparison over the frame.

A name-only reference uses `ImportMeta.language_hint` to choose where to
look: rST's `:func:` hints `python`, while `:ref:` hints `rst`. Its query
sets this with `#set! import.language_hint`; resolution returns the first
matching chunk in that language, comparing section names as its plugin
declares. [Git and extraction](#git-and-extraction) explains the choice
of names and comparison rules.

Whether each language's own syntax reaches a file is pinned in that
language's plugin: its sample holds a file importing a sibling inside a
subdirectory, and its edge snapshot records the edge the build infers.
Nested because two files at the repository root cannot tell a sibling
reference from a root-relative one. A plugin's other import forms are
small projects under its `tests/samples/imports/`. Core pins the rules
of each import way on literal rows in neutral languages
(`cases_import_ways.py`), so it needs no plugin to test them.

### Calls and bases

Extraction records, on the innermost chunk around each call and base,
a reference (`metadata.refs`): the edge it makes, `calls` or
`inherits`, and the path it is written as: `self.save()` is a path through the
enclosing class's instance, `models.CharField(…)` the names `models`
then `CharField`, `super().save()` a path through the class's bases. A
path through a value (`x[0].m()`, `f().g()`) is not recorded. The edge
phase resolves each path by its names alone, with no types:

| Path starts with | Reaches                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| a name           | what the file makes available under that name at the innermost enclosing scope: its own functions and classes (a method is never in scope), else what its imports bind (an alias, a module, a submodule, a name followed through re-exports), else the first star import or `#include`, in order, that has it at that scope, else, where the language declares `directory_scope`, a top-level definition of another file in its directory, else, where it declares `members_in_scope`, the enclosing class's member, else its first ancestor's holding one |
| `self`           | the enclosing class's member of the next name, else its first ancestor's holding one                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| a local          | an instance of the local's written type (an annotation, or the class called to make it): the path goes on from that type, so `order.save()` with `order: Order` is `Order` → `save`; a local bound more than once takes its latest binding before the call, else its earliest after; with no written type, or calling the value itself, nothing                                                                                                                                                                                                            |
| a field          | an instance of the field's written type, a field declared in the class of the call's file named like the class around the call: `self.store.load()`, or a bare `store.load()` the file neither defines outside a class nor imports, with `store: Store` declared is `Store` → `load`; after a local, `holder.store.load()` reads the field of the local's type                                                                                                                                                                                             |
| `super`          | the first ancestor's member of the next name, the class itself left out                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

Each further name is looked for inside what the previous one reached: a module's
top-level definition, or a class's member, else its first ancestor's holding one. A
function ends the path. A function reached in a language that declares
`linked_functions` (C, C++) also reaches every function of its scope and name in those
languages: a call to the prototype a header declares reaches each definition too, which
no include brings in. Names cannot tell one program's definition from another's, so a
name defined in several programs of one repository reaches each. No match makes no edge,
and several make an edge to each. A file's names are what its imports bind as their
language's extractor records them (`ImportMeta.bindings`), so a binding belongs to the
importing file: two files may bind one name to different modules, and each reaches its
own.

A class's ancestors are searched in its language's member order (`MemberOrder`).
`LISTED` and `REVERSED` walk the bases depth first and keep each ancestor's last visit,
so a base two others share comes after both: `LISTED` takes the bases as written
(Python, Java, C++, JavaScript, Rust), `REVERSED` last written first (Ruby, where a
later `include` precedes an earlier one and both precede the superclass). `NEAREST`
takes the shallowest, ties alike (Go's embedding). Call resolution walks the bases in
the order they are written: each resolved base keeps its position (`ResolvedPathRow`)
for the calls that follow it. Each code plugin's `member-order` sample states what its
language resolves.

Exact C3 linearisation is not used. It differs from the depth-first walk on 22 of 39,469
inherited-member lookups in home-assistant and on none of 5,497 in django. It also finds
no order for a Java class implementing an interface and its subinterface
(`K implements I, J`, `J extends I`), and it needs a merge per class rather than one
walk over the edges. Ranking by distance alone is wrong in 3% of those lookups, for
Python, Java and Ruby. Ruby's `prepend` puts a module before the class itself, which no
order of bases expresses; a language with a rule like it would need one more
`MemberOrder`.

Resolving by names alone, with no types and no control flow, gets these
wrong in every language. Each is a strict expected failure, so fixing one
fails its test and asks for the test to change. What a single language's
names leave unresolved is listed in that plugin's README, under
"Limitations":

- A call on a local reaches its class's member only through a written type: `x = make()`
  reads `make` as the type, and a local with no annotation or constructor reaches
  nothing: types are read from what is written beside the local, not inferred. Pinned by
  `case_a_local_assigned_from_a_factory_reaches_the_class_it_returns`.
- A name imported twice in one file reaches both: bindings keep no order, so a later
  import shadowing an earlier one cannot be told from alternatives
  (`try: import ujson as json / except: import json`), which should reach both. Pinned
  by `case_a_later_import_of_a_name_shadows_an_earlier`.
- `Special.save` returns every `save` up the chain: the qualified-name reader admits
  each ancestor's scope; the member order is applied to calls only. Pinned by
  `test_a_class_qualified_name_reaches_the_override_it_calls`.
- An import of one name of a declaration of several (`from config import high` for
  `low, high = 1, 9`) reaches nothing: the declaration is one chunk, named `low, high`,
  and an import matches a name exactly. Pinned by
  `test_an_import_of_one_name_reaches_the_declaration_of_several`.

Powers `find-refs` and the importance signal in search
ranking. `find-refs` first resolves the user's symbol *name*
to chunk IDs via `name_matches` (edges are keyed on chunk
IDs, not names), then a single `inbound_refs` query joins the
inbound edges to their *source* chunk so the response names
the referring symbol (`RefOut`) rather than exposing an opaque
hash.

### Computing a snapshot's edges

The build's edge phase (`index.build`) compiles each language's registration into a
`LanguageResolutionRow` frame (`languages.resolution.language_resolutions`), reads the
snapshot's chunks as `EdgeChunkRow`, infers the edges of every file
(`domain.edges.infer_edges`), and replaces the snapshot's edges in one write session.

`infer_edges` runs four steps over every import, call and base of the snapshot at once.
Each is a polars process with a typed result, declared in
`domain.edge_frames`; a language's resolution reaches a step as columns joined from
that frame.

| Step                | Result                                                                                                                              | Read by                         |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| `requested_imports` | `ImportRow`: source location/language and line, text, way, the module as written and read (depth, module), names, bindings and hint | File resolution, targets, calls |
| `resolved_files`    | `FileMatchRow`: source location and a file it reaches                                                                               | Targets                         |
| `reached_targets`   | `InferredEdgeRow`: located source-to-target edge                                                                                    | Writer                          |
| `called_targets`    | `InferredEdgeRow`: the `calls` and `inherits` edges of each call and base                                                           | Writer                          |

`resolved_files` finds module files through `module_files`, which turns
`ModulePathRow` lookups into `ModuleFileRow` files. Qualified-name lookup
calls it too ([Symbol name resolution](#symbol-name-resolution)).

`called_targets` (`domain.calls`) resolves the paths extraction recorded on
each chunk ([Calls and bases](#calls-and-bases)) in two steps. `exports`
gives the names every file makes available: its top-level functions and
classes, and what its imports bind, followed through other files'
imports (re-exports) and star imports. `path_targets` then resolves
each path from its head one name at a time against those names and the
classes' members, first for bases, giving the `inherits` edges, then for
calls, reaching inherited members through those edges. Re-exports, star
imports and bases are followed at most `config.follow_steps` times.
It runs in polars rather than as recursive SQL: on home-assistant's
461,105 calls the two gave the same edges, in 0.22 s and 0.84 GB
against 4–6 s and 7.5 GB.

Two choices keep the answers right. An import's location is its chunk id, its
path, and its place among its chunk's imports (`source_import`): chunks are
content-addressed, so byte-identical files share an import chunk, and each copy
resolves relative to its own path; and one chunk can make several imports
(`import os as o, a as b`), each binding its own module. And an
import's scope, its resolved files or its hinted language, is chosen
before candidates are ranked, so an earlier chunk outside the scope cannot
hide one inside it.

For example, take three files: `app.py` holding `from pkg.util import greet`,
`src/pkg/util.py` defining `greet`, and `docs/guide.rst` saying
``Call :func:`greet` first.`` Python's resolution row tries the source roots `""` and
`src`, the extensions `.py` and `.pyi`, and reads modules dotted; rST is prose and
folds section names. The build reads the two importing chunks as `EdgeChunkRow`s, each
with a list of imports of one here:

| `file_path`      | `name`                       | `language` | `imports`: `module` | `names` | `language_hint` |
| ---------------- | ---------------------------- | ---------- | ------------------- | ------- | --------------- |
| `app.py`         | `from pkg.util import greet` | `python`   | `pkg.util`          | `greet` |                 |
| `docs/guide.rst` | ``:func:`greet` ``           | `rst`      |                     | `greet` | `python`        |

`requested_imports` reads every chunk's imports, one row each, and classifies them. The
Python import names a module; the rST role is prose naming a name and no file, so it
documents rather than imports:

| `source_path`    | `way`    | `kind`      | `depth` | `module`   | `names`     | `language_hint` |
| ---------------- | -------- | ----------- | ------- | ---------- | ----------- | --------------- |
| `app.py`         | `module` | `imports`   | 0       | `pkg.util` | `["greet"]` |                 |
| `docs/guide.rst` | `name`   | `documents` | 0       |            | `["greet"]` | `python`        |

`resolved_files` looks for `pkg.util` as `pkg/util`. Under the root `""`, none of
`pkg/util`, `pkg/util.py`, `pkg/util.pyi` or `pkg/util/__init__.py` exists; under
`src`, `src/pkg/util.py` does. The name import resolves no file:

| `source_path` | `target_path`     |
| ------------- | ----------------- |
| `app.py`      | `src/pkg/util.py` |

`reached_targets` reads the target chunks: `run` in `app.py`, the `Guide` section
of `docs/guide.rst`, and `greet` in `src/pkg/util.py`. The import reaches `greet`
in its resolved file. The role looks only at Python, its hint, where `greet` is the
first symbol of that name:

| `source_path`    | `target_path`     | target  | `kind`      |
| ---------------- | ----------------- | ------- | ----------- |
| `app.py`         | `src/pkg/util.py` | `greet` | `imports`   |
| `docs/guide.rst` | `src/pkg/util.py` | `greet` | `documents` |

## Working-tree indexing

Working-tree indexing extends the commit pipeline to staged,
unstaged, and untracked changes, so searches reflect the user's
current edits. The unit of work is no longer only a commit: the
working tree is indexed as its own git tree SHA.

### Identity: tree SHAs

The working tree's identity is a git tree SHA computed by
`worktree_tree_sha(repo_path, max_untracked_files=...)` in
`rbtr.git`:

```python
repo.index.read()  # load on-disk index
for path, flags in changes.items():  # each path git status lists
    if flags & FileStatus.WT_DELETED:
        repo.index.remove(path)
    elif flags != FileStatus.INDEX_DELETED:
        repo.index.add(path)  # stage it in memory
tree_sha = str(repo.index.write_tree())  # write tree object
repo.index.read()  # reset (no side effects on disk)
```

This produces a real git tree object that includes all
committed files plus working-tree modifications (staged,
unstaged, untracked, deleted). When git lists more than
`max_untracked_files` untracked files, only the tracked changes
are staged, and `rbtr status` reports the count. A repository
nested in the working tree, which git lists as one `dir/`
entry, is left out. Properties:

- **Deterministic.** Same file contents → same tree SHA.
- **Content-sensitive.** Any edit changes the SHA.
- **Clean tree = HEAD tree.** `worktree_tree_sha` returns
  `None` when the tree SHA equals HEAD's tree SHA.
- **Blobs are persisted.** Staging writes blob objects
  to `.git/objects`, so `list_files` can walk the tree
  directly — the same code path as commit trees.

Tree SHAs never collide with commit SHAs (different git
object types), so they coexist safely in `indexed_snapshots`.

Describing an indexed SHA back to the user — `status` naming a
worktree snapshot rather than printing a hash — tests the SHAs
already in hand with `is_tree_sha`, which reads. It does not
recompute `worktree_tree_sha`, which would write a tree and a
blob per changed file into the repository being described.

### What a worktree build writes

The working tree is indexed under its tree SHA in the
same schema as commits — no sentinel, no special columns.

When a worktree build runs, the store receives:

- **`file_snapshots`** with `snapshot_sha = <tree_sha>`.
  One row per file in the working tree. Each row's
  `blob_sha` is the git blob hash written by staging
  (dirty files) or the committed blob SHA (clean files).
- **`chunks`** are content-addressed and carry no `repo_id`
  (see [Data model](#data-model)). Because `id` includes the
  `blob_sha`, a dirty file produces different chunk IDs from the
  committed version of the same file, even when symbol name and
  position are identical.
- **`edges`** with `snapshot_sha = <tree_sha>`.
- **`indexed_snapshots`** with `snapshot_sha = <tree_sha>`.

Queries scope results through `file_snapshots` exactly as for
commits ([Snapshot resolution](#snapshot-resolution)) — the join is
on `blob_sha + file_language`, with the repo scope *and the path*
coming from the snapshot, never the chunk:

```sql
FROM chunks c
JOIN file_snapshots fs
  ON c.blob_sha = fs.blob_sha
  AND c.file_language = fs.detected_language
WHERE fs.repo_id = $repo_id AND fs.snapshot_sha = $snapshot_sha
```

When `$snapshot_sha` is a tree SHA, the join resolves to
the working-tree snapshots. When it's a commit SHA, the
join resolves to committed blobs. The same chunk row can
be visible through both paths if the file hasn't changed.

### What is shared, what is duplicated

**Shared (not duplicated):**

- **Chunks for clean files.** A file that hasn't changed
  has the same `blob_sha` in both HEAD and worktree
  snapshots. The `file_snapshots` rows differ (different
  `snapshot_sha`) but point at the same chunks. No chunk
  rows are duplicated.
- **Embeddings.** Since clean files share chunk rows,
  their embeddings are shared too. A dirty file's new
  chunks start with `embedding IS NULL` and are embedded
  in a subsequent pass.

**Duplicated (per tree SHA):**

- **`file_snapshots`** — one full set per tree SHA.
  `replace_snapshots` deletes old snapshots for that SHA
  and inserts the current set.
- **`edges`** — one full set per tree SHA.
- **`indexed_snapshots`** — one row per tree SHA.

**New content-addressed rows (per dirty blob, not per repo):**

- **Chunks for dirty files.** A modified file has a new
  `blob_sha`, so its chunks get new content-addressed IDs
  distinct from the committed version's. Both sets coexist —
  HEAD snapshots point at the committed chunks, worktree
  snapshots at the dirty ones. These rows are still shared:
  any other checkout of the project holding the same dirty
  blob reaches the very same chunks (nothing is duplicated per
  checkout).

### Build lifecycle

`build_index(repo_path, tree_sha, store, ...)` runs the
same pipeline as a commit build, preceded by registering
the repo — and since `repo_path` canonicalises to the
worktree's own directory, a linked worktree registers as a
repo of its own:

1. **Extract** — `list_files(repo_path, tree_sha)` walks
   the tree object directly (same as commit trees). Each
   file gets a `FileEntry` with `blob_sha` from the tree.
   The blob check (`current_blobs`) skips files whose blob SHA
   already has chunks in the store.
2. **Edges** — inferred from the worktree's chunk set.
3. **Finalise** — `mark_indexed(repo_id, tree_sha)`,
   cleanup orphans.
4. **Embed** — deferred, same as commits.

Because the blob check works on content identity (blob SHA),
a rebuild where nothing changed skips all files.

### Staleness detection

`has_indexed`, asked about the worktree's tree SHA, is the
staleness check — the same mechanism as commits. When the user edits a file,
`worktree_tree_sha` returns a different SHA,
`has_indexed` misses, and a rebuild is triggered. When
the same content is polled again, `has_indexed` hits and
the rebuild is skipped.

### Lifecycle scenarios

The daemon's watcher drives the worktree lifecycle. On
each poll cycle:

- `poll_watched()` resolves each watched ref (HEAD is the
  default) and checks `indexed_snapshots`.
- `pending_builds()` calls both, in that order. The watcher
  calls it on each poll (see [Requests and background
  work](#requests-and-background-work)).
- `poll_worktree()` computes `worktree_tree_sha` and
  checks `has_indexed`. It writes no index rows, but computing
  the SHA writes git objects into the repository being polled:
  a tree, plus a blob for each changed file whose content git
  does not already hold. No ref reaches them, so `git gc` may
  prune them at any time — which is why neither cleanup nor
  labelling may ask git to look one up again.

#### Dirty repo (first edit)

```text
State: HEAD=abc123 indexed. User edits foo.py.

poll_worktree → worktree_tree_sha = tree_A (≠ HEAD tree)
             → has_indexed(tree_A) = False
             → returns DirtyWorktree(tree_sha=tree_A)

Indexer.next_work → BuildWork(ref=tree_A)
build_index(tree_A):
  list_files(tree_A) → walks tree object
  foo.py: dirty blob_sha → not current → extract
  other files: same blob_sha as HEAD → skip
  replace_snapshots(tree_A), replace_edges(tree_A)
  mark_indexed(tree_A)

Next poll: worktree_tree_sha = tree_A (same edit)
         → has_indexed(tree_A) = True → skip
```

Every later edit repeats this against a new tree SHA, and each
build ends by calling `drop_stale_worktree_shas`, which drops
any indexed tree SHA that is not the one just built — so at
most one worktree snapshot survives per repo.

The two scenarios below are the ones that do not follow from
that; the [rules](#rules) cover the rest.

#### New commit while still dirty

```text
State: HEAD=abc123, tree_A indexed. User commits → HEAD=def456.

poll_watched → WatchedTarget(ref=HEAD, sha=def456)
Indexer.next_work → BuildWork(ref=def456)  # watched refs first

build_index(def456) completes.
drop_stale_worktree_shas → drops tree_A.

Next poll: worktree_tree_sha = tree_C (against new HEAD)
         → has_indexed(tree_C) = False → rebuild
```

#### Clean tree, worktree lingering

```text
State: tree_A indexed. User runs `git checkout .`.

poll_worktree → worktree_tree_sha = None → skip.
tree_A row lingers in indexed_snapshots but is inert:
  resolve_read_ref(None) computes worktree_tree_sha (None)
  → falls back to HEAD.

tree_A is cleaned up by:
  - The next build (commit or worktree) via drop_stale_worktree_shas
  - GC (tree SHAs are not reachable from any ref)
```

### Rules

1. **`has_indexed(tree_sha)` is the staleness check.**
   Same mechanism as commits. No fingerprint, no
   in-memory state.
2. **The watcher is read-only.** All writes go through
   write sessions, under `_write_sem`.
3. **Stale worktree SHAs are cleaned eagerly.** After each
   build, `drop_stale_worktree_shas` scans
   `indexed_snapshots` and drops any indexed SHA that is not a
   commit and is not the one just built. The cleanup asks whether
   a SHA *is not a commit*, rather than whether it is a tree,
   so a row whose object git has already pruned is still
   dropped. Labelling asks the opposite question, because the
   two tolerate different mistakes: dropping a SHA that names
   nothing is harmless, calling it a worktree is a lie.
4. **GC protects the current tree SHA.** `_resolve_drop_set`
   calls `worktree_tree_sha` and excludes it. Stale tree
   SHAs are included in the drop set (not reachable from
   any ref).
5. **Watched-ref builds have priority over worktree
   builds.** `pending_builds()` checks `poll_watched()`
   before `poll_worktree()`.
6. **A build makes an embed job stand aside.** The embed
   worker returns at its next batch while a build is due,
   and the remainder is re-derived (see [Standing
   aside](#standing-aside)).
7. **A linked worktree is a separate repo.** Its path
   canonicalises to its own directory rather than the main
   checkout's, so it gets its own `repos` row, watch set,
   `file_snapshots`, `edges`, `indexed_snapshots` and HEAD,
   and is built and collected independently. Any path inside
   it — a subdirectory, or the trailing-slash form `pygit2`
   reports — leads back to that same directory, so one
   checkout is always one repo. The two share only `chunks`,
   by content — see [What is shared, what is
   duplicated](#what-is-shared-what-is-duplicated).

## Data model

The code index is derived from Git. It lives in a registry and one
DuckDB file per project. The data directory also holds the
[user-authored opinion file](#the-opinion-file), which has its own lifetime.

In the code index, **`chunks` is a content-addressed store**: a chunk row is keyed by
`id` alone (a hash of its blob, file language and byte span) and carries
**no `repo_id`**. The only table where a repo meets content is **`file_snapshots`**,
which maps `(repo_id, snapshot_sha, file_path) -> blob_sha`. So:

- A chunk is reached by joining `file_snapshots` on `(blob_sha,
  file_language)`; the repo scope, a result row's `repo_id`, and its
  path all come from that join, never from the chunk. A chunk carries no
  path: identical content at four paths is one row reached four ways,
  and a search result lists every location it was found at.
- Byte-identical content in a project's checkouts and paths shares one
  physical `chunks` row. Their `file_snapshots` rows point at it.
  Another project holds a separate copy in its own file.
- `edges` and `indexed_snapshots` stay per-repo (they carry `repo_id`);
  only `chunks` is shared.

### Index files

The registry, project files and opinion file share one data directory:

```text
<data_dir>/
  index.duckdb          the registry: projects, checkouts, schema version
  index.duckdb.tmp/     where DuckDB spills past its memory limit
  index/<uuid>.duckdb   one project's data, named by the registry
  opinions.duckdb      user-authored opinions
```

A **project** is a git common directory. A main checkout and its linked
worktrees share one, so they share one data file, and a new worktree
finds its content already indexed. A path git does not know is a
project of its own. The registry (`registry.sql`) has two tables:
`projects` names each project's file and the size the file had when it
was last written whole (`compacted_bytes`), and `repos` maps each
checkout to its project. A project file holds the tables of
`schema.sql` and a `meta` of its own, and no `repos` table. File names
carry no data: every file gets a fresh uuid, and a file is live only if
the registry names it.

![Inside one project's file: chunks shared by the project, and each
checkout's rows and snapshots](docs/diagrams/project-file.png)

`Store` opens one in-memory DuckDB instance with the configured memory
limit and thread count. It attaches the registry, each live project file
and the [opinion file](#the-opinion-file). A writable store owns the index:
DuckDB's lock on the registry keeps every other store out, in another
process or this one, and both cases raise `IndexLockedError`. A
read-only store attaches every file `READ_ONLY`, so DuckDB refuses any
write it is asked to make, and read-only stores share the files; a
writable store is still refused while one holds them, and the reverse.
A read-only open of an index that does not exist raises
`IndexNotBuiltError` and creates no file. A writable open deletes
whatever under `index/` the registry does not name: a crash during a
build or a retirement leaves such files.

`Store` also keeps a copy of the registry, which routes each read
and write to its project's file and answers repo lookups. Only the
process holding the registry writes it, and only `Store` changes it:
each change ends by reloading the copy, which also retires any file
the registry stopped naming. The copy is reloaded rather than edited
in step with each transaction, so the two cannot disagree. Both registry
tables are read in one transaction and replace the copy in one step, so a
read on another thread routes by one registry state or the next.

One instance holds every file;
[Design decisions](#design-decisions) explains why.

![One DuckDB, many files: the daemon's one instance attaches the registry
and every project's file](docs/diagrams/index-instance.png)

The store routes a repo through `Store.project_file(repo)`. `Registry()`
and `Opinions()` name the fixed files. Each value gives the alias under
which its file is attached, and each thread has one cursor per file.
`Index` supplies the SQL, parameters, result schema and view data.
`Store.sql_in` (one project or the opinion file),
`Store.sql_within` (the project files some refs are in) or
`Store.sql_in_each_project` (every project) runs it, on a read cursor in a read-only
transaction, and returns a frame of the schema. DuckDB refuses any write a read
attempts, even in a writable store, and the read finishes its frame before the
transaction ends. `Store.session(file)` opens a write. A DuckDB transaction writes one
file, so `index.session(repo)` is bound to one project's file and writes for that repo
alone; registering, forgetting and compacting are the store's own registry transactions.
A read over several projects runs on each file at once, one pool thread per file, and
merges the results (see
[Cross-repo search](#cross-repo-search)).

**Switching a project's file.** No open file is ever renamed. To
replace a project's file, the store attaches a fresh one, copies the
old file into it with `COPY FROM DATABASE`, checkpoints it, and commits
one registry `UPDATE` naming the new file; that commit is the switch.
Reads already running finish on the old file, which stays attached for
`retire_delay_s` (60 s) and is then detached and deleted. A crash
before the commit leaves the new file unnamed, and a crash after it
leaves the old one unnamed; the next open deletes either. Closing the
store deletes every old file still waiting. Compaction switches to a
plain copy; migrating a project file switches to a copy the migrations
ran on (see [Migrations](#migrations)), and deletes the old file at
once, since no read uses a file waiting to migrate. A migration of many
files therefore holds one extra copy at a time, not one per file.

![How compaction replaces a project's file: copy, switch the registry,
and delete the old file after the retire delay](docs/diagrams/file-switch.png)

### The opinion file

`opinions.duckdb` is attached as `opinions`, with its own `meta` and a
schema defined by [`opinions.sql`](src/rbtr/index/sql/opinions.sql).
It is outside the registry and project-file lifecycle. A read-only
open with no opinion file attaches an empty one in memory.

An opinion pairs a statement with a diff in one language. Its ID hashes
those three values. Recording the same three values preserves the
existing row, including its provenance (`origin` and optional `repo_path`)
and state. A row starts `live`. A replacement leaves it `superseded` with
its successor's ID; withdrawing it leaves it `retracted`.

`Index` records and supersedes in one transaction on the opinion file.
Each replacement target must be another live opinion of the same language.
Retraction requires an existing ID. A failed SQL check raises
`OpinionConflictError` and the write session rolls back the whole request.

### Repo registration

Every per-repo table — `file_snapshots`, `edges`, `indexed_snapshots`,
`watched_refs` — names its repo with a small integer `repo_id` rather than a
path. The registry's `repos` table holds that mapping: one row per
checkout, pairing an id with the checkout's absolute path and its project.
Ids come from one sequence, so they are unique across project files.
**Registering** a repo means adding that row, and the project's row and
file when its project is new.

In code a repo is a `Repo` value, its id and path together, and the
registry hands them out (`register`, `repo`, `find_repo` and
`repos` on the index). Every method about one repo takes
one, and `repo.at(sha)` names one of its snapshots, so an id and a path
cannot be paired wrongly.

Nothing registers a repo on its own. Indexing a path is what makes it known:
`build_index` looks the path up and inserts a row if it has not seen it
before, and adding a watched ref does the same. A repo is in the index
because it was indexed or watched, never because it was declared separately.

That row has to exist, because everything that goes looking for work starts
from the list of repos — garbage collection (`run_gc_all`), the watcher's
reconcile loop, `rbtr forget --stale` and cross-repo search all walk
`repos()`. Rows carrying a `repo_id` with no matching `repos` row are
reachable by none of them: never collected, never rebuilt, and impossible to
forget. They just sit in a project's file.

So `build_index` derives the repo from the path rather than taking one as
an argument, and the two cannot disagree. `run_gc` and search look the path up
the same way but fail when it has no row, since a repo that was never
indexed has nothing to collect or search.

The path is what identifies a checkout, so it is canonicalised before use
(`normalise_repo_path`). The same checkout can be named several ways —
`pygit2` reports a working directory with a trailing slash, a caller may
pass a subdirectory, and a path may reach the repo through a symlink.
Matching on the string as given would register each spelling separately and
split one repo's index between them.

The link between `repos` and the tables that reference it is maintained in
code rather than declared as a foreign key;
[Design decisions](#design-decisions) explains why.

### Record identity

The code index's tables and their keys. `projects` and `repos` are in
the registry; the data tables are in each project's file:

![The index data model: the registry's meta, projects and repos, and a
project file's tables, with the joins between them](docs/diagrams/data-model.png)

| Table               | Natural key                                                                                                                                                                                                         |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `projects`          | `common_dir`, the git common directory, unique; `file` is unique too, so no two projects share a file                                                                                                               |
| `repos`             | `path`, unique and always canonical; `id` is a surrogate the other tables carry                                                                                                                                     |
| `file_snapshots`    | `(repo_id, snapshot_sha, file_path)`                                                                                                                                                                                |
| `chunks`            | `(id)` = first 16 hex of `sha256(blob_sha:file_language:start_byte:end_byte)` — one span of a blob, shared across a project's checkouts and paths                                                                   |
| `edges`             | `(id)` = first 128 bits of `sha256` of `(repo_id, snapshot_sha, source_id, target_id, kind, source_path, target_path)`, the paths included: one import chunk imports a different sibling from each of its locations |
| `indexed_snapshots` | `(repo_id, snapshot_sha)`                                                                                                                                                                                           |
| `watched_refs`      | `(repo_id, ref)`                                                                                                                                                                                                    |
| `meta`              | `(key)`                                                                                                                                                                                                             |

Chunk ids are sha256, so Python and DuckDB compute the same value: Python as rows
are staged, polars having no sha256, and migrations in SQL. [Tables](#tables)
gives every column of each.

Making chunk ids in SQL as rows are inserted does not pay. The delete of a
re-extracted blob's stale chunks and the insert both need them, so the formula
becomes a macro on the store's connection, called as `memory.main.chunk_id(...)`
from cursors that have `USE`d a project file, and each staged row is hashed twice.
Per batch of 2,000 chunks against a 300,000-chunk file, a re-extraction took
18.1 ms against 15.4 ms with Python ids, and new blobs 18.5 ms either way; the
Python hashing is 1.4 ms of it. Revisit if staging stops needing the ids before
the insert.

### Tables

Every column, key, sequence, index and check of the registry
(`registry.sql`) and of a project's file (`schema.sql`), and what reads
each. `metadata.*` are the fields of `chunks.metadata`; a **Joins** row
names a join a read or write makes, which no table declares.

#### Registry: `meta`

| Column  | Type            | Key | Why                                                                          |
| ------- | --------------- | --- | ---------------------------------------------------------------------------- |
| `key`   | `TEXT`          | PK  | one value per key: schema_version, the version this registry was migrated to |
| `value` | `TEXT NOT NULL` |     | the value; migrations on open compare it with SCHEMA_VERSION                 |

#### Registry: `projects`

| Column                       | Type              | Key | Why                                                                                       |
| ---------------------------- | ----------------- | --- | ----------------------------------------------------------------------------------------- |
| `id`                         | `INTEGER`         | PK  | surrogate from projects_id_seq; repos.project_id names it                                 |
| `common_dir`                 | `TEXT NOT NULL`   | UQ  | the git common directory: a checkout and its linked worktrees share one, so one project   |
| `file`                       | `TEXT NOT NULL`   | UQ  | the project's data file under index/; replaced by a fresh copy on compaction              |
| `compacted_bytes`            | `BIGINT NOT NULL` |     | the file's size when last written whole: the baseline the compaction threshold grows from |
| **Sequence projects_id_seq** |                   |     |                                                                                           |

#### Registry: `repos`

| Column                                                     | Type               | Key | Why                                                                                                                     |
| ---------------------------------------------------------- | ------------------ | --- | ----------------------------------------------------------------------------------------------------------------------- |
| `id`                                                       | `INTEGER`          | PK  | surrogate from repos_id_seq, unique across files; every per-repo row in a project file carries it as repo_id            |
| `path`                                                     | `TEXT NOT NULL`    | UQ  | the canonical checkout path; requests name a repo by its path                                                           |
| `project_id`                                               | `INTEGER NOT NULL` |     | the project whose file holds this repo's rows; no FOREIGN KEY, as DuckDB rejects updating a referenced projects.file    |
| `missing_since`                                            | `TIMESTAMP`        |     | when maintenance first found the path gone; it forgets the repo after forget_after_s, clears this when the path is back |
| **Sequence repos_id_seq**                                  |                    |     |                                                                                                                         |
| **Joins**                                                  |                    |     |                                                                                                                         |
| `projects ON project_id = id`                              |                    |     | which data file holds this checkout's rows                                                                              |
| `every per-repo table of the project file ON id = repo_id` |                    |     | file_snapshots, edges, indexed_snapshots, watched_refs: across files, kept whole by the store                           |

#### Project file: `meta`

| Column  | Type            | Key | Why                                                                                                |
| ------- | --------------- | --- | -------------------------------------------------------------------------------------------------- |
| `key`   | `TEXT`          | PK  | schema_version, embedding_model, embedding_version                                                 |
| `value` | `TEXT NOT NULL` |     | a model or format change clears every embedding on open (vectors of two models cannot be compared) |

#### Project file: `file_snapshots`

| Column                                                     | Type               | Key | Why                                                                                                             |
| ---------------------------------------------------------- | ------------------ | --- | --------------------------------------------------------------------------------------------------------------- |
| `repo_id`                                                  | `INTEGER NOT NULL` | PK  | which checkout; no DEFAULT, so a write that forgot it fails rather than filing rows under another repo          |
| `snapshot_sha`                                             | `TEXT NOT NULL`    | PK  | a commit, or the working tree's tree SHA                                                                        |
| `file_path`                                                | `TEXT NOT NULL`    | PK  | where the file is: a chunk carries no path, so a result's paths come from here                                  |
| `blob_sha`                                                 | `TEXT NOT NULL`    |     | the file's content: joins to chunks, so unchanged files share extractions                                       |
| `detected_language`                                        | `TEXT NOT NULL`    |     | the language the file was read as; joins to chunks.file_language; reused for files only content detection names |
| **Keys, indexes**                                          |                    |     |                                                                                                                 |
| `PRIMARY KEY (repo_id, snapshot_sha, file_path)`           |                    |     | one row per file of a snapshot; uniqueness only (replace_snapshots deletes, then inserts)                       |
| `idx_snapshots_repo_commit (repo_id, snapshot_sha)`        |                    | IDX | every snapshot-scoped read filters on it                                                                        |
| **Joins**                                                  |                    |     |                                                                                                                 |
| `chunks ON blob_sha AND detected_language = file_language` |                    |     | a snapshot's chunks: every read and the edge pass go through this join                                          |
| `indexed_snapshots ON repo_id, snapshot_sha`               |                    |     | a build writes a snapshot's rows here and its completion row in one transaction                                 |
| `repos (registry) ON repo_id = id`                         |                    |     | across files, so no FOREIGN KEY: the store writes repo_id from the repo it holds                                |

#### Project file: `chunks`

| Column                                                          | Type               | Key | Why                                                                                                                                               |
| --------------------------------------------------------------- | ------------------ | --- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `id`                                                            | `TEXT`             | PK  | first 16 hex of sha256(blob_sha:file_language:start_byte:end_byte): one span of a blob read as one language; edges and the search index key on it |
| `blob_sha`                                                      | `TEXT NOT NULL`    |     | the blob the chunk is a span of: joins to file_snapshots; re-extraction replaces by blob                                                          |
| `kind`                                                          | `TEXT NOT NULL`    |     | the chunk's role, the narrowest of its captures (`narrows`): filters reads, sets the kind boost, picks edge rules                                 |
| `name`                                                          | `TEXT NOT NULL`    |     | the name its captures give it, several joined by `,` (`low, high`), `''` when unnamed: name search, read-symbol, find-refs, edge targets          |
| `scope`                                                         | `TEXT NOT NULL`    |     | the enclosing names (Outer::Inner): qualified names, member lookup, display                                                                       |
| `language`                                                      | `TEXT NOT NULL`    |     | the chunk's own language (an embedded block's): its serial, hinted resolution, the plugin check                                                   |
| `file_language`                                                 | `TEXT NOT NULL`    |     | the language the file was read as; joins to detected_language; the same bytes read twice are two extractions                                      |
| `extraction_serial`                                             | `INTEGER NOT NULL` |     | the serial of the plugin that wrote it: a blob is re-extracted when this differs                                                                  |
| `content`                                                       | `TEXT NOT NULL`    |     | exactly the blob's text from start_byte to end_byte: read-symbol's body, previews, the reranker, the embedding's input                            |
| `content_tokens`                                                | `TEXT NOT NULL`    |     | search_tokens(content), computed once at write: the search index's body field                                                                     |
| `name_tokens`                                                   | `TEXT NOT NULL`    |     | search_tokens(name): the search index's name field                                                                                                |
| `start_byte`                                                    | `BIGINT NOT NULL`  |     | where the span starts in the blob: identity                                                                                                       |
| `end_byte`                                                      | `BIGINT NOT NULL`  |     | where it ends, exclusive: identity                                                                                                                |
| `line_start`                                                    | `INTEGER NOT NULL` |     | the first line: navigation, display, ordering (reads have no file text to turn bytes into lines)                                                  |
| `line_end`                                                      | `INTEGER NOT NULL` |     | the line of the span's last byte: spans in replies, range checks                                                                                  |
| `metadata`                                                      | `STRUCT NOT NULL`  |     | what the role carries beyond kind and names                                                                                                       |
| `metadata.node_types`                                           | `TEXT[]`           |     | a fragment's syntax: diagnostic, read by rbtr-eval's index report                                                                                 |
| `metadata.refs`                                                 | `STRUCT[]`         |     | the calls and bases a definition, class, statement or fragment writes: call and inherit edges                                                     |
| `metadata.imports`                                              | `STRUCT[]`         |     | every import the span makes, on any kind (a $ref key imports): text, module, names, hint, bindings                                                |
| `embedding`                                                     | `FLOAT[]`          |     | the semantic channel's vector, variable length; kept across re-extraction while names and content are unchanged                                   |
| `embedding_truncated`                                           | `BOOLEAN NOT NULL` |     | the text exceeded the model's context: diagnostic, reported, never ranked                                                                         |
| **Keys, checks, indexes**                                       |                    |     |                                                                                                                                                   |
| `PRIMARY KEY (id)`                                              |                    |     | the target of the upsert's ON CONFLICT (id); staging refuses two rows of one id                                                                   |
| `CHECK chunk_span`                                              |                    |     | end_byte >= start_byte and line_end >= line_start                                                                                                 |
| `CHECK truncation_needs_embedding`                              |                    |     | truncation describes an embedding that exists                                                                                                     |
| `idx_chunks_blob (blob_sha, file_language)`                     |                    | IDX | the snapshot join, current_blobs, replace by blob, the orphan prune                                                                               |
| `search index fts_main_chunks`                                  |                    | FTS | BM25 over name_tokens and content_tokens, keyed by id; rebuilt after writes; IDF neutralised                                                      |
| **Joins**                                                       |                    |     |                                                                                                                                                   |
| `file_snapshots ON blob_sha, file_language = detected_language` |                    |     | where a chunk is: its repos and paths; one chunk, many locations                                                                                  |
| `edges ON id = source_id / target_id`                           |                    |     | what it reaches and what reaches it                                                                                                               |

#### Project file: `edges`

| Column                                        | Type                | Key | Why                                                                                    |
| --------------------------------------------- | ------------------- | --- | -------------------------------------------------------------------------------------- |
| `id`                                          | `UHUGEINT NOT NULL` | PK  | the first 128 bits of the sha256 of the seven columns below, computed by insert_edges  |
| `repo_id`                                     | `INTEGER NOT NULL`  |     | edges are per checkout                                                                 |
| `snapshot_sha`                                | `TEXT NOT NULL`     |     | and per snapshot: a build replaces the edges of each snapshot whose chunks it changed  |
| `source_id`                                   | `TEXT NOT NULL`     |     | the chunk that imports, calls, inherits or documents                                   |
| `target_id`                                   | `TEXT NOT NULL`     |     | the chunk it reaches; find-refs and the importance signal read inbound edges           |
| `kind`                                        | `TEXT NOT NULL`     |     | imports, documents, calls or inherits; weighted per kind in search                     |
| `source_path`                                 | `TEXT NOT NULL`     |     | a chunk shared by two paths resolves relative to each, so the path is part of the edge |
| `target_path`                                 | `TEXT NOT NULL`     |     | the same for the target; read by get_edges and qualified-name lookup                   |
| **Keys**                                      |                     |     |                                                                                        |
| `PRIMARY KEY (id)`                            |                     |     | one row per edge; insert_edges de-duplicates with ON CONFLICT DO NOTHING               |
| **Joins**                                     |                     |     |                                                                                        |
| `chunks ON source_id = id, ON target_id = id` |                     |     | inbound_refs names the referring chunk; search weighs a target's edges by kind         |
| `file_snapshots ON repo_id, snapshot_sha`     |                     |     | clean-up deletes the edges of a snapshot with no file list                             |

#### Project file: `indexed_snapshots`

| Column                                | Type                 | Key | Why                                                                                     |
| ------------------------------------- | -------------------- | --- | --------------------------------------------------------------------------------------- |
| `repo_id`                             | `INTEGER NOT NULL`   | PK  | completion is per checkout                                                              |
| `snapshot_sha`                        | `TEXT NOT NULL`      | PK  | a snapshot is readable only with this row, written with its file list and edges         |
| `indexed_at`                          | `TIMESTAMP NOT NULL` |     | newest first: the latest indexed commit for reads, the order embedding works in, status |
| **Keys**                              |                      |     |                                                                                         |
| `PRIMARY KEY (repo_id, snapshot_sha)` |                      |     | the target of mark_indexed's ON CONFLICT, which refreshes indexed_at                    |

#### Project file: `watched_refs`

| Column                       | Type               | Key | Why                                                                                    |
| ---------------------------- | ------------------ | --- | -------------------------------------------------------------------------------------- |
| `repo_id`                    | `INTEGER NOT NULL` | PK  | intent is per checkout; HEAD is seeded for every repo                                  |
| `ref`                        | `TEXT NOT NULL`    | PK  | a branch, tag or SHA the watcher keeps indexed; garbage collection keeps what it names |
| **Keys**                     |                    |     |                                                                                        |
| `PRIMARY KEY (repo_id, ref)` |                    |     | the target of insert_watched_refs' ON CONFLICT DO NOTHING: watching twice is one watch |

### Embedding column

`chunks.embedding` is a variable-length `FLOAT[]`. The dimension
is a property of the configured embedding model, not the schema,
so the column is not fixed-size: the table is created before any
model loads (indexing without embeddings is a supported fast
path), and search scores with
`LIST_COSINE_SIMILARITY`, which works on any length. Consistency
is maintained without a stored dimension:

- All stored vectors share one length because they come from one
  model. `_check_embedding_version` clears every embedding when
  `config.embedding_model` changes (see [Versioning](#versioning)),
  so they are re-embedded at the new model's width.
- The embedding staging frame (`EmbeddingStagingRow`) enforces
  uniform length per write batch via the `embedding_dim_is_uniform`
  rule.

The column is also most of the database by size, and a predicate on it
(`embedding IS NULL`) reads all of it. Three paths depend on that
predicate, and each issues it once per request: completeness for a whole
repo comes from one grouped pass (see
[Completion tracking](#completion-tracking)), the worker's job search
reads that same result, and the embed loop resolves its work list in one
pass and then fetches pages by chunk id.

`chunks.embedding_truncated` records whether a chunk's text
exceeded the model's context window and was truncated before
embedding (`embeddings.embed` flags it; `update_embeddings.sql`
persists it). It is a **diagnostic flag only** — written on
embed, never read by search, ranking, or re-embedding.

### Snapshot resolution

Chunks are blob-addressed (shared across snapshots with the
same blob) but visible through the lens of a specific
snapshot's file tree:

```sql
FROM chunks c
JOIN file_snapshots fs
  ON c.blob_sha = fs.blob_sha
  AND c.file_language = fs.detected_language
WHERE fs.repo_id = ? AND fs.snapshot_sha = ?
```

The repo scope, the result row's `repo_id`, and the path all come from
`file_snapshots` (or `_snapshot_refs`), never from the chunk — the chunk
is repo-less and path-less. A chunk shared by several repos, or found at
several paths within one, fans out to one row per location through this
join, which is how a location-sensitive signal like the file-category
penalty still sees each path. Once every row is scored, and before the
list is cut to the results asked for or the reranker's pool, search
collapses a chunk's rows into one per repo, keeping the best-scoring one
and listing every path on it, so copies of a chunk take one place.

The language is part of the join because it is part of a chunk's
identity: the same bytes extracted as two languages are two chunks, and
each must pair with the files read as that language.

Because the scope is always a repo and a `snapshot_sha` together, the
two travel as one value. `SnapshotRef` carries a `Repo` and a SHA, and
`repo.at(sha)` makes one; `SnapshotRange` carries one `Repo` with a base
and a head SHA for the symbol diff. A query cannot name a snapshot in
one repo and a repo from another, and whatever reads a ref has the
repo's path without a lookup. Neither crosses the RPC boundary, because
clients name repos by path.

Every read and write on the store takes its scope as a keyword, and the
keyword says how many snapshots it holds: `at=` one `SnapshotRef`,
`within=` a list of them, `between=` a `SnapshotRange`. The leading
positional parameter is what the call asks for — the query, the pattern,
the chunk ids, the edges to write — so a call site reads as the subject
first and the scope after it.

### Registered frames as query inputs

Both reads and writes pass polars frames into DuckDB by
**registering them as named views** (`register` → query →
`unregister`), rather than
interpolating values into SQL or issuing one query per
row. The motive is speed: it collapses N round trips into
one set-based operation — one table scan instead of N, one
bulk upsert instead of per-row inserts — and DuckDB reads
the registered frame zero-copy, so one query handles any
number of rows. The multi-vector scan below quantifies the
win (7–32× for 3 vectors).

- **Reads** register a frame and join against it:
  `_snapshot_refs` (the `(repo_id, snapshot_sha)` snapshots a
  search spans — see [Cross-repo search](#cross-repo-search)),
  `_qvecs` (query vectors — see
  [Multi-vector semantic scan](#multi-vector-semantic-scan)),
  and `_chunk_ids` (one page of the embed work list, which the
  fetch matches chunks against by id).
- **Writes** register a staging frame the upsert reads from:
  `_stg` (chunks / snapshots / edges) and `_emb_stg`
  (embeddings), via `ProjectSession._bulk_insert`.
- **Sets of strings** use the same mechanism. For inputs such as
  `_file_paths` or `_opinion_ids`, the caller passes a list or set and
  `registered_views` supplies the `String` column `value`.

Write/staging schemas live in `index/staging.py` and read-result
schemas in `index/results.py`, kept independent by import-linter.
[Extraction](#extraction) and edge inference supply frames, which
staging prepares for storage. Snapshot writes start from `FileSnapshot`
values. Reads keep rows in frames: handlers validate them into reply
DTOs, search builds `ScoredChunk` results, and edge inference and the
embedder consume the read frames directly.

Registration is cursor-scoped, and the store uses one
thread-local cursor per thread (see
[Concurrency model](#concurrency-model)), so concurrent
calls register identically-named views without colliding —
no locking needed. Registered frames carry a `dataframely`
schema like any other frame, so the view's column types
match the table it joins against; a set of strings has one
type, fixed where `registered_views` encodes it. The caller-side
convention lives in the `rbtr-data` skill.

Reads run through `cur.sql(...)` and are read to the end with
`.pl()` or `.fetchall()`; `execute()` runs DDL and DML, and any
rows it returns are read with `.fetchall()`. DuckDB holds a
cursor while an `execute()` result is unread, and refuses
`register`, `unregister` and relation reads on it until then.
The store caches one cursor per thread and file, so one
half-read result would break every later call on that thread. A
relation has no `fetchone()`, so a read through one cannot be
left half-read; it costs about 60 µs more per statement.

A statement that fails inside a transaction aborts it, and an
aborted transaction refuses `unregister`. `registered_views`
therefore lets the statement's exception propagate and leaves
the views to the owner's rollback.

### Completion tracking

`indexed_snapshots` records which `(repo, snapshot)` pairs are
fully indexed. The daemon watcher checks this to trigger
builds. A build writes it in the transaction that writes the
snapshot's file list and edges, so a snapshot has a file list
only once it is indexed.

`indexed_snapshots` is **completion**; `watched_refs` is
**intent** (which refs to keep indexed). See
[Watched refs](#watched-refs).

### Versioning

Every attached file has a `meta` table for compatibility. Project
files also record which embeddings they hold:

- `schema_version`, in every file — the `SCHEMA_VERSION` of the
  rbtr that last migrated it. A file at an older version is
  migrated on open (see [Migrations](#migrations)).
- `embedding_model`, in each project file — the GGUF model
  ID used to compute its vectors.
- `embedding_version`, in each project file — a format
  version for the embedding pipeline.

When the model or version changes, the file's embeddings are
cleared and recomputed on the next build: vectors from two models
cannot be compared, so no migration keeps them.

A fourth invalidation axis lives outside `meta`, per chunk:
`chunks.extraction_serial`, the extraction serial of the chunk's
*own* `language`. For a multi-language file a delegated TypeScript
chunk carries TypeScript's serial, not the host svelte plugin's.
Its only reader is the blob-dedup check, so a plugin can invalidate
only its own stale extractions (see
[Content-addressed chunks and blob dedup](#content-addressed-chunks-and-blob-dedup)),
with no schema change.

#### Migrations

`registry.sql`, `schema.sql` and `opinions.sql` create new files.
Every later schema change, a new table included, is a migration under
`index/sql/migrations/<kind>/` (`registry`, `project` or `opinions`) and bumps
`SCHEMA_VERSION`. A migration named `<start>__<end>.sql` applies to a
file recording any version from `<start>` up to `<end>`. Each kind's
migrations form one chain ordered by version, since rbtr releases from
one line.

Opening the index for writing brings each file forward from the
version it records; `migrations.plan` decides and `Store` acts:

- current: nothing runs;
- older: the migrations whose `<end>` is newer run in order, each in
  its own transaction that records its `<end>`. A failure leaves the
  file at the last version reached, and the next open resumes;
- newer: refused with `IndexSchemaTooNewError`, since migrations run
  forward only;
- too old: a missing or invalid version, or one older than the
  applicable migration chain. For registry and project files the floor
  is the oldest `<start>` across both chains (`SCHEMA_VERSION` when
  neither ships), and the index is replaced as described below. For
  opinions the floor comes from their own chain. A file too old for it
  is left untouched and reported as `OpinionsTooOldError`. With no opinion
  migrations, a valid older version can be advanced by updating `meta`
  alone, so keep the last released opinion migration in the chain.

A read-only open refuses any file it would change and names
`rbtr watch`.

The registry migrates in place before the store resolves project files.
A project schema migration runs on a copy, which the registry then names
as in compaction (see [Index files](#index-files)). A failure or crash
leaves the old file live. A copy past `compact_growth_ratio` is compacted
before the switch. Opinions migrate in place during open, before the
store becomes available.

The copies run during the open. The daemon passes `Migrate.LATER`
instead, so it can report ready first (see
[Daemon startup](#daemon-startup)); until `Index.migrate` runs, a read
or write of a waiting file raises `IndexMigratingError`
(`index_in_progress`). The open logs `index_file_migrated` and
`index_replaced`. The CLI migrates right after opening and draws the
progress as a bar on stderr; the daemon's migration runs as tracked
work (see [State and progress](#state-and-progress)), so `status` shows it.

A migration keeps every column it does not change, vectors included.
DuckDB cannot add a constraint with `ALTER`, so such a migration
rebuilds the table with `INSERT … SELECT`. A test runs each kind's
chain over its base schema (`<start>.base.sql`) and compares the result
with a new file's.

A migration whose stored rows SQL cannot carry forward empties the
project file instead, keeping its watched refs and `meta`.
`2026.10.0__2026.11.2.sql` does, for any file from `2026.10.0`: a chunk's
id hashes its byte span, which no stored row records, and every id and
edge is of an earlier kind. On the first start after it, every read
answers "not indexed" until its ref is built again; the daemon builds
the watched refs before it embeds, so semantic search finds nothing
until embedding catches up; a ref no one watches stays unindexed until
it is watched.

**Replacing an index too old to migrate.** The index is rebuilt from
git, so it is replaced with an empty one, at the cost of re-indexing
every repository. It is replaced, not emptied, because deleting rows
does not shrink a DuckDB file. The old registry is unlinked while
still open, so its lock holds until the new one exists; a process that
creates it first wins the lock, and this one stops with
`IndexLockedError`. The old project files are deleted as residue. A
daemon records the replacement in its discovery file, from which the
command that started it logs the same warning and `rbtr daemon status`
reports it for the daemon's lifetime.

rbtr declares no foreign keys; see
[Design decisions](#design-decisions).

## Garbage collection

`indexed_snapshots` is the authority: a snapshot is kept or dropped by
its row there. Both operations live on `ProjectSession`:

- `drop_snapshot` — removes all trace of a commit
  (indexed_snapshots row, snapshots, edges, orphaned chunks).
- `cleanup` — removes what no snapshot claims: chunks not
  referenced by any snapshot, and edges whose commit has no
  snapshots. A build commits a snapshot's file list, edges and
  mark together, so it leaves no unmarked snapshot to sweep.

Because chunks are content-addressed and **shared by a project's
checkouts**, the orphan sweep is a reference count over the
project's file: a chunk is deleted only when **no** `file_snapshots`
row of **any** of its checkouts references its blob. Dropping a
commit (or a whole checkout) that shared content with another
checkout leaves the shared chunks intact until the last referencing
snapshot is gone. Consequently the chunk count in `GcCounts` is a
per-project figure, not a per-repo one. Content two projects hold
is a copy in each file, collected in each on its own.

This sweep rests on **a chunk entering only for a blob somebody
claims**. `ProjectSession`'s commit check counts the `(blob_sha,
file_language)` pairs the session stored chunks for, and rolls back
when any of them has no `file_snapshots` row in the file. An
unreferenced chunk is therefore one whose claims were removed later,
never a half-written build, so the sweep cannot take chunks another
checkout still needs. The check keys on the blob rather than on
writing a claim in the same session, which is what lets one
re-extraction re-chunk a blob for every checkout sharing it.

**Compaction.** Deleting rows does not shrink a DuckDB file — the
freed space is kept inside it for reuse, so a file never shrinks.
To hand that space back, `gc` finishes by rewriting each project
file it collected: `Index.compact` switches the project to a
fresh copy, search index included (see
[Index files](#index-files)), so search keeps working without a
rebuild.

The switch either commits or leaves the old file live, and the row
deletions are already durable by then, so an interrupted or failed
rewrite leaves the index correct — just not smaller. `gc` logs the
failure and carries on; `--no-compact` skips the rewrite entirely.
The size `gc` reports counts live files only, not the old ones
waiting out `retire_delay_s`.

Both modes rewrite the same way: standalone, `rbtr gc` owns the
database; in the daemon gc holds the writer (its handler's `resource`)
like every write, and searches keep running throughout (see
[Concurrency model](#concurrency-model)).

The keep-set depends on the `GcMode`. The **default** is
`WATCHED`: keep HEAD, every local branch / tag / note,
**and** every resolved [watched ref](#watched-refs) (the
current worktree tree is always protected). So a routine
`rbtr gc` only drops genuinely unreferenced snapshots — it
never discards anything a branch points at or that you
asked to keep indexed. `WATCHED_ONLY` keeps just HEAD plus
the watch set, dropping unwatched branches/tags — the opt-in
way to reclaim refs you no longer index. `HEAD_ONLY` and
`KEEP` are the other explicit modes. Each
names a different keep-set, so the CLI refuses two at once
rather than resolving them by precedence. If a mode drops a
still-watched snapshot, the watcher rebuilds it on the next
poll (self-healing); an unwatched ref is rebuilt when
somebody asks to read it. Collection never edits the watch set
itself — that is `rbtr unwatch`'s job — so a thorough tidy trims
first and collects second.

GC is **per-repo by default**; `rbtr gc --workspace every` reclaims across **every**
registered repo at once (`EveryWorkspaceGc` ⇒ `run_gc_all` loops `run_gc` over
`repos()`), and each repo's sweep reclaims the chunks no surviving snapshot of its
project references. Globally it takes **`WATCHED` or `WATCHED_ONLY`** — the retentions
stated in a repo's own terms, so every repo keeps at least its HEAD and its watch set.
`HEAD_ONLY` and `KEEP` name one repo's refs, so `EveryWorkspaceGc` cannot carry them. A
repo is **skipped** when git cannot answer for it: a path that no longer resolves (never
purged — forgetting it is a separate, explicit action; see below) or an unborn HEAD,
which `run_gc` raises on and which must not end a pass over every other repo. Each repo
is reported through `on_progress` as it is collected: inline, as a bar on stderr; from
the daemon, as `progress` notifications whose work is `collect`, the first sent as it
starts, and then `gc_ended`, which is sent however gc ends. None of them names a repo,
since one gc covers many, and none touches a running build's progress.

**Forgetting a repo** removes it entirely from the index, undoing what
[registration](#repo-registration) set up (`Store.forget`).
A project's last checkout takes the project with it: one registry
transaction deletes both rows, and the project's file is retired and
deleted. Another checkout's `watched_refs`, `indexed_snapshots`,
`file_snapshots` and `edges` are deleted from the project's file in one
transaction, then its `repos` row.
That is **metadata-only**: it deliberately does not sweep chunks, so it
reports no statistics; the chunks it orphans are reclaimed by the next
GC (or build cleanup), keeping removal cheap and uniform with ref
removal.

`rbtr forget` forgets the current repo, but only when HEAD is its sole
watched ref; `rbtr forget --stale` forgets every repo whose stored path
no longer resolves. The latter is **daemon-driven enumeration**, not a
per-path request: a removed checkout's path cannot be normalised into a
request, which is why it is a request of its own —
`ForgetStaleRequest` carries no path, and
`rbtr.index.watch.forget_stale_repos` walks `repos()` and forgets
the unresolvable ones.

Its sibling `remove_stale_refs` answers the other
question — which of a *live* repo's watched refs git still resolves, in
one repo or in all of them — and leaves a vanished repo alone, since git
cannot answer for it. The two are separate commands over separate state,
so each runs in its own request and its own sessions.

Outside [maintenance](#maintenance), forgetting is **explicit**:
`poll_watched` skips a vanished path rather than purging it, since the
absence may be transient (an unmounted volume). The wire surface is a dedicated
`ForgetRequest`/`ForgetResponse` (the response carries only the
forgotten paths), kept separate from the reclamation-shaped
`GcResponse`.

### Maintenance

When the daemon's worker has had no job for `maintenance_idle_s`
(10 min), and at most every `maintenance_interval_s` (6 h), the
daemon runs `run_maintenance` under `_write_sem`. In order, it:

1. stops watching refs git no longer resolves (`remove_stale_refs`);
2. forgets checkouts whose path has been gone for `forget_after_s`
   (3 h): `repos.missing_since` records the first pass that found a
   path gone, and is cleared when the path is back;
3. collects every repo in `WATCHED` mode (`run_gc_all`);
4. compacts each project file grown past `compact_growth_ratio` (2)
   times its `compacted_bytes`;
5. rebuilds every project file's FTS index (`rebuild_fts`).

Each removing step removes only what `rbtr unwatch --stale`, `rbtr
forget --stale`, `rbtr gc --workspace every` and `rbtr gc --compact` would.
The rebuild writes each index in the loaded FTS extension's format, so
an index another DuckDB built, which may search far slower, is
replaced within one pass of an upgrade, without rbtr detecting which
DuckDB built it. It costs about 1.6 s for an index of eight files. A pass
is published as a gc (`progress` with `collect` work, per repo, then
`gc_ended`), which clients already show, and logged as
`maintenance_started` and `maintenance_finished` with what it
did. The same task deletes the files compactions replaced, every
idle poll, once `retire_delay_s` has passed.

## Search fusion

![How a search is answered: prepare the query, run three searches on
every project file at once, then merge, fuse and rerank](docs/diagrams/search-flow.png)

Three channels fused into one ranked list:

- **Name matching** — how well the query names each chunk, by the
  tiers of [Symbol name resolution](#symbol-name-resolution).
- **BM25 keyword search** — DuckDB FTS over code-aware
  tokenised content.
- **Semantic similarity** — exact cosine between query and
  chunk embeddings. Local GGUF model, no API calls.

![How scores are fused: normalise, weigh, multiply, then blend the top few
with the reranker](docs/diagrams/fusion.png)

Each channel is normalised to [0, 1], then combined:

```text
score = alpha × semantic + beta × lexical + gamma × name
```

Four multipliers then scale that score. They carry what a
channel score cannot see: that some kinds of chunk are better
answers than others, that some files matter less than their
contents suggest, and that a symbol many things depend on is
more often the one you meant.

**Kind boost** — what the chunk is. A class scores 1.5, a
function or method 1.3, a variable or API endpoint 1.0, a doc
section 0.8, a test function 0.7, a config key 0.6, a comment,
raw line-chunk, fragment or statement 0.5, a migration 0.4, an
import 0.3. An import line
matches a name as well as the definition does and is almost
never what was wanted, which is what the bottom of that range
is for.

**File category** — where it lives. Vendored and generated
code 0.3, tests 0.5, config 0.7, documentation 0.8, ordinary
source 1.0. Classified by path pattern, first match wins.

**Importance** — how much depends on it:
`1 + log2(1 + degree) / 4`, capped at 3.0, where `degree` is
the inbound edge count, each edge counted at its kind's weight
(`config.edge_weights`, 1 for every kind by default). One inbound
edge gives 1.25, three 1.5, fifteen 2.0. Logarithmic because the step from one
dependent to three says far more than the step from thirty to
thirty-two.

**Proximity** — distance from the current diff, when there is
one. 1.5 for a chunk in a changed file, 1 + 0.2 × the edge kind's
weight for one with an edge to a changed file (1.2 by default),
1.1 for one in a changed directory, 1.0 otherwise.

These magnitudes are hand-set. The fusion weights below are
chosen with [`rbtr-eval`](../rbtr-eval/README.md)'s
measurements as evidence, not copied from its tuner (see
[Search](#search) under Design decisions).

Weights are configured per query kind. Every search
classifies the query via `classify_query` and selects the
matching `(alpha, beta, gamma)` triple from
`config.search_weights`. The classifier is a cheap
heuristic (additive scoring on syntax characters and
language keywords), so it runs on every query regardless
of whether expansion is enabled. Per-query overrides
via `SearchRequest.weights` take precedence over the
config (used by the tuner). Run `rbtr config` for
current defaults.

### Cross-repo search

`SearchRequest.scope` (`workspace` | `all`) controls
breadth. `workspace` searches the single repo at `path`;
`all` searches every indexed repo in the index and
merges the hits into one ranked list.

Both modes run the *same* pipeline — `_retrieve` →
`fuse_scores` → reranker → `materialise_scored`. The only
difference is the list of refs fed in. Rather than branch
into parallel SQL or duplicate the channel methods,
`_retrieve` takes a `list[SnapshotRef]` (see
[Snapshot resolution](#snapshot-resolution)) and each channel query
joins against a cursor-registered temporary view,
`_snapshot_refs(repo_id, snapshot_sha)`. For a workspace search
the view holds one row; for a search of every workspace it holds one
per repo. This mirrors the `_qvecs`
register/unregister pattern used for multi-vector semantic scan,
and needs no scalar `repo_id`/`snapshot_sha` bind params in the
search SQL.

A search reads every project file the refs span twice, all files at
once, with that file's refs in its view (see
[Index files](#index-files)). The first read is the name channel: the
chunks whose name matches the query. The second scores every chunk
once, by BM25 for the query and by its best cosine over the query
vectors. It keeps the best *k* rows by each score, *k* set in config
whatever the search's limit, adds the named chunks, and returns each
candidate once with both scores and its incoming edges weighted by
kind. The files' candidates are then merged: each channel keeps its
best rows over all files, the name channel keeps the best match tier
any file found, and a chunk's edges are summed.

Every candidate carries every channel's score, whichever channel found
it: a chunk found by meaning alone still carries its BM25, and one
found by keyword its cosine. A score is 0 only when the chunk lacks
the signal itself: none of the query's words, or no embedding. Imports
and doc sections are gathered by meaning like any chunk, though their
short, keyword-dense text can score high cosines: the fusion weights,
not an exclusion from the channel, decide how far that carries them.

Each file scores BM25 against its own document lengths, so lexical
scores differ slightly from those of one shared index.

The *k* each channel keeps is fixed by config
(`retrieval_candidates_lexical`, `retrieval_candidates_semantic`),
whatever the request's `limit`. `limit` sets only how many results
come back, so a search for five returns the first five of the
ranking a search for ten makes, and a caller can ask for the whole
reranked pool without widening what is ranked. Deriving *k* from
`limit` does not work here: a five-result search becomes a narrower
search, and a fifty-result capture ranks candidates no ordinary search
ranks.

`SearchHandler` builds the refs list: a one-element list
from `resolve_read_ref` for `workspace`, or
`latest_refs(index)` for `all`. `latest_refs`
applies the same dirty-or-HEAD resolution as
`resolve_read_ref` to every registered repo — preferring
an indexed dirty worktree tree SHA, else the newest indexed
commit — and skips repos with no indexed data.

Result attribution flows through a `repo_id` column carried
on the chunk-result frames (`ChunkResultRow` →
`FusedRow`). When the handler asks for attribution
(`attribute_repos`), `materialise_scored` maps `repo_id` to
the path of the searched ref's repo, populating
`ScoredChunk.repo_path`. It stays `None` for workspace
searches, so single-repo consumers are unaffected. `find_refs`,
`changed_symbols`, `read_symbol`, and `list_symbols` remain
single-repo: their edges and ref comparisons don't span
repos.

### Preview anchor

`materialise_scored` attaches a render hint to each result:
`match_line_offset` (the `"\n"`-line of `content` that best
matches the query) and `matched_terms` (the query tokens
present in it). Both come from `match_preview_exprs` — polars
expressions evaluated over the fused top-k frame, so there is
no extra pass or DB round-trip. The token set is
`search_tokens(query + keywords)`, the same tokens BM25 saw,
so the preview agrees with why the lexical channel retrieved
the hit; substring containment lets a fragment like `deps`
anchor inside `AgentDeps`. A hit with no literal overlap
(e.g. a purely semantic match) gets `None`/`[]`, and renderers
fall back to the first lines. The CLI emphasises the whole
matched line (rich `Syntax` highlight, which can't overlay
sub-spans); the pi TUI highlights the matched terms within it.
Both renderers window a few lines around the anchor; when that
window scrolls past the chunk's start to reach a deep match,
they keep the first line (the signature) above the elision, so
a result shows what it is as well as where it matched.

### Read-ref resolution and scoping

Read handlers pick their ref through `resolve_read_ref`, in
`index/refs.py`, the one module that decides which snapshot a
read means. It asks git about the worktree and the index which
snapshots are indexed. With no explicit ref, a read takes the
indexed dirty-worktree tree SHA if there is one, else `HEAD`. The
ref has to be indexed to read from, and the two cases differ on
purpose:

- An explicit ref that isn't indexed is an error — you asked
  for that ref, so we don't quietly answer from another.
- An *implicit* ref that isn't indexed yet (a build still
  finalising) falls back to the latest indexed snapshot, so a
  read returns a slightly stale answer rather than nothing. It
  only errors when the repo has no indexed snapshots at all.

`file_paths` is normalised to repo-root-relative POSIX form,
so absolute, `./`-prefixed, and relative inputs all match the
stored (repo-relative) chunk paths.

### Symbol name resolution

`read-symbol`, `find-refs` and search share one rule for how well a
request names a chunk. From best to worst: the exact name, the name
ignoring case, a name starting with the request, a name containing it,
and, for a request of two or more words, a name containing every word.
In a request, `_` stands for any one character and `%` for any run of
characters.

The callers keep different parts of the answer. `read-symbol` and
`find-refs` return only the best tier any file reached, and never the
every-word tier: a lookup by name does not guess. Search takes those
same chunks as its name channel's candidates, and scores every
candidate by its own tier, so a name that only starts with the request
still counts for something.

A declaration of several names is one chunk named `low, high`, so
`high` finds it by containing it, and only where nothing matches `high`
better.

A qualified name is written in the canonical form a scope is
stored in, `Outer::Inner::name` (`compose_scope`), or with any
separator in `config.qualifier_separators` (`.`, `#`, `/` by
default), each read as `::`. Its last part matches by the same tiers;
the parts before it say where the symbol may be:

- read whole as a scope, the symbol's scope must end with it
  (`EngineArgs.add_cli_args`, `Inner.m` for `Outer::Inner`);
- its leading parts may name a module, resolved as an import
  would be (for each language in the snapshot: source roots, index
  files, path substitutions, a path suffix of two or more parts);
  the symbol must then be in a file they name, with the
  remaining parts as its exact scope
  (`vllm.engine.arg_utils.EngineArgs.add_cli_args`,
  Rust's `crate::foo::bar`).

The whole name is also tried as a literal name, so a heading
such as `Release 1.2` still resolves, and the better tier of
the two readings counts. A qualifier that places nothing finds
nothing rather than falling back to the bare name, so an empty
answer means the qualified symbol does not exist.

Module resolution reuses import resolution, so a qualified
name reaches a module exactly when an import of it would.

A class the qualifier places also places the scope of each of its
bases, followed through `inherits` edges in the same query, so
`Order.check`, where only `Base` defines
`check`, reaches `Base.check`. Every matching member up the chain is
returned: `Special.save`, where `Order` overrides `Base.save`, gives
both. The member order is applied to calls only.

### Query expansion

Query expansion is client-supplied: the caller passes
`keywords` and `variants` directly on `SearchRequest`,
which strips, de-duplicates, and caps them
(`config.max_expansion_keywords`). In pi sessions the
session LLM generates them inline as tool-call
parameters, guided by `promptGuidelines`. In eval the
`expand` DVC stage pre-generates them via an LLM API.

A heuristic classifier (`classify_query` in
`index/classify.py`) determines the query kind, from
which `search()` selects the per-kind fusion weights.
The caller may force the kind with the
`SearchRequest.query_kind` override; otherwise the
query text is classified.
Classification uses additive scoring: syntax characters
(braces, operators, function-call patterns) and language
keywords each contribute points. A query is classified
as `CODE` when its total reaches a threshold of 2.
Keywords are extracted at runtime from all registered
tree-sitter grammars, so new language plugins
automatically contribute.

`CONCEPT` additionally requires low punctuation density
(`_punct_ratio <= 0.04`) on top of the word-count minimum.
Word count alone routes any structured name long enough to
split — a CSS selector, a dot-joined path — down the concept
path, where it gets variant rephrasings that dilute the exact
lexical signal it needed. The density threshold costs a fraction of true
concept queries and removes most of that misrouting; the
[eval](../rbtr-eval/README.md) has the measured trade.

| Kind           | Example                       | Expansion strategy       |
| -------------- | ----------------------------- | ------------------------ |
| **concept**    | `"how does idle unload work"` | keywords + NL variants   |
| **identifier** | `fuse_scores`                 | keywords only            |
| **code**       | `def fuse_scores(`            | expansion skipped        |

Keywords are synonym identifiers (e.g.
`getName` → `fetchName`, `retrieveName`) appended to
the BM25 query. Variants are natural-language
rephrasings embedded alongside the original query to
widen the semantic candidate pool. Identifier and code
queries skip variant generation — NL rephrasings would
add noise to queries already well-served by BM25 and
name matching.

### Cross-encoder reranking

When a reranker model is configured (on by default), a
cross-encoder re-scores the top fusion candidates before
results are returned. The reranker evaluates each
`(query, chunk)` pair with full cross-attention, improving
ranking precision — particularly promoting correct results
from lower fusion positions to position 1.

The pipeline after fusion becomes:

```text
fuse → rerank → materialise
```

`rerank()` takes the fused frame, scores each row with
the cross-encoder, normalises scores to [0, 1], and
blends them with the fusion score:

```text
score = w × fusion + (1 − w) × reranker
```

where `w` is the per-kind `blend_weight` from
`config.reranker_settings`. The result is re-sorted
and trimmed to `top_k`.

Pool size and blend weight are configured per query kind
via `reranker_settings` (a `dict[QueryKind,
RerankerSettings]`). Every search classifies the query
and selects the matching entry. `SearchRequest` can
override both via `reranker_pool` and
`reranker_blend_weight`. The actual pool is
`max(pool, request.limit)` so the reranker never
discards candidates the caller asked for.

The `Reranker` class follows the same `GpuModelSlot`
lifecycle as the embedder — lazy load, idle
unload, `_gpu_lock` serialisation. On model failure,
`rerank()` returns fusion-order results with `reranker`
scores at `0.0` (graceful fallback).

### Multi-vector semantic scan

When expansion produces variants, the original query
vector and all variant vectors are evaluated in a
single DuckDB scan. The vectors are registered as the
cursor-scoped view `_qvecs` and joined
via `CROSS JOIN` + `MAX(cosine_similarity)` so each
chunk is scored against the closest matching vector.
This avoids N separate table scans — benchmarked at
7–32× faster than sequential scans for 3 vectors.

### FTS index lifecycle

Lexical search uses DuckDB's FTS extension, scoring with BM25F
over `name_tokens` and `content_tokens`. Both columns and incoming
queries use `search_tokens`: identifiers contribute their lower-case
whole and split forms, with duplicates removed. For example,
`AgentDeps` becomes `agentdeps agent deps`, so a query for either the
name or its component words can match. Preview anchors use those same
query tokens.

An FTS index is ordinary
tables and SQL macros (`match_bm25`) that the extension writes
into the file. It persists across close and reopen, and does
**not** update after `INSERT` or `DELETE`.

Each project file has its own FTS index, made with the file over
its still empty `chunks` table, so every file has one.

**IDF is neutralised.** After each build every term's document
frequency is set to 1 (`neutralise_fts_idf.sql`), so a score
depends on term frequency and document length only. In code a
term common across chunks is often the one asked for — `config`,
`model` — and IDF would suppress it.

**Write path** (build, GC): a [write session](#write-path) that
modified chunks rebuilds its file's FTS index (`overwrite = 1`) and
neutralises its IDF in its own transaction, before the commit. A
failure rolls back the rows and the index together: the previous index
stays whole, and a snapshot is never marked indexed without the index
that searches it, so the watcher builds it again. Making a file, this and
[maintenance](#maintenance) are the only paths that write FTS DDL;
a compaction copies the index with the rest of the file.

**Read path** (search): queries the persisted index and never
rebuilds. A search running during a rebuild reads the previous
index until the rebuild commits, so a build in progress still
returns results for the chunks indexed before it.

`incremental = 1`, the extension's trigger-maintained index, does
not replace the rebuild. It rejects the chunk upsert's
`ON CONFLICT DO UPDATE` ("not yet supported with REFERENCING NEW
TABLE AS triggers"), leaves rows changed by `UPDATE` unindexed, and
increments `dict.df` on insert, which undoes the neutralised IDF.
Revisit if the extension supports upserts and stops maintaining
`df`.

## Storage models vs API DTOs

The read commands (`search`, `read-symbol`, `list-symbols`,
`find-refs`, `changed-symbols`) do not return the index's rows or
`ScoredChunk`. Those carry persistence detail — identity hashes
(`id`, `blob_sha`), the embedding flag, the full ranking-signal
breakdown, every role's payload — that no caller needs and that
adds noise and tokens to an agent's context. Handlers instead
project to output DTOs in `rbtr.daemon.dto` (`SymbolRefOut`,
`SymbolOut`, `SearchHitOut`, `RefOut`): a curated, low-noise
public contract. The boundary is also a vocabulary shift: the
internal unit is a content-addressed `chunk`, but the public
API speaks of `symbol`s — the term agents actually navigate by.

`SearchHitOut` keeps one identity hash, the chunk `id`. Two hits
can agree on every other field, as same-named methods on one
minified line do, and a caller that has to tell them apart (the
evaluation, matching a hit to the chunk it targets) can only do so
by `id`. pi-rbtr leaves it out of the text it gives the model.

How much source a shape carries follows from what its command
is for. `read-symbol` returns a body, in `SymbolOut`; that is
the command whose whole job is to fetch one. `search` returns
a capped preview, enough to judge a hit's relevance. Anything
that enumerates — `list-symbols`, `changed-symbols` — returns
`SymbolRefOut`: a name, a place, a span, and no `content` field
to put a body in. An outline of a large file would otherwise
cost an agent more context than reading the file, which is the
opposite of what it is asked for. Each shape is its own type
rather than one type with an optional body, so the wrong
payload cannot be assembled by accident.

`imports` appears only on a symbol that makes some (an import, or a
key or section that imports), and null `repo_path` is omitted,
as is the preview anchor (`match_line_offset`, `matched_terms`)
when the hit has no literal match; the nine search signals
collapse to a single `score` unless
the request sets `explain`, which attaches a nested
`SearchSignals` (used by the eval tuners). The DTOs are
output-only. Write frames instead supply the columns staging validates
for storage.

## Daemon

The daemon answers requests about code while keeping that code indexed as
repositories change. These duties have different timescales. Reading a
symbol might take milliseconds; rebuilding a repository or computing its
embeddings can take much longer. Making every request wait for background
work would turn an otherwise usable index into an unavailable one.

The design separates responsibility for answering a client from
responsibility for keeping stored data current. RPC owns each accepted
request until its reply has been attempted. Indexer decides what background
work is due. Both use Index, the same synchronous storage API available to
inline CLI and library workflows. Daemon connects these parts and owns their
shared resources and lifetime. The separation lets transport and indexing
policy change without making the database API a service, or making request
handling responsible for background scheduling.

![Separate client service and background policy share storage inside one
application lifetime](docs/diagrams/daemon-tasks.png)

A single event loop coordinates work whose progress depends on other work:
waiting for a request, a resource or a result. Blocking Git, database and
model operations run on executor threads so they leave that loop available.
The distinction matters more than the number of tasks. A request waiting
for the GPU must not consume the thread that could answer an unrelated
status query. Sharing an executor avoids assigning permanent threads to
components, although CPU, database and executor contention can still delay
otherwise independent requests.

### Requests and background work

A client's request and the indexing it may cause have different completion
conditions. Saving a watch succeeds once the requested intent is stored;
the resulting build may take much longer. Holding the request open until
that build finished would couple client availability to the whole indexing
pipeline. Instead, the reply confirms the saved watch, and subsequent
notifications describe background progress.

This also separates responsibility for delivery. A reply belongs to one
requesting client, whereas progress can interest several subscribers,
including clients that did not ask for the build. Request/reply traffic and
published notifications therefore use separate channels. A disconnected
client does not cancel work that has already started, and slow notification
delivery does not determine what a status query reports.

![Replies confirm individual requests; published progress describes shared
background work](docs/diagrams/protocol.png)

Background work comes from comparing what should be indexed with what
is. The watcher reads Git: it polls on an interval, and at once when
woken, and keeps the builds it finds due. Selection reads those builds
and the index's stored state, and runs a due build first, else embeds the
newest snapshot missing vectors. A wake means “look again”, not “perform
this queued job”; the worker wakes the watcher once it has seeded its
watches, and so does every successful write request; wakes that arrive
while work runs become one more look. That keeps an
interrupted build, a branch move and a restart on the same path. Builds
take priority over embedding so new source becomes readable before an
older vector backlog is exhausted.

### State and progress

Stored data and live progress answer different questions. The databases say
which snapshots and vectors are available. Live progress says what the
background worker is currently trying to do. A build can be selected but
still waiting for writer access, so an active job is not proof that its
native computation has begun.

One `Activity` (`index/activity.py`) keeps an immutable record of each
piece of running work, named by the domain's `Work`: the indexer's
builds, embeds, maintenance and migrations,
and every gc, whether maintenance or a client asked for it. Work outside
the indexer reports the same way, so a gc a client requested shows in
every client's `status` and notifications. A gc can run beside an embed,
which writes only between batches. A record's
identity, start time and progress are replaced together, allowing a status reader on
another thread to capture a coherent answer under a short lock. Holding
that lock only for capture and replacement keeps status independent of
long database operations. Updates are associated with their originating
run, so a late report cannot overwrite a newer run's progress.

State changes happen before output is published. A subscriber can be slow,
absent or newly connected without becoming the source of truth for status.
Every event goes through `Activity.report`, which the daemon hands to its
event loop, in order, to publish; the reporter does not wait for delivery,
and a failed send does not fail the work. Shutdown waits for every worker
and request before closing the loop, so no report arrives after it.

Activity reports internal typed values rather than public wire messages.
Daemon translates them for the notification channel; running work is
named by the domain's `Work`, which the protocol carries as it is. This
boundary lets
background indexing have a different output consumer while leaving the
public protocol under the runtime's control. The protocol reference below
defines the external messages.

### Watched refs

Watched refs are durable intent; completed snapshots are durable results.
Keeping these separate lets a watch exist before its first build and lets
the system distinguish a moving branch from the commit it last finished.
Symbolic refs are resolved again when polling; a bare SHA settles after its
one snapshot has been built. Several refs pointing at the same repository
snapshot produce one build target.

Every registered repository tracks HEAD. Default watches are seeded during
exclusive startup, and removing HEAD is rejected atomically. Other watches
can be added or removed independently. Removing a watch or forgetting a
missing checkout changes what should be retained; garbage collection later
reclaims data that is no longer needed. Changes across repositories use
separate transactions and can be repeated after interruption.

A failed build is suppressed in memory so the watcher does not retry the
same failure on every poll. A ref moving to another snapshot makes new work
eligible; restarting makes the failed snapshot eligible again. A failure
in selection, watching or maintenance instead stops the application.
Continuing to answer queries while the mechanism responsible for freshness
has silently failed would give clients a misleadingly healthy service.

### Concurrency model

Independent execution does not mean unrestricted execution. Requests are
separated by the resource they need, so a backlog of GPU searches or writes
does not consume the capacity reserved for ordinary reads. Each request is
a task that waits for its resource's limit (by default two reads, the GPU
lock, the writer semaphore), then runs its handler on RPC's own thread
pool, sized to those limits, so a request that holds its resource never
waits for a thread.

Each handler is a class in `daemon/handlers.py` that states the resource
its whole call holds (`resource`), takes what it uses as fields, and
answers the request type its `__call__` takes. The daemon builds every
handler at startup, in one explicit list, and RPC files each request
under its handler's resource ([Daemon and
interface](#daemon-and-interface) says why).

Extra requests wait in memory, each for its limit. Waiting is uncapped, so
sustained excess arrivals increase both waiting time and retained memory.
This favours accepting work over returning capacity errors; it establishes
neither a latency guarantee nor a fixed memory bound. On stop, requests
still waiting reply `shutting_down`; running ones finish and reply.

Foreground requests and background work share one GPU lock and one writer
semaphore. Separate locks for the two sides would preserve apparent
independence while allowing them to use the same resource concurrently.
Waiting for either shared resource happens on the event loop before native
submission, keeping those waits out of the executor. Requests wait on the
shared lock and semaphore themselves, in arrival order, so a burst of
searches runs before the indexer's next embedding batch.

GPU ownership covers a whole foreground search, including query embedding,
fusion and reranking. Background embedding releases the GPU after each
inference batch, then acquires writer access to persist the result. A
waiting search can therefore run between batches instead of waiting for
the repository's entire embedding job. Status and ordinary symbol reads
need neither resource.

![Shared resource ownership permits reads during GPU work and searches
between embedding batches](docs/diagrams/daemon-locks.png)

The writer semaphore protects complete write workflows rather than
individual database calls. Compaction illustrates why: it copies a project
file and switches to the copy. A batch committing to the old file during
that copy would be missing from the replacement. Locking each call
separately would still leave the gap. Builds retain writer access through
their phases; embedding retains it for one persistence batch. Collection,
watch edits and maintenance use the same writer.

This application-level coordination is distinct from DuckDB's file and
transaction rules. Reads use thread-local cursors and can overlap writes.
A read already using a file finishes against it when compaction switches
to a replacement. A watcher poll makes several reads, so a repository
forgotten between them ends that poll without work; the next poll starts
from the current registry. Cross-project reads also have their own query pool;
[Index files](#index-files) explains the storage-level ownership. A DuckDB
connection busy with one thread's call refuses another thread's call
rather than waiting, so the store's root connection runs `ATTACH` and
`DETACH` only under the writer semaphore, and other threads only take
cursors from it, which a busy connection still allows.

Model handles need protection beyond scheduling inference. Idle unload
takes the same GPU lock so it cannot dispose of a model still in use.
Per-handle thread locks protect handle access, and a separate shared load
lock serialises native model initialisation. Each lock covers the resource
lifetime it actually protects.

### Standing aside

There is one background job runner. Even with independent foreground
requests, a long embedding job could keep a newly due build waiting for
every vector to finish. Embedding therefore ends its current run after a
committed batch while a build is due, and selection gives the build
priority, then returns to the vectors still missing in storage.

A commit interrupts embedding after the watcher's next poll, at most
`busy_poll_interval` later. Embedding reads the builds the watcher
found rather than checking Git itself, which would repeat the scan of
every registered working tree after each batch.

The database is the continuation: committed vectors remain available and
unwritten vectors remain outstanding. There is no separate suspended-job
state to reconcile after a crash. The embedding outcome distinguishes
finishing a pass from standing aside or stopping, with stored counts showing
the snapshot's actual completeness.

A build holds writer access for its one transaction, which has no point
to yield at. Embedding has a safe yield point after each finite commit.

### Daemon startup

One daemon serves a data directory. The writable Index takes DuckDB's
process/file lock before the runtime binds sockets, so competing starts
converge on one owner rather than coordinating ownership in their parent
processes. A losing start can encounter the lock before the winner has
published discovery. Clients therefore allow the winner time to become
ready instead of treating that lock failure as immediate startup failure.

The indexer, the RPC and the daemon's `Activity` belong to the event
loop: the indexer wakes through it, the RPC binds its socket on it as it
is made, and every report reaches the PUB socket through it. So the
daemon creates all three in `serve`, then publishes discovery once its
sockets are bound. The indexer's `run` seeds a HEAD watch for every
registered repo before selecting work.

Readiness has a narrower meaning than a fully prepared index. The runtime
checks required language plugins, binds its sockets and publishes process
discovery before reporting ready. Models can still need loading and
snapshots can still need building or embedding. Background selection makes
an initial pass over stored intent without waiting for the first watcher
poll.

Migrating project files can take as long as a compaction, longer than
clients wait for a daemon to start (`daemon_start_timeout`). So the daemon
opens the index with `Migrate.LATER`, reports ready, then has the indexer
migrate the waiting files under the writer semaphore before starting its
other tasks. Meanwhile status says `migrating`, a read of a waiting file
replies `index_in_progress`, and writes wait. The language check, which
reads every file, runs after the migration. A failed migration stops the
daemon.

Discovery records the process identity and connection details, and what its
open replaced, not work in progress. Process status consequently differs from
a query of index state, and a snapshot-ready notification differs from both:
it reports a completed build's counts, which can still show vectors awaiting
computation.

### Stopping

Shutdown is an ownership problem before it is a cancellation problem.
Cancelling an async wait does not stop the native function running behind
it. Releasing a GPU lock, closing a model or switching a database file while
that function continues would let the application dispose of resources
still in use.

Accepted client work therefore has a precise start boundary. Queued calls,
resource waiters and executor submissions that no native thread has claimed
can still be rejected with `shutting_down`. A native thread claims a call
under the same short lock used by shutdown. Whichever side wins determines
whether the call may run; submission to the executor alone is insufficient.
Started calls retain their resources until native execution and the reply
attempt finish.

This produces two completion points. A shutdown reply confirms that
foreground requests have been rejected or finished. Application shutdown
also waits for background work and the output it can still produce.
Notification transport remains available until those producers finish.
Only afterwards can models and sockets be closed.

Background work stops cooperatively at boundaries it can safely leave.
An interrupted build rolls its transaction back, leaving the index as it
was. An embedding run reports its stopped outcome, retaining committed
batches. Maintenance already running finishes with writer access retained.
Cooperative stopping is not an indexing failure.

Every scheduled startup model load also remains owned until completion,
even one still waiting for an executor thread or a companion load after
another fails. Waiting can extend shutdown, but it prevents a load from
creating a model after model cleanup has already run. A caller-supplied
Index remains the caller's responsibility and stays open until serving
has finished.

Client wait budgets and process-exit checks measure different parts of this
sequence. The Python client waits for its shutdown reply before starting
its exit checks and possible SIGTERM fallback. Those checks are not an
overall stop deadline; native work and model loading can delay final exit.

### Crash recovery

Recovery uses the same mismatch between intent and completion that drives
normal indexing. Watched refs and working trees identify desired snapshots;
completion records identify finished builds; missing vectors identify
outstanding embedding. A restart selects work from those inputs rather
than restoring a transient job queue.

Only the active transaction rolls back on failure. A build is one
transaction, so a failure leaves every snapshot's chunks, file list and
edges as they were; embedding batches committed earlier remain, and a new
embedding run reads the remaining missing vectors. Standing aside and
crashing therefore resume through the same stored state.

Partially built or retired project files are reconciled against the registry
on the next writable open, as described in [Index files](#index-files).
Live progress, failed-build suppression and accepted client requests
disappear with the process. Recovery of indexing does not imply replay of
client requests; the [protocol](#daemon-protocol) explains why a client
missing a reply must treat execution as uncertain.

### Daemon protocol

Two ZMQ sockets, both bound in `runtime_dir`:

- **ROUTER** (`daemon.rpc`) — independently routed replies to REQ clients.
- **PUB** (`daemon.pub`) — fan-out notifications.

Messages are JSON, discriminated on a `kind` field. Every
request has a `kind`; every response echoes it or returns
`kind: "error"`.

Each message has one JSON body frame. ROUTER keeps the complete
return envelope through its empty delimiter, including any REQ
correlation frame, and sends the reply with that envelope unchanged.
Completion order may differ from receive order. Socket operations
stay on the event loop. Mandatory non-blocking replies make an
unreachable or non-reading peer a local delivery failure; a
disconnect does not cancel its running handler. Other transport
failures stop intake and use the [shutdown procedure](#stopping).
A malformed body with a usable return envelope receives
`invalid_request`; a message with no usable envelope is logged
and discarded.

Requests and responses are pydantic models (`messages.py`).
The daemon writes a status file to `runtime_dir` on startup;
`DaemonClient` reads it to connect. That file is a model too (`DaemonStatus`), read
through pydantic like any other message: unknown fields are
ignored, so an older client still finds a newer daemon's
endpoints, and a missing or malformed file reads as no
daemon.

`opinion_record`, `opinion_retract` and `opinion_list` address the
[opinion file](#the-opinion-file). The optional `repo_path` on a record
is provenance; it does not determine which store the request uses.

`StatusResponse` is the most complex response. For one repo (`status`), `repo_path` is
the repository's normalised root, even when nothing in it is indexed, so a client in a
subdirectory or behind a symlink learns what its paths are relative to. `state`
(`IndexState`) says what the index holds for the request: no repository at all, not this
one, this one but not the snapshot a read without a ref would use (`resolve_read_ref`
falls back to the latest indexed commit), or that snapshot. The daemon computes it where
the index is read, so the CLI, the footer and the status tool word the same cases alike;
while the daemon migrates the index's files, the state is `migrating`, read from no
project file. Per-ref state is grouped in `IndexedRef` (sha, symbolic names, chunk
count, embed completeness) — a single list rather than parallel maps. `active` lists the
work running now, each an `ActiveJob` whose `work` says what it does and to what: a
build or an embed names its repo and snapshot, and a gc names none. Work on a snapshot
is filtered to the requested repo, so a status query never leaks activity from unrelated
repos; work that names no repo concerns every client and is listed in every status. Text
renderers (CLI, TUI, LLM) derive output solely from the response model — never from
external state like config. `watched` lists the repo's watch set (each `WatchedRef`
carries the resolved sha and whether it is indexed yet).

PUB carries progress, in one form for all background work (`progress`, whose
`work` is the same union `ActiveJob` carries), the end of each kind of work
(`ready` for a build, `embed_ended` for an embed, `gc_ended` for a gc), automatic
rebuilds and index errors. The
[`Notification` union](src/rbtr/daemon/messages.py) defines the payloads.
Snapshot `ready` reports indexed chunks, embedded chunks and edges; it
establishes snapshot readiness for reads, while its counts can still show
outstanding embedding work.

[Requests and background work](#requests-and-background-work) explains the
separate completion and delivery responsibilities of replies and notifications.

A concrete search exchange:

```json
→ {"kind": "search", "repo_path": "/path/to/repo", "query": "retry logic", "limit": 10}
← {"kind": "search", "results": [{"name": "retry_with_backoff", "kind": "function",
    "file_paths": ["src/client.py"], "line_start": 12, "line_end": 30,
    "preview": {"text": "def retry_with_backoff(operation):", "clipped": true,
                "total_lines": 19}, "score": 0.87}],
   "resolved": {"sha": "abc123…", "source": "head"}}
```

A progress notification (PUB):

```json
{"kind": "progress",
 "work": {"kind": "build", "repo_path": "/path/to/repo", "ref": "abc123"},
 "phase": "parsing", "current": 42, "total": 177}
```

Error responses carry a `code` field:

- `index_not_built` — what the read needs is not indexed,
  and nothing will index it. Client should trigger
  `rbtr watch`.
- `index_in_progress` — the daemon will index what the read
  needs without being asked: a ref being built or watched, or
  the working tree, which the watcher builds while it is dirty;
  retry after the `ready` notification. It also answers a read
  of a project file the daemon is still migrating; retry after
  `migration_ended`.
- `repo_not_found` — the supplied path is not a Git checkout, or the index has not
  registered that checkout.
- `index_locked` — another process holds the index's write
  lock; retry once it has let go.
- `shutting_down` — the daemon rejected this call before its native work started.
- `out_of_memory` — DuckDB needed more memory than
  `duckdb_memory_limit` allows; the CLI and pi add how to
  raise it.
- `invalid_request` — malformed or missing fields; the message
  names each offending field and the value it received, so a
  caller can see how an argument was mis-shaped.
- `internal` — unexpected server error.

The Python client's local `DaemonBusyError` uses `daemon_busy` for discovery,
wait-budget or liveness failure. It is distinct from a returned error:
once a request has been sent, a missing reply does not establish whether the
operation ran. The client sends once and keeps receiving on the same REQ
socket, checking process liveness at its configured interval until its reply
budget expires. A budget failure does not cancel the daemon's native work.
A new send requires a fresh REQ socket, but the client does not automatically
resend an ambiguous request. Process checks belong to the Python client;
other clients follow their own wait/abort policy.

A missing-index exception names the snapshot/ref a read needed. After
resource release, RPC calls the runtime's bound error mapper on the native
executor. The mapper reads the Indexer's coherent run and stored watches to
choose `index_in_progress` when that exact target will be built, otherwise
`index_not_built`. An unrelated running build is not evidence that this
request's target will become readable.

**Schema generation.** `messages.py` is the source of
truth for the messages, and the handlers' annotations for which
reply each request gets. `rbtr schema-dump` produces JSON Schema
and, from each handler class's `__call__` parameter and return
type, each request kind's reply kind (`reply_kind_by_request_kind`); TypeScript
can send only a request some handler answers.
`just schema-check` regenerates `protocol.ts` (the
TypeScript types used by `pi-rbtr`) and `schemas.ts` (the
schemas and the pairing, which pi-rbtr checks every reply
against) and fails CI if a generated file is stale.

## Observability

rbtr's own code logs through `structlog.get_logger(__name__)`,
producing event dictionaries (a short snake_case `event` name plus
keyword fields). `rbtr.logging.configure_logging` is the single setup
point; see its docstring for the call contract.

### Pipeline and sinks

```text
rbtr code ─ structlog.get_logger ─┐
                                  ├─ shared processors ─ ProcessorFormatter ─ handler ─ sink
third-party ─ logging.getLogger ──┘   (foreign_pre_chain)
```

Application events and third-party `logging` records (llama.cpp,
huggingface_hub, duckdb, pyzmq, pygit2) converge on **one** stdlib
handler whose formatter is a `structlog.stdlib.ProcessorFormatter`.
Foreign records are lifted through a `foreign_pre_chain` that mirrors
the structlog processors, so every line carries the same fields
(level, logger, ISO timestamp, callsite) regardless of origin. A
single sink means level, format, and rotation are configured once.

### Renderers

- **CLI** → `StreamHandler` on stderr. `ConsoleRenderer` (coloured)
  on a TTY, JSON otherwise. stdout is reserved for command output
  (`cli.output.emit`), so logs never corrupt a `--json` result.
- **Daemon** → `RotatingFileHandler` on `daemon.log`, always JSON
  lines, sized by `log_max_size` / `log_backup_count`.

`log_format=auto` chooses console-on-TTY-else-JSON for the stream;
`console` and `json` force one. A rendered daemon line:

```json
{"event": "request_complete", "level": "info", "logger": "rbtr.daemon.rpc",
 "timestamp": "2026-06-15T10:00:44Z", "func_name": "_respond", "lineno": 846,
 "request_id": "a1b2c3d4", "kind": "search", "repo": "/p", "elapsed_ms": 12.4}
```

### Correlation

Keys are bound with `structlog.contextvars` so they merge into every
event emitted within their scope, and reset on exit:

- `_answer` binds `request_id` (+ `kind`, `repo`) per request.
- the job worker binds `job_id` (+ `repo`, `ref`, `job_kind`) per job.
- `_watcher_loop` binds a `watch_cycle` id per poll.

Bindings ride `asyncio.to_thread` — it copies the context — so a
search handler running in a worker thread, or a build/embed running
in `to_thread`, still tags its lines with the originating request or
job. This is what lets one request or background job be followed
across `server`, `handlers`, `search`, `index`, and the index
pipeline.

### Timing

Latency is logged as structured fields: `request_complete`
(`elapsed_ms`) per dispatch, `embedded_chunks` (`elapsed_ms`) per
embed run, `index_complete` (`elapsed_seconds`) per build, and
`reranked_candidates` (`elapsed_ms`) per rerank.

Watch-set lifecycle events: `watched_ref_stale` (a watched ref
resolved to an un-indexed SHA, naming `repo`/`ref`/`sha`),
`watched_refs_added` / `watched_refs_removed` (an `index`
add/remove request), `head_watch_backfill` (startup seeding), and
`gc_complete` (mode + drop counts). The build job binds `ref` into
its log context, so `index_complete` names the SHA it indexed.

### Testing

Log behaviour is asserted on captured event dicts via
`structlog.testing` (the autouse `log_output` fixture); see the
`rbtr-testing` skill for the fixture and conventions.

## Design decisions

### Git and extraction

**pygit2 over git CLI.** A build reads every blob in a tree.
Through the CLI that is a subprocess per object, and the cost
is process spawn rather than I/O. pygit2 reads the object
store directly, so walking a tree and fetching blobs stays
in-process, and the working-tree tree SHA
([Identity: tree SHAs](#identity-tree-shas)) can be computed by
building an index in memory and writing a tree object — no
staging area is touched, which a CLI-based equivalent could
not promise. The cost is a compiled dependency with its own
libgit2 version skew, paid at install time rather than per
build.

**Staging one path at a time, not `add_all`.** `add_all` compares
each changed file through a memory map, and a file that shrinks
while it is mapped kills the process with SIGBUS, which nothing in
Python can catch: a daemon dies this way mid-snapshot, with
nothing logged. With a writer truncating a changed file, `add_all`
crashed within 60 s; staging each path git status lists ran 12,674
snapshots in 60 s without a crash, and was no slower (290–371 ms
against 324–644 ms for 1,100 changed files). The errors it raises
instead, for a file that changes mid-read, skip that poll's snapshot.

**A cap on untracked files.** Staging a file for the working-tree
snapshot reads, hashes and compresses it, on every watcher poll
while the tree is dirty, and indexing drops oversized and binary
files only after that. Without a cap, untracked data, caches and
nested checkouts are re-read every poll and never indexed: on a
checkout where git listed 6,749 untracked files, among them a
10 GiB database, that was 29 MiB/s of reads while the daemon was
idle. Counting what git's status already lists needs no file
access, and new work stays well below the cap, so it is indexed
before `git add`.

**Entry-point registry for language plugins.** Languages are
discovered from the `rbtr.languages` entry-point group via
`importlib.metadata`, each resolving to a `LanguageRegistration`.
No hook framework (pluggy): the domain is single-dispatch by
language id, where a plain registry is simpler and a
multi-dispatch hook loop buys nothing (YAGNI).

**Suffix-match import resolution.** Absolute/dotted
imports resolve by matching the module path as a suffix
of candidate file paths, not by per-repo module-root
configuration. This supports monorepos transparently;
genuinely ambiguous matches are dropped rather than
guessed. A build matches every import's suffix lookups in
one join of the names against each file's path tails
(`module_files`). Scanning the repository's files for each
lookup does not work here: its cost is the repository's size
times its imports, and on a large repository it was most of
the edge phase. The rest of resolution is joins too: candidate
paths are source roots × extensions × index files, and first
match is a rank. Resolving each reference in a Python callback
made resolution the largest edge step: on Django's 14,358 module
references, the callbacks took 0.25 s and the joins 0.05 s.

**Standalone comments as their own `COMMENT` kind.** A comment
that isn't a symbol's documentation — a banner, licence header,
section note, or module docstring — is indexed as its own chunk
rather than dropped, so its text is searchable even before a
reader knows the symbol names. It gets a dedicated kind, not
`DOC_SECTION` (which is structured prose that participates in doc
edges), ranked at 0.5: genuine natural-language signal, but below
structured prose because a comment is rarely the thing you
navigate *to*. Capture is query-driven — a per-grammar `@comment`
capture, like every other construct — rather than a bespoke engine
tree-walk, so one extraction model covers every language. The cost
is that tree-sitter cannot see blank lines, so grouping comment
runs into blocks is a rule over the captured rows (`fold_comments`).

**Declared statements.** A language may declare the top-level statements a
file runs as `@statement` (Python's `if __name__ == "__main__":`, a test file's
multi-line `describe(…)` call): each is one unnamed chunk, and what its query
captures inside it is a chunk nested in it, as a method is in its class, so the
statement's text is never cut into fragments around a `def`. Core applies no
rule of its own on a file's root; a language with no declaration leaves such text
to fragments. Every captured kind narrows a statement (`narrows`), so a
JavaScript `test(…)` captured as a test and as a statement is a test. A
statement holds the calls written in it, as a fragment does. A query capture
must name a kind, a metadata capture or a `_` helper: any other name
(`@statment`, or `@fragment`, which no capture makes) fails the build with
`QueryCaptureError`, raised past `extract_files`' per-file isolation since no
file is at fault.

**Fragments for code no query names.** A query selects the constructs it names;
everything else in a file — a module-level `if __name__ == "__main__":`,
`module.exports = {…}`, a Go `package` clause, a parse error — would otherwise reach no
chunk, and no search could find it. After the query's chunks, the engine walks the tree
by lines: a node no chunk touches is left over, a node one touches in part, or a
left-over one longer than `chunk_lines`, is looked into, and left-over siblings join one
`FRAGMENT` chunk until a blank line, a covered node or `chunk_lines` lines separate
them. Consecutive runs at any tree level with only whitespace and no blank line between
them are one fragment too, up to `chunk_lines` lines: `run(` is one fragment though
`run` and `(` sit at two levels, and Go's `import (` one though `(` belongs to the
import list. A fragment per token was noise in results, and on one line such fragments
shared an id under a line-based one. A run of anonymous syntax alone (a `try:` around
captured imports, an `#endif`) is a fragment too, so every line of code reaches a chunk,
as is a leaf touched only in part. A block the host's injection query delegates (an HTML
`<script>`'s content) belongs to the language reading it, and the host's syntax around
it (the `</script>` tag, a code fence, a section's other blocks) is the host's own,
unless the block's language makes no fragments (`QueryExtraction.fragments`): Markdown
hands every paragraph to its inline half for links, and that half's text is Markdown's.
Each fragment records the types of the named nodes it holds, so what a language leaves
to fragments is counted, and a frequent type is a pattern its query should name. Lines
decide coverage: a fragment holds no line a captured span holds, but for a leaf touched
only in part.

A fragment is unnamed, weighted 0.5 in search like a comment, left out
of bare-import fan-out (an importer depends on definitions, not on a
module's loose code) and out of pi-rbtr's outlines. The walk runs in
the adapter, per source, while the source's tree is in hand; run after
the rules, it would hold every tree of a batch until they finish.
Revisit a language whose fragments stay
large once its query names the common shapes: it needs a better grammar
or query, not a bigger fallback.

**A section that ends in subsections holds its own text.** A captured
section node spans what nests in it, as a class spans its methods. A
section that ends in captured sections, nothing else after the first,
holds only the text before them, as a levelled heading holds its text up
to the next heading.
Spanning the subsections does not work here: on the eval repositories'
Markdown it stores 2.5 times the text, and 135 chunks run past the
embedding context against 3. An HTML element's own content continues past
a nested element, to its end tag at least, so it keeps its span.

**A reference's URL fragment is a name.** An `@import` whose module
holds `#` names what follows in the file before it (`page.html#intro`),
or in its own file when nothing precedes it (`#intro`). `#` is URL
syntax in every language a fragment appears in, and the rules read the
file path the second form needs from the batch's files.

**Directives shape what a capture gives.** tree-sitter leaves a query's
directives to its bindings, and py-tree-sitter applies `#set!` alone. The
engine applies `#strip! @capture "regex"` too, as tree-sitter's query
documentation defines it, to the name and import values read from a
capture: `` (#strip! @_import_names "^`~[^`]*\\.|^`|`$") `` names the
rST role `` :func:`~pkg.greet` `` `greet`. Text a grammar leaves inside
one leaf (backticks, `<target>`, a `~`) is shaped this way in the
query, not in plugin code. In py-tree-sitter 0.26.1 a pattern's `#set!` must come
before its predicates: after one, the query frees that predicate twice
and a later query crashes.

**Grammar gaps.** Two rules stand in for nodes a grammar lacks. Each use
says why beside its pattern, so a new use is a decision rather than a
way around writing a pattern:

- A quantified `@_import_module` names one module per line its nodes sit
  on. tree-sitter-rst tokenises a `toctree`'s content by word, so no node
  holds an entry; a pattern capturing whole entries would make one import
  per match, as Python's `import os, sys` does.
- A capture whose pattern states a level is levelled ("Where a scope
  comes from"): `#set! level "2"` states it as a number, as Markdown does
  (`#` to `######` are 1 to 6, an `=` underline 1, a `-` underline 2);
  an `@_level` capture states it as a style ranked by its first use in the
  source, docutils' rule, as rST does. tree-sitter-rst's section holds
  its title alone, "to avoid guessing the level of subtitles" (its
  README); tree-sitter-markdown nests sections for `#` headings only.

Each rule is deleted when its grammar gives the node: entries in a
`toctree`'s content, sections nesting their body, a section for every
Markdown heading.

**Section references use captured names and a comparison rule.** Queries
capture author-defined ids and labels; an enum lets core compare names
in columns. Stored anchor lists mix those names with renderer-derived
data, while plugin callbacks would either expose polars to plugins or
run Python per row. `language_hint` already distinguishes the scope of
`:ref:` from `:func:`, so a separate reference-kind field repeats that
information. Folding does not reproduce renderer-specific numbering or
transliteration; revisit if unresolved links require those rules.

**Batch extraction amortises frame processing.** Comment folding, text
materialisation, ordering and tokenisation operate on sets of rows. A
polars run of the extraction rules costs about 9 ms even for one file;
batching a hundred files amortises that cost while bounding the source
content held in memory. The trade-off is batch setup: extraction alone
costs about 8% more per file than the Python implementation, while bulk
tokenisation and persistence benefit from processing rows together.
The single-file API uses the same process so plugin tests exercise the
same rules as a build.

**Each extraction rule is one lazy plan.** A rule ends in
`Schema.validate`, which dataframely adds to a lazy plan rather than
running at once, so every frame's shape is checked within the plan, at a
fraction of an eager check's fixed cost per call. `extract_batch` collects
each rule's plan before the next reads it. One plan for the whole batch
does not work: a plan copies a frame it reads twice into each use, and
`with_metadata` reads its inputs many times, so the plan grows past
what polars builds quickly, even for one small file.

**Tree-dependent work ends before batch rules run.** Names, scopes,
injection ranges and some capture spans need tree-sitter nodes or
plugin callbacks. The adapter resolves them while each source's tree
is alive and passes plain rows onwards. Keeping nodes in the frames
would retain every tree until the batch finished and couple the domain
rules to the parser. Value-only rules instead use polars expressions.
Levelling headings reads only rows, so it is a rule after `read`: the
adapter makes fragments of a heading's body, as it reads the heading's
span alone, and the rule drops them, at some cost for documents of many
headings. Levelling in the adapter, before its fragments, needed every
tree of a batch at once.

**Store lookups follow the streaming batch.** A query per file repeats planning and
serial-map preparation; one lookup per batch checks all its blobs against a serial map
built once per build. A whole-tree lookup would require changing how git listing and
content reading are streamed, including the files whose language needs a content sniff.
The batch already holds Python SHA values, so the query binds that list and reads stored
host languages directly. Across Django's 5,668 files in batches of a hundred, this takes
about 0.15 s against 0.30 s for constructing and registering a frame of pairs. Frames
already produced by extraction and edge inference remain registered inputs for bulk
writes; see [Registered frames as query inputs](#registered-frames-as-query-inputs).

### Storage

**DuckDB over SQLite.** Three channels have to run over one
store. SQLite gives BM25 through FTS5, but not the other two:
no array column to hold an embedding, so vectors would live as
blobs and cosine similarity would run in Python over rows
pulled out of the database, and no way to hand a polars frame
to a query without inserting it first. DuckDB has `FLOAT[]`
and `LIST_COSINE_SIMILARITY`, so semantic scoring is a SQL
expression, and it reads registered frames zero-copy, which is
what lets retrieval and bulk upsert both be single set-based
statements (see
[Registered frames as query inputs](#registered-frames-as-query-inputs)).
The cost is a young file format whose `ALTER TABLE` cannot add a
constraint, so some migrations rebuild a table (see
[Migrations](#migrations)), and one writer at a time, which a
single writing daemon accepts. Revisit if the index ever needs
concurrent writers.

**Migrations, not rebuilds.** A schema change migrates every file
from the version it records. Replacing the index on every breaking
change does not work here: it re-extracts every checkout and
re-embeds every chunk to change a column. A change whose stored rows
SQL cannot carry forward empties the project files instead, keeping the
registry and watched refs: a chunk id built from byte offsets the file
does not hold is one. Three ways of carrying the rows do not work here:
nullable offsets filled in on the next extraction leave a state every
reader must handle; a table holding embeddings to restore after the
rebuild, and a Python migration step that re-extracts from git, are each
a mechanism kept for a one-off cost.

**A chunk is a span of a blob.** Its id is the first 16 hex characters
(64 bits) of the sha256 of its blob, file language and byte span; the
odds of two spans sharing one are about 2.7e-8 at a million chunks in a
project file, 2.7e-6 at ten million. An id from the span's text alone,
as git names a blob, does not work here: a chunk's lines, scope, calls
and edges depend on where its text is, so they would move to a table of
placements that every read joins through. 128 bits would add 16 bytes
to every stored id, in `chunks` and twice per edge, for odds already
small.

**Roles describe chunks; rows expose their fields.** A custom chunker returns `Chunk`
values whose roles (`Definition`, `Section`, `Import`, `Comment`, `RawSlice`,
`Fragment`) carry the data for that kind. Query extraction produces the corresponding
columns directly. Both paths reach `ChunkRow`: `kind`, `name` and span columns support
filtering and identity, while `metadata` is a `STRUCT` of role payload fields: the
imports the chunk makes (a list, empty when it makes none, each with its module, names,
hint and bindings), a fragment's node types, what a definition, class, statement or
fragment calls, and a class's bases. A role that can record calls always stores a list,
empty when it records none. `chunk_rows` flattens the chunker's values, an `Import` role
becoming an import list of one; staging adds the storage columns. Reads keep those rows
rather than reconstructing write models. A struct passes between DuckDB and polars as
Arrow; storing metadata as JSON would add per-row encoding and parsing.

**One span, one chunk.** A node two patterns capture is one chunk: a JSON `$ref` is a
key that imports, an HCL `module` block a key that imports its `source`, `import os,
sys` one import of two modules, `low, high = 1, 9` one variable named `low, high`: its
name is its captures' names joined by `, `, less an import's text where a key imports.
Its kind is the narrowest of its captures
(`narrows`, the one statement of kind precedence: a test narrows a function, every kind
narrows an import); its imports and calls are every capture's. Indexes that
cross-reference code hold the same: SCIP gives one occurrence several `symbol_roles`,
and Kythe hangs several edges off one anchor. Two chunks of one span do not work here:
the id is the span, so they would share an id and the index would keep either. Search
weights a chunk by its kind, so a key that imports ranks as a key, and an import's
lower weight applies only to a chunk that is an import alone.

Three other ways of choosing do not work here. A priority per pattern, as Neovim's
`#set! priority` gives highlights, is a setting no overlap in any plugin needs, since
`narrows` decides every one the samples hold. The earliest or latest pattern
winning makes the kind depend on a query's order, and tree-sitter's own runners
disagree on which (tree-sitter issue #1374). Naming each import by its module, so
`import os, sys` is two chunks, keeps two chunks over one span. Revisit if a language
needs two kinds on one node that neither narrows.

A list of names per chunk, so that `from config import high` and `read-symbol high`
reach `low, high = 1, 9` exactly, does not pay. On five eval corpora (django,
excalidraw, tokio, hugo, redis) a chunk of several names is 0 to 0.064% of named
chunks, and some of those were query defects since fixed: Go's grouped `type ( … )`
named every type on one chunk, and HTML named a form field by its `name`. The list made
every reader join the names to show them and edge inference read a chunk once per
name. One name costs the edge from an import of one of the names
([what names resolve wrongly](#calls-and-bases)), and `read-symbol high` finds the
declaration only within its name, beside any import named with `high`.

**Opening the index migrates it.** Migration belongs to the `index`
layer and reports through the log; the CLI just opens the index, and
the daemon only chooses when the copies run. Migrating in each command
instead repeats the work in every interface, and one that forgets opens
an index it never brought forward.

**One data file per project, named by a registry.** Deleting rows
never shrinks a DuckDB file, so reclaiming space means writing the
live data into a new file and using that one instead. DuckDB
reuses the freed space for later writes but returns none to the
operating system: a file of 60,000 chunks at about 22 MB was
still 16.0 MB after 90% of them were deleted, and a copy wrote it
as 1.8 MB. Renaming a
compacted copy over the open index loses writes after a crash: a
connection adopted after the rename goes on writing its WAL under
the copy's old name, which the next open does not look for, and a
crash can replay the old WAL's committed inserts onto the compacted
file (2,000 rows for 1,000 primary keys in the reproduction). Switching which file a
registry names never renames an open file.

One data file named by the registry would get the same switch, but
search is slower in it. On a 13-repo, 304,278-chunk index
compacted into one file, the database part of a one-repo search
took 2.74 s against 1.26 s on the repo's own file, and a 13-repo
search 2.85 s against 1.69 s with the 13 files read at once.
Restricting the scan to the repo's chunks first does not recover
it in one file (2.5 s): BM25 still scores over the whole full-text
index, and the vector scan still reads every row. Per-project
files change BM25's document-length statistics; on 1,000 eval
queries, lexical Hit@1, Hit@10 and MRR each moved by about a point,
in both directions.

The files of a cross-repo read are read at once, because a
statement costs 10–30 ms on even a tiny file: in turn, 13 files
took 3.55 s. They cannot be read as one query, because DuckDB's
`match_bm25` is a macro whose body names its tables without a
database, so it reads whichever file the cursor has `USE`d; called
by another file's name, it silently reads the wrong tables. Plain
tables can be: on six projects, one `UNION ALL` query naming each
file's tables counted chunks as fast as the six files read at once
(13 ms against 14 ms), so full-text search is what keeps a read
across projects a query per file. A file
per checkout, rather than per project, would duplicate every chunk
a worktree shares with its main checkout, and a name derived from
the project would be wanted by the old file and the new at once
during a switch. Revisit if DuckDB gains a way to vacuum a file in
place: one file would then need neither the registry nor the
switch.

**Authored data has a separate lifetime.** Re-indexing can recover
chunks and embeddings, but it cannot recover an opinion. Keeping the
opinion file in a project file, or naming it through the registry,
would tie it to data that can be replaced. A fixed file with its own
migration chain lets the index be replaced without losing authored data.

**Every write in one kind of transaction.** DuckDB lets a transaction
write one attached file, and leaves a transaction aborted after a failed
statement until it is rolled back; with one cached cursor per thread and
file, a write that does not roll back breaks every later statement on its
thread. So every write runs in a `WriteSession`, the one place that
begins, commits and rolls back. Its type names its file, so a write meant
for one file cannot be handed a session on another. Writes that hold
state across calls wrap it, as `ProjectSession` does with its chunk
buffer; writes that hold none take the session. One session class
carrying every file's writes was rejected: each caller uses one file's
slice, and a write on the wrong file fails only in DuckDB. A base class
calling commit hooks its subclasses fill in was rejected too: control
then jumps between the classes, where wrapping keeps the commit's steps
in one method.

**Reads are named in `Index` and run in `Store`.** `Index` owns each
read's SQL, parameters and schema; `Store` opens the read transaction,
registers its views, runs it and returns a frame of the schema, as a
book's view hands its SQL to the session. `_snapshot_refs` is the one
view `Store` provides itself, because only it knows which refs each file
holds; any read that joins it goes through `Store.sql_within`, even for one
ref. `Store` taking a function to call on each file was rejected: its
only use was this one, and every read then built that function as a
closure. So was `Index` opening reads and registering views itself: both
sides then ran SQL, and both bound `_snapshot_refs`.

**A set of keys reaches SQL as a registered view.** A list of
chunk ids, paths, blob SHAs or ref names is registered as a view and
matched by name, the way search already joins `_snapshot_refs` and
`_qvecs`. List parameters
(`IN (SELECT unnest($ids))`) were the other form, and measured the
same: on rbtr's project, fetching a 1,000-id embed page took 17.0 ms
through a view against 16.4 ms as a list, and a changed-symbols diff
scoped to all 1,417 files 28.4 ms against 26.5 ms. With speed equal,
one form wins on consistency. A set is a statement's parameter, so
the binder encodes it: callers pass the strings, and
`registered_views` gives every set the same column. A schema and a
builder per set was rejected: seven one-column classes named after
what each set holds, with a `String` column whose width needs no
pinning, built by hand at every call. A gap of several times at the
sizes the index passes would justify a second form.

**One store; scope is a value; a session holds its repo.**
Callers name what they read by value: a `Repo` from the registry,
`repo.at(sha)` for one snapshot, a list of `SnapshotRef`s for a
search. The store routes each to its file. A `ProjectSession` is bound
to one file and one repo: a DuckDB transaction writes one file, and a
session that took a repo with every write could file rows under a
repo of another project. Two of its writes reach the project's other
checkouts, because chunks are shared by all of them: clean-up sweeps
the chunks no snapshot claims, and re-extracting a blob re-infers the
edges of every snapshot that lists it, which is why `edge_chunks` and
`replace_edges` take a `SnapshotRef`.

**A blob's chunks and the edges read from them commit together.**
The build that re-extracts a blob re-infers, in its transaction, the
edges of every other indexed snapshot that lists it.
On this repository (1,075 files, 24,080 chunks) inferring and storing
one snapshot's edges takes 0.23 to 0.29 s, so a plugin upgrade costs
that per older indexed commit, with the writer held; reads go on
against the last committed state. Two other shapes do not work here.
Removing the older snapshots' indexed marks, for the watcher to
rebuild them, makes a missing mark mean two things: clean-up reads it
as a build that never finished and deletes the snapshot's file list
and the chunks only it lists, embeddings included. A stored flag of
stale edges, cleared by the worker one snapshot per transaction, adds
state to read and keep right for a cost paid only when a serial
changes. Revisit if re-inferring older snapshots grows long enough to
hold the writer noticeably.

**A build is one transaction.** Extraction, every edge it changes, the
snapshot's file list and its indexed mark commit together, so no build
commits a state a later step must repair. Splitting it (extract; edges;
finish) keeps the extraction when a stop falls after the first commit,
but the window that buys is the edge and finishing steps, 0.37 to 0.43 s
on this repository (1,082 files) against 4.6 to 6.8 s of extraction,
and the price is
committing what is not yet whole: chunks no file list claims, which
`ProjectSession`'s commit check refuses, or a file list not marked
indexed, which clean-up must sweep. Revisit if those steps grow long
enough that a stop in them loses noticeable work.

Two other shapes were considered and rejected. A store, or a DuckDB
instance, per repo or per project breaks four things: the memory and
thread caps cover the daemon only when one instance holds every file,
compaction's `COPY FROM DATABASE` needs the old and new file in the
same instance, DuckDB attaches a file once per process, and a
cross-repo search reads every file from one pool of threads. A handle
object per repo is scoped to the wrong thing: the file, the
transaction, blob dedup and compaction belong to the project, so the
handle's `compact` would rewrite its sibling checkouts too, and search
would still need `SnapshotRef`s, giving a snapshot two names. Revisit
if a second storage backend arrives: a port at the store's boundary
would then pay for itself.

**No foreign keys.** The data tables cannot reference `repos`:
they live in other files. `repos.project_id` could reference
`projects`, but DuckDB rejects an `UPDATE` of a referenced row
whose indexed column changes, and switching a project to a new file
updates `projects.file`; it also rejects `ON DELETE CASCADE`
outright. The mappings are inexpensive to keep correct in code: the
store inserts a project in the registry transaction that registers
its first checkout, and deletes it in the one that forgets its last.

**Edges are keyed by a fingerprint.** The database keeps one row per
edge, through its `id`, the first 128 bits of the sha256 of its seven
columns, as a chunk's id is a sha256 prefix of its location. A primary
key is an ART index, and DuckDB removes a deleted row from it when the
transaction commits, reading the key's columns back to do so. Keyed by
the seven columns, mostly long text, dropping a working-tree snapshot
of 434,073 home-assistant edges spent 10.4 s in that commit, against
0.2 s keyed by the 128-bit integer, with reads unchanged (six snapshots,
2.6 million edges, on DuckDB 2.0). A 64-bit fingerprint stored as 16
hex characters of text only halved the commit: the cost follows the
key's width. Dropping the key is not taken: uniqueness belongs in the
database, whatever writes the rows. At 128 bits two distinct edges
cannot be expected to share a key, so a conflict is a repeated edge.

**`build_index` canonicalises paths; store lookups do not.**
`find_repo` and `repo` match a path exactly as it
was stored. That is what lets a deleted checkout still be
found: `forget --stale` notices one *because* canonicalising
its path now fails, and then removes the row using the path
recorded when it was registered. Canonicalising inside the
lookups would leave a vanished checkout's rows in the database
with no way left to name them.

**Embedding completeness is counted.** Whether a snapshot is fully
embedded is derived, by counting the chunks it reaches and the
subset of those carrying an `embedding`. The counts are grouped, so
one pass over the embedding column answers for every snapshot in a
repo, and the cost follows the size of the column rather than the
number of snapshots asked about.

A denormalised `embedded` column on `indexed_snapshots` would make
it a lookup. It loses on correctness, not speed: every write path
that sets or clears an embedding would have to maintain it, and
"flag says embedded, column is NULL" becomes a state the schema
admits. Revisit if one grouped pass grows to dominate a status
request.

**A fixed DuckDB memory limit, not DuckDB's default.** DuckDB's
default limit is 80% of RAM, and it treats that limit as a cache:
it keeps every block it reads and does not give memory back. The
exact cosine scan and compaction's `COPY FROM DATABASE` read a
whole file, so on a 10 GiB index a compacting `gc` reached a
5.2 GiB footprint and still held 4.6 GiB afterwards. The store's
one DuckDB instance therefore opens through `Store._connect`
with `duckdb_memory_limit` (1 GiB by default) and
`duckdb_threads`, and every index file is attached to it, so the
limit covers them all. Under 1 GiB the same `gc`
peaked at 1.2 GiB and ran faster (34 s against 43 s), and search
and `gc` began failing only between 256 MiB and 128 MiB. Past the
limit DuckDB spills to `<index>.tmp`, or fails that one query with
`OutOfMemoryException`. The daemon and the CLI reply to that with
the `out_of_memory` error code, and the CLI and pi add how to raise
`duckdb_memory_limit`; a build or embed that fails this way is
logged. The limit covers DuckDB's buffer manager only: query
results are allocated outside it, and ART index memory (every
table has a primary key) counts against it but cannot be evicted,
about 100 MiB at that size. Threads default to half the usable
cores, capped at one per 128 MiB of the limit, just above DuckDB's
documented minimum per thread; the thread count barely moved the
footprint, and half the cores was faster than either a quarter or
all of them. DuckDB also starts an asynchronous I/O pool of
four threads per core, at most 256. rbtr leaves it at its default:
capping it at `duckdb_threads` changed neither the test suite's
time nor memory, only the number of idle threads (49 to 10).
Revisit if rbtr reads files over a network.

### Search

**Exact cosine over approximate NN.** Exact recall
outweighs marginal latency. Revisit when query latency is
measured as a bottleneck. DuckDB's `NEAREST` join returns
the same top 50 more slowly: on a 23,542-chunk file the current
query took 0.68 s, an exact `NEAREST` join 1.50 s and `APPROX
NEAREST` 1.30 s. Revisit if DuckDB gains a vector index the join
uses.

**Client-supplied query expansion over static rules.**
Query expansion (synonym keywords and variant phrasings)
is supplied by the caller rather than a built-in model.
In pi sessions the LLM generates expansion inline; in
eval a dedicated stage pre-generates it via an LLM API.
This stays language-agnostic (no hand-curated synonym
tables) and avoids the latency and GPU memory cost of
a local expansion model.

**Cross-encoder reranking after fusion.** Fusion is
fast but shallow — it combines independent channel
scores without seeing query and document together. A
cross-encoder evaluates each `(query, chunk)` pair
with full cross-attention, catching relevance that
channel scores miss. It is the largest single ranking
improvement measured, in both Hit@1 and MRR, and costs about
two seconds at p50. Current figures are in
[`data/BENCHMARKS.md`](../rbtr-eval/data/BENCHMARKS.md),
regenerated by each eval run — not repeated here, where they
would go stale silently.

**Fusion weights are set for code the eval has not seen.**
`config.search_weights` has to rank well on any repository, and
the tuner fits weights to the few repositories in rbtr-eval's
corpus and scores them on the queries it fitted them to. A triple
that ranks the corpus best can therefore be tuned to that corpus.
The tuner's recommendations also move between runs on nearly the
same queries, because many different triples score within noise of
each other. So the defaults favour weights that hold up across
kinds of code over the best score on the corpus. The tuner's
output is treated as evidence about the trade-off, not as the
answer. Revisit when a recommendation holds across repeated runs
and improves ranking on repositories the tuner did not fit.

### Daemon and interface

The [daemon design](#daemon) explains the separation of client service,
background policy and storage, the shared resource constraints, and why
running work determines resource lifetime. [Index files](#index-files)
covers the separate database ownership rules.

**Clients interpret feedback; rbtr stores opinions.** An extension
interprets its own session events and sends an ordinary opinion request.
Storing session identifiers in core would couple readers to the platform
that recorded each opinion, even though the stored preference can be
used by any client.

**ZMQ for the daemon.** The transport needs
request/response for queries and fan-out for build progress,
over a local socket, with clients that come and go. HTTP gives
the first and needs polling, SSE or websockets bolted on for
the second, plus a port to allocate and defend. ZMQ has both
patterns natively over IPC — ROUTER for queries, PUB for
progress — and its SUB sockets reconnect on their own, which
is what lets a pi session survive a daemon restart without
re-discovering an endpoint (see
[Daemon protocol](#daemon-protocol)). The cost is a
hand-rolled message contract; `messages.py` and
`just schema-check` exist to keep it honest.

**Watched refs over hardcoded HEAD tracking.** The daemon
derives builds from a durable `watched_refs` table rather
than a hardcoded HEAD poll: this keeps the “derive work from
DB + git” design (no in-memory queue), survives restart, and
lets review run against arbitrary refs, with HEAD as the
default entry. GC follows suit — `rbtr gc` defaults to
keeping HEAD, local branches/tags, and the watch set, so it
never discards anything reachable from a branch
(`--keep watched-only` opts into reclaiming unwatched branches).
See [Watched refs](#watched-refs).

**Where a request looks is a typed field.** A search, a status, a stale
unwatch and a gc each name their workspace as one of two shapes: the
current repo, with its path, or every indexed repo. Each shape carries
only what it reads, so a request of every repo needs no git
repository, and nothing rides along unread. A search's current shape
(`CurrentSnapshot`) adds the ref it reads at; a gc's shapes carry the
retention, since every repo can keep only what each states in its own
terms, its HEAD and watch set, so `EveryWorkspaceGc` takes `WATCHED`
or `WATCHED_ONLY` and no refs. A flat `scope` field does not work: it
needs a path the every-repo handlers never read, so a request of every
repo would fail outside a git repository, and it lets a `ref` or a
retention ride along that the other scope cannot honour. A request
kind per place does not work either: one operation becomes two kinds
whose fields repeat. The CLI's `--workspace` and pi's `workspace`
argument choose the shape. `forget_stale` stays a kind of its own: it
forgets the repos whose checkout is gone, which no path can name, so
it is a different operation from `forget`, not `forget` across every
repo.

**One class per handler, built by hand.** A handler states the
resource its call holds and the request it answers where it is
defined, and takes exactly the dependencies it uses as fields, so mypy
checks each one where the daemon builds it. Three other forms were
tried and dropped. A `match` over requests in the daemon keeps every
resource away from its handler. A decorator that registers handlers
needs their dependencies bound by name at startup, which mypy cannot
check, and a module-level registry filled on import. One class holding
every dependency, with a method per request, gives each handler all of
them and says nothing of what it uses. The cost is a constructor call
per handler in the daemon's list; a test sends one request of every kind
and fails on any the list leaves out.

**A resource for the whole call.** A request holds its resource from
before its handler starts until it returns: the GPU lock for all of a
search, the writer for all of a write. Taking the locks where the model
or the session is used would let a search read DuckDB without the GPU,
but the lock is then a thread lock: a waiting search holds a thread, the
queue for each resource becomes one, and shutdown cannot cancel a wait.
The gain would be small, since a search spends most of its time
reranking on the GPU.

**A task per request, on RPC's own threads.** Each request is a task
that waits on its resource's limit on the event loop, then runs its
handler on a thread pool sized to the limits, so a request that holds its
resource never waits for a thread and shutdown cancels only what is still
waiting. A `TaskGroup` would wrap a failed reply in an exception group,
changing what `serve` raises; anyio's capacity limiters would do the same
work in a second vocabulary beside the asyncio lock and semaphore the
indexer shares.

**Every socket on the loop, asyncio locks for the GPU and the writer.**
ZeroMQ's guide builds a multithreaded server from worker threads that own
their sockets behind a ROUTER-DEALER proxy, and calls locks an
anti-pattern there. The daemon keeps every socket on its event loop, as
the guide requires, but its locks guard resources outside ZeroMQ, the GPU
and the DuckDB writer, which the indexer takes through asyncio too. The
guide's form would give those resources threads of their own and have the
indexer send them its batches and builds as messages.

**One record of running work, outside the indexer.** Builds, embeds,
gc, maintenance and migrations all run inside `Activity.track`, which
takes the `Work` they do: the indexer selects `BuildWork` or `EmbedWork`
and an embed finds its snapshot from the registry, so no job type wraps
the work the record, status and notifications describe. Every
event goes through `Activity.report`, so a gc a client asks for shows in
every client's `status` and notifications as maintenance's does. The
record had been the indexer's, and work outside it could report only by
borrowing the indexer's tracking. It cannot live on the indexer, the
daemon or the RPC, because the CLI runs the gc handlers with no daemon
and none of those exists there; it does not belong on `Index`, the
storage API. Leaving a requested gc untracked would hide it from every
other client, and the tests would lose the dry-run gc they use to know a
subscription is live.

**One form for background work, one end per kind.** Status
(`ActiveJob`) and `progress` notifications carry a `work` union with one
member per kind, saying what the work does and to what, so a gc on a
snapshot cannot be expressed. Each kind keeps its own end notification
(`ready`, `embed_ended`, `gc_ended`, `migration_ended`), because each
carries that work's result. Separate start and progress notifications
per kind would need a new form for every kind of work outside a repo,
and status could not list them.

**pydantic-settings for CLI + config.** Every setting has to
be reachable three ways — `config.toml`, a `RBTR_` environment
variable, and a command-line flag — with a documented
precedence between them. Written by hand that is three parsers
and a merge; here the `Config` model *is* all three, so a new
field gains a flag, an env var and a TOML key at once, and
`rbtr config` renders the merged result from the same object.
The cost is that the CLI's `--help` is generated from field
names and types, so flag naming is not free to diverge from
the config schema.

**structlog through one stdlib sink.** Application code uses
structlog, but the renderer is a `ProcessorFormatter` on a single
stdlib handler so third-party `logging` output is captured and
formatted identically. A pure `WriteLoggerFactory` was rejected:
third-party libraries still log via stdlib, so capturing them would
need a second handler writing the same file. See [Observability](#observability).

## Testing

For conventions (TDD workflow, fixture design, parametrise
patterns), see the `rbtr-testing` skill. This section
covers the test infrastructure.

**Isolation.** `[tool.pytest_env]` points `RBTR_DATA_DIR`,
`RBTR_CONFIG_DIR`, and `RBTR_LOG_DIR` at the system temp
directory, and the autouse `_test_dirs` fixture asserts that
before creating them — so a misconfigured run fails loudly
instead of writing to real data. `cache_dir` is deliberately not
redirected: it holds the shared model cache and is safe to
reuse. Tests run a tiny CPU embedding model (all-MiniLM-L6-v2,
~19 MiB) rather than the production GGUF; `stub_embedding_model`
is opt-in, for tests that drive the model from several threads.

**Fixture composition.** Three layers: root conftest
(isolation) → domain conftest per subdirectory (data
fixtures — `index/conftest.py` has git repos and the ranking
dataset, each built as a user's commits are; `daemon/conftest.py` has seeded
stores and running servers) → case files (scenarios via
pytest-cases, e.g. `cases_import_ways.py`, `cases_fuse.py`).

**Real infrastructure, not mocks.** Index tests create
real `pygit2` repositories with deliberate data shapes.
Daemon tests spin up real `Daemon` instances on
IPC sockets in threads (`serving`, `running_daemon` in the
[daemon fixtures](src/rbtr/tests/daemon/conftest.py)). These tests exercise
observable replies, stored effects and notification delivery across the
ZMQ/DuckDB boundary.

Import contracts verify dependency direction and component independence.
Runtime tests verify the facts those checks cannot:
[contention tests](src/rbtr/tests/daemon/test_embed_search_contention.py)
observe model-call overlap and stored writes;
[lifecycle tests](src/rbtr/tests/daemon/test_server.py) cover failure and stop;
[standalone indexing](src/rbtr/tests/index/test_indexer.py) leaves its borrowed
Index usable after joining.

**Test location.** In-package: `src/rbtr/tests/`. The
pi-rbtr tests live at `packages/pi-rbtr/tests/`. They exercise the
extension in pi sessions against a real rbtr daemon. A run shares a
repository and daemon; tests that stop or freeze a daemon get their
own. `session.fixtures.ts` owns session and process isolation, and
Vitest scenario tables keep test data beside assertions.
