# Architecture

Technical reference for contributors and maintainers.
For usage, see [README.md](README.md).

---

## What pi-rbtr is

pi-rbtr connects [pi][pi-pkg] to rbtr's code index. It
registers tools the model calls, adds what the index knows
to the results of the model's own `bash`, `read`, `write` and
`edit` calls, and shows the index's state in pi's footer.

[pi-pkg]: https://pi.dev/docs/latest/packages

It does no indexing. rbtr's daemon does the work, and
pi-rbtr asks it over ZMQ; when no daemon answers, it runs
the `rbtr` CLI instead. Both reply with the same JSON
objects, defined in Python and generated into TypeScript
(`generated/`); pi-rbtr checks every reply, from the daemon or
the CLI, against the generated schema of the reply it asked for. pi-rbtr keeps no
index or build state of its own, only how to reach rbtr.

---

## How a session works

When a session starts, pi-rbtr finds rbtr, starts or restarts its daemon if its version
needs it, and reads the index status. If the repository has no index, it starts one.
Outside a git repository rbtr replies `repo_not_found`, and pi-rbtr starts no index and
adds no prompt section. All of this runs in the background, and tools wait for it.

A tool call goes to the daemon first, and to the CLI when
the daemon cannot be reached. Whatever rbtr replies goes
back to the model as rbtr's JSON object, errors included.

The daemon publishes notifications about its builds.
pi-rbtr subscribes to them and paints the footer: progress
while a build runs, the symbol count when it ends. A health
check every 30 s notices a daemon that stops or comes back.
A daemon that comes back without this repository, as after
replacing an index too old to migrate, gets the
session-start decision again: with `autoIndex` on, pi-rbtr
indexes it. The footer shows a migration, and pi-rbtr
decides on indexing when it ends; a subscriber can miss
that notification, so the health check asks again while
the daemon last said it was migrating.

After the model's `bash` searches and its reads of long
files, pi-rbtr asks the daemon what the index knows and
appends it to the result. After a write or an edit, it first
asks a model whether the code is worth searching for, and if
so appends code in the repository like it.

---

## Choices

### Start in the background

pi holds the user's first prompt until every
`session_start` handler has finished, and finding and
starting rbtr can take seconds. So startup runs as a
background task, as pi's own MCP extension connects its
servers. Tools, and the facts added to the model's own tools'
results, wait for the task, and an abort ends the wait.

Each `rbtr` process costs most of a second in Python
imports. Startup therefore finds rbtr by asking each
candidate (`python3 -m rbtr`, `rbtr`, `uvx rbtr`) for its
daemon's status: the first answer says both that rbtr runs
and where its daemon is. Startup runs one process when a
daemon is running, and two when it has to start one.

Startup moves to the next candidate only when one cannot
run. A candidate that runs is waited for, up to 30 s, and
one that has not answered by then ends the search: on a
busy machine a Python process can take seconds to start,
and the next candidate may be another installation of rbtr.

When no candidate runs, pi-rbtr cannot tell why: pi
reports a program that cannot start as a silent exit 1. It
suggests installing rbtr, the likeliest cause, and does
nothing more.

The daemon is restarted only when it is older than the
extension. Versions are compared by their parts, and one
that cannot be read leaves the daemon running.

### Daemon first, the CLI as fallback

The daemon keeps the index open and its models loaded, so a
call costs milliseconds, where a CLI call pays for a new
process every time. The CLI keeps the tools working when no
daemon runs. A CLI process with no daemon opens the index and
holds it alone, so pi-rbtr runs its rbtr commands one at a
time: pi runs a turn's tool calls at once, and side by side
they would fail with `index_locked`.

The daemon's sockets sit at fixed paths, so a restarted
daemon is reached again without looking for it. ZMQ never
fails a request sent to a socket nobody listens on, so
pi-rbtr checks the daemon's pid before each request: a
request to a daemon that has stopped would otherwise wait
out the whole time limit. The health check uses the same
pid check, and runs the CLI only while the daemon is gone.

zeromq's socket monitor could report a daemon's death at
once, without polling. It is untested on `ipc://`, and the
pid check needs nothing new; it is worth revisiting if the
30 s delay matters.

### Patient time limits

A request can wait for its execution resource and for native work to finish.
The [core concurrency model](../rbtr/ARCHITECTURE.md#concurrency-model)
defines those queues and shared controls. A tool call waits 120 s for the daemon,
and the CLI fallback 150 s, enough to outlast the client it starts.
A status asked of the CLI, for the footer or `rbtr_status`,
waits 15 s, as starting or stopping the daemon does.
A CLI process can take seconds to start on a busy machine.
An abort from the user ends any wait at once and is never
retried. The [core protocol](../rbtr/ARCHITECTURE.md#daemon-protocol)
distinguishes a returned error from a local wait ending without a reply.

A read whose ref rbtr is building, or will build without
being asked, waits for that build to end, at most 30 s,
showing the build's phase in the tool's row, and then asks
again. It waits for the build only, not for embeddings,
which reads do not need. After 30 s the model gets rbtr's
"in progress" reply and can go on with other tools.

### Replies: the response for scripts, text for the model

Each tool returns rbtr's response three ways. A codemode script
gets the object as `structuredContent`, typed by the tool's
output schema; the renderers draw from `details.response`; and
the model reads `content`, the text `model-text.ts` renders from
the same object. A script never reads `content`, so the text is
shaped for the model alone.

The text uses the `[rbtr index]` facts' line shapes, so the model
reads one vocabulary for the index: `path:line kind name`, each
file once, a method named `Class::method` as `rbtr_read_symbol`
takes it. A read first names the commit it read and how rbtr chose
it, which the model cannot know otherwise. Outlines leave out
imports, comments and fragments (`OUTLINE_EXCLUDES`, asked of rbtr with the
`kinds` filter), and search previews carry 8 lines
(`SEARCH_PREVIEW_LINES`, about half the median hit) with
`… N more lines` when clipped. Errors, and the replies that
report on the index rather than code (status, watch, gc), stay
rbtr's JSON: they are small and have no repeated values.

Sending the model rbtr's raw JSON does not work here: over 127
rbtr calls in 12 `rbtr-agent-eval` runs it was 585,998
characters, of which keys, punctuation, values repeated on every
item and fields the model does not use were 40%; an outline's
were 78%. Revisit if rbtr's responses stop repeating a path and
its metadata on every item, which is most of the difference.

Each tool's output schema lists rbtr's error object beside
its success reply. Leaving the error out would shorten
codemode's declaration of the tools by about a quarter
(4,466 to 3,446 characters), but codemode hands a script
the error object, so its declared type has to include it.

### What the model reads first

Open models reach for the tools they were trained on,
mostly `bash`: with the shipped text, `deepseek-v4-flash`
made 1.8% of its tool calls through rbtr. Leading each
description with what the tool replaces, usually grep,
tripled that (measured in `rbtr-agent-eval`'s screen of tool
use). pi lists tools in the order they are registered, so
the five tools that find code come first, and each keeps at
most two guidelines.

`rbtr_status` and `rbtr_gc` start inactive, so the prompt
the model reads first is about finding code; the loader,
`rbtr_index_tools`, activates them on request. pi restores
the tools a session loaded when it forks or resumes it, so
they stay active there.

The line saying the repository has an index is pi's `rbtr`
prompt section. Returning a whole `systemPrompt` instead
would make pi send it as an opaque prompt on every request,
and override the sections other extensions set.

Every tool declares the `rbtr` namespace and MCP-style
annotations, which codemode and permission extensions read.
`rbtr_gc` is the one destructive tool: it deletes only after
the user confirms what a dry run would drop, refuses
without a UI, and, like the loader, is not callable from a
codemode script.

Some providers send a list argument as a JSON-encoded
string. Each tool with a list parameter repairs that before
pi validates the call (`prepareArguments`), as pi's own
`edit` tool does.

### Facts in the agent's own tools

Leading with what each tool replaces still left most of an
open model's calls in `bash`. So pi-rbtr meets the model
there: after a `grep`, `rg`, `ag` or `git grep`, after a read
of a long file, and after a write, it appends what the index
knows, at most ten lines and nothing the output already shows.
Every line costs tokens on every call.

The facts come from the daemon only, because a CLI fallback
would start a process for every call they follow. A failure
adds nothing, so the tool's own output is never lost. A
search that looks only outside the repository gets nothing:
the index knows nothing true about another tree.

A file is outlined once while the outline is in the model's
context. pi-rbtr reads that from the session's context
entries, which follow `/tree` and compaction, rather than
keeping a set of its own, which would not. Within one turn
the entries cannot answer: pi runs a turn's calls in
parallel, and neither of two reads of a file has its result
in the context when the other's is noted, so both would be
outlined. pi-rbtr keeps
the files this turn's reads outline, and empties the set
when the next turn starts, by which time the results are
entries.

### Code like what was written

Code an agent writes may already exist in another form, or
follow a convention it should match. After a successful `write`
or `edit` in the repository, pi-rbtr looks for such code in
three steps:

1. The decider judges whether the code is worth searching for
   (`WORTH_SEARCHING`). A change to a README, for instance, is
   not.
2. A chat model picks the lines that show what the code does
   (`pickQuery`).
3. rbtr's ordinary search runs with those lines. It embeds them
   on demand and matches by meaning as well as words, so a hit
   can do the same job under other names.

The index holds the written file as it was before the write. A
hit there that the written code names is the old version of
what the code rewrites, and would only match itself, so it is
left out (`similarFacts`). Other definitions in the file stay:
code copied beside its original should find the original.
pi-rbtr parses no syntax, so "names" means the hit's name
appears as a whole word of the code.

The write's result waits for the facts, at most
`WRITE_NOTE_MS`. A decision of no, an empty pick, or the time
running out leaves the result as it was. The usage of both
model calls is returned as the write's usage, so pi counts it
in the session's cost.

Two simpler queries do not work here. The whole written code
says more or less than what it does: a write's content is a
whole file, and an edit can be one line. A rule cannot pick
the lines that matter; a model can. Matching the code's names,
as a keyword search does, finds code with the same names, which
the agent already knows; the code worth showing does the same
job under other names.

### One decider for yes-or-no questions

Some facts need a judgement no rule makes, such as whether
code is worth searching for. Each feature owns its question and
what it does with the answer; `decider.ts` owns who answers.
The `decider` setting names one of two kinds of model:

- `{ "kind": "llm" }` asks a chat model, the session's unless
  `model` names another, through
  `ctx.modelRegistry.streamSimple`, with no reasoning and a few
  tokens, and reads the first word of the reply.
- `{ "kind": "classifier", "model": … }` asks a decision model
  a `bool` question through `ctx.modelRegistry.classify`, and
  takes a probability of `YES_FROM` or more as yes.

`loadSettings` parses the setting once. A decision model
without a model name cannot be represented, and a malformed
setting falls back to the default with a warning.

When no decision comes, the feature carries on as if it had
not asked: a model that is missing or has no credentials, an
error, a reply that is neither yes nor no, or a wait past
`DECIDE_TIMEOUT_MS`. A named model that cannot be called is
reported once per session, because every running process must
be visible. Strings in the question's state are cut at
`STATE_STRING_LIMIT`, so a long diff cannot break the call.

pi has no setting that picks a decision model for extensions:
`ctx.modelRegistry.classify()` takes its model from the caller,
and pi's own Jev router example names its model in code. So
pi-rbtr owns the choice and exposes it as one setting. A
setting per feature would be several settings for one choice.
A decider that could be turned off would leave a feature
running that never decides; a feature's own setting turns the
feature off instead.

### The repository root comes from rbtr

rbtr names a repository by its git root's real path, which
differs from pi's working directory when pi runs in a
subdirectory or through a symlink. pi-rbtr takes the root
from rbtr's replies: a status reply states it even when
nothing is indexed. Notifications are matched to the
session by that root, and the index facts name files from it.

### No build state in the extension

The daemon schedules builds and removes duplicates, so
pi-rbtr holds no promise or "already running" flag; the
footer follows the daemon's notifications. Which watched
refs are stale is rbtr's to decide too, so removing them is
one request rather than a second definition in TypeScript.

### A status line, not a widget

The index's state is one line, and `ctx.ui.setStatus` is
pi's primitive for one line of status. A widget would take
rows above or below the editor, and `setFooter` would
replace pi's whole footer, other extensions' statuses
included.

The footer animates only in pi's terminal UI. In RPC mode
every status is a message on stdout, so it paints one
static status per state. Without a UI it paints nothing,
because pi's theme may not exist there.

### Project settings only when trusted

The `command` setting is run at session start, so an
untrusted checkout must not choose it. The project's
`.pi/rbtr-index.json` is read only when pi trusts the
project, as pi treats its own `.pi/` files.
`/rbtr-settings` writes only that project file: project
settings are visible and versioned, and global ones are
edited by hand.

---

## Testing

Tests run the extension in a real pi session, with pi-ai's
faux model making the tool calls, against a real rbtr
daemon and a real git repository. The daemon runs with
embedding off (`RBTR_EMBED=false`, `tests/rbtr-env.ts`), so
no embedding model runs and search matches by keywords alone,
which is enough to test what the extension does with its hits.
The faux model also answers the decider and picks the lines to
search for after a write.
`tests/session.fixtures.ts` and `tests/global-setup.ts`
describe the setup.

Tests run on the installed pi, the one that loads the
extension: `vitest.config.ts` asks `pi` for its package and
resolves pi's packages and `typebox` from it, and global
setup stops a run that loaded another. CI installs the
latest pi from npm. `tsc` checks against the workspace's
locked pi. The locked pi does not work as the tests' pi: the
extension accepts any pi, and a user runs the pi they have
installed, so tests on the locked one check a pi nobody runs
(1.0.0, with 1.1.0 installed).

The repository is a clone of this checkout, so the tests
run over real code: global setup indexes it once and picks
what the tests use, a function used in another file and a
long file, by rules applied to rbtr's own replies. A test
names none of it, and takes each expected value from the
daemon's reply to the same request; index facts' expected
lines, from what `annotate.ts` gives for the daemon's replies.
Which facts a result gets is tested in tables over a stand-in
index (`annotate.test.ts`), with the facts written out. An
invented sample application does not do this: its code and
its tests' names are written for each other, and say
nothing about real code.
Indexing the checkout in place does not work: CI's
depth-1 checkout has no history to compare, and tests
write branches and settings into their repository.

Tests read that repository and never write to it. A test
that writes settings or changes the watch set gets a small
repository of its own, made from two of the clone's files
(`writableRepo`); one that watches a build adds copies of a
long file, so the build lasts over a second (`longBuild`).
A copy of the whole clone does not work: each copy is a
build of the whole snapshot, 2.2 s alone at load average 6,
and several at once took tests past their 20 s waits at
load average 10 to 15.

The clone costs time and ties the tests to the checkout.
Global setup takes about 18 s and the whole run about 45 s,
at load average 7. A commit to the checkout can change what
setup picks, and so which code a test runs over: a test
that fails after an unrelated commit may have a new
subject. Setup asks the daemon through the extension's own
client, so a defect there fails the run in setup, before
the client's tests run.

The run shares one daemon. A test that stops, starts or
freezes the daemon gets its own (`ownDaemon`). A daemon per
test file does not work: every file's first test paid for
starting a daemon and indexing (up to 10 s at load average
9), past the tests' waits under load.

Tests check only what pi, the model or the user would see:
tool results, notifications, footer statuses, and the
processes the extension starts.

Conditions that are hard to reach use real processes:
stand-in scripts in `tests/fixtures/` for a missing, slow or
stuck rbtr, and `SIGSTOP` for a silent daemon. `FakeDaemon`
only sends `index_error`, which a real daemon cannot be
made to send.

Pure functions with many edge cases keep table tests:
`args`, `classify`, `render`, `daemon-reconcile`, `annotate`
and `post-write`. The decider is tested against pi's own model
registry, over faux chat models and a fake decision-model
provider (`decider.test.ts`).
