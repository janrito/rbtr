"""Shared test fixtures for rbtr."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Generator
from pathlib import Path

import pygit2
import pytest
import structlog
from pytest_mock import MockerFixture

from rbtr.config import config
from rbtr.git import normalise_repo_path
from rbtr.index.activity import Activity, ActivityEvent, EmbeddingEnded
from rbtr.index.embeddings import Embedder
from rbtr.index.index import Index
from rbtr.index.indexer import Indexer


class StubModel:
    """Deterministic model stub for tests.

    Satisfies the `llama_cpp.Llama` interface the `Reranker` uses
    and the concurrency-detection subclass in
    `test_embed_search_contention`.

    *vectors* maps a chunk name to the vector its embedding text gets;
    the name is the text's first line, as `embedding_text` writes it.
    Any other text gets a constant vector as long as the table's
    vectors (`EMBED_DIM` long when the table is empty), so one batch
    never mixes lengths.
    """

    EMBED_DIM = 8

    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self._vectors = vectors or {}
        dim = len(next(iter(self._vectors.values()))) if self._vectors else self.EMBED_DIM
        self._constant = [0.1] * dim

    def _vector(self, text: str) -> list[float]:
        return self._vectors.get(text.split("\n", 1)[0], self._constant)

    def n_ctx(self) -> int:
        return 2048

    def tokenize(self, b: bytes) -> list[int]:
        return list(range(len(b) // 4))

    def embed(
        self,
        text: str | list[str],
        *,
        normalize: bool = True,
        truncate: bool = False,
    ) -> list[float] | list[list[float]]:
        if isinstance(text, list):
            return [self._vector(t) for t in text]
        return self._vector(text)

    def close(self) -> None:
        pass


def run_cli(args: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    """Run `python -m rbtr <args>` as a subprocess."""
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "rbtr", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def build_tree(
    repo: pygit2.Repository,
    files: dict[str, bytes],
) -> pygit2.Oid:
    """Build a nested tree from `{"dir/file.py": b"..."}` paths.

    Pure projection over the caller-supplied `files` mapping; does
    not read from module state.
    """
    subtrees: dict[str, dict[str, bytes]] = {}
    blobs: dict[str, bytes] = {}

    for path, content in files.items():
        if "/" in path:
            top, rest = path.split("/", 1)
            subtrees.setdefault(top, {})[rest] = content
        else:
            blobs[path] = content

    tb = repo.TreeBuilder()
    for name, data in blobs.items():
        tb.insert(name, repo.create_blob(data), pygit2.GIT_FILEMODE_BLOB)
    for name, sub_files in subtrees.items():
        tb.insert(name, build_tree(repo, sub_files), pygit2.GIT_FILEMODE_TREE)
    return tb.write()


def make_commit(
    repo: pygit2.Repository,
    files: dict[str, bytes],
    *,
    message: str = "commit",
    parents: list[pygit2.Oid] | None = None,
    ref: str = "refs/heads/main",
    author: str = "Test Author",
) -> pygit2.Oid:
    """Create a commit with the given file tree and return its OID.

    Pure projection over caller-supplied arguments.
    """
    tree_oid = build_tree(repo, files)
    # A fixed time, so a commit's sha follows from its content alone.
    sig = pygit2.Signature(author, "test@test.com", 1_700_000_000, 0)
    return repo.create_commit(ref, sig, sig, message, tree_oid, parents or [])


@pytest.fixture
def fake_repo(tmp_path: Path) -> str:
    """Minimal real git repo — one empty commit, returns workdir path.

    Canonical, so registering it and building it yield one repo row.
    """
    path = tmp_path / "repo"
    repo = pygit2.init_repository(str(path), bare=False, initial_head="main")
    sig = pygit2.Signature("t", "t@t.t")
    tree = repo.TreeBuilder().write()
    repo.create_commit("refs/heads/main", sig, sig, "init", tree, [])
    return normalise_repo_path(str(path))


@pytest.fixture
def second_repo(tmp_path: Path) -> str:
    """A second `fake_repo`, for anything that needs two repos at once.

    Same shape and same canonical path treatment; only the directory
    differs, so the two register as distinct repos.
    """
    path = tmp_path / "other-repo"
    repo = pygit2.init_repository(str(path), bare=False, initial_head="main")
    sig = pygit2.Signature("t", "t@t.t")
    tree = repo.TreeBuilder().write()
    repo.create_commit("refs/heads/main", sig, sig, "init", tree, [])
    return normalise_repo_path(str(path))


@pytest.fixture
def index() -> Generator[Index]:
    """In-memory writable Index."""
    s = Index(writable=True)
    yield s
    s.close()


@pytest.fixture
def git_repo(tmp_path: Path) -> pygit2.Repository:
    """Git repo with 3 Python files, tests, and README.

    Writes to working directory (needed by tests that exercise
    tree-sitter extraction via `build_index`).
    """
    repo = pygit2.init_repository(str(tmp_path), bare=False, initial_head="main")

    files = {
        "src/models.py": b"""\
\"\"\"Data models.\"\"\"

class User:
    pass

class Order:
    pass
""",
        "src/utils.py": b"""\
\"\"\"Utility functions.\"\"\"

def helper():
    return 42

def format_name(name):
    return name.strip()
""",
        "src/main.py": b"""\
\"\"\"Main module.\"\"\"

from src.models import User
from src.utils import helper

def run():
    u = User()
    return helper()
""",
        "tests/test_utils.py": b"""\
\"\"\"Tests for utils.\"\"\"

from src.utils import helper, format_name

def test_helper():
    assert helper() == 42

def test_format():
    assert format_name(\"  hi  \") == \"hi\"
""",
        "README.md": b"""\
# My Project

This project uses `helper` and `User` for things.

## Setup

Run `format_name` to clean strings.
""",
    }

    git_index = repo.index
    for path, content in files.items():
        full = tmp_path / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(content)
        git_index.add(path)

    git_index.write()
    tree_oid = git_index.write_tree()
    sig = pygit2.Signature("Test", "test@test.com")
    repo.create_commit("HEAD", sig, sig, "Initial commit", tree_oid, [])

    return repo


@pytest.fixture
def linked_worktree(
    git_repo: pygit2.Repository, tmp_path_factory: pytest.TempPathFactory
) -> pygit2.Repository:
    """A linked git worktree of `git_repo` at the same HEAD commit.

    Models a second checkout of one repository: a distinct workdir over
    the *same* object store, so identical content yields identical blob
    SHAs — the real-world worktree/clone case the content-addressed
    store deduplicates.
    """
    path = tmp_path_factory.mktemp("linked") / "checkout"
    git_repo.add_worktree("checkout", str(path))
    return pygit2.Repository(pygit2.discover_repository(str(path)))


@pytest.fixture
def project_index(
    index: Index, git_repo: pygit2.Repository, linked_worktree: pygit2.Repository
) -> Index:
    """`index` with two checkouts of one project registered, as repos 1 and 2.

    Repo 1 is `git_repo`'s main checkout and repo 2 its linked worktree, so
    both write to one project file, as every checkout of a project does.
    """
    index.register(normalise_repo_path(git_repo.workdir))
    index.register(normalise_repo_path(linked_worktree.workdir))
    return index


@pytest.fixture
def repo_path(git_repo: pygit2.Repository) -> str:
    """`git_repo`'s canonical root — the path a repo is identified by.

    `pygit2`'s raw `workdir` carries a trailing slash, and on macOS a
    temp path resolves through a symlink, so the raw string and the
    normalised one differ.  Registering one and building the other
    would create two repo rows for one repo; always use this.
    """
    return normalise_repo_path(git_repo.workdir)


@pytest.fixture(scope="module")
def module_index() -> Generator[Index]:
    """In-memory writable Index shared by one module's tests.

    For snapshots every test in a module only reads: built once, not
    once per test.  A test that writes uses `index`.
    """
    s = Index(writable=True)
    yield s
    s.close()


@pytest.fixture(scope="module")
def module_repo(tmp_path_factory: pytest.TempPathFactory) -> pygit2.Repository:
    """Empty git repo shared by one module's tests, for `module_index` builds."""
    path = tmp_path_factory.mktemp("module-repo")
    return pygit2.init_repository(str(path), bare=False, initial_head="main")


@pytest.fixture(autouse=True)
def _test_dirs() -> None:
    """Validate and create the dirs set by ``[tool.pytest_env]``, and check
    that `config` reads them: a `config` built before pytest-env set them
    holds the user's real directories."""
    sys_tmp = Path(tempfile.gettempdir()).resolve()
    slash_tmp = Path("/tmp").resolve()  # noqa: S108
    for key, configured in (
        ("RBTR_DATA_DIR", config.data_dir),
        ("RBTR_CONFIG_DIR", config.config_dir),
        ("RBTR_LOG_DIR", config.log_dir),
    ):
        d = Path(os.environ[key]).resolve()
        assert d.is_relative_to(sys_tmp) or d.is_relative_to(slash_tmp), f"{key}={d} not under temp"
        assert "test" in d.name, f"{key}={d} missing 'test'"
        assert configured.resolve() == d, f"config holds {configured}, not {key}={d}"
        d.mkdir(parents=True, exist_ok=True)


@pytest.fixture(name="log_output")
def fixture_log_output() -> structlog.testing.LogCapture:
    """Capture structlog events emitted during a test.

    Assert on `log_output.entries` — a list of event dicts, each with
    `event`, `log_level`, and any bound/contextvar keys.
    """
    return structlog.testing.LogCapture()


@pytest.fixture(autouse=True)
def _configure_structlog(log_output: structlog.testing.LogCapture) -> Generator[None]:
    """Route structlog through `LogCapture` for every test.

    Without this, unconfigured structlog prints to stdout in-process.
    `merge_contextvars` is included so correlation tests (request_id /
    job_id bound via contextvars) see those keys.  Caching stays off so
    per-test reconfiguration is honoured; `reset_defaults` restores the
    real config on teardown.
    """
    structlog.configure(
        processors=[structlog.contextvars.merge_contextvars, log_output],
        cache_logger_on_first_use=False,
    )
    yield
    structlog.contextvars.clear_contextvars()
    structlog.reset_defaults()


@pytest.fixture
def chains(tmp_path_factory: pytest.TempPathFactory, mocker: MockerFixture) -> Path:
    """An empty root of migration chains, standing in for the ones rbtr ships.

    A test writes a kind's migrations under `<root>/<kind>/`.
    """
    root = tmp_path_factory.mktemp("migrations")
    mocker.patch("rbtr.index.migrations._CHAINS", root)
    return root


@pytest.fixture
def stub_vectors() -> dict[str, list[float]]:
    """The vectors `stub_embedding_model` gives chosen chunks, by name.

    Empty here; a module whose tests need chosen vectors overrides it.
    """
    return {}


@pytest.fixture
def stub_embedding_model(mocker: MockerFixture, stub_vectors: dict[str, list[float]]) -> None:
    """Opt-in: replace the embedding model loader with the deterministic stub.

    By default tests load the real (tiny, env-configured) embedding
    model through the normal `_load_model` path.  Request this fixture
    for tests that drive the model from multiple threads — the native
    `llama_cpp` model aborts under concurrent access (it is not
    thread-safe the way this pure-Python stub is), and such tests are
    exercising concurrency, not embedding quality — and for tests that
    need chosen vectors (`stub_vectors`).
    """
    mocker.patch("rbtr.index.embeddings._load_model", return_value=StubModel(stub_vectors))


@pytest.fixture
def stubbed_embedder(stub_embedding_model: None) -> Generator[Embedder]:
    """An `Embedder` over `StubModel`: `stub_vectors`' chunks get their chosen vectors."""
    instance = Embedder()
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def indexer_outputs() -> list[ActivityEvent]:
    return []


@pytest.fixture
def indexer_stop() -> threading.Event:
    return threading.Event()


@pytest.fixture
def indexer_activity(
    indexer_outputs: list[ActivityEvent], indexer_stop: threading.Event
) -> Activity:
    """Records every event in `indexer_outputs`; the end of an embedding run stops the indexer."""

    def report(event: ActivityEvent) -> None:
        indexer_outputs.append(event)
        if isinstance(event, EmbeddingEnded):
            indexer_stop.set()

    return Activity(report=report)


@pytest.fixture
def indexer_loop() -> Generator[asyncio.AbstractEventLoop]:
    """An event loop running on a thread of its own, to own a test's `Indexer`.

    A test runs the indexer's coroutines on it with
    `asyncio.run_coroutine_threadsafe`.
    """
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=10)
    assert not thread.is_alive(), "indexer loop did not stop"
    loop.close()


@pytest.fixture
def indexer(
    index_for_indexer: Index,
    indexer_activity: Activity,
    indexer_stop: threading.Event,
    indexer_loop: asyncio.AbstractEventLoop,
    stub_embedding_model: None,
) -> Generator[Indexer]:
    """A standalone service over the caller's dataset, on `indexer_loop`, stopping after one embed run."""
    gpu_lock = asyncio.Lock()
    embedder = Embedder(gpu_lock=gpu_lock, abort=indexer_stop)

    async def build() -> Indexer:
        return Indexer(
            index_for_indexer,
            embedder=embedder,
            gpu_lock=gpu_lock,
            write_sem=asyncio.Semaphore(1),
            stop=indexer_stop,
            activity=indexer_activity,
        )

    service = asyncio.run_coroutine_threadsafe(build(), indexer_loop).result(timeout=10)
    try:
        yield service
    finally:
        service.request_shutdown()
        embedder.close()


@pytest.fixture(autouse=True)
def _stub_reranker(mocker: MockerFixture) -> None:
    """Never load the real GGUF reranker model during tests."""
    mocker.patch("rbtr.index.reranker._load_model", return_value=StubModel())
