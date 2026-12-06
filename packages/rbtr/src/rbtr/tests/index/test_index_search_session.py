"""Behavioural tests for store-level search — FTS, name, and semantic.

All data seeded through sessions. Case-driven for FTS and
name search; standalone tests for multi-repo, semantic,
IDF, persistence, and unified search.
"""

from __future__ import annotations

import polars as pl
import pygit2
import pytest
from pytest_cases import fixture, parametrize_with_cases

from rbtr.config import config
from rbtr.domain.models import EmbeddingState, SnapshotRef
from rbtr.git import normalise_repo_path
from rbtr.index.build import build_index
from rbtr.index.embed import embed_index
from rbtr.index.embeddings import Embedder
from rbtr.index.index import Index
from rbtr.index.search import search

from ..conftest import make_commit
from .cases_search import SearchScenario


@fixture
@parametrize_with_cases("scenario", cases=".cases_search", has_tag="fts_hit")
def fts_hit(scenario: SearchScenario) -> SearchScenario:
    return scenario


@pytest.fixture
def fts_hit_ref(
    fts_hit: SearchScenario, index: Index, git_repo: pygit2.Repository, repo_path: str
) -> SnapshotRef:
    sha = str(make_commit(git_repo, fts_hit.files, ref="refs/heads/case"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_fts_finds_hit(fts_hit: SearchScenario, fts_hit_ref: SnapshotRef, index: Index) -> None:
    matched = index.fulltext_matches(fts_hit.query, within=[fts_hit_ref])
    assert len(matched) > 0
    assert matched["name"].to_list()[0] == fts_hit.expected_hit_names[0]


@fixture
@parametrize_with_cases("scenario", cases=".cases_search", has_tag="fts_empty")
def fts_empty(scenario: SearchScenario) -> SearchScenario:
    return scenario


@pytest.fixture
def fts_empty_ref(
    fts_empty: SearchScenario, index: Index, git_repo: pygit2.Repository, repo_path: str
) -> SnapshotRef:
    sha = str(make_commit(git_repo, fts_empty.files, ref="refs/heads/case"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_fts_returns_empty(
    fts_empty: SearchScenario, fts_empty_ref: SnapshotRef, index: Index
) -> None:
    assert len(index.fulltext_matches(fts_empty.query, within=[fts_empty_ref])) == 0


@fixture
@parametrize_with_cases("scenario", cases=".cases_search", has_tag="name_hit")
def name_hit(scenario: SearchScenario) -> SearchScenario:
    return scenario


@pytest.fixture
def name_hit_ref(
    name_hit: SearchScenario, index: Index, git_repo: pygit2.Repository, repo_path: str
) -> SnapshotRef:
    sha = str(make_commit(git_repo, name_hit.files, ref="refs/heads/case"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_name_search_finds_hit(
    name_hit: SearchScenario, name_hit_ref: SnapshotRef, index: Index
) -> None:
    names = index.name_matches(name_hit.query, within=[name_hit_ref])["name"].to_list()
    assert names[:1] == name_hit.expected_hit_names[:1]


@fixture
@parametrize_with_cases("scenario", cases=".cases_search", has_tag="name_empty")
def name_empty(scenario: SearchScenario) -> SearchScenario:
    return scenario


@pytest.fixture
def name_empty_ref(
    name_empty: SearchScenario, index: Index, git_repo: pygit2.Repository, repo_path: str
) -> SnapshotRef:
    sha = str(make_commit(git_repo, name_empty.files, ref="refs/heads/case"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_name_search_returns_empty(
    name_empty: SearchScenario, name_empty_ref: SnapshotRef, index: Index
) -> None:
    assert index.name_matches(name_empty.query, within=[name_empty_ref]).is_empty()


@pytest.fixture
def repo_one_ref(index: Index, git_repo: pygit2.Repository, repo_path: str) -> SnapshotRef:
    """`git_repo` built holding `alpha_func`.

    Its name shares the token `func` with `repo_two_ref`'s function, so
    one query reaches both repos; the rest of the name is distinct, so a
    result says which repo it came from.
    """
    a = b"""\
def alpha_func():
    pass
"""
    sha = str(make_commit(git_repo, {"a.py": a}, ref="refs/heads/alpha"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


@pytest.fixture
def repo_two_ref(index: Index, second_repo: str) -> SnapshotRef:
    """`second_repo` built holding `beta_func` — see `repo_one_ref`."""
    b = b"""\
def beta_func():
    pass
"""
    sha = str(make_commit(pygit2.Repository(second_repo), {"b.py": b}, ref="refs/heads/beta"))
    build_index(second_repo, sha, index)
    return index.register(second_repo).at(sha)


def test_shared_chunk_found_via_fts_from_both_repos(
    shared_chunk_index: Index, shared_sha: str
) -> None:
    """A chunk shared by two repos is found by FTS from either repo.

    One physical row, two snapshot references: the id-keyed FTS index
    must surface it for whichever repo scopes the query.
    """
    index = shared_chunk_index
    repo1, repo2 = index.repos()
    r1 = index.fulltext_matches("shared", within=[repo1.at(shared_sha)])
    r2 = index.fulltext_matches("shared", within=[repo2.at(shared_sha)])
    assert r1["name"].to_list() == ["shared_fn"]
    assert r2["name"].to_list() == ["shared_fn"]


def test_shared_chunk_found_via_semantic_from_both_repos(
    shared_chunk_index: Index, shared_sha: str, stubbed_embedder: Embedder
) -> None:
    """A shared chunk's single embedding is reachable by semantic search from either repo."""
    index = shared_chunk_index
    repo1, repo2 = index.repos()
    embed_index(index, at=repo1.at(shared_sha), embedder=stubbed_embedder)
    query_vec = [1.0, 0.0, 0.0, 0.0]
    r1, r2 = (
        index.search_candidates(
            "",
            [query_vec],
            [],
            within=[repo.at(shared_sha)],
            lexical_n=5,
            semantic_n=5,
            edge_weights={},
        )
        for repo in (repo1, repo2)
    )
    assert r1["name"].to_list() == ["shared_fn"]
    assert r2["name"].to_list() == ["shared_fn"]


def test_cross_repo_search_attributes_shared_chunk_to_each_repo(
    shared_chunk_index: Index,
    shared_sha: str,
) -> None:
    """Cross-repo search keeps a shared chunk as one row per repo, each attributed."""
    index = shared_chunk_index
    repo1, repo2 = index.repos()
    refs = [
        repo1.at(shared_sha),
        repo2.at(shared_sha),
    ]
    results = search(index, "shared", within=refs, top_k=10, attribute_repos=True)
    shared = [r for r in results if r.name == "shared_fn"]
    assert {r.repo_path for r in shared} == {repo1.repo_path, repo2.repo_path}


def test_cross_repo_search_merges_both_repos(
    index: Index, repo_one_ref: SnapshotRef, repo_two_ref: SnapshotRef
) -> None:
    """Two refs return hits from both repos."""
    results = search(index, "func", within=[repo_one_ref, repo_two_ref], top_k=10)
    names = {r.name for r in results}
    assert "alpha_func" in names
    assert "beta_func" in names


@pytest.fixture
def stub_vectors() -> dict[str, list[float]]:
    """Chosen vectors: `close_match` near `[1, 0, 0, 0]`, `far_match` away from it."""
    return {
        "close_match": [0.9, 0.1, 0.1, 0.1],
        "far_match": [0.3, 0.7, 0.7, 0.7],
        "shared_fn": [1.0, 0.0, 0.0, 0.0],
        # Every query's embedding text starts with the instruction's first line.
        config.query_instruction.split("\n", 1)[0]: [1.0, 0.0, 0.0, 0.0],
        "unrelated": [1.0, 0.0, 0.0, 0.0],
        "Deployment": [0.6, 0.8, 0.0, 0.0],
        "deploy_app": [0.0, 1.0, 0.0, 0.0],
        "Shipping": [1.0, 0.0, 0.0, 0.0],
        "tally_votes": [1.0, 0.0, 0.0, 0.0],
        "near_fn": [1.0, 0.0, 0.0, 0.0],
        "far_fn": [0.6, 0.8, 0.0, 0.0],
    }


@pytest.fixture
def semantic_ref(
    index: Index, git_repo: pygit2.Repository, repo_path: str, stubbed_embedder: Embedder
) -> SnapshotRef:
    """A built snapshot of two functions, embedded at different distances."""
    close = b"""\
def close_match():
    pass
"""
    far = b"""\
def far_match():
    pass
"""
    sha = str(make_commit(git_repo, {"close.py": close, "far.py": far}, ref="refs/heads/semantic"))
    build_index(repo_path, sha, index)
    ref = index.register(repo_path).at(sha)
    embed_index(index, at=ref, embedder=stubbed_embedder)
    return ref


def test_the_semantic_channel_gathers_the_closest_chunk(
    index: Index, semantic_ref: SnapshotRef
) -> None:
    """With room for one, the channel gathers the chunk closest to the query."""
    query_vec = [1.0, 0.0, 0.0, 0.0]
    result = index.search_candidates(
        "", [query_vec], [], within=[semantic_ref], lexical_n=1, semantic_n=1, edge_weights={}
    )
    assert result["name"].to_list() == ["close_match"]


def test_a_chunk_scores_its_best_cosine_over_the_query_vectors(
    index: Index, semantic_ref: SnapshotRef
) -> None:
    """Two query vectors — each chunk keeps its best similarity."""
    # vec_a is close to "close" chunk ([0.9, 0.1, ...]).
    vec_a = [1.0, 0.0, 0.0, 0.0]
    # vec_b is close to "far" chunk ([0.3, 0.7, ...]).
    vec_b = [0.0, 1.0, 0.0, 0.0]
    result = index.search_candidates(
        "", [vec_a, vec_b], [], within=[semantic_ref], lexical_n=2, semantic_n=2, edge_weights={}
    )
    names = result["name"].to_list()
    assert "close_match" in names
    assert "far_match" in names
    # Each chunk should score better with the multi-vector query
    # than with only the *other* vector (the one it's far from).
    scores = dict(zip(names, result["semantic"].to_list(), strict=True))
    assert scores["close_match"] > scores["far_match"]  # vec_a boosts "close" more


@pytest.fixture
def deploy_ref(
    index: Index, git_repo: pygit2.Repository, repo_path: str, stubbed_embedder: Embedder
) -> SnapshotRef:
    """Three chunks for a search for `deploy`, each channel cut to one candidate.

    `unrelated` is embedded as the query is, so it is the semantic
    channel's one candidate, and holds no `deploy`, so its keyword score
    is the lowest. `Deployment` and `deploy_app` name `deploy`, so keyword
    and name gather them; `Deployment`'s cosine with the query is 0.6,
    `deploy_app`'s 0, the lowest.
    """
    readme = b"""\
# Guide

## Deployment

Deploy the app with make deploy.
"""
    app = b"""\
def deploy_app():
    return "deploy"
"""
    other = b"""\
def unrelated():
    pass
"""
    files = {"README.md": readme, "app.py": app, "other.py": other}
    sha = str(make_commit(git_repo, files, ref="refs/heads/deploy"))
    build_index(repo_path, sha, index)
    ref = index.register(repo_path).at(sha)
    embed_index(index, at=ref, embedder=stubbed_embedder)
    return ref


def test_a_candidate_another_channel_found_carries_its_semantic_score(
    index: Index,
    deploy_ref: SnapshotRef,
    stubbed_embedder: Embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Deployment` reaches search by keyword and name, not meaning; its cosine still counts.

    Normalised between `deploy_app`'s 0 and `unrelated`'s 1, its cosine
    of 0.6 reads 0.6, not the 0 of a channel that did not return it.
    """
    monkeypatch.setattr(config, "retrieval_candidates_lexical", 1)
    monkeypatch.setattr(config, "retrieval_candidates_semantic", 1)

    results = search(index, "deploy", within=[deploy_ref], top_k=10, embedder=stubbed_embedder)

    [section] = [r for r in results if r.name == "Deployment"]
    assert section.semantic == pytest.approx(0.6)


def test_a_candidate_another_channel_found_carries_its_keyword_score(
    index: Index,
    deploy_ref: SnapshotRef,
    stubbed_embedder: Embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The keyword channel returns one of the two chunks naming `deploy`; both score on keywords."""
    monkeypatch.setattr(config, "retrieval_candidates_lexical", 1)
    monkeypatch.setattr(config, "retrieval_candidates_semantic", 1)

    results = search(index, "deploy", within=[deploy_ref], top_k=10, embedder=stubbed_embedder)

    lexical = {r.name: r.lexical for r in results}
    assert lexical["Deployment"] > 0
    assert lexical["deploy_app"] > 0


@pytest.fixture
def shipping_ref(
    index: Index, git_repo: pygit2.Repository, repo_path: str, stubbed_embedder: Embedder
) -> SnapshotRef:
    """A doc section sharing no word or name with `deploy`, embedded as the query is."""
    readme = b"""\
# Guide

## Shipping

Ship the app with make release.
"""
    app = b"""\
def deploy_app():
    return "deploy"
"""
    sha = str(make_commit(git_repo, {"README.md": readme, "app.py": app}, ref="refs/heads/ship"))
    build_index(repo_path, sha, index)
    ref = index.register(repo_path).at(sha)
    embed_index(index, at=ref, embedder=stubbed_embedder)
    return ref


def test_the_semantic_channel_gathers_a_doc_section(
    index: Index, shipping_ref: SnapshotRef, stubbed_embedder: Embedder
) -> None:
    """A doc section matching by meaning alone is gathered, as a chunk of any kind is."""
    results = search(index, "deploy", within=[shipping_ref], top_k=10, embedder=stubbed_embedder)

    assert "Shipping" in {r.name for r in results}


@pytest.fixture
def twin_ref(
    index: Index, git_repo: pygit2.Repository, repo_path: str, stubbed_embedder: Embedder
) -> SnapshotRef:
    """One function written twice, in files that differ elsewhere, so two chunks score alike."""
    body = """\
def tally_votes(ballots):
    return len(ballots)
"""
    files = {"a.py": f"A = 1\n\n\n{body}".encode(), "b.py": f"B = 2\n\n\n{body}".encode()}
    sha = str(make_commit(git_repo, files, ref="refs/heads/twins"))
    build_index(repo_path, sha, index)
    ref = index.register(repo_path).at(sha)
    embed_index(index, at=ref, embedder=stubbed_embedder)
    return ref


@pytest.mark.parametrize(
    ("lex_query", "vectors", "lexical_n", "semantic_n"),
    [
        ("tally_votes", [], 1, 0),
        ("", [[1.0, 0.0, 0.0, 0.0]], 0, 1),
    ],
    ids=["keyword", "semantic"],
)
def test_a_tie_at_a_channels_cut_off_goes_to_the_lower_chunk_id(
    index: Index,
    twin_ref: SnapshotRef,
    lex_query: str,
    vectors: list[list[float]],
    lexical_n: int,
    semantic_n: int,
) -> None:
    """With room for one, a channel picks the same twin every time: the lower id."""
    twins = index.chunks(at=twin_ref).filter(pl.col("name") == "tally_votes")["id"].to_list()

    result = index.search_candidates(
        lex_query,
        vectors,
        [],
        within=[twin_ref],
        lexical_n=lexical_n,
        semantic_n=semantic_n,
        edge_weights={},
    )

    assert len(twins) == 2
    assert result["id"].to_list() == [min(twins)]


def test_a_chunk_every_channel_gathers_is_one_result_carrying_every_score(
    index: Index, twin_ref: SnapshotRef, stubbed_embedder: Embedder
) -> None:
    """`tally_votes` is named, holds the query's words and is embedded: one result each, all scored."""
    results = search(index, "tally_votes", within=[twin_ref], top_k=10, embedder=stubbed_embedder)

    twins = [r for r in results if r.name == "tally_votes"]
    assert len(twins) == len({r.id for r in twins}) == 2
    assert all(r.lexical > 0 and r.semantic > 0 and r.name_match > 0 for r in twins)


def test_scores_not_the_channels_that_gathered_a_chunk_decide_its_fusion(
    index: Index,
    twin_ref: SnapshotRef,
    stubbed_embedder: Embedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With room for one, meaning gathers one twin and not the other; both still fuse alike.

    The twins have the same text, so the same BM25, cosine and name
    score; being gathered by one channel more adds nothing.
    """
    monkeypatch.setattr(config, "retrieval_candidates_semantic", 1)

    results = search(index, "tally_votes", within=[twin_ref], top_k=10, embedder=stubbed_embedder)

    fusions = {r.fusion for r in results if r.name == "tally_votes"}
    assert len([r for r in results if r.name == "tally_votes"]) == 2
    assert len(fusions) == 1


@pytest.fixture
def copied_ref(index: Index, git_repo: pygit2.Repository, repo_path: str) -> SnapshotRef:
    """One file committed at two paths: one chunk, two rows."""
    tools = b"""\
def tally_votes(ballots):
    return len(ballots)
"""
    files = {"a/tools.py": tools, "b/tools.py": tools}
    sha = str(make_commit(git_repo, files, ref="refs/heads/copied"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_every_row_of_a_chunk_carries_its_scores(index: Index, copied_ref: SnapshotRef) -> None:
    """The keyword channel keeps one row; the name channel adds both; both carry the BM25."""
    [chunk] = index.chunks(at=copied_ref).filter(pl.col("name") == "tally_votes")["id"].unique()

    result = index.search_candidates(
        "tally_votes", [], [chunk], within=[copied_ref], lexical_n=1, semantic_n=0, edge_weights={}
    )

    lexical = dict(zip(result["file_path"], result["lexical"], strict=True))
    assert set(lexical) == {"a/tools.py", "b/tools.py"}
    assert lexical["a/tools.py"] == lexical["b/tools.py"] > 0


@pytest.fixture
def two_project_refs(
    index: Index,
    git_repo: pygit2.Repository,
    repo_path: str,
    second_repo: str,
    stubbed_embedder: Embedder,
) -> list[SnapshotRef]:
    """Two repositories, so two project files, each calling one shared function.

    `lib.py` is byte-identical in both, so `common_fn` is one chunk with
    an import and a call reaching it in each file. `near_fn`, in the
    first, is embedded as the query is; `far_fn`, in the second, at a
    cosine of 0.6.
    """
    lib = b"""\
def common_fn():
    return 1
"""
    main = b"""\
from lib import common_fn


def run():
    return common_fn()
"""
    refs = []
    for path, repo, extra in (
        (repo_path, git_repo, {"near.py": b"def near_fn():\n    return 2\n"}),
        (second_repo, pygit2.Repository(second_repo), {"far.py": b"def far_fn():\n    return 3\n"}),
    ):
        sha = str(
            make_commit(repo, {"lib.py": lib, "main.py": main, **extra}, ref="refs/heads/two")
        )
        build_index(path, sha, index)
        ref = index.register(path).at(sha)
        embed_index(index, at=ref, embedder=stubbed_embedder)
        refs.append(ref)
    return refs


def test_a_channel_keeps_its_best_rows_over_every_project_file(
    index: Index, two_project_refs: list[SnapshotRef]
) -> None:
    """Each file offers its closest chunk; with room for one, the closer of the two is kept."""
    result = index.search_candidates(
        "",
        [[1.0, 0.0, 0.0, 0.0]],
        [],
        within=two_project_refs,
        lexical_n=0,
        semantic_n=1,
        edge_weights={},
    )

    assert result["name"].to_list() == ["near_fn"]


def test_a_chunks_inbound_edges_are_summed_over_every_project_file(
    index: Index, two_project_refs: list[SnapshotRef]
) -> None:
    """`common_fn` is imported and called in each file, so both its rows weigh both files' edges."""
    [chunk] = index.chunks(at=two_project_refs[0], name="common_fn")["id"].to_list()
    one_file = index.search_candidates(
        "", [], [chunk], within=two_project_refs[:1], lexical_n=0, semantic_n=0, edge_weights={}
    )

    both = index.search_candidates(
        "", [], [chunk], within=two_project_refs, lexical_n=0, semantic_n=0, edge_weights={}
    )

    assert one_file["degree"].to_list() == [2.0]
    assert both["degree"].to_list() == [4.0, 4.0]


def test_a_query_with_no_searchable_words_still_finds_by_meaning(
    index: Index, semantic_ref: SnapshotRef, stubbed_embedder: Embedder
) -> None:
    results = search(index, "!!!", within=[semantic_ref], top_k=10, embedder=stubbed_embedder)

    assert {r.name for r in results} == {"close_match", "far_match"}
    assert {r.lexical for r in results} == {0.0}


@pytest.fixture(scope="module")
def unembedded_ref(module_index: Index, module_repo: pygit2.Repository) -> SnapshotRef:
    """A snapshot of one function, built into `module_index` and never embedded."""
    a = b"""\
def a():
    pass
"""
    sha = str(make_commit(module_repo, {"a.py": a}, ref="refs/heads/unembedded"))
    path = normalise_repo_path(module_repo.workdir)
    build_index(path, sha, module_index)
    return module_index.register(path).at(sha)


def test_the_semantic_channel_gathers_nothing_unembedded(
    module_index: Index, unembedded_ref: SnapshotRef
) -> None:
    vec = [1.0, 0.0, 0.0, 0.0]
    result = module_index.search_candidates(
        "", [vec], [], within=[unembedded_ref], lexical_n=5, semantic_n=5, edge_weights={}
    )
    assert result.is_empty()


def test_a_candidate_with_no_embedding_has_no_semantic_score(
    module_index: Index, unembedded_ref: SnapshotRef
) -> None:
    named = module_index.chunks(at=unembedded_ref)["id"].to_list()

    result = module_index.search_candidates(
        "",
        [[1.0, 0.0, 0.0, 0.0]],
        named,
        within=[unembedded_ref],
        lexical_n=5,
        semantic_n=5,
        edge_weights={},
    )

    assert result["semantic"].to_list() == [None]


def test_unseeded_chunks_have_no_embedding(
    module_index: Index, unembedded_ref: SnapshotRef
) -> None:
    assert module_index.chunks(at=unembedded_ref)["embedding_state"].to_list() == [
        EmbeddingState.NONE
    ]


def test_embedded_chunks_have_embedding_flag(index: Index, semantic_ref: SnapshotRef) -> None:
    assert index.chunks(at=semantic_ref)["embedding_state"].to_list() == [EmbeddingState.FULL] * 2


@pytest.fixture
def idf_ref(index: Index, git_repo: pygit2.Repository, repo_path: str) -> SnapshotRef:
    """A built snapshot of many files sharing a common term."""
    template = """\
def config_{i}():
    config = load_{i}()
"""
    files = {f"c{i}.py": template.format(i=i).encode() for i in range(10)}
    sha = str(make_commit(git_repo, files, ref="refs/heads/idf"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_idf_neutralised_common_term(index: Index, idf_ref: SnapshotRef) -> None:
    """A term appearing in many chunks is still findable."""
    assert len(index.fulltext_matches("config", within=[idf_ref])) > 0


@pytest.fixture
def unified_ref(index: Index, git_repo: pygit2.Repository, repo_path: str) -> SnapshotRef:
    """A built snapshot where `b.py` imports the class `a.py` defines."""
    a = b"""\
class AppConfig:
    pass
"""
    b = b"""\
from a import AppConfig


def load_config():
    return AppConfig()
"""
    sha = str(make_commit(git_repo, {"a.py": a, "b.py": b}, ref="refs/heads/unified"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_unified_search_returns_results_with_breakdown(
    index: Index, unified_ref: SnapshotRef
) -> None:
    """search(
    store,
    ) returns ScoredChunks with score breakdown."""
    results = search(index, "config", within=[unified_ref])
    assert len(results) > 0
    top = results[0]
    assert top.score >= 0.0
    assert top.kind_boost > 0.0
    assert top.file_penalty > 0.0


@fixture
@parametrize_with_cases("scenario", cases=".cases_search", has_tag="unified_no_embed")
def unified_no_embed(scenario: SearchScenario) -> SearchScenario:
    return scenario


@pytest.fixture
def unified_no_embed_ref(
    unified_no_embed: SearchScenario, index: Index, git_repo: pygit2.Repository, repo_path: str
) -> SnapshotRef:
    sha = str(make_commit(git_repo, unified_no_embed.files, ref="refs/heads/case"))
    build_index(repo_path, sha, index)
    return index.register(repo_path).at(sha)


def test_unified_search_without_embeddings(
    unified_no_embed: SearchScenario, unified_no_embed_ref: SnapshotRef, index: Index
) -> None:
    """search() works when no embeddings exist (semantic weight redistributed)."""
    results = search(index, unified_no_embed.query, within=[unified_no_embed_ref])
    assert len(results) > 0
    assert all(r.score >= 0.0 for r in results)
