"""Cases for searching and reporting status in one repo or in every repo.

Each case says how to search and how to ask for status, and which repos
the results should hold, so one search test and one status test cover
the single-repo and the every-repo requests.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pytest_cases import case

from rbtr.daemon.handlers import (
    SearchHandler,
    StatusHandler,
)
from rbtr.daemon.messages import (
    CurrentSnapshot,
    CurrentWorkspace,
    EveryWorkspace,
    SearchRequest,
    SearchResponse,
    StatusRequest,
    StatusResponse,
)
from rbtr.index.activity import Activity
from rbtr.index.index import Index


@dataclass(frozen=True)
class ScopeScenario:
    """How to search and ask for status from a repo, and which repos the results hold."""

    search: Callable[[Index, str], SearchResponse]
    status: Callable[[Index, str], StatusResponse]
    # Repo indices (1, 2) expected in the result.
    expected_repos: frozenset[int]
    # Whether results should carry repo_path attribution.
    attributed: bool


@case(id="workspace")
def case_workspace() -> ScopeScenario:
    """Only the request's own repo, no search attribution."""
    return ScopeScenario(
        search=lambda index, path: SearchHandler(index)(
            SearchRequest(workspace=CurrentSnapshot(repo_path=path), query="load")
        ),
        status=lambda index, path: StatusHandler(index, Activity())(
            StatusRequest(workspace=CurrentWorkspace(repo_path=path))
        ),
        expected_repos=frozenset({1}),
        attributed=False,
    )


@case(id="all")
def case_all() -> ScopeScenario:
    """Every indexed repo, attributed by path."""
    return ScopeScenario(
        search=lambda index, _path: SearchHandler(index)(
            SearchRequest(workspace=EveryWorkspace(), query="load")
        ),
        status=lambda index, _path: StatusHandler(index, Activity())(
            StatusRequest(workspace=EveryWorkspace())
        ),
        expected_repos=frozenset({1, 2}),
        attributed=True,
    )
