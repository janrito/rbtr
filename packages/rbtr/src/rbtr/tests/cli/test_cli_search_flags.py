"""The `search` command forwards its flags into `SearchRequest`: expansion and workspace."""

from __future__ import annotations

from pathlib import Path

import pygit2
import pytest
from pydantic import ValidationError
from pytest_mock import MockerFixture

from rbtr.cli import Search
from rbtr.daemon.messages import CurrentSnapshot, EveryWorkspace, SearchRequest, SearchResponse


@pytest.fixture
def empty_repo(tmp_path: Path) -> str:
    """A git repo path; no commits are needed to build a request."""
    pygit2.init_repository(str(tmp_path), bare=False, initial_head="main")
    return str(tmp_path)


def test_search_forwards_expansion_flags(empty_repo: str, mocker: MockerFixture) -> None:
    captured = mocker.patch(
        "rbtr.cli.try_daemon", return_value=SearchResponse(results=[], resolved=None)
    )
    command = Search.model_validate(
        {
            "query": "load_config",
            "keywords": ["settings", "configuration"],
            "variants": ["read configuration from file"],
            "repo_path": empty_repo,
        }
    )
    command.cli_cmd()
    request = captured.call_args.args[0]
    assert isinstance(request, SearchRequest)
    assert request.keywords == ["settings", "configuration"]
    assert request.variants == ["read configuration from file"]


@pytest.mark.parametrize(
    ("workspace", "searched"),
    [
        ("current", CurrentSnapshot),
        ("1", CurrentSnapshot),
        ("this", CurrentSnapshot),
        ("every", EveryWorkspace),
        ("*", EveryWorkspace),
        ("ALL", EveryWorkspace),
    ],
)
def test_search_sends_the_workspace_asked_for(
    workspace: str, searched: type, empty_repo: str, mocker: MockerFixture
) -> None:
    captured = mocker.patch(
        "rbtr.cli.try_daemon", return_value=SearchResponse(results=[], resolved=None)
    )
    Search.model_validate({"query": "q", "workspace": workspace, "repo_path": empty_repo}).cli_cmd()
    assert isinstance(captured.call_args.args[0].workspace, searched)


def test_search_refuses_a_ref_of_every_workspace() -> None:
    with pytest.raises(ValidationError, match="only --workspace current"):
        Search.model_validate({"query": "q", "workspace": "every", "ref": "main"})
