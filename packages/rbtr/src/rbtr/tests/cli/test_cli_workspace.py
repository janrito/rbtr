"""The `--workspace` CLI flag of status, gc and unwatch: any case or a
short form, and `every` needs no repository.

Exercised through the real CLI subprocess (read-only `status`, so no
write-lock on the shared test store).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ..conftest import run_cli


@pytest.mark.parametrize("text", ["every", "EVERY", "*", "all", "current", "Current", "1", "this"])
def test_workspace_flag_accepts_any_case_and_short_forms(text: str, isolated_db: Path) -> None:
    r = run_cli(["--json", "status", "--workspace", text])
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("command", [["status"], ["search", "x"], ["gc"], ["unwatch", "--stale"]])
def test_every_workspace_runs_outside_a_git_repository(
    command: list[str], tmp_path: Path, isolated_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every repo is covered from anywhere: the current directory is not read as a repo."""
    monkeypatch.chdir(tmp_path)
    r = run_cli(["--json", *command, "--workspace", "every"])
    assert "Not a git repository" not in r.stdout + r.stderr
