"""End-to-end smoke for `rbtr opinion` via subprocess, on the inline (no-daemon) path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rbtr.tests.conftest import run_cli


@pytest.fixture
def diff_file(tmp_path: Path) -> Path:
    """A diff whose `-` lines nest and whose `+` lines return early."""
    path = tmp_path / "early-return.diff"
    path.write_text("""\
-    if user:
-        return user.name
+    if not user:
+        return None
""")
    return path


def test_an_opinion_is_recorded_listed_and_retracted(
    isolated_db: Path, diff_file: Path, fake_repo: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before anything is recorded there is no index, and so no opinions to list.

    An opinion recorded from the CLI is stated, in the repo the command runs in.
    """
    monkeypatch.chdir(fake_repo)
    empty = run_cli(["opinion", "list", "--no-daemon"])
    assert empty.returncode == 0, empty.stdout
    assert json.loads(empty.stdout)["opinions"] == []

    recorded = run_cli(
        [
            "opinion",
            "record",
            "--no-daemon",
            "--language",
            "python",
            "--statement",
            "Return early rather than nest.",
            "--example-file",
            str(diff_file),
        ]
    )
    assert recorded.returncode == 0, recorded.stderr
    opinion = json.loads(recorded.stdout)["opinion"]
    assert (opinion["state"], opinion["origin"], opinion["repo_path"]) == (
        "live",
        "stated",
        fake_repo,
    )

    listed = run_cli(["opinion", "list", "--no-daemon"])
    assert [p["id"] for p in json.loads(listed.stdout)["opinions"]] == [opinion["id"]]

    retracted = run_cli(["opinion", "retract", "--no-daemon", opinion["id"]])
    assert json.loads(retracted.stdout)["retracted"] == [opinion["id"]]
    listed = run_cli(["opinion", "list", "--no-daemon", "--states", "retracted"])
    assert [p["state"] for p in json.loads(listed.stdout)["opinions"]] == ["retracted"]
