"""The daemon's reply to an opinion record: the opinion read back, and what it superseded."""

from __future__ import annotations

import pytest

from rbtr.daemon.handlers import OpinionRecordHandler
from rbtr.daemon.messages import OpinionRecordRequest
from rbtr.domain.opinion import OpinionState, Origin
from rbtr.index.index import Index


@pytest.fixture
def early_return() -> OpinionRecordRequest:
    """Record a Python opinion drawn from feedback on the agent's work in a repo."""
    return OpinionRecordRequest(
        language="python",
        statement="Return early rather than nest the path that succeeds.",
        example="""\
-    if user:
-        return user.name
+    if not user:
+        return None
""",
        origin=Origin.FEEDBACK,
        repo_path="/work/rbtr",
    )


def test_recording_replies_with_the_opinion_and_what_it_superseded(
    index: Index, early_return: OpinionRecordRequest
) -> None:
    record = OpinionRecordHandler(index)
    first = record(early_return)
    replacement = early_return.model_copy(
        update={"statement": "Return early.", "supersedes": [first.opinion.id]}
    )

    second = record(replacement)

    assert second.superseded == [first.opinion.id]
    assert (second.opinion.statement, second.opinion.state) == (
        "Return early.",
        OpinionState.LIVE,
    )
    assert (second.opinion.origin, second.opinion.repo_path) == (Origin.FEEDBACK, "/work/rbtr")
