"""Opinions about code, each a statement in its author's words and an example diff.

ARCHITECTURE's "The opinion file" describes where they are kept.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, StringConstraints


def _diff_lines(example: str) -> str:
    """*example* if it reads as a hunk body with at least one `-` line; `ValueError` otherwise.

    Each line starts with `-` (objected to), `+` (preferred) or a space
    (context); an empty line is a blank context line whose space an
    editor trimmed.  The `-` lines are what the opinion is about, so a
    diff with none has nothing to object to.
    """
    lines = example.splitlines()
    unprefixed = [line for line in lines if line and not line.startswith(("-", "+", " "))]
    if unprefixed:
        msg = f"every line of an opinion's diff starts with '-', '+' or a space: {unprefixed[0]!r}"
        raise ValueError(msg)
    if not any(line.startswith("-") for line in lines):
        msg = "an opinion's diff needs at least one '-' line: the code it objects to"
        raise ValueError(msg)
    return example


type Example = Annotated[str, AfterValidator(_diff_lines)]
"""A diff whose `-` lines show code objected to and whose `+` lines show the code preferred."""

type Statement = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Origin(StrEnum):
    """What an opinion responded to; not part of what it says."""

    FEEDBACK = "feedback"  # feedback on, or a correction of, the agent's work
    REVIEW = "review"  # a review of code
    STATED = "stated"  # stated directly, not drawn from other work


class Opinion(BaseModel, frozen=True, extra="forbid"):
    """One opinion about code, in one language: what it says, and an example diff.

    Its id is made when it is recorded, from these three fields
    (`insert_opinion.sql`), so recording it twice is one opinion.
    """

    language: str
    statement: Statement
    example: Example


class OpinionState(StrEnum):
    """Where an opinion is in its life: in force, replaced by another, or withdrawn."""

    LIVE = "live"
    SUPERSEDED = "superseded"
    RETRACTED = "retracted"
