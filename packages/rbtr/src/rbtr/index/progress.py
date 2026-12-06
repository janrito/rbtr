"""Progress reporting for index build, embed, and collection.

Work reports `(phase, done, total)` through a `ProgressCallback`;
`rbtr.index.activity` records it and reports it on.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum


class EmbedOutcome(StrEnum):
    """How an embed run ended.

    `FINISHED` reached the end of its work list; the other two left
    chunks unembedded, and the worker picks them up again later.
    """

    FINISHED = "finished"
    STOOD_ASIDE = "stood_aside"
    STOPPED = "stopped"


type ProgressCallback = Callable[[str, int, int], None]
"""`(phase, done, total)` — called to report build/embed progress."""


def _noop_progress(_phase: str, _done: int, _total: int) -> None:
    pass
