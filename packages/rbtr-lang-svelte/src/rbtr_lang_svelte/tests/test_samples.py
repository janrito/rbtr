"""Svelte sample extraction: the `samples/svelte/` project, built as rbtr builds a repository and read as an agent reads it."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rbtr.testing import Indexed
from rbtr.testing.assertions import assert_reached
from rbtr.testing.reads import outline

if TYPE_CHECKING:
    from syrupy.assertion import SnapshotAssertion


def test_extraction_matches_snapshot(indexed: Indexed, snapshot_json: SnapshotAssertion) -> None:
    with indexed(Path(__file__).parent / "samples" / "svelte") as build:
        symbols = outline(build)
    assert symbols == snapshot_json


def test_every_edge_reaches_what_it_names(indexed: Indexed) -> None:
    """Each target the sample's edges reach is reached by exactly the chunks named, by any edge."""
    reached = {
        ("greeter.ts", "greet"): {
            ("Greeting.svelte", 'import { greet } from "./greeter";', "imports"),
            ("Greeting.svelte", "shout", "calls"),
        },
        ("greeter.ts", "Greeter::say"): {("Greeting.svelte", "welcome", "calls")},
        ("src/b.js", "helper"): {("src/A.svelte", "import { helper } from './b.js';", "imports")},
    }
    with indexed(Path(__file__).parent / "samples" / "svelte") as build:
        assert_reached(build, reached)
