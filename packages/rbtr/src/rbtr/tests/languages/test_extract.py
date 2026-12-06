"""Tests for routing a file to its language, through the engine."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rbtr.domain.models import ChunkKind
from rbtr.testing import Indexed
from rbtr.testing.reads import outline


@pytest.mark.parametrize(
    ("file_path", "file_content", "expected"),
    [
        pytest.param(
            "mod.py",
            """\
def greet():
    return 1
""",
            [("python", ChunkKind.FUNCTION, "greet")],
            id="python",
        ),
        pytest.param(
            "doc.md",
            """\
# Title

Body text.
""",
            [("markdown", ChunkKind.DOC_SECTION, "Title")],
            id="markdown",
        ),
        pytest.param(
            "doc.rst",
            """\
Title
=====

Body text.
""",
            [("rst", ChunkKind.DOC_SECTION, "Title")],
            id="rst",
        ),
        pytest.param(
            "CHANGES.txt",
            """\
Title
=====

Body text.
""",
            [("rst", ChunkKind.DOC_SECTION, "Title")],
            id="unknown-ext-rst",
        ),
        pytest.param(
            "README.txt",
            """\
# Title

Body text.
""",
            [("markdown", ChunkKind.DOC_SECTION, "Title")],
            id="unknown-ext-md",
        ),
        pytest.param(
            "empty.txt",
            "",
            [("plaintext", ChunkKind.RAW_CHUNK, "")],
            id="empty-file",
        ),
        pytest.param(
            "blank.txt",
            "   \n\n  \n",
            [("plaintext", ChunkKind.RAW_CHUNK, "")],
            id="whitespace-only",
        ),
        pytest.param(
            "data.txt",
            """\
Just some plain text.
Nothing special.
""",
            [("plaintext", ChunkKind.RAW_CHUNK, "")],
            id="unknown-ext-plain",
        ),
    ],
)
def test_a_file_is_extracted_by_the_language_it_is(
    indexed: Indexed,
    file_path: str,
    file_content: str,
    expected: list[tuple[str, ChunkKind, str]],
) -> None:
    """With every language installed, a file's path or text picks the language that extracts it."""
    with indexed({file_path: file_content}) as build:
        symbols = outline(build, [file_path])
    assert [(s.language, s.kind, s.name) for s in symbols] == expected


@pytest.fixture(params=[2, None], ids=["indented", "one-line"])
def many_keys(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """A JSON document of about 12,000 chunks, nested as a converted document's pages are, indented or on one line."""
    pages = [
        {
            "cells": [
                {"bbox": {"l": i, "t": j, "r": i + 1, "b": j + 1}, "text": f"cell {i}.{j}"}
                for j in range(10)
            ],
            "size": {"width": 612, "height": 792},
        }
        for i in range(196)
    ]
    path = tmp_path / "pages.json"
    path.write_text(json.dumps({"pages": pages}, indent=request.param))
    return path


def test_a_file_of_many_chunks_is_extracted_without_a_copy_of_it_per_chunk(
    many_keys: Path,
) -> None:
    """Extracting a file grows memory by about its size, not its size times its chunks.

    Copied into each of this file's 12,000 chunks, its 400 KB would take
    4.8 GB; on one line, the text before each chunk on its line, 1 GB. It
    runs in a process of its own, so the peak is this extraction's and no
    earlier test's.
    """
    measured = subprocess.run(
        [
            sys.executable,
            "-c",
            """\
import resource, sys
import polars as pl
from rbtr.domain.rules import FileRow
from rbtr.languages.extract import extract_batch
content = sys.stdin.buffer.read()
files = FileRow.validate(pl.DataFrame({"file": [0], "path": ["pages.json"], "blob_sha": [""], \
"language": ["json"], "content": [content]}), cast=True)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
chunks = extract_batch(files).chunks
print(len(chunks), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)
""",
        ],
        input=many_keys.read_bytes(),
        check=True,
        capture_output=True,
    ).stdout.split()
    chunks, grown = int(measured[0]), int(measured[1])
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    grown_mib = grown / 2**20 if sys.platform == "darwin" else grown / 2**10
    assert chunks > 12000
    assert grown_mib < 300
