"""Tests for daemon protocol messages — discriminated unions.

Scenarios live in `case_messages.py`. Two behaviours:
- **Routing:** raw JSON bytes → TypeAdapter → correct model type
  with expected field values.
- **Roundtrip:** model → JSON → TypeAdapter → same type preserved.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from pytest_cases import parametrize_with_cases

from rbtr.daemon.messages import request_adapter

from .cases_messages import MessageScenario


@parametrize_with_cases("scenario")
def test_routing(scenario: MessageScenario) -> None:
    """Raw JSON is routed to the correct model type."""
    result = scenario.adapter.validate_json(scenario.raw)
    assert isinstance(result, scenario.expected_type)
    for field_name, expected in scenario.checks.items():
        assert getattr(result, field_name) == expected


@parametrize_with_cases("scenario")
def test_roundtrip(scenario: MessageScenario) -> None:
    """Model survives serialise → deserialise via its adapter."""
    model = scenario.adapter.validate_json(scenario.raw)
    roundtripped = scenario.adapter.validate_json(model.model_dump_json())
    assert type(roundtripped) is type(model)


def test_index_rejects_whitespace_ref() -> None:
    """A whitespace-joined ref is a mis-shaped call, not one ref."""
    raw = b'{"kind":"watch","repo_path":"/r","refs":["main HEAD"]}'
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert "main HEAD" in str(excinfo.value)


def test_unwatch_rejects_a_request_naming_no_refs() -> None:
    """Unwatching nothing is a mis-shaped call; finding the stale ones
    is a different request."""
    raw = b'{"kind":"unwatch","repo_path":"/r","refs":[]}'
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert "at least 1 item" in str(excinfo.value)


def test_named_refs_and_the_stale_rule_cannot_be_asked_for_together() -> None:
    """The two ways of choosing refs are two requests, so no request
    can carry both — a caller must pick before it reaches the daemon."""
    raw = b'{"kind":"unwatch","repo_path":"/r","refs":["main"],"stale":true}'
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert "stale" in str(excinfo.value)


@pytest.mark.parametrize(
    "kinds",
    [
        b'{"include":["class"],"exclude":["import"]}',
        b'{"include":[]}',
        b"{}",
    ],
    ids=["both", "empty", "neither"],
)
def test_a_kind_filter_names_kinds_to_include_or_to_exclude(kinds: bytes) -> None:
    """A filter is one list of kinds, kept or dropped; any other shape is refused."""
    raw = b'{"kind":"list_symbols","repo_path":"/r","file_path":"a.py","kinds":' + kinds + b"}"
    with pytest.raises(ValidationError):
        request_adapter.validate_json(raw)


def test_a_scope_cannot_be_asked_of_named_refs() -> None:
    """Breadth belongs to the stale rule: a named ref is watched in the
    one repo the request names."""
    raw = b'{"kind":"unwatch","repo_path":"/r","refs":["main"],"scope":"all"}'
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert "scope" in str(excinfo.value)


@pytest.mark.parametrize(
    ("raw", "field"),
    [
        (b'{"kind":"gc","workspace":{"kind":"every","mode":"head_only"}}', "mode"),
        (b'{"kind":"gc","workspace":{"kind":"every","mode":"keep","refs":["main"]}}', "mode"),
        (b'{"kind":"gc","workspace":{"kind":"every","mode":"watched","refs":["main"]}}', "refs"),
        (
            b'{"kind":"gc","workspace":{"kind":"every","mode":"watched","repo_path":"/r"}}',
            "repo_path",
        ),
        (b'{"kind":"status","workspace":{"kind":"every","repo_path":"/r"}}', "repo_path"),
        (b'{"kind":"unwatch_stale","workspace":{"kind":"every","repo_path":"/r"}}', "repo_path"),
        (b'{"kind":"search","workspace":{"kind":"every","ref":"main"},"query":"q"}', "ref"),
    ],
)
def test_a_request_across_every_repo_carries_nothing_of_one_repo(raw: bytes, field: str) -> None:
    """A path, a ref, or a retention that names one repo's refs means
    nothing across every repo, so no such request can be built."""
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert field in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"kind":"status","workspace":{"kind":"current","repo_path":"/r","ref":"main"}}',
        b'{"kind":"unwatch_stale","workspace":{"kind":"current","repo_path":"/r","ref":"main"}}',
        b'{"kind":"gc","workspace":{"kind":"current","repo_path":"/r","mode":"watched","ref":"main"}}',
    ],
    ids=["status", "unwatch_stale", "gc"],
)
def test_only_a_search_reads_a_snapshot(raw: bytes) -> None:
    """A ref chooses the snapshot a search reads; status, unwatch and gc concern the whole repo."""
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert "ref" in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"kind":"search","workspace":{"kind":"current","repo_path":"/r"},"query":"q","limit":0}',
        b'{"kind":"search","workspace":{"kind":"every"},"query":"q","limit":-1}',
    ],
    ids=["zero", "negative"],
)
def test_a_search_asks_for_at_least_one_result(raw: bytes) -> None:
    """A search for no results is a mis-shaped call, refused before it reaches search."""
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert "limit" in str(excinfo.value)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (
            b'{"kind":"opinion_record","language":"klingon","statement":"o",\
"example":"-x\\n+y\\n"}',
            "klingon",
        ),
        (
            b'{"kind":"opinion_record","language":"python","statement":"o",\
"example":"+y\\n"}',
            "'-' line",
        ),
        (
            b'{"kind":"opinion_record","language":"python","statement":"o",\
"example":"-x\\ny\\n"}',
            "starts with",
        ),
        (
            b'{"kind":"opinion_record","language":"python","statement":"  ",\
"example":"-x\\n"}',
            "statement",
        ),
        (b'{"kind":"opinion_retract","ids":[]}', "at least 1 item"),
    ],
    ids=["unknown-language", "nothing-objected-to", "unprefixed-line", "blank-statement", "no-ids"],
)
def test_an_opinion_request_that_could_not_be_kept_is_refused(raw: bytes, reason: str) -> None:
    """An opinion in a language no plugin reads, a diff with nothing objected to, or an empty statement, never reaches the store."""
    with pytest.raises(ValidationError) as excinfo:
        request_adapter.validate_json(raw)
    assert reason in str(excinfo.value)
