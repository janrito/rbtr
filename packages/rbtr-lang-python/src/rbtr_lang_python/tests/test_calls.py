"""Python's call edges, each a small project under `samples/calls/`.

- `rebinding`: an import in a `try` body and one in its `except` body are
  alternatives, so a call reaches both; a later import of a name in the
  same block replaces the earlier, which names alone do not tell.
- `reassigned-local`: a call on a local reaches the type of its latest
  binding before the call, the same in every build.
- `member-order`: which inherited member a call on the instance reaches,
  by Python's method resolution order (C3): an override hides what it
  overrides, the first listed base wins, a base's base precedes a later
  base, and a diamond's shared base comes last.
- `call-forms`: a method reached through `self`, the class, a typed
  parameter, a constructed local and an annotated local; a typed attribute
  and a factory's return are not followed.
- `bare-name-not-a-field`: a bare name the file defines is the file's, not a
  field of the class around the call.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rbtr.domain.models import EdgeKind
from rbtr.testing import Indexed
from rbtr.testing.assertions import Referrer, Target, assert_reached


@pytest.mark.parametrize(
    ("sample", "reached"),
    [
        # `store.load()` in `Holder.run` is the module's `store`, an `Other`, not the field.
        pytest.param(
            "bare-name-not-a-field",
            {("store.py", "Store::load"): set()},
            id="a-bare-name-the-file-defines-is-not-a-field",
        ),
        pytest.param(
            "call-forms",
            {
                ("store.py", "Store::load"): {
                    ("app.py", "run", "calls"),
                    ("store.py", "reload", "calls"),
                    ("app.py", "via_param", "calls"),
                    ("app.py", "via_constructor", "calls"),
                    ("app.py", "via_annotated", "calls"),
                },
                ("store.py", "Store::create"): {
                    ("app.py", "via_class", "calls"),
                    ("app.py", "via_annotated", "calls"),
                    ("app.py", "via_factory", "calls"),
                },
            },
            id="each-typed-call-form-reaches-the-method",
        ),
        pytest.param(
            "call-forms",
            {
                ("store.py", "Store::load"): {
                    ("store.py", "reload", "calls"),
                    ("app.py", "via_param", "calls"),
                    ("app.py", "via_constructor", "calls"),
                    ("app.py", "via_annotated", "calls"),
                    ("app.py", "via_factory", "calls"),
                }
            },
            id="a-factorys-return-reaches-the-method",
            marks=pytest.mark.xfail(
                strict=True,
                reason="names only: a function's written return type is not recorded",
            ),
        ),
        pytest.param(
            "reassigned-local",
            {
                ("ops.py", "AddField"): {
                    ("migrate.py", "migrate", "calls"),
                    ("migrate.py", "before_and_after", "calls"),
                },
                ("ops.py", "RemoveField"): {
                    ("migrate.py", "migrate", "calls"),
                    ("migrate.py", "before_and_after", "calls"),
                },
                ("ops.py", "AddField::run"): {("migrate.py", "before_and_after", "calls")},
                ("ops.py", "RemoveField::run"): {
                    ("migrate.py", "migrate", "calls"),
                    ("migrate.py", "before_and_after", "calls"),
                },
            },
            id="a-call-on-a-local-reaches-its-latest-binding-before-it",
        ),
        pytest.param(
            "rebinding",
            {
                ("fast.py", "loads"): {("app.py", "run", "calls")},
                ("slow.py", "loads"): {("app.py", "run", "calls")},
            },
            id="alternative-imports-are-both-reached",
        ),
        pytest.param(
            "rebinding",
            {
                ("two.py", "second"): {("app.py", "run", "calls")},
                ("one.py", "first"): set(),
            },
            id="a-later-import-in-one-block-replaces-the-earlier",
            marks=pytest.mark.xfail(
                strict=True,
                reason="names only: a later import binding the same name shadows the earlier, "
                "but resolution keeps no order and reaches both",
            ),
        ),
        pytest.param(
            "member-order",
            {
                ("override/order.py", "save"): {("override/special.py", "run", "calls")},
                ("override/base.py", "save"): {("override/order.py", "save", "calls")},
                ("override/base.py", "check"): {
                    ("override/base.py", "save", "calls"),
                    ("override/special.py", "run", "calls"),
                },
            },
            id="an-override-hides-its-bases-member",
        ),
        pytest.param(
            "member-order",
            {
                ("two/a.py", "m"): {("two/c.py", "run", "calls")},
                ("two/b.py", "m"): set(),
            },
            id="the-first-listed-base-wins",
        ),
        pytest.param(
            "member-order",
            {
                ("deeper/x.py", "m"): {("deeper/c.py", "run", "calls")},
                ("deeper/b.py", "m"): set(),
            },
            id="a-bases-base-precedes-a-later-base",
        ),
        pytest.param(
            "member-order",
            {
                ("diamond/right.py", "m"): {("diamond/bottom.py", "run", "calls")},
                ("diamond/top.py", "m"): set(),
            },
            id="a-diamonds-shared-base-comes-last",
        ),
    ],
)
def test_a_call_reaches_the_member_it_resolves_to(
    indexed: Indexed,
    sample: str,
    reached: dict[Target, set[Referrer]],
) -> None:
    """Each target `(path, symbol)` is called by exactly the callers named."""
    with indexed(Path(__file__).parent / "samples" / "calls" / sample) as build:
        assert_reached(build, reached, edges={EdgeKind.CALLS})
