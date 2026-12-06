"""What Java's call edges cannot resolve by names alone, each a small project under `samples/calls/`.

- `static-import`: a static import binds a class's member, listed by its
  path in the class (`Strings.shout`).
- `member-order`: which inherited member a call reaches: a class's own
  chain before any interface's default method, and of interfaces the most
  specific (one extending another overrides it).
- `root-package`: classes at the repository root are one (unnamed) package, each seeing the others.
- `call-forms`: a method reached through `this`, the class, a typed
  parameter, a typed local and `var` made by `new`; a typed field and a
  factory's return are not followed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rbtr.testing import Indexed
from rbtr.testing.assertions import Referrer, Target, assert_reached


@pytest.mark.parametrize(
    ("sample", "reached"),
    [
        # Each caller calls `Store.load` its own way.
        pytest.param(
            "call-forms",
            {
                ("Store.java", "Store::load"): {
                    ("Store.java", "reload", "calls"),
                    ("App.java", "viaParam", "calls"),
                    ("App.java", "viaDeclared", "calls"),
                    ("App.java", "viaVar", "calls"),
                },
                ("Store.java", "Store::create"): {
                    ("App.java", "viaStatic", "calls"),
                    ("App.java", "viaDeclared", "calls"),
                    ("App.java", "viaFactory", "calls"),
                },
            },
            id="each-typed-call-form-reaches-the-method",
        ),
        pytest.param(
            "call-forms",
            {
                ("Store.java", "Store::load"): {
                    ("App.java", "viaField", "calls"),
                    ("App.java", "viaFactory", "calls"),
                }
            },
            id="a-typed-field-and-a-factorys-return-reach-the-method",
            marks=pytest.mark.xfail(
                strict=True,
                reason="names only: a field's and a function's written types are not "
                "recorded (call-graph coverage plan, Phase 4)",
            ),
        ),
        # `Main.java` and `Util.java` at the repository root, one package: `Util.helper()` calls `Util.java`'s.
        pytest.param(
            "root-package",
            {("Util.java", "helper"): {("Main.java", "run", "calls")}},
            id="classes-at-the-root-see-each-other",
        ),
        # `import static util.Strings.shout` then `shout("hi")` calls `Strings.shout`.
        pytest.param(
            "static-import",
            {
                ("util/Strings.java", "shout"): {("App.java", "run", "calls")},
            },
            id="a-static-import-reaches-the-member-it-names",
        ),
        # `Special extends Order extends Base`, `Order.save` overriding: `save()` is `Order.save`.
        pytest.param(
            "member-order",
            {
                ("override/Base.java", "check"): {
                    ("override/Base.java", "save", "calls"),
                    ("override/Special.java", "run", "calls"),
                },
                ("override/Base.java", "save"): {("override/Order.java", "save", "calls")},
                ("override/Order.java", "save"): {("override/Special.java", "run", "calls")},
            },
            id="an-override-hides-its-bases-member",
        ),
        # `C extends B implements I`, both defining `m`: `m()` is `B.m`.
        pytest.param(
            "member-order",
            {
                ("classwins/B.java", "m"): {("classwins/C.java", "run", "calls")},
                ("classwins/I.java", "m"): set(),
            },
            id="a-classs-method-wins-over-an-interfaces-default",
        ),
        # `K implements I, J`, `J extends I`, both defining `m`: `m()` is `J.m`.
        pytest.param(
            "member-order",
            {
                ("specific/I.java", "m"): set(),
                ("specific/J.java", "m"): {("specific/K.java", "run", "calls")},
            },
            id="the-most-specific-interface-default-wins",
        ),
        # `Bottom implements Left, Right`, both extending `Top`, `Right.m` overriding: `m()` is `Right.m`.
        pytest.param(
            "member-order",
            {
                ("diamond/Right.java", "m"): {("diamond/Bottom.java", "run", "calls")},
                ("diamond/Top.java", "m"): set(),
            },
            id="a-diamonds-overriding-interface-wins",
        ),
    ],
)
def test_each_target_is_reached_by_exactly_the_chunks_named(
    indexed: Indexed,
    sample: str,
    reached: dict[Target, set[Referrer]],
) -> None:
    """Each target `(path, symbol)` of the sample under `samples/calls/` is reached by exactly the chunks named, by any edge."""
    with indexed(Path(__file__).parent / "samples" / "calls" / sample) as build:
        assert_reached(build, reached)
