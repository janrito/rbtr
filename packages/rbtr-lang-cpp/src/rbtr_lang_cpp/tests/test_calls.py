"""What C++'s call edges cannot resolve by names alone, each a small project under `samples/calls/`.

- `out-of-class`: members declared in a header and defined in two `.cpp`
  files, one calling the other's.
- `c-header`: a C header's prototype, defined in a `.cpp` file.
- `member-order`: which inherited member a call reaches. A name found in
  two bases is ambiguous, a compile error, unless one hides the other: an
  override hides what it overrides, through a shared virtual base too.
- `call-forms`: a method reached through `this`, the class, a parameter by
  value, reference or pointer, a declared local and `auto` made by the class;
  a typed member and a factory's return are not followed.
- `header-class`: a C++ class declared in a `.h` header is read as C++, so its
  methods are reached.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rbtr.testing import Indexed
from rbtr.testing.assertions import Referrer, Target, assert_reached


@pytest.mark.parametrize(
    ("sample", "reached"),
    [
        pytest.param(
            "header-class",
            {
                ("store.h", "Store::load"): {
                    ("app.cpp", '#include "store.h"', "imports"),
                    ("app.cpp", "use", "calls"),
                },
            },
            id="a-class-in-a-dot-h-header-is-cpp",
        ),
        # Each caller calls `Store::load` its own way.
        pytest.param(
            "call-forms",
            {
                ("store.hpp", "Store::load"): {
                    ("app.cpp", '#include "store.hpp"', "imports"),
                    ("store.hpp", "reload", "calls"),
                    ("app.cpp", "via_value", "calls"),
                    ("app.cpp", "via_reference", "calls"),
                    ("app.cpp", "via_pointer", "calls"),
                    ("app.cpp", "via_declared", "calls"),
                    ("app.cpp", "via_auto", "calls"),
                },
                ("store.hpp", "Store::create"): {
                    ("app.cpp", '#include "store.hpp"', "imports"),
                    ("app.cpp", "via_static", "calls"),
                    ("app.cpp", "via_factory", "calls"),
                },
            },
            id="each-typed-call-form-reaches-the-method",
        ),
        pytest.param(
            "call-forms",
            {
                ("store.hpp", "Store::load"): {
                    ("app.cpp", '#include "store.hpp"', "imports"),
                    ("store.hpp", "reload", "calls"),
                    ("app.cpp", "via_value", "calls"),
                    ("app.cpp", "via_reference", "calls"),
                    ("app.cpp", "via_pointer", "calls"),
                    ("app.cpp", "via_declared", "calls"),
                    ("app.cpp", "via_auto", "calls"),
                    ("app.cpp", "run", "calls"),
                    ("app.cpp", "via_factory", "calls"),
                }
            },
            id="a-typed-member-and-a-factorys-return-reach-the-method",
            marks=pytest.mark.xfail(
                strict=True,
                reason="names only: a member's and a function's written types are not "
                "recorded (call-graph coverage plan, Phase 4)",
            ),
        ),
        # `check()` in `Order::save`, defined in `save.cpp`, reaches `Order`'s `check` through its class.
        pytest.param(
            "out-of-class",
            {
                ("order.hpp", "check"): {
                    ("check.cpp", '#include "order.hpp"', "imports"),
                    ("save.cpp", '#include "order.hpp"', "imports"),
                    ("save.cpp", "close", "calls"),
                    ("save.cpp", "save", "calls"),
                },
            },
            id="an-out-of-class-member-calls-through-its-class",
        ),
        # `check()` in `Order::save` calls the `Order::check` `check.cpp` defines.
        pytest.param(
            "out-of-class",
            {
                ("check.cpp", "check"): {
                    ("save.cpp", "close", "calls"),
                    ("save.cpp", "save", "calls"),
                },
            },
            id="a-member-call-reaches-the-members-definition",
        ),
        # `check()` in `void shop::Order::close()` reaches `Order`'s `check`.
        pytest.param(
            "out-of-class",
            {
                ("order.hpp", "check"): {
                    ("check.cpp", '#include "order.hpp"', "imports"),
                    ("save.cpp", '#include "order.hpp"', "imports"),
                    ("save.cpp", "close", "calls"),
                    ("save.cpp", "save", "calls"),
                },
            },
            id="a-member-defined-by-its-full-name-calls-through-its-class",
        ),
        # `helper()` in `main.cpp` calls `util.h`'s prototype, read as C, and the `helper` `util.cpp` defines.
        pytest.param(
            "c-header",
            {
                ("util.cpp", "helper"): {("main.cpp", "run", "calls")},
                ("util.h", "helper"): {
                    ("main.cpp", '#include "util.h"', "imports"),
                    ("main.cpp", "run", "calls"),
                    ("util.cpp", '#include "util.h"', "imports"),
                },
            },
            id="a-call-reaches-a-c-prototype-and-its-cpp-definition",
        ),
        # `Special : Order : Base`, `Order::save` hiding `Base::save`: `save()` is `Order::save`.
        pytest.param(
            "member-order",
            {
                ("override/base.hpp", "check"): {
                    ("override/base.hpp", "save", "calls"),
                    ("override/order.hpp", '#include "base.hpp"', "imports"),
                    ("override/special.hpp", "run", "calls"),
                },
                ("override/base.hpp", "save"): {
                    ("override/order.hpp", '#include "base.hpp"', "imports"),
                    ("override/order.hpp", "save", "calls"),
                },
                ("override/order.hpp", "save"): {
                    ("override/special.hpp", '#include "order.hpp"', "imports"),
                    ("override/special.hpp", "run", "calls"),
                },
            },
            id="an-override-hides-its-bases-member",
        ),
        # `Bottom : Left, Right`, both virtually from `Top`, `Right::m` overriding: `m()` is `Right::m`.
        pytest.param(
            "member-order",
            {
                ("diamond/right.hpp", "m"): {
                    ("diamond/bottom.hpp", '#include "right.hpp"', "imports"),
                    ("diamond/bottom.hpp", "run", "calls"),
                },
                ("diamond/top.hpp", "m"): {
                    ("diamond/left.hpp", '#include "top.hpp"', "imports"),
                    ("diamond/right.hpp", '#include "top.hpp"', "imports"),
                },
            },
            id="an-override-dominates-through-a-virtual-base",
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
