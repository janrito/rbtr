"""What JavaScript's call edges cannot resolve by names alone, each a small project under `samples/calls/`.

- `default-export`: a default import binds the module's default export,
  whatever name the importing file gives it.
- `member-order`: which inherited member a call on `this` reaches. A class
  has one base, so an override hides what it overrides; TypeScript's
  `implements` names an interface, whose signatures no call reaches.
- `call-forms-ts`: a method reached through each way TypeScript writes a call
  on a value: `this`, the class, a typed parameter, a constructed local, an
  annotated local; a typed field and a factory's return are not followed.
- `call-forms-js`: a method reached through `this`, the class, and a local
  made by `new`.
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
            "call-forms-js",
            {
                ("store.js", "Store::load"): {
                    ("store.js", "reload", "calls"),
                    ("app.js", "viaConstructor", "calls"),
                },
                ("store.js", "Store::create"): {("app.js", "viaStatic", "calls")},
            },
            id="a-local-made-by-new-reaches-the-method",
        ),
        # Each caller calls `Store.load` its own way.
        pytest.param(
            "call-forms-ts",
            {
                ("store.ts", "Store::load"): {
                    ("store.ts", "reload", "calls"),
                    ("app.ts", "viaParam", "calls"),
                    ("app.ts", "viaConstructor", "calls"),
                    ("app.ts", "viaAnnotated", "calls"),
                },
                ("store.ts", "Store::create"): {
                    ("app.ts", "viaStatic", "calls"),
                    ("app.ts", "viaAnnotated", "calls"),
                    ("app.ts", "viaFactory", "calls"),
                },
            },
            id="each-typed-call-form-reaches-the-method",
        ),
        pytest.param(
            "call-forms-ts",
            {
                ("store.ts", "Store::load"): {
                    ("app.ts", "run", "calls"),
                    ("app.ts", "viaFactory", "calls"),
                }
            },
            id="a-typed-field-and-a-factorys-return-reach-the-method",
            marks=pytest.mark.xfail(
                strict=True,
                reason="names only: a field's and a function's written types are not "
                "recorded (call-graph coverage plan, Phase 4)",
            ),
        ),
        # `import Button from "./widget.js"` binds `Widget`, the default export; `Button()` calls it.
        pytest.param(
            "default-export",
            {
                ("widget.js", "Widget"): {("app.js", "run", "calls")},
            },
            id="a-default-import-reaches-the-default-export",
            marks=pytest.mark.xfail(
                strict=True,
                reason="names only: a default import binds its local name, and the module "
                "defines nothing by that name, so the default export is not reached",
            ),
        ),
        # `Special extends Order extends Base`, `Order.save` overriding: `this.save()` is `Order.save`.
        pytest.param(
            "member-order",
            {
                ("override-js/base.js", "check"): {
                    ("override-js/base.js", "save", "calls"),
                    ("override-js/special.js", "run", "calls"),
                },
                ("override-js/base.js", "save"): {("override-js/order.js", "save", "calls")},
                ("override-js/order.js", "save"): {("override-js/special.js", "run", "calls")},
            },
            id="an-override-hides-its-bases-member-js",
        ),
        # `Special extends Order extends Base`, `Order.save` overriding: `this.save()` is `Order.save`.
        pytest.param(
            "member-order",
            {
                ("override-ts/base.ts", "check"): {
                    ("override-ts/base.ts", "save", "calls"),
                    ("override-ts/special.ts", "run", "calls"),
                },
                ("override-ts/base.ts", "save"): {("override-ts/order.ts", "save", "calls")},
                ("override-ts/order.ts", "save"): {("override-ts/special.ts", "run", "calls")},
            },
            id="an-override-hides-its-bases-member-ts",
        ),
        # `Order extends Base implements Saver`: `this.save()` is `Base.save`, not `Saver`'s signature.
        pytest.param(
            "member-order",
            {
                ("implements-ts/base.ts", "save"): {("implements-ts/order.ts", "run", "calls")},
                ("implements-ts/saver.ts", "save"): set(),
            },
            id="an-implemented-interfaces-signature-is-not-reached",
        ),
        # `const { log } = require("./util")` and a whole-module `require` (every
        # name, as `import * as`) reach `util.js`'s definitions, a call each only
        # its own; `index.js` re-exports `log`, and an import of it from there
        # reaches `util.js`'s. A required name's variable is no target.
        pytest.param(
            "commonjs",
            {
                ("util.js", "log"): {
                    ("app.js", 'const util = require("./util");', "imports"),
                    ("app.js", 'const { log } = require("./util");', "imports"),
                    ("app.js", "run", "calls"),
                    ("index.js", 'export { log } from "./util.js";', "imports"),
                    ("start.js", 'import { log } from "./index.js";', "imports"),
                    ("start.js", "start", "calls"),
                },
                ("util.js", "warn"): {
                    ("app.js", 'const util = require("./util");', "imports"),
                    ("app.js", "run", "calls"),
                },
            },
            id="required-and-reexported-names-reach-their-definitions",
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
