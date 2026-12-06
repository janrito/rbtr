"""Python's import forms, each a small project under `samples/imports/`, built as rbtr builds a repository.

- `named-imports`: A named import reaches each name: a function, a class,
  variables, and a relative module's class. One name of a declaration of
  several (`low, high = 1, 9`) is not reached: the declaration is one chunk
  named `low, high`.
- `bare-import`: A bare import reaches a module's definitions, not its
  imports or the code no query names.
- `suffix-in-a-monorepo`: An absolute import resolves across a
  `packages/*/src` layout by its full path suffix.
- `suffix-in-two-packages`: A full path suffix two packages share is
  ambiguous, so it reaches neither.
- `package-roots`: A directory holding `__init__.py` is a package, and the
  parent of the outermost one an import root, so `from pkg import make`
  reaches `packages/a/src/pkg/__init__.py`.
- `package-roots-in-two-fixtures`: Of two roots holding the module, the one
  above the importing file wins; from elsewhere the import is ambiguous and
  reaches neither.
- `through-a-reexport`: An import of a name a package only re-exports
  reaches the definition the re-export reaches.
- `imports-that-reach-nothing`: Imports whose module the repository does not
  hold reach nothing.
- `import-with-no-module`: An import its extractor records nothing for
  reaches files its words name.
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
            "named-imports",
            {
                ("pkg/models.py", "User"): {("pkg/a.py", "from .models import User", "imports")},
                ("pkg/b.py", "Config"): {
                    ("pkg/a.py", "from pkg.b import helper, Config", "imports")
                },
                ("pkg/b.py", "helper"): {
                    ("pkg/a.py", "from pkg.b import helper, Config", "imports")
                },
                ("pkg/config.py", "settings"): {
                    ("pkg/a.py", "from pkg.config import settings, high", "imports")
                },
            },
            id="named-imports",
        ),
        pytest.param(
            "named-imports",
            {
                ("pkg/config.py", "low, high"): {
                    ("pkg/a.py", "from pkg.config import settings, high", "imports")
                },
            },
            id="named-import-of-one-of-several",
            marks=pytest.mark.xfail(
                strict=True,
                reason="a declaration of several names is one chunk named by them joined, and \
an import names one of them, which matches no chunk's name",
            ),
        ),
        pytest.param(
            "bare-import",
            {
                ("pkg/models.py", "User"): {
                    ("pkg/a.py", "import pkg.models", "imports"),
                    ("pkg/models.py", "load", "calls"),
                },
                ("pkg/models.py", "load"): {
                    ("pkg/a.py", "import pkg.models", "imports"),
                    ("pkg/models.py", "", "calls"),
                },
                ("pkg/models.py", "import os"): set(),
            },
            id="bare-import",
        ),
        pytest.param(
            "suffix-in-a-monorepo",
            {
                ("packages/core/src/core/helpers.py", "assist"): {
                    (
                        "packages/app/src/app/main.py",
                        "from core.helpers import assist",
                        "imports",
                    )
                },
                ("packages/core/src/core/models.py", "Model"): {
                    ("packages/app/src/app/main.py", "from core.models import Model", "imports")
                },
            },
            id="suffix-in-a-monorepo",
        ),
        pytest.param(
            "suffix-in-two-packages",
            {
                ("packages/a/src/core/models.py", "Model"): set(),
                ("packages/b/src/core/models.py", "Model"): set(),
            },
            id="suffix-in-two-packages",
        ),
        pytest.param(
            "package-roots",
            {
                ("packages/a/src/pkg/__init__.py", "make"): {
                    ("app/main.py", "from pkg import make", "imports")
                },
                ("packages/a/src/pkg/sub.py", "helper"): {
                    ("app/main.py", "from pkg.sub import helper", "imports")
                },
            },
            id="package-roots",
        ),
        pytest.param(
            "package-roots-in-two-fixtures",
            {
                ("fixtures/one/pkg/__init__.py", "make"): {
                    ("fixtures/one/use.py", "from pkg import make", "imports")
                },
                ("fixtures/two/pkg/__init__.py", "make"): set(),
            },
            id="package-roots-in-two-fixtures",
        ),
        pytest.param(
            "through-a-reexport",
            {
                ("pkg/models.py", "User"): {
                    ("pkg/__init__.py", "from .models import User", "imports"),
                    ("app.py", "from pkg import User", "imports"),
                },
            },
            id="through-a-reexport",
        ),
        pytest.param(
            "imports-that-reach-nothing",
            {
                ("deep/nested/helpers.py", "assist"): set(),
                ("pkg/models.py", "User"): set(),
                ("pkg/utils.py", "util"): set(),
            },
            id="imports-that-reach-nothing",
        ),
        pytest.param(
            "import-with-no-module",
            {
                ("pkg/annotations.py", "note"): {
                    ("pkg/a.py", "from __future__ import annotations", "imports")
                },
                ("pkg/annotations.py", "other"): set(),
            },
            id="import-with-no-module",
        ),
    ],
)
def test_an_import_reaches_what_its_form_resolves_to(
    indexed: Indexed,
    sample: str,
    reached: dict[Target, set[Referrer]],
) -> None:
    """Each target `(path, symbol)` is reached by exactly the chunks named, by any edge."""
    with indexed(Path(__file__).parent / "samples" / "imports" / sample) as build:
        assert_reached(build, reached)
