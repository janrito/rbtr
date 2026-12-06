"""JSON language plugin.

One config-key chunk per key, at every depth, each with an empty scope;
a `$ref` or `extends` key is also an import. Syntax no key covers, such
as the outer braces, is in fragments.

Extracted chunks::

    {
      "name": "my-project",         → config_key "name", scope ""
      "dependencies": {             → config_key "dependencies", scope ""
        "polars": "2.1"             → config_key "polars", scope ""
      }
    }
"""

from __future__ import annotations

from rbtr.languages.registration import (
    LanguageRegistration,
    QueryExtraction,
    load_query,
)

json = LanguageRegistration(
    id="json",
    extensions=frozenset({".json"}),
    grammar_module="tree_sitter_json",
    extraction=QueryExtraction(
        query=load_query(__package__, "json"),
    ),
    extraction_serial=6,
)
