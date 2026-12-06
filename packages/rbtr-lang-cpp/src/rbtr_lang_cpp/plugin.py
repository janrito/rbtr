"""C++ language plugin.

Provides symbol extraction (functions, prototypes, classes, structs,
unions, enums, type aliases, namespaces, methods including operator
overloads, namespace/global variables, and function/object-like
macros) and include directive capture.  Namespaces are both a symbol
(class) and a naming scope.  CUDA sources (`.cu`, `.cuh`) are read as
C++.

Extracted chunks::

    void greet() {}                 → function "greet", scope ""
    class Shape {};                 → class "Shape", scope ""
    struct Point { ... };           → class "Point", scope ""
    class Foo {
      void bar() {}                 → method "bar", scope "Foo"
    };

    #include <iostream>
        → import, imports [{module: "iostream", names: "*"}]
"""

from __future__ import annotations

import re

from rbtr.languages.registration import LanguageRegistration, QueryExtraction, load_query

cpp = LanguageRegistration(
    id="cpp",
    # `.h` is C's too: a header holding C++'s constructs, by its content, is C++.
    extensions=frozenset({".cpp", ".cc", ".cxx", ".h", ".hpp", ".hxx", ".cu", ".cuh"}),
    content_signals=(
        re.compile(
            r"^\s*class\s+\w+\s*(?:final\s*)?(?:\{|:\s*(?:public|protected|private)\b)", re.M
        ),
        re.compile(r"^\s*namespace\s+\w+\s*\{", re.M),
        re.compile(r"^\s*template\s*<", re.M),
        re.compile(r"^\s*(?:public|protected|private)\s*:", re.M),
    ),
    grammar_module="tree_sitter_cpp",
    extraction=QueryExtraction(
        query=load_query(__package__, "cpp") + load_query(__package__, "references"),
        scope_types=frozenset({"class_specifier", "struct_specifier", "namespace_definition"}),
        class_scope_types=frozenset({"class_specifier", "struct_specifier"}),
    ),
    import_targets=frozenset({"cpp", "c"}),
    source_roots=("", "include", "src"),
    members_in_scope=True,
    linked_functions=True,
    extraction_serial=16,
)
