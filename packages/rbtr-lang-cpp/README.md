# rbtr-lang-cpp

C++ support for [rbtr]. A **default** plugin — installed with rbtr
itself (`pip install rbtr`).

[rbtr]: https://github.com/janrito/rbtr/tree/main/packages/rbtr#readme

## What it ingests

- **Functions** — free functions, function templates and their
  specialisations, and members defined outside their class
  (`Order::~Order()`, `Order::operator<<`).
- **Classes** — classes, structs, and enums.
- **Methods** — member functions, constructors, destructors and operators,
  scoped to their class.
- **Variables** — namespace-level and top-level variables, and with
  prototypes, those inside `#if` / `#ifdef` and `extern "C"` blocks.
- **Imports** — `#include` headers, C's `.h` too.
- **Calls** — each function's calls. A call reaching a function's
  prototype also reaches its definitions, in C++ or C, as in C.

Scope uses `::` and includes the enclosing namespace. CUDA sources (`.cu`,
`.cuh`) are read as C++.

## Chunks produced

```cpp
int add(int a, int b) { … }        // function "add"
namespace ui {                     //
  class Widget { void draw(); };   //   class "Widget"; method "draw" scope "ui::Widget"
  int count = 0;                   //   variable "count", scope "ui"
}
#include <vector>                  // import, imports [{module: vector, names: *}]
```

## Embedded / injected chunks

None. C++ does not embed other languages.

## Limitations

rbtr resolves calls by the names they are written with, without types
or control flow. These are what that gets wrong in this language; each
is a strict expected failure, so fixing one fails its test.

- A call on a call's result (`Store::create().load()`) reaches nothing: a function's
  written return type is not recorded. A call through a member declared in another
  file than the call (a header's class used from a `.cpp`) reaches nothing too:
  members are read within one file. Pinned by
  `test_a_factorys_return_reaches_the_method`.

## Grammar & dependencies

Uses the `tree-sitter-cpp` grammar. No dependency on other language plugins.
