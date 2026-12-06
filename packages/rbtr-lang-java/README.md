# rbtr-lang-java

Java support for [rbtr]. Optional plugin — install with
`pip install rbtr[java]`.

[rbtr]: https://github.com/janrito/rbtr/tree/main/packages/rbtr#readme

## What it ingests

Java is class-only (no free functions), so extraction is class-centred:

- **Classes** — classes, interfaces, enums, records, annotations.
- **Methods** — methods and constructors, scoped to their type.
- **Variables** — fields (class members are data-scope, captured as
  variables) and enum constants.
- **Imports** — `import` (and `import static`) declarations.

Leading Javadoc (`/** … */`) folds into the symbol's content.

## Chunks produced

```java
public class Formatter {           // class "Formatter"
  private int width;               //   variable "width", scope "Formatter"
  Formatter(int w) { … }           //   method "Formatter", scope "Formatter"
  String format(String s) { … }    //   method "format", scope "Formatter"
}
import java.util.List;             // import, imports [{module: java.util.List, names: List}]
```

## Embedded / injected chunks

None. Java does not embed other languages.

## Limitations

rbtr resolves calls by the names they are written with, without types
or control flow. These are what that gets wrong in this language; each
is a strict expected failure, so fixing one fails its test.

| What happens                                                                                                                     | Why                                                                                      | Pinned by                                                   |
| -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| A call through a typed field (`field.load()` with `Store field`) or on a call's result (`Store.create().load()`) reaches nothing | A field's and a method's written types are not recorded; a parameter's and a local's are | `test_a_typed_field_and_a_factorys_return_reach_the_method` |

## Grammar & dependencies

Uses the `tree-sitter-java` grammar. No dependency on other language plugins.
