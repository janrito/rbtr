; What a chunk calls and a class extends, for call and inherits edges.
; Mined from tags.scm's `@reference.call`; a template call (`make<int>()`)
; by its name, and the class a `new` constructs.
(call_expression
  function: [
    (identifier)
    (field_expression)
    (qualified_identifier)
  ] @_call)

(call_expression
  function: (template_function
    name: (_) @_call))

(new_expression
  type: [
    (type_identifier)
    (qualified_identifier)
  ] @_call)

; A class's bases, after their access specifiers.
(base_class_clause
  [
    (type_identifier)
    (qualified_identifier)
  ] @_base)

; `this` is the enclosing class's instance.
(this) @_self

; A function's parameters of a named type, by value, reference or pointer,
; and its declared locals are its locals (`@_local`), with their written
; type as `@_local_type`: in `int f(const Store& store)`, `store.load()` is
; a call on a `Store`. An `auto` local made by calling or `new`-ing a class
; takes that class.
(parameter_declaration
  type: [
    (type_identifier)
    (qualified_identifier)
  ] @_local_type
  declarator: [
    (identifier) @_local
    (reference_declarator
      (identifier) @_local)
    (pointer_declarator
      declarator: (identifier) @_local)
  ])

(declaration
  type: [
    (type_identifier)
    (qualified_identifier)
  ] @_local_type
  declarator: [
    (identifier) @_local
    (init_declarator
      declarator: [
        (identifier) @_local
        (reference_declarator
          (identifier) @_local)
        (pointer_declarator
          declarator: (identifier) @_local)
      ])
  ])

(declaration
  type: (placeholder_type_specifier)
  declarator: (init_declarator
    declarator: (identifier) @_local
    value: [
      (call_expression
        function: [
          (identifier)
          (qualified_identifier)
        ] @_local_type)
      (new_expression
        type: [
          (type_identifier)
          (qualified_identifier)
        ] @_local_type)
    ]))

; A class's typed members are its fields (`@_local` at class scope), with
; their written type as `@_local_type`: `store.load()` in a member function
; is a call on one.
(field_declaration
  type: [
    (type_identifier)
    (qualified_identifier)
  ] @_local_type
  declarator: [
    (field_identifier) @_local
    (pointer_declarator
      declarator: (field_identifier) @_local)
    (reference_declarator
      (field_identifier) @_local)
  ])
