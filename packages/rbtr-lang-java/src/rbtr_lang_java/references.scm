; What a chunk calls and a class extends, for call and inherits edges.
; Mined from tags.scm's `@reference.call` and `@reference.class`. Java's
; `method_invocation` has no single callee node, so the object and the name
; are captured together and read as one path; a callee through a value
; (`items.get(0).size()`) names no path, so the engine drops it.
(method_invocation
  object: (_) @_call
  name: (identifier) @_call)

(method_invocation
  !object
  name: (identifier) @_call)

(object_creation_expression
  type: [
    (type_identifier) @_call
    (generic_type (type_identifier) @_call)
  ])

; A class's bases are its superclass, then the interfaces it implements; an
; interface's are the interfaces it extends. Written in that order, they are
; searched in it: a class's own chain before an interface's default method.
(superclass
  [
    (type_identifier) @_base
    (generic_type (type_identifier) @_base)
    (scoped_type_identifier) @_base
  ])

(super_interfaces
  (type_list
    [
      (type_identifier) @_base
      (generic_type (type_identifier) @_base)
      (scoped_type_identifier) @_base
    ]))

(extends_interfaces
  (type_list
    [
      (type_identifier) @_base
      (generic_type (type_identifier) @_base)
      (scoped_type_identifier) @_base
    ]))

; `this` is the enclosing class's instance and `super` its base.
(this) @_self

(super) @_super

; A method's typed parameters and locals are its locals (`@_local`), with
; their written type as `@_local_type`: in `int f(Store store)`,
; `store.load()` is a call on a `Store`. A generic type is read by its name,
; and a `var` local by the class its `new` constructs.
(formal_parameter
  type: [
    (type_identifier)
    (scoped_type_identifier)
  ] @_local_type
  name: (identifier) @_local)

(formal_parameter
  type: (generic_type
    .
    [
      (type_identifier)
      (scoped_type_identifier)
    ] @_local_type)
  name: (identifier) @_local)

((local_variable_declaration
  type: [
    (type_identifier)
    (scoped_type_identifier)
  ] @_local_type
  declarator: (variable_declarator
    name: (identifier) @_local))
  (#not-eq? @_local_type "var"))

(local_variable_declaration
  type: (generic_type
    .
    [
      (type_identifier)
      (scoped_type_identifier)
    ] @_local_type)
  declarator: (variable_declarator
    name: (identifier) @_local))

(local_variable_declaration
  declarator: (variable_declarator
    name: (identifier) @_local
    value: (object_creation_expression
      type: [
        (type_identifier)
        (scoped_type_identifier)
      ] @_local_type)))

; A class's typed fields are its fields (`@_local` at class scope), with
; their written type as `@_local_type`: `store.load()` in a method is a call
; on one.
(field_declaration
  type: [
    (type_identifier)
    (scoped_type_identifier)
  ] @_local_type
  declarator: (variable_declarator
    name: (identifier) @_local))

(field_declaration
  type: (generic_type
    .
    [
      (type_identifier)
      (scoped_type_identifier)
    ] @_local_type)
  declarator: (variable_declarator
    name: (identifier) @_local))
