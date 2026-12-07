; TypeScript adds type-level declarations (interface, enum, type alias,
; abstract class) as classes, and class/interface members as methods.
(class_declaration
  name: (type_identifier) @_cls_name) @class

(abstract_class_declaration
  name: (type_identifier) @_cls_name) @class

(interface_declaration
  name: (type_identifier) @_cls_name) @class

(enum_declaration
  name: (identifier) @_cls_name) @class

(enum_body
  (property_identifier) @_var_name @variable)

(enum_body
  (enum_assignment
    name: (property_identifier) @_var_name) @variable)

(type_alias_declaration
  name: (type_identifier) @_cls_name) @class

(internal_module
  name: (identifier) @_cls_name) @class

(module
  name: (identifier) @_cls_name) @class

(method_signature
  name: (property_identifier) @_method_name) @method

(abstract_method_signature
  name: (property_identifier) @_method_name) @method


; A class's base, for inherits edges: `extends B`; `implements` names
; interfaces, not bases.
(extends_clause
  value: [
    (identifier)
    (member_expression)
  ] @_base)

; A function's typed parameters and annotated locals are its locals
; (`@_local`), with their written type as `@_local_type`: in
; `function f(store: Store)`, `store.load()` is a call on a `Store`. A
; generic type is read by its name (`Box<Store>` is a `Box`).
(required_parameter
  pattern: (identifier) @_local
  type: (type_annotation
    [
      (type_identifier)
      (nested_type_identifier)
    ] @_local_type))

(optional_parameter
  pattern: (identifier) @_local
  type: (type_annotation
    [
      (type_identifier)
      (nested_type_identifier)
    ] @_local_type))

(required_parameter
  pattern: (identifier) @_local
  type: (type_annotation
    (generic_type
      name: [
        (type_identifier)
        (nested_type_identifier)
      ] @_local_type)))

(variable_declarator
  name: (identifier) @_local
  type: (type_annotation
    [
      (type_identifier)
      (nested_type_identifier)
    ] @_local_type))

; A class's typed fields are its fields (`@_local` at class scope), with
; their written type as `@_local_type`: `this.store.load()` is a call on it.
(public_field_definition
  name: (property_identifier) @_local
  type: (type_annotation
    [
      (type_identifier)
      (nested_type_identifier)
    ] @_local_type))

(public_field_definition
  name: (property_identifier) @_local
  value: (new_expression
    constructor: [
      (identifier)
      (member_expression)
    ] @_local_type))
