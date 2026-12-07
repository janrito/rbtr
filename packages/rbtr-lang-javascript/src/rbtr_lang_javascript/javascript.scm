; JS uses `identifier` for class names (TS uses `type_identifier`).
(class_declaration
  name: (identifier) @_cls_name) @class


; A class's base, for inherits edges: `class A extends B`.
(class_heritage
  [
    (identifier)
    (member_expression)
  ] @_base)

; A class's field made by `new` is its field (`@_local` at class scope), of
; the class constructed (`@_local_type`): `this.store.load()` is a call on it.
(field_definition
  property: (property_identifier) @_local
  value: (new_expression
    constructor: [
      (identifier)
      (member_expression)
    ] @_local_type))
