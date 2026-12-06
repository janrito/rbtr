# Expansion report

LLM-generated keyword synonyms and variant rephrasings for
search queries. Every query kind receives both keywords and
variants; the prompt is tailored per kind. The downstream
ablation in `measure` isolates the effect of each channel.

## Summary

| field         | value                                         |
| ------------- | --------------------------------------------- |
| model         | `openai-chat:deepseek/deepseek-v4-flash-0731` |
| total queries | 4822                                          |
| expanded      | 4822 / 4822 (100%)                            |

## Per-kind breakdown

| query_kind | n    | avg_keywords | avg_variants |
| ---------- | ---- | ------------ | ------------ |
| code       | 897  | 5.1          | 2.0          |
| concept    | 2238 | 5.1          | 2.0          |
| identifier | 1687 | 4.8          | 2.0          |

## Per-repo breakdown

| slug               | total | expanded | rate |
| ------------------ | ----- | -------- | ---- |
| anthropics__skills | 1215  | 1215     | 100% |
| astral-sh__uv      | 1087  | 1087     | 100% |
| badlogic__pi-mono  | 865   | 865      | 100% |
| django__django     | 970   | 970      | 100% |
| rbtr__rbtr         | 685   | 685      | 100% |

## Per-provenance breakdown

| provenance | total | expanded | rate |
| ---------- | ----- | -------- | ---- |
| body       | 1422  | 1422     | 100% |
| concept    | 2126  | 2126     | 100% |
| docstring  | 512   | 512      | 100% |
| name       | 762   | 762      | 100% |

## Examples

### concept: `pack` (`django__django`)

````python
convert data into a little-endian hex string
````

- **keywords:** to_hex_le, hexlify, bytes_to_hex, little_endian, encodeBE
- **variants:** serialize bytes in reverse byte order as a hex codec, format binary data
  with least significant byte first into hex

### concept: `Always` (`astral-sh__uv`)

````rust
how to force authentication and fail on missing credentials instead of using unauthenticated requests
````

- **keywords:** require_auth, enforce_login, auth_required, reject_anonymous,
  401_redirect
- **variants:** make requests fail without a valid session token, prevent anonymous
  access and return an error when auth is absent

### concept: `_EXTERNAL_SCHEMES` (`rbtr__rbtr`)

````python
how to detect external links from their URL scheme
````

- **keywords:** is_external, url_parse, get_protocol, link_classifier, scheme_origin
- **variants:** check if a URL points to a different domain or protocol, route
  classification based on href prefix

### concept: `{{ widget.checkbox_id }}` (`django__django`)

````html
how to render a disabled or checked checkbox widget in HTML
````

- **keywords:** checked, disabled, input[type=checkbox], setAttribute, form_field
- **variants:** mark a checkbox input as selected or uneditable, preset the checked
  state and lock a checkbox field

### concept: `get_hidden_node_count` (`django__django`)

````javascript
count hidden or invisible nodes in a select box
````

- **keywords:** filterHidden, countVisible, display:none, visibility:hidden,
  options.length
- **variants:** how many options are not displayed, measure the number of hidden select
  options

### identifier: `TIME_FORMAT` (`django__django`)

````python
TIME_FORMAT
````

- **keywords:** time_format_string, datetime_format, time_pattern, formatStrategy,
  timeFormatSpecifier, datetime_pattern
- **variants:** define how a time value should be displayed or serialized, specify the
  layout used to render timestamps

### identifier: `command` (`astral-sh__uv`)

````python
"""Generate a command to benchmark a given tool."""
````

- **keywords:** benchmark_command, run_benchmark, perf_command, benchmark_runner,
  command_benchmark
- **variants:** create a command that measures the performance of an executable,
  construct a CLI command to test the speed of a given program

### identifier: `detectTransition` (`rbtr__rbtr`)

````typescript
/**
   * Refresh daemon status and classify the transition.
````

- **keywords:** refresh_device_status, update_daemon_state, daemon_state_transition,
  poll_scheduler_status, check_service_status
- **variants:** refresh the daemon's current state and categorize any state change that
  occurs, poll background service status and identify transition type

### identifier: `MapWidget` (`django__django`)

````javascript
MapWidget
````

- **keywords:** map_view, MapView, GeoWidget, MapContainer, LeafletMap
- **variants:** display an interactive map component in a UI, render a geographical map
  inside a widget with pan and zoom controls

### identifier: `test_tabular_inline_show_change_link_false_registered` (`django__django`)

````python
TestInline::test_tabular_inline_show_change_link_false_registered
````

- **keywords:** tabular_inline_display, change_link_hidden, inline_list_show,
  tabular_display_render, hide_change_action
- **variants:** render tabular inline form without showing change link, test tabular
  inline display with change link disabled

### code: `InvalidStorageError` (`django__django`)

````python
class InvalidStorageError(ImproperlyConfigured):
    pass
````

- **keywords:** InvalidStorageError, ImproperlyConfigured, custom_exception, storage,
  error_class
- **variants:** exception raised for invalid storage configuration, define
  InvalidStorageError subclassing ImproperlyConfigured

### code: `homeassistant.components.fireservicerota` (`astral-sh__uv`)

````markdown
# homeassistant.components.fireservicerota
pyfireservicerota==0.0.43
````

- **keywords:** fireservicerota, pyfireservicerota, homeassistant, integration,
  fire_service_rota
- **variants:** Fire Service Rota Home Assistant integration component,
  pyfireservicerota dependency usage in homeassistant

### code: `DEFAULTS` (`rbtr__rbtr`)

````typescript
DEFAULTS: RbtrIndexSettings = {
  command: "rbtr",
  autoIndex: true,
}
````

- **keywords:** RbtrIndexSettings, autoIndex, command, default_settings, config_defaults
- **variants:** default index configuration with command and auto-index enabled,
  initialize Rbtr settings object with command and autoIndex flags

### code: `content-main` (`django__django`)

````html
<div id="content-main">
<form{% if form_url %} action="{{ form_url }}"{% endif %} method="post" id="{{ opts.model_name }}_form">{% csrf_token %}{% block form_top %}{% endblock %}
<input type="text" na
````

- **keywords:** opts.model_name, csrf_token, form_url, form_top, form_id
- **variants:** Django admin change form template with csrf token and custom model name,
  admin form markup with action URL and model-specific form id

### code: `submit_row` (`django__django`)

````python
def submit_row(context):
    """
    Display the row of buttons for delete and save.
````

- **keywords:** submit_row, delete_button, save_button, action_row, render_buttons
- **variants:** render the delete and save action buttons for a row, draw the button
  toolbar with delete and submit controls
