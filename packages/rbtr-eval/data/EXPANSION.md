# Expansion report

LLM-generated keyword synonyms and variant rephrasings for
search queries. Every query kind receives both keywords and
variants; the prompt is tailored per kind. The downstream
ablation in `measure` isolates the effect of each channel.

## Summary

| field         | value                                         |
| ------------- | --------------------------------------------- |
| model         | `openai-chat:deepseek/deepseek-v4-flash-0731` |
| total queries | 4820                                          |
| expanded      | 4820 / 4820 (100%)                            |

## Per-kind breakdown

| query_kind | n    | avg_keywords | avg_variants |
| ---------- | ---- | ------------ | ------------ |
| code       | 897  | 5.1          | 1.9          |
| concept    | 2240 | 5.1          | 2.0          |
| identifier | 1683 | 4.9          | 2.0          |

## Per-repo breakdown

| slug               | total | expanded | rate |
| ------------------ | ----- | -------- | ---- |
| anthropics__skills | 1215  | 1215     | 100% |
| astral-sh__uv      | 1086  | 1086     | 100% |
| badlogic__pi-mono  | 866   | 866      | 100% |
| django__django     | 968   | 968      | 100% |
| rbtr__rbtr         | 685   | 685      | 100% |

## Per-provenance breakdown

| provenance | total | expanded | rate |
| ---------- | ----- | -------- | ---- |
| body       | 1422  | 1422     | 100% |
| concept    | 2124  | 2124     | 100% |
| docstring  | 512   | 512      | 100% |
| name       | 762   | 762      | 100% |

## Examples

### concept: `FileResponseTests` (`django__django`)

````python
test FileResponse headers for content length, type, and disposition
````

- **keywords:** content_length, Content-Disposition, mime_type, send_file,
  response_headers
- **variants:** assert FileResponse sends correct Content-Length and Content-Type,
  verify download response header metadata

### concept: `ARTIFACT_REGISTRY_TOKEN` (`astral-sh__uv`)

````bash
how to authenticate with Google Cloud artifact registry
````

- **keywords:** gcloud auth configure-docker, credential_helper, service_account_key,
  docker login
- **variants:** set up registry credentials for pulling container images, configure
  docker access to the Google artifact registry

### concept: `EXTENSION_VERSION` (`rbtr__rbtr`)

````typescript
where to read the extension version number from package.json
````

- **keywords:** manifest.version, packageJson.version, read_package, app_version,
  getVersion
- **variants:** how to access the version field from the extension manifest, which file
  stores the extension version metadata

### concept: `getClass` (`django__django`)

````javascript
retrieve the class attribute value from an element
````

- **keywords:** getAttribute, className, classList, attr, dataset
- **variants:** read the css class name property off a dom node, extract the class
  property from a DOM element

### concept: `#nav-sidebar .module td` (`django__django`)

````css
Prevent table cells from wrapping in the navigation sidebar module
````

- **keywords:** white-space: nowrap, table-layout: fixed, overflow: hidden, word-break,
  shrink-wrap
- **variants:** keep sidebar cell text on a single line, disable text wrap in nav table
  widget

### identifier: `MONTH_DAY_FORMAT` (`django__django`)

````python
MONTH_DAY_FORMAT
````

- **keywords:** month_day, MM_DD_FORMAT, date_format_short, day_month_style
- **variants:** format a date showing only month and day, date pattern with month and
  day components

### identifier: `install_cold` (`astral-sh__uv`)

````python
"""Resolve a set of dependencies using pip-tools, from a cold cache.
````

- **keywords:** resolve_dependencies, pip_compile, dependency_resolver,
  install_requirements, lock_dependencies
- **variants:** install python package dependencies from scratch without cached
  downloads, compile a requirements lock file for a python project with an empty package
  cache

### identifier: `available` (`rbtr__rbtr`)

````typescript
/** ``true`` if the daemon has been reachable at least once this session.
````

- **keywords:** daemon_ever_connected, service_was_reachable, daemon_online_once,
  had_reachability
- **variants:** whether the background service has ever responded during this run, flag
  indicating at least one successful connection to the daemon in the current session

### identifier: `mfunc` (`django__django`)

````javascript
// from ticket 14045
````

- **keywords:** issue_14045, ticket_14045, bug_14045, task_14045, case_14045
- **variants:** work item tracked under number 14045, reference code related to trouble
  ticket 14045

### identifier: `acycle_key` (`django__django`)

````python
acycle_key
````

- **keywords:** annual_cycle, yearly_rate, per_annum_renewal, daily_recurrence,
  periodic_cycle
- **variants:** repeat according to a calendar interval, frequency expressed per year

### code: `RequestContextProcessorTests` (`django__django`)

````python
@override_settings(
    ROOT_URLCONF="context_processors.urls",
    TEMPLATES=[
        {
            "BACKEND": "django.template.backends.django.DjangoTemplates",
            "APP_DIRS": True,
````

- **keywords:** override_settings, ROOT_URLCONF, context_processors, TEMPLATES,
  DjangoTemplates
- **variants:** decorator configuring test URLconf and template backend, set
  ROOT_URLCONF and Django template settings for a test

### code: `homeassistant.components.kodi` (`astral-sh__uv`)

````markdown
# homeassistant.components.kodi
pykodi==0.2.7
````

- **keywords:** kodi, pykodi, KodiClient, media_player, home_assistant_component
- **variants:** Home Assistant integration for the Kodi media player, pykodi client
  library wrapper module

### code: `repo` (`rbtr__rbtr`)

````typescript
repo = mkdtempSync(join(tmpdir(), `rbtr-r-${randomBytes(3).toString("hex")}-`))
````

- **keywords:** mkdtempSync, tmpdir, randomBytes, create_temp_directory, temp_dir
- **variants:** create a unique temporary directory with a random suffix, make a temp
  folder named with random hex id

### code: `content-related` (`django__django`)

````html
<div id="content-related" class="sidebar">
<div class="module">
<h2>{% translate 'Model groups' %}</h2>
<ul>
{% regroup models by app_config as grouped_models %}
{% for group in grouped_models %}
````

- **keywords:** regroup, models, app_config, grouped_models, sidebar
- **variants:** group the models list by their application in a Django template, display
  model groups sorted by app config in the sidebar

### code: `submit_row` (`django__django`)

````python
def submit_row(context):
    """
    Display the row of buttons for delete and save.
````

- **keywords:** submit_row, action_buttons, save_delete, row_actions, context_widgets
- **variants:** render the button group with save and delete actions for each row,
  display row-level delete and save buttons
