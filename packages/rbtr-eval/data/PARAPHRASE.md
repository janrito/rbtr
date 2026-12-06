# Paraphrase report

LLM-generated concept queries: natural-language descriptions
of what each symbol does, without using identifier names.
These test vocabulary mismatch — the failure mode where a
developer searches with different words than the code uses.

## Summary

| metric          | value                                         |
| --------------- | --------------------------------------------- |
| model           | `openai-chat:deepseek/deepseek-v4-flash-0731` |
| concept queries | 2124                                          |

## Per repo

| slug               | n   |
| ------------------ | --- |
| anthropics__skills | 523 |
| astral-sh__uv      | 487 |
| badlogic__pi-mono  | 381 |
| django__django     | 444 |
| rbtr__rbtr         | 289 |

## Per language

| language   | n   |
| ---------- | --- |
| python     | 472 |
| typescript | 294 |
| javascript | 243 |
| bash       | 209 |
| css        | 154 |
| markdown   | 141 |
| rust       | 124 |
| json       | 113 |
| html       | 85  |
| rst        | 64  |
| yaml       | 45  |
| toml       | 43  |
| sql        | 34  |
| plaintext  | 30  |
| java       | 28  |
| ruby       | 23  |
| go         | 22  |

## Examples

Randomly sampled symbols showing the source code (LLM input)
and the generated concept query (LLM output).

### ```MultipleHiddenInput``` (`django__django`)

````rst
``MultipleHiddenInput``
~~~~~~~~~~~~~~~~~~~~~~~

.. class:: MultipleHiddenInput

    * ``template_name``: ``'django/forms/widgets/multiple_hidden.html'``
    * Renders as: multiple ``<input type="hidden" ...>`` tags

    A widget that handles multiple hidden widgets for fields that have a list
    of values.
````

> **concept:** how to render multiple hidden input fields for a list of values in a form

### `command` (`astral-sh__uv`)

````python
def command(
        self,
        benchmark: Benchmark,
        requirements_file: str,
        *,
        cwd: str,
    ) -> Command | None:
        """Generate a command to benchmark a given tool."""
        match benchmark:
            case Benchmark.RESOLVE_COLD:
                return self.resolve_cold(requirements_file, cwd=cwd)
            case Benchmark.RESOLVE_WARM:
                return self.resolve_warm(requirements_file, cwd=cwd)
            case Benchmark.RESOLVE_INCREMENTAL:
                return self.resolve_incremental(requirements_file, cwd=cwd)
            case Benchmark.RESOLVE_NOOP:
                return self.resolve_noop(requirements_file, cwd=cwd)
            case Benchmark.INSTALL_COLD:
                return self.install_cold(requirements_file, cwd=cwd)
            case Benchmark.INSTALL_WARM:
                return self.install_warm(requirements_file, cwd=cwd)
            case _:
                raise ValueError(f"Invalid benchmark: {benchmark}")
````

> **concept:** build the benchmark invocation for a given tool and requirements file

### `` (`rbtr__rbtr`)

````python
"""Vega-Lite chart rendering to PNG."""
````

> **concept:** how to render a Vega-Lite chart as a PNG image

### `name` (`django__django`)

````yaml
name: Selenium Tests
````

> **concept:** How to run browser UI tests with Selenium in CI

### `container` (`django__django`)

````html
<!-- Container -->
<div id="container">

    {% if not is_popup %}
    <!-- Header -->
    {% block header %}
      <header id="header">
        <div id="branding">
        {% block branding %}{% endblock %}
        </div>
        {% block usertools %}
        {% if has_permission %}
        <div id="user-tools">
            {% block welcome-msg %}
                {% translate 'Welcome,' %}
                <strong>{% firstof user.get_short_name user.get_username %}</strong>.
            {% endblock %}
            {% block userlinks %}
                {% if site_url %}
                    <a href="{{ site_url }}">{% translate 'View site' %}</a> /
                {% endif %}
                {% if user.is_active and user.is_staff %}
                    {% url 'django-admindocs-docroot' as docsroot %}
                    {% if docsroot %}
                        <a href="{{ docsroot }}">{% translate 'Documentation' %}</a> /
                    {% endif %}
                {% endif %}
                {% if user.has_usable_password %}
                <a href="{% url 'admin:password_change' %}">{% translate 'Change password' %}</a> /
                {% endif %}
                <form id="logout-form" method="post" action="{% url 'admin:logout' %}">
                    {% csrf_token %}
                    <button type="submit">{% translate 'Log out' %}</button>
                </form>
                {% include "admin/color_theme_toggle.html" %}
            {% endblock %}
        </div>
        {% endif %}
        {% endblock %}
        {% block nav-global %}{% endblock %}
      </header>
    {% endblock %}
    <!-- END Header -->
    {% block nav-breadcrumbs %}
      <nav aria-label="{% translate 'Breadcrumbs' %}">
        {% block breadcrumbs %}
          <ol class="breadcrumbs">
            <li><a href="{% url 'admin:index' %}">{% translate 'Home' %}</a></li>
            {% if title %}<li aria-current="page">{{ title }}</li>{% endif %}
          </ol>
        {% endblock %}
      </nav>
    {% endblock %}
    {% endif %}

    <div class="main" id="main">
      {% if not is_popup and is_nav_sidebar_enabled %}
        {% block nav-sidebar %}
          {% include "admin/nav_sidebar.html" %}
        {% endblock %}
      {% endif %}
      <main id="content-start" class="content" tabindex="-1">
        {% block messages %}
          {% if messages %}
            <ul class="messagelist">{% for message in messages %}
              <li{% if message.tags %} class="{{ message.tags }}"{% endif %}>{{ message|capfirst }}</li>
            {% endfor %}</ul>
          {% endif %}
        {% endblock messages %}
        <!-- Content -->
        <div id="content" class="{% block coltype %}colM{% endblock %}">
          <div class="titles-and-tools">
            <div class="titles">
              {% block pretitle %}{% endblock %}
              {% block content_title %}{% if title %}<h1>{{ title }}</h1>{% endif %}{% endblock %}
              {% block content_subtitle %}{% if subtitle %}<h2>{{ subtitle }}</h2>{% endif %}{% endblock %}
            </div>
            {% block object-tools %}{% endblock %}
          </div>
          {% block content %}
            {{ content }}
          {% endblock %}
          {% block sidebar %}{% endblock %}
          <br class="clear">
        </div>
        <!-- END Content -->
      </main>
    </div>
    <footer id="footer">{% block footer %}{% endblock %}</footer>
</div>
````

> **concept:** how to customize the Django admin base template header and user links

### `` (`badlogic__pi-mono`)

````typescript
const FAUX_API = "anthropic-messages" as const;
````

> **concept:** what does the faux API constant represent and where is it defined

### `` (`anthropics__skills`)

````python
client.messages.create(temperature=0.7, top_p=0.9, ...)
````

> **concept:** how to set sampling parameters like temperature and top p when generating
> messages

### `` (`badlogic__pi-mono`)

````javascript
// Read all package.json files and build version map
````

> **concept:** how to scan all package.json files and build a version map

### `` (`anthropics__skills`)

````typescript
app.post('/mcp', async (req, res) => {
  // Create new transport for each request (stateless, prevents request ID collisions)
  const transport = new StreamableHTTPServerTransport({
    sessionIdGenerator: undefined,
    enableJsonResponse: true
  });

  res.on('close', () => transport.close());

  await server.connect(transport);
  await transport.handleRequest(req, res, req.body);
});
````

> **concept:** how to set up an MCP HTTP endpoint with stateless per-request transports

### `` (`rbtr__rbtr`)

````python
if TYPE_CHECKING:
    from rbtr.index.embeddings import Embedder
    from rbtr.index.expander import Expansion
    from rbtr.index.store import IndexStore
````

> **concept:** how to avoid circular imports with type checking annotations
