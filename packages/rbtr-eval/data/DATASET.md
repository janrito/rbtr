# rbtr search-quality dataset

Characterisation of the query set **before** measurement — the input
to the benchmark, not its results. 4822 queries across
5 repos and 17 languages.

The three axes are independent: `symbol_kind` is the target chunk,
`provenance` is how the query was generated, and `query_kind` is
`classify_query(text)` — the request shape search routes on.

## Repos

The indexed commit and sampled sizes per repo.

| slug                 | sha            | symbols | sampled queries |
| -------------------- | -------------- | ------- | --------------- |
| `anthropics__skills` | `5128e1865d67` | 4861    | 692             |
| `astral-sh__uv`      | `cfe5277bc422` | 27836   | 599             |
| `badlogic__pi-mono`  | `a0a16c7762e6` | 26323   | 485             |
| `django__django`     | `e78a46a8fb29` | 71733   | 524             |
| `rbtr__rbtr`         | `d6ebe41d8953` | 6145    | 396             |

## Queries per language

| language   | n    |
| ---------- | ---- |
| python     | 1085 |
| typescript | 720  |
| javascript | 567  |
| bash       | 478  |
| css        | 364  |
| markdown   | 285  |
| rust       | 265  |
| json       | 230  |
| html       | 187  |
| rst        | 144  |
| yaml       | 101  |
| toml       | 92   |
| sql        | 86   |
| java       | 62   |
| plaintext  | 60   |
| ruby       | 49   |
| go         | 47   |

## Target coverage — `symbol_kind` × `provenance`

Which kinds of chunk the queries target, and how each splits across
generation strategies. A kind absent here is not measured.

| symbol_kind   | body | concept | docstring | name | total |
| ------------- | ---- | ------- | --------- | ---- | ----- |
| variable      | 184  | 316     | 76        | 190  | 766   |
| class         | 142  | 262     | 110       | 143  | 657   |
| function      | 132  | 249     | 107       | 132  | 620   |
| fragment      | 270  | 291     | 21        | 0    | 582   |
| doc_section   | 145  | 259     | 57        | 95   | 556   |
| comment       | 224  | 224     | 0         | 0    | 448   |
| method        | 102  | 174     | 61        | 102  | 439   |
| config_key    | 80   | 162     | 21        | 80   | 343   |
| statement     | 93   | 139     | 59        | 0    | 291   |
| raw_chunk     | 30   | 30      | 0         | 0    | 60    |
| test_function | 20   | 20      | 0         | 20   | 60    |

## Target × request shape — `symbol_kind` × `query_kind`

For each target kind, the request shapes generated against it. Both
axes are independent of provenance.

| symbol_kind   | concept | identifier | code | total |
| ------------- | ------- | ---------- | ---- | ----- |
| variable      | 334     | 316        | 116  | 766   |
| class         | 264     | 255        | 138  | 657   |
| function      | 251     | 237        | 132  | 620   |
| fragment      | 304     | 104        | 174  | 582   |
| doc_section   | 297     | 185        | 74   | 556   |
| comment       | 236     | 189        | 23   | 448   |
| method        | 176     | 172        | 91   | 439   |
| config_key    | 164     | 151        | 28   | 343   |
| statement     | 148     | 63         | 80   | 291   |
| raw_chunk     | 31      | 12         | 17   | 60    |
| test_function | 33      | 3          | 24   | 60    |

## Not measured

No queries are generated for these chunk kinds: `import`.

Languages skipped for having fewer measurable chunks than the
threshold:

| slug                | language     | n_chunks |
| ------------------- | ------------ | -------- |
| `astral-sh__uv`     | `c`          | 5        |
| `astral-sh__uv`     | `javascript` | 18       |
| `badlogic__pi-mono` | `c`          | 15       |
| `badlogic__pi-mono` | `html`       | 37       |
| `badlogic__pi-mono` | `plaintext`  | 8        |
| `badlogic__pi-mono` | `python`     | 8        |
| `badlogic__pi-mono` | `yaml`       | 32       |
| `django__django`    | `toml`       | 9        |
| `rbtr__rbtr`        | `css`        | 2        |
| `rbtr__rbtr`        | `javascript` | 1        |
| `rbtr__rbtr`        | `plaintext`  | 38       |
| `rbtr__rbtr`        | `rust`       | 1        |
| `rbtr__rbtr`        | `toml`       | 47       |
| `rbtr__rbtr`        | `yaml`       | 13       |

## Classification — `provenance` × `query_kind`

How each generation strategy's text classifies as a request shape
(row-normalised). Provenance and query_kind are different axes: the
scatter here is that difference made visible.

| provenance  | concept | identifier | code  | n    |
| ----------- | ------- | ---------- | ----- | ---- |
| `body`      | 2.7%    | 38.1%      | 59.2% | 1422 |
| `concept`   | 99.6%   | 0.4%       | 0.0%  | 2126 |
| `docstring` | 10.5%   | 82.0%      | 7.4%  | 512  |
| `name`      | 3.8%    | 94.1%      | 2.1%  | 762  |

## Examples

Sampled queries per provenance — the actual text fed to search,
verbatim.

**`body` → code** · python · `function` · main

````text
def main():
    results = [run_command(command) for command in read_commands()]
    failed = sum(result.returncode != 0 for result in results)
    for result in results:
        report_result(result)
````

**`body` → code** · html · `fragment` ·

````text
<p align="center">
  <img alt="Shows a bar chart with benchmark results." src="https://github.com/astral-sh/uv/assets/1309177/03aa9163-1c79-4a87-a31d-7a9311ed9310#only-dark">
</p>
````

**`body` → code** · python · `variable` · URL

````text
# To be kept in sync with: `docs/index.md`
URL = "https://github.com/astral-sh/uv/assets/1309177/{}"
````

**`concept` → concept** · python · `method` · load_module

````text
apply compatibility patches to imported distutils modules
````

**`concept` → concept** · css · `variable` · --rock

````text
what color is the rock theme variable
````

**`concept` → concept** · bash · `doc_section` ·

````text
how to install keyring and artifact registry auth plugin with uv
````

**`docstring` → concept** · python · `variable` · CPYTHON_MUSL_STATIC_RELEASE_END

````text
# The date at which the default CPython musl builds became dynamically linked
# instead of statically.
````

**`docstring` → identifier** · rust · `function` · virtual_empty

````text
/// Test for how run reacts to a pyproject.toml without a `[project]`
#[test]
````

**`docstring` → identifier** · python · `class` · Plan

````text
"""Return the full environment for running uv publish."""
````

**`name` → identifier** · rust · `function` · run_zipapp

````text
run_zipapp
````

**`name` → identifier** · python · `variable` · widget

````text
widget
````

**`name` → identifier** · python · `function` · report_result

````text
report_result
````
