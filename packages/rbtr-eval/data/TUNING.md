# rbtr search-weight tuning report

## Fusion weights

The search score fuses three channels:

- **alpha** — semantic (embedding cosine similarity)
- **beta** — lexical (BM25 keyword search)
- **gamma** — name-match (identifier matching)

`score = alpha × semantic + beta × lexical + gamma × name`

| kind       | alpha    | beta     | gamma    |
| ---------- | -------- | -------- | -------- |
| concept    | 0.07207  | 0.262867 | 0.665063 |
| identifier | 0.015743 | 0.146812 | 0.837445 |
| code       | 0.001159 | 0.122831 | 0.876011 |

## Result

One row per query kind. Each kind is tuned as its own
optimisation, against its own query set, so the rows are
three separate results rather than parts of one.

`std error` is the standard error of the delta, taken over
the per-query differences between the two arms. The verdict
is `recommend` only where the delta exceeds twice that
error; otherwise this run cannot tell the tuned weights
from the current ones, and the recommended config below
comments that kind out.

What the MRR measures: each trial reorders a pool of 50
candidates fetched once per query under the current default
weights, and scores the target's position in the top 10.
The reranker takes no part. `pool ceiling` is the share of
queries whose target reached that pool at all — a target the
defaults did not retrieve scores zero under every weight
triple, so the MRR cannot rise above the ceiling, and a
weight set whose merit would be retrieving something new
earns nothing for it here. These figures answer "which of
these weightings orders this pool best", not "how well does
search work", and are not comparable with the MRR in
`BENCHMARKS.md`.

| kind       | metric | current             | recommended         | delta                         | std error | verdict   | n   | pool ceiling |
| ---------- | ------ | ------------------- | ------------------- | ----------------------------- | --------- | --------- | --- | ------------ |
| concept    | MRR    | 0.08906373794497718 | 0.11833319673250825 | 0.029269458787531066 (+32.9%) | ± 0.0083  | recommend | 581 | 0.4096       |
| identifier | MRR    | 0.44268000327278684 | 0.453619293078056   | 0.010939289805269148 (+2.5%)  | ± 0.0035  | recommend | 970 | 0.8299       |
| code       | MRR    | 0.5142226769179893  | 0.5286065641534392  | 0.014383887235449921 (+2.8%)  | ± 0.0087  | withhold  | 384 | 0.8698       |

## Top-trial spread

The range each weight covers across a study's ten
best-scoring trials, and the MRR those trials span. Wide
weight ranges beside a narrow `mrr_range` mean the
objective cannot separate the weights it is choosing
between, and the single triple above is one point drawn
from a plateau.

| kind       | n_top | alpha_min | alpha_max | beta_min | beta_max | gamma_min | gamma_max | mrr_range |
| ---------- | ----- | --------- | --------- | -------- | -------- | --------- | --------- | --------- |
| concept    | 10    | 0.00806   | 0.116286  | 0.145723 | 0.301945 | 0.581769  | 0.846217  | 0.001776  |
| identifier | 10    | 0.001185  | 0.029632  | 0.096108 | 0.345049 | 0.636583  | 0.902706  | 0.005461  |
| code       | 10    | 0.001159  | 0.028247  | 0.122831 | 0.480672 | 0.503672  | 0.876011  | 0.007381  |

## Impact by dimension

MRR and NDCG@10 under the current (baseline) and recommended
(best) weights: over every query, then per repo, language and
provenance.

| dimension  | value                | baseline MRR | best MRR | delta   | baseline NDCG@10 | best NDCG@10 | delta NDCG@10 |
| ---------- | -------------------- | ------------ | -------- | ------- | ---------------- | ------------ | ------------- |
| **all**    |                      | 0.3507       | 0.3678   | 0.0171  | 0.3915           | 0.4074       | 0.0159        |
| slug       | `anthropics__skills` | 0.413        | 0.4404   | 0.0274  | 0.4639           | 0.4964       | 0.0325        |
| slug       | `astral-sh__uv`      | 0.3194       | 0.322    | 0.0025  | 0.3539           | 0.3544       | 0.0005        |
| slug       | `badlogic__pi-mono`  | 0.3484       | 0.372    | 0.0236  | 0.3828           | 0.402        | 0.0192        |
| slug       | `django__django`     | 0.2988       | 0.3      | 0.0013  | 0.3325           | 0.3298       | -0.0027       |
| slug       | `rbtr__rbtr`         | 0.3677       | 0.4093   | 0.0416  | 0.4185           | 0.4554       | 0.0369        |
| language   | `bash`               | 0.4467       | 0.498    | 0.0514  | 0.486            | 0.532        | 0.046         |
| language   | `css`                | 0.6366       | 0.6141   | -0.0225 | 0.6719           | 0.6481       | -0.0238       |
| language   | `go`                 | 0.3135       | 0.3151   | 0.0016  | 0.3686           | 0.3833       | 0.0147        |
| language   | `html`               | 0.2464       | 0.2856   | 0.0392  | 0.2957           | 0.327        | 0.0313        |
| language   | `java`               | 0.3137       | 0.3302   | 0.0166  | 0.3913           | 0.417        | 0.0257        |
| language   | `javascript`         | 0.425        | 0.4212   | -0.0038 | 0.4676           | 0.4615       | -0.0062       |
| language   | `json`               | 0.1445       | 0.1403   | -0.0042 | 0.1782           | 0.1778       | -0.0003       |
| language   | `markdown`           | 0.1693       | 0.2202   | 0.0509  | 0.2082           | 0.2584       | 0.0502        |
| language   | `plaintext`          | 0.1499       | 0.1461   | -0.0037 | 0.178            | 0.1711       | -0.0069       |
| language   | `python`             | 0.4832       | 0.4927   | 0.0095  | 0.5271           | 0.5383       | 0.0112        |
| language   | `rst`                | 0.1911       | 0.2069   | 0.0158  | 0.2115           | 0.2432       | 0.0317        |
| language   | `ruby`               | 0.2946       | 0.3242   | 0.0296  | 0.3756           | 0.387        | 0.0114        |
| language   | `rust`               | 0.4595       | 0.4206   | -0.0389 | 0.5112           | 0.4731       | -0.0381       |
| language   | `sql`                | 0.4502       | 0.4729   | 0.0227  | 0.5176           | 0.5308       | 0.0131        |
| language   | `toml`               | 0.0915       | 0.0656   | -0.026  | 0.1187           | 0.0923       | -0.0264       |
| language   | `typescript`         | 0.4388       | 0.4889   | 0.0501  | 0.4814           | 0.5237       | 0.0424        |
| language   | `yaml`               | 0.0805       | 0.0893   | 0.0088  | 0.1081           | 0.1146       | 0.0065        |
| provenance | `body`               | 0.4114       | 0.4251   | 0.0136  | 0.4706           | 0.4801       | 0.0095        |
| provenance | `concept`            | 0.0774       | 0.0763   | -0.0011 | 0.0974           | 0.0982       | 0.0008        |
| provenance | `docstring`          | 0.4633       | 0.5047   | 0.0414  | 0.497            | 0.5391       | 0.0421        |
| provenance | `name`               | 0.4683       | 0.4947   | 0.0263  | 0.5046           | 0.5298       | 0.0252        |

## Convergence

![Convergence](convergence.png)

## Simplex exploration

![Simplex](simplex.png)

## Recommended config

```toml
[search_weights.concept]
alpha = 0.07207038604469113
beta = 0.26286652817845907
gamma = 0.6650630857768498

[search_weights.identifier]
alpha = 0.015742816624234587
beta = 0.1468122218460868
gamma = 0.8374449615296785
# [search_weights.code]
# alpha = 0.0011585812320451944
# beta = 0.12283085345950347
# gamma = 0.8760105653084514
```

## Run metadata

- Optuna trials: 50
- queries evaluated: 1935
- elapsed: 14054 s

## Sample distribution

| slug               | language   | provenance | n_queries |
| ------------------ | ---------- | ---------- | --------- |
| anthropics__skills | bash       | body       | 17        |
| anthropics__skills | bash       | concept    | 10        |
| anthropics__skills | bash       | docstring  | 16        |
| anthropics__skills | bash       | name       | 10        |
| anthropics__skills | css        | body       | 11        |
| anthropics__skills | css        | concept    | 10        |
| anthropics__skills | css        | docstring  | 10        |
| anthropics__skills | css        | name       | 11        |
| anthropics__skills | go         | body       | 19        |
| anthropics__skills | go         | concept    | 10        |
| anthropics__skills | go         | docstring  | 1         |
| anthropics__skills | go         | name       | 2         |
| anthropics__skills | html       | body       | 14        |
| anthropics__skills | html       | concept    | 10        |
| anthropics__skills | html       | docstring  | 8         |
| anthropics__skills | html       | name       | 10        |
| anthropics__skills | java       | body       | 18        |
| anthropics__skills | java       | concept    | 10        |
| anthropics__skills | java       | name       | 8         |
| anthropics__skills | javascript | body       | 20        |
| anthropics__skills | javascript | concept    | 10        |
| anthropics__skills | javascript | docstring  | 11        |
| anthropics__skills | javascript | name       | 10        |
| anthropics__skills | json       | body       | 12        |
| anthropics__skills | json       | concept    | 10        |
| anthropics__skills | json       | name       | 10        |
| anthropics__skills | markdown   | body       | 10        |
| anthropics__skills | markdown   | concept    | 10        |
| anthropics__skills | markdown   | name       | 10        |
| anthropics__skills | plaintext  | body       | 10        |
| anthropics__skills | plaintext  | concept    | 10        |
| anthropics__skills | python     | body       | 20        |
| anthropics__skills | python     | concept    | 11        |
| anthropics__skills | python     | docstring  | 18        |
| anthropics__skills | python     | name       | 10        |
| anthropics__skills | rst        | body       | 15        |
| anthropics__skills | rst        | concept    | 10        |
| anthropics__skills | rst        | name       | 10        |
| anthropics__skills | ruby       | body       | 23        |
| anthropics__skills | ruby       | concept    | 10        |
| anthropics__skills | ruby       | name       | 3         |
| anthropics__skills | typescript | body       | 21        |
| anthropics__skills | typescript | concept    | 11        |
| anthropics__skills | typescript | docstring  | 12        |
| anthropics__skills | typescript | name       | 10        |
| astral-sh__uv      | bash       | body       | 21        |
| astral-sh__uv      | bash       | concept    | 11        |
| astral-sh__uv      | bash       | docstring  | 19        |
| astral-sh__uv      | bash       | name       | 10        |
| astral-sh__uv      | css        | body       | 11        |
| astral-sh__uv      | css        | concept    | 10        |
| astral-sh__uv      | css        | docstring  | 10        |
| astral-sh__uv      | css        | name       | 12        |
| astral-sh__uv      | html       | body       | 19        |
| astral-sh__uv      | html       | concept    | 10        |
| astral-sh__uv      | json       | body       | 11        |
| astral-sh__uv      | json       | concept    | 10        |
| astral-sh__uv      | json       | name       | 10        |
| astral-sh__uv      | markdown   | body       | 14        |
| astral-sh__uv      | markdown   | concept    | 10        |
| astral-sh__uv      | markdown   | name       | 10        |
| astral-sh__uv      | plaintext  | body       | 10        |
| astral-sh__uv      | plaintext  | concept    | 10        |
| astral-sh__uv      | python     | body       | 21        |
| astral-sh__uv      | python     | concept    | 10        |
| astral-sh__uv      | python     | docstring  | 14        |
| astral-sh__uv      | python     | name       | 10        |
| astral-sh__uv      | rst        | body       | 13        |
| astral-sh__uv      | rst        | concept    | 11        |
| astral-sh__uv      | rst        | name       | 5         |
| astral-sh__uv      | rust       | body       | 20        |
| astral-sh__uv      | rust       | concept    | 10        |
| astral-sh__uv      | rust       | docstring  | 18        |
| astral-sh__uv      | rust       | name       | 10        |
| astral-sh__uv      | toml       | body       | 19        |
| astral-sh__uv      | toml       | concept    | 10        |
| astral-sh__uv      | toml       | docstring  | 10        |
| astral-sh__uv      | toml       | name       | 10        |
| astral-sh__uv      | yaml       | body       | 14        |
| astral-sh__uv      | yaml       | concept    | 10        |
| astral-sh__uv      | yaml       | docstring  | 10        |
| astral-sh__uv      | yaml       | name       | 10        |
| badlogic__pi-mono  | bash       | body       | 24        |
| badlogic__pi-mono  | bash       | concept    | 10        |
| badlogic__pi-mono  | bash       | docstring  | 18        |
| badlogic__pi-mono  | bash       | name       | 10        |
| badlogic__pi-mono  | css        | body       | 13        |
| badlogic__pi-mono  | css        | concept    | 10        |
| badlogic__pi-mono  | css        | docstring  | 10        |
| badlogic__pi-mono  | css        | name       | 10        |
| badlogic__pi-mono  | javascript | body       | 20        |
| badlogic__pi-mono  | javascript | concept    | 10        |
| badlogic__pi-mono  | javascript | docstring  | 11        |
| badlogic__pi-mono  | javascript | name       | 10        |
| badlogic__pi-mono  | json       | body       | 17        |
| badlogic__pi-mono  | json       | concept    | 10        |
| badlogic__pi-mono  | json       | name       | 10        |
| badlogic__pi-mono  | markdown   | body       | 12        |
| badlogic__pi-mono  | markdown   | concept    | 14        |
| badlogic__pi-mono  | markdown   | name       | 10        |
| badlogic__pi-mono  | typescript | body       | 20        |
| badlogic__pi-mono  | typescript | concept    | 10        |
| badlogic__pi-mono  | typescript | docstring  | 14        |
| badlogic__pi-mono  | typescript | name       | 19        |
| django__django     | bash       | body       | 18        |
| django__django     | bash       | concept    | 10        |
| django__django     | bash       | docstring  | 6         |
| django__django     | bash       | name       | 10        |
| django__django     | css        | body       | 20        |
| django__django     | css        | concept    | 10        |
| django__django     | css        | docstring  | 10        |
| django__django     | css        | name       | 12        |
| django__django     | html       | body       | 19        |
| django__django     | html       | concept    | 10        |
| django__django     | html       | docstring  | 10        |
| django__django     | html       | name       | 10        |
| django__django     | javascript | body       | 20        |
| django__django     | javascript | concept    | 10        |
| django__django     | javascript | docstring  | 14        |
| django__django     | javascript | name       | 10        |
| django__django     | json       | body       | 10        |
| django__django     | json       | concept    | 10        |
| django__django     | json       | name       | 10        |
| django__django     | markdown   | body       | 20        |
| django__django     | markdown   | concept    | 10        |
| django__django     | markdown   | name       | 10        |
| django__django     | plaintext  | body       | 10        |
| django__django     | plaintext  | concept    | 10        |
| django__django     | python     | body       | 21        |
| django__django     | python     | concept    | 11        |
| django__django     | python     | docstring  | 18        |
| django__django     | python     | name       | 10        |
| django__django     | rst        | body       | 20        |
| django__django     | rst        | concept    | 10        |
| django__django     | rst        | name       | 10        |
| django__django     | yaml       | body       | 11        |
| django__django     | yaml       | concept    | 10        |
| django__django     | yaml       | docstring  | 1         |
| django__django     | yaml       | name       | 10        |
| rbtr__rbtr         | bash       | body       | 15        |
| rbtr__rbtr         | bash       | concept    | 10        |
| rbtr__rbtr         | bash       | docstring  | 3         |
| rbtr__rbtr         | json       | body       | 11        |
| rbtr__rbtr         | json       | concept    | 10        |
| rbtr__rbtr         | json       | name       | 10        |
| rbtr__rbtr         | markdown   | body       | 11        |
| rbtr__rbtr         | markdown   | concept    | 10        |
| rbtr__rbtr         | markdown   | name       | 10        |
| rbtr__rbtr         | python     | body       | 20        |
| rbtr__rbtr         | python     | concept    | 10        |
| rbtr__rbtr         | python     | docstring  | 11        |
| rbtr__rbtr         | python     | name       | 10        |
| rbtr__rbtr         | sql        | body       | 16        |
| rbtr__rbtr         | sql        | concept    | 10        |
| rbtr__rbtr         | sql        | docstring  | 10        |
| rbtr__rbtr         | sql        | name       | 10        |
| rbtr__rbtr         | typescript | body       | 20        |
| rbtr__rbtr         | typescript | concept    | 10        |
| rbtr__rbtr         | typescript | docstring  | 12        |
| rbtr__rbtr         | typescript | name       | 18        |
