# rbtr search-weight tuning report

## Fusion weights

The search score fuses three channels:

- **alpha** — semantic (embedding cosine similarity)
- **beta** — lexical (BM25 keyword search)
- **gamma** — name-match (identifier matching)

`score = alpha × semantic + beta × lexical + gamma × name`

| kind       | alpha    | beta     | gamma    |
| ---------- | -------- | -------- | -------- |
| concept    | 0.080605 | 0.025882 | 0.893514 |
| identifier | 0.006381 | 0.101447 | 0.892172 |
| code       | 0.013314 | 0.258091 | 0.728596 |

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

| kind       | metric | current             | recommended        | delta                          | std error | verdict   | n   | pool ceiling |
| ---------- | ------ | ------------------- | ------------------ | ------------------------------ | --------- | --------- | --- | ------------ |
| concept    | MRR    | 0.15636733542824913 | 0.1914363602180861 | 0.03506902478983698 (+22.4%)   | ± 0.0091  | recommend | 591 | 0.7411       |
| identifier | MRR    | 0.529442308324296   | 0.5288454270597127 | -0.0005968812645832378 (-0.1%) | ± 0.0032  | withhold  | 966 | 0.8323       |
| code       | MRR    | 0.5814277447089947  | 0.5914703207671957 | 0.010042576058201025 (+1.7%)   | ± 0.0045  | recommend | 384 | 0.8802       |

## Top-trial spread

The range each weight covers across a study's ten
best-scoring trials, and the MRR those trials span. Wide
weight ranges beside a narrow `mrr_range` mean the
objective cannot separate the weights it is choosing
between, and the single triple above is one point drawn
from a plateau.

| kind       | n_top | alpha_min | alpha_max | beta_min | beta_max | gamma_min | gamma_max | mrr_range |
| ---------- | ----- | --------- | --------- | -------- | -------- | --------- | --------- | --------- |
| concept    | 10    | 0.029752  | 0.144016  | 0.001632 | 0.078753 | 0.777231  | 0.960543  | 0.007076  |
| identifier | 10    | 0.001405  | 0.074446  | 0.101447 | 0.320868 | 0.604686  | 0.892172  | 0.005018  |
| code       | 10    | 0.000169  | 0.038066  | 0.157706 | 0.456875 | 0.526541  | 0.835008  | 0.006982  |

## Impact by dimension

MRR and NDCG@10 under the current (baseline) and recommended
(best) weights: over every query, then per repo, language and
provenance.

| dimension  | value                | baseline MRR | best MRR | delta   | baseline NDCG@10 | best NDCG@10 | delta NDCG@10 |
| ---------- | -------------------- | ------------ | -------- | ------- | ---------------- | ------------ | ------------- |
| **all**    |                      | 0.4261       | 0.4385   | 0.0124  | 0.4736           | 0.4863       | 0.0126        |
| slug       | `anthropics__skills` | 0.489        | 0.4919   | 0.0029  | 0.5476           | 0.5527       | 0.0051        |
| slug       | `astral-sh__uv`      | 0.3849       | 0.3832   | -0.0017 | 0.4259           | 0.4262       | 0.0002        |
| slug       | `badlogic__pi-mono`  | 0.4324       | 0.4642   | 0.0318  | 0.4681           | 0.5015       | 0.0334        |
| slug       | `django__django`     | 0.3605       | 0.3735   | 0.013   | 0.405            | 0.4149       | 0.0099        |
| slug       | `rbtr__rbtr`         | 0.4733       | 0.5076   | 0.0343  | 0.5283           | 0.5598       | 0.0315        |
| language   | `bash`               | 0.5718       | 0.5696   | -0.0022 | 0.6282           | 0.6264       | -0.0018       |
| language   | `css`                | 0.7287       | 0.7481   | 0.0194  | 0.7648           | 0.7797       | 0.0149        |
| language   | `go`                 | 0.3792       | 0.3714   | -0.0078 | 0.439            | 0.4324       | -0.0066       |
| language   | `html`               | 0.3074       | 0.3067   | -0.0007 | 0.3606           | 0.355        | -0.0056       |
| language   | `java`               | 0.3654       | 0.3817   | 0.0163  | 0.4447           | 0.4571       | 0.0124        |
| language   | `javascript`         | 0.4636       | 0.4686   | 0.005   | 0.5042           | 0.5126       | 0.0084        |
| language   | `json`               | 0.1966       | 0.1907   | -0.0058 | 0.2369           | 0.2356       | -0.0013       |
| language   | `markdown`           | 0.3381       | 0.3665   | 0.0284  | 0.3919           | 0.4158       | 0.0239        |
| language   | `plaintext`          | 0.1457       | 0.1551   | 0.0094  | 0.1705           | 0.1926       | 0.0221        |
| language   | `python`             | 0.5177       | 0.5047   | -0.013  | 0.5632           | 0.5534       | -0.0098       |
| language   | `rst`                | 0.2857       | 0.3389   | 0.0532  | 0.3385           | 0.3973       | 0.0588        |
| language   | `ruby`               | 0.4408       | 0.423    | -0.0178 | 0.5158           | 0.5014       | -0.0145       |
| language   | `rust`               | 0.4924       | 0.4846   | -0.0078 | 0.54             | 0.5338       | -0.0062       |
| language   | `sql`                | 0.4988       | 0.4808   | -0.018  | 0.5689           | 0.5456       | -0.0233       |
| language   | `toml`               | 0.1509       | 0.1469   | -0.0039 | 0.1839           | 0.1816       | -0.0024       |
| language   | `typescript`         | 0.5057       | 0.586    | 0.0803  | 0.5527           | 0.6302       | 0.0775        |
| language   | `yaml`               | 0.1159       | 0.1281   | 0.0123  | 0.1479           | 0.1576       | 0.0097        |
| provenance | `body`               | 0.4946       | 0.4949   | 0.0003  | 0.5562           | 0.5552       | -0.001        |
| provenance | `concept`            | 0.1237       | 0.1395   | 0.0157  | 0.1642           | 0.1842       | 0.02          |
| provenance | `docstring`          | 0.5255       | 0.5044   | -0.0211 | 0.5672           | 0.5472       | -0.02         |
| provenance | `name`               | 0.5772       | 0.6326   | 0.0555  | 0.6113           | 0.6647       | 0.0534        |

## Convergence

![Convergence](convergence.png)

## Simplex exploration

![Simplex](simplex.png)

## Recommended config

```toml
[search_weights.concept]
alpha = 0.08060466857048232
beta = 0.02588160607046211
gamma = 0.8935137253590556

[search_weights.code]
alpha = 0.013313614515655065
beta = 0.25809068862497575
gamma = 0.7285956968593692
# [search_weights.identifier]
# alpha = 0.006380839742490381
# beta = 0.101446790465072
# gamma = 0.8921723697924375
```

## Run metadata

- Optuna trials: 50
- queries evaluated: 1941
- elapsed: 8056 s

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
| anthropics__skills | html       | concept    | 11        |
| anthropics__skills | html       | docstring  | 8         |
| anthropics__skills | html       | name       | 10        |
| anthropics__skills | java       | body       | 18        |
| anthropics__skills | java       | concept    | 10        |
| anthropics__skills | java       | name       | 8         |
| anthropics__skills | javascript | body       | 20        |
| anthropics__skills | javascript | concept    | 11        |
| anthropics__skills | javascript | docstring  | 11        |
| anthropics__skills | javascript | name       | 10        |
| anthropics__skills | json       | body       | 12        |
| anthropics__skills | json       | concept    | 10        |
| anthropics__skills | json       | name       | 10        |
| anthropics__skills | markdown   | body       | 10        |
| anthropics__skills | markdown   | concept    | 11        |
| anthropics__skills | markdown   | name       | 10        |
| anthropics__skills | plaintext  | body       | 10        |
| anthropics__skills | plaintext  | concept    | 10        |
| anthropics__skills | python     | body       | 20        |
| anthropics__skills | python     | concept    | 12        |
| anthropics__skills | python     | docstring  | 18        |
| anthropics__skills | python     | name       | 10        |
| anthropics__skills | rst        | body       | 15        |
| anthropics__skills | rst        | concept    | 10        |
| anthropics__skills | rst        | name       | 10        |
| anthropics__skills | ruby       | body       | 23        |
| anthropics__skills | ruby       | concept    | 10        |
| anthropics__skills | ruby       | name       | 3         |
| anthropics__skills | typescript | body       | 21        |
| anthropics__skills | typescript | concept    | 10        |
| anthropics__skills | typescript | docstring  | 12        |
| anthropics__skills | typescript | name       | 10        |
| astral-sh__uv      | bash       | body       | 21        |
| astral-sh__uv      | bash       | concept    | 10        |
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
| astral-sh__uv      | rst        | concept    | 10        |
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
| badlogic__pi-mono  | bash       | concept    | 11        |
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
| badlogic__pi-mono  | markdown   | concept    | 12        |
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
| django__django     | html       | concept    | 12        |
| django__django     | html       | docstring  | 10        |
| django__django     | html       | name       | 10        |
| django__django     | javascript | body       | 20        |
| django__django     | javascript | concept    | 12        |
| django__django     | javascript | docstring  | 14        |
| django__django     | javascript | name       | 10        |
| django__django     | json       | body       | 10        |
| django__django     | json       | concept    | 11        |
| django__django     | json       | name       | 10        |
| django__django     | markdown   | body       | 20        |
| django__django     | markdown   | concept    | 10        |
| django__django     | markdown   | name       | 10        |
| django__django     | plaintext  | body       | 10        |
| django__django     | plaintext  | concept    | 10        |
| django__django     | python     | body       | 21        |
| django__django     | python     | concept    | 10        |
| django__django     | python     | docstring  | 18        |
| django__django     | python     | name       | 10        |
| django__django     | rst        | body       | 20        |
| django__django     | rst        | concept    | 11        |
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
| rbtr__rbtr         | python     | concept    | 11        |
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
