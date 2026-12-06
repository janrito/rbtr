# rbtr search-quality benchmark

Hit@k / MRR / NDCG@10 for queries against the rbtr index. See
`packages/rbtr-eval/README.md` for methodology.

## Run

Reproduce: `cd packages/rbtr-eval && uv run dvc repro`.

| field         | value                                     |
| ------------- | ----------------------------------------- |
| seed          | 0                                         |
| sample target | 10 per (repo, language, kind, provenance) |
| total queries | 4822                                      |
| elapsed       | 91721 s                                   |

## Headline metrics

No-expansion baseline (arm `none`) per repo. The expansion
ablation is in the section below.

| repo                 | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | median rank | not found |
| -------------------- | ---- | ----- | ----- | ------ | ----- | ------- | ----------- | --------- |
| **all repos**        | 4822 | 43.5% | 63.6% | 77.5%  | 0.55  | 0.605   | 1           | 22.5%     |
| `anthropics__skills` | 1215 | 49.3% | 73.7% | 88.4%  | 0.631 | 0.693   | 1           | 11.6%     |
| `astral-sh__uv`      | 1087 | 39.6% | 58.1% | 69.1%  | 0.499 | 0.546   | 1           | 30.9%     |
| `badlogic__pi-mono`  | 865  | 42.4% | 61.3% | 78.2%  | 0.538 | 0.597   | 1           | 21.8%     |
| `django__django`     | 970  | 39.4% | 56.0% | 68.2%  | 0.489 | 0.536   | 1           | 31.8%     |
| `rbtr__rbtr`         | 685  | 46.6% | 67.9% | 83.8%  | 0.59  | 0.65    | 1           | 16.2%     |

## Expansion ablation

MRR / Hit@k for each expansion arm (`none`, `keywords`,
`variants`, `both`) broken down by query kind, aggregated
across all repos. Compare arms within a kind to read the
effect of each channel.

| arm      | query kind   | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 |
| -------- | ------------ | ---- | ----- | ----- | ------ | ----- | ------- |
| both     | **all**      | 4822 | 41.4% | 61.7% | 76.3%  | 0.531 | 0.587   |
| keywords | **all**      | 4822 | 41.8% | 61.8% | 76.4%  | 0.534 | 0.589   |
| none     | **all**      | 4822 | 43.5% | 63.6% | 77.5%  | 0.55  | 0.605   |
| variants | **all**      | 4822 | 43.5% | 63.7% | 77.5%  | 0.55  | 0.605   |
| both     | `code`       | 897  | 56.6% | 77.7% | 86.7%  | 0.68  | 0.726   |
| keywords | `code`       | 897  | 57.2% | 77.9% | 86.7%  | 0.683 | 0.728   |
| none     | `code`       | 897  | 60.8% | 80.4% | 89.7%  | 0.716 | 0.76    |
| variants | `code`       | 897  | 60.5% | 80.3% | 89.9%  | 0.715 | 0.76    |
| both     | `concept`    | 2238 | 28.6% | 49.4% | 69.3%  | 0.413 | 0.48    |
| keywords | `concept`    | 2238 | 29.1% | 49.6% | 69.7%  | 0.417 | 0.485   |
| none     | `concept`    | 2238 | 28.4% | 49.2% | 67.8%  | 0.41  | 0.475   |
| variants | `concept`    | 2238 | 28.5% | 49.3% | 67.6%  | 0.41  | 0.474   |
| both     | `identifier` | 1687 | 50.1% | 69.5% | 79.9%  | 0.608 | 0.655   |
| keywords | `identifier` | 1687 | 50.4% | 69.5% | 79.8%  | 0.608 | 0.655   |
| none     | `identifier` | 1687 | 54.3% | 73.7% | 83.9%  | 0.648 | 0.695   |
| variants | `identifier` | 1687 | 54.2% | 73.9% | 84.1%  | 0.649 | 0.696   |

![MRR by repo](mrr_by_repo.png)

## Per-kind breakdown

Retrieval quality for each target chunk kind (`symbol_kind`),
aggregated across repos, languages and provenances.

| symbol_kind     | n   | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | not found |
| --------------- | --- | ----- | ----- | ------ | ----- | ------- | --------- |
| `class`         | 657 | 66.7% | 85.4% | 93.6%  | 0.768 | 0.81    | 6.4%      |
| `function`      | 620 | 66.0% | 85.6% | 94.7%  | 0.764 | 0.809   | 5.3%      |
| `variable`      | 766 | 51.7% | 72.5% | 88.0%  | 0.639 | 0.698   | 12.0%     |
| `method`        | 439 | 43.5% | 72.2% | 91.3%  | 0.601 | 0.677   | 8.7%      |
| `comment`       | 448 | 33.3% | 57.6% | 74.1%  | 0.471 | 0.536   | 25.9%     |
| `raw_chunk`     | 60  | 31.7% | 50.0% | 60.0%  | 0.41  | 0.456   | 40.0%     |
| `fragment`      | 582 | 28.5% | 49.0% | 66.2%  | 0.407 | 0.469   | 33.8%     |
| `statement`     | 291 | 24.4% | 52.6% | 70.4%  | 0.401 | 0.475   | 29.6%     |
| `doc_section`   | 556 | 30.6% | 43.9% | 55.6%  | 0.386 | 0.427   | 44.4%     |
| `test_function` | 60  | 16.7% | 35.0% | 75.0%  | 0.322 | 0.423   | 25.0%     |
| `config_key`    | 343 | 22.7% | 32.4% | 43.1%  | 0.287 | 0.321   | 56.9%     |

![MRR by target kind](mrr_by_kind.png)

## Target × request shape

MRR for each target kind sliced by request shape (`query_kind`) —
which kinds search finds well, and via which kind of query.

| symbol_kind     | concept | identifier | code  |
| --------------- | ------- | ---------- | ----- |
| `class`         | 0.645   | 0.84       | 0.873 |
| `comment`       | 0.386   | 0.578      | 0.455 |
| `config_key`    | 0.162   | 0.373      | 0.552 |
| `doc_section`   | 0.197   | 0.582      | 0.651 |
| `fragment`      | 0.293   | 0.558      | 0.516 |
| `function`      | 0.651   | 0.786      | 0.939 |
| `method`        | 0.486   | 0.586      | 0.849 |
| `raw_chunk`     | 0.331   | 0.625      | 0.402 |
| `statement`     | 0.311   | 0.47       | 0.513 |
| `test_function` | 0.224   | 0.264      | 0.463 |
| `variable`      | 0.506   | 0.707      | 0.839 |

## Search latency

| repo                 | search P50 | search P95 |
| -------------------- | ---------- | ---------- |
| **all repos**        | 4032 ms    | 9037 ms    |
| `anthropics__skills` | 3750 ms    | 9158 ms    |
| `astral-sh__uv`      | 4918 ms    | 10316 ms   |
| `badlogic__pi-mono`  | 3825 ms    | 8187 ms    |
| `django__django`     | 4207 ms    | 7967 ms    |
| `rbtr__rbtr`         | 3751 ms    | 8416 ms    |

## Per-language breakdown

Aggregated across all repos for each language present in the sample.

| language     | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | median rank | not found |
| ------------ | ---- | ----- | ----- | ------ | ----- | ------- | ----------- | --------- |
| `bash`       | 478  | 54.8% | 72.4% | 83.7%  | 0.647 | 0.693   | 1           | 16.3%     |
| `css`        | 364  | 58.5% | 76.4% | 91.2%  | 0.694 | 0.747   | 1           | 8.8%      |
| `go`         | 47   | 31.9% | 66.0% | 85.1%  | 0.503 | 0.588   | 2           | 14.9%     |
| `html`       | 187  | 28.3% | 43.3% | 59.4%  | 0.384 | 0.435   | 2           | 40.6%     |
| `java`       | 62   | 29.0% | 69.4% | 87.1%  | 0.51  | 0.599   | 2           | 12.9%     |
| `javascript` | 567  | 53.1% | 76.9% | 86.1%  | 0.655 | 0.706   | 1           | 13.9%     |
| `json`       | 230  | 19.6% | 30.0% | 41.7%  | 0.256 | 0.294   | 2           | 58.3%     |
| `markdown`   | 285  | 33.0% | 47.4% | 61.1%  | 0.418 | 0.464   | 1           | 38.9%     |
| `plaintext`  | 60   | 31.7% | 50.0% | 60.0%  | 0.41  | 0.456   | 1           | 40.0%     |
| `python`     | 1085 | 48.3% | 70.9% | 84.7%  | 0.612 | 0.669   | 1           | 15.3%     |
| `rst`        | 144  | 27.8% | 37.5% | 47.9%  | 0.337 | 0.371   | 1           | 52.1%     |
| `ruby`       | 49   | 44.9% | 67.3% | 91.8%  | 0.589 | 0.667   | 2           | 8.2%      |
| `rust`       | 265  | 40.0% | 61.9% | 75.8%  | 0.523 | 0.581   | 1           | 24.2%     |
| `sql`        | 86   | 43.0% | 65.1% | 82.6%  | 0.552 | 0.618   | 1           | 17.4%     |
| `toml`       | 92   | 29.3% | 40.2% | 44.6%  | 0.351 | 0.375   | 1           | 55.4%     |
| `typescript` | 720  | 41.4% | 65.3% | 84.9%  | 0.556 | 0.626   | 2           | 15.1%     |
| `yaml`       | 101  | 22.8% | 33.7% | 48.5%  | 0.304 | 0.347   | 2           | 51.5%     |

## Per-provenance breakdown

Aggregated across all repos and languages for each provenance.

| provenance  | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | median rank | not found |
| ----------- | ---- | ----- | ----- | ------ | ----- | ------- | ----------- | --------- |
| `body`      | 1422 | 57.5% | 78.6% | 88.2%  | 0.689 | 0.736   | 1           | 11.8%     |
| `concept`   | 2126 | 27.9% | 48.8% | 67.2%  | 0.405 | 0.469   | 2           | 32.8%     |
| `docstring` | 512  | 58.6% | 78.9% | 86.1%  | 0.693 | 0.735   | 1           | 13.9%     |
| `name`      | 762  | 50.5% | 66.5% | 80.4%  | 0.601 | 0.65    | 1           | 19.6%     |

![MRR by provenance](mrr_by_provenance.png)

## Truncation impact

MRR breakdown by whether the target chunk's embedding was truncated
to fit the context window.

| embedding | n     | MRR   |
| --------- | ----- | ----- |
| full      | 19088 | 70.4% |
| truncated | 200   | 59.6% |
