# rbtr search-quality benchmark

Hit@k / MRR / NDCG@10 for queries against the rbtr index. See
`packages/rbtr-eval/README.md` for methodology.

## Run

Reproduce: `cd packages/rbtr-eval && uv run dvc repro`.

| field         | value                                     |
| ------------- | ----------------------------------------- |
| seed          | 0                                         |
| sample target | 10 per (repo, language, kind, provenance) |
| total queries | 4820                                      |
| elapsed       | 85941 s                                   |

## Headline metrics

No-expansion baseline (arm `none`) per repo. The expansion
ablation is in the section below.

| repo                 | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | median rank | not found |
| -------------------- | ---- | ----- | ----- | ------ | ----- | ------- | ----------- | --------- |
| **all repos**        | 4820 | 44.0% | 63.5% | 77.5%  | 0.553 | 0.607   | 1           | 22.5%     |
| `anthropics__skills` | 1215 | 47.2% | 72.2% | 86.3%  | 0.611 | 0.672   | 1           | 13.7%     |
| `astral-sh__uv`      | 1086 | 41.9% | 59.1% | 70.4%  | 0.517 | 0.563   | 1           | 29.6%     |
| `badlogic__pi-mono`  | 866  | 43.6% | 60.2% | 77.4%  | 0.54  | 0.596   | 1           | 22.6%     |
| `django__django`     | 968  | 40.2% | 55.7% | 69.0%  | 0.496 | 0.543   | 1           | 31.0%     |
| `rbtr__rbtr`         | 685  | 47.2% | 70.4% | 85.0%  | 0.603 | 0.663   | 1           | 15.0%     |

## Expansion ablation

MRR / Hit@k for each expansion arm (`none`, `keywords`,
`variants`, `both`) broken down by query kind, aggregated
across all repos. Compare arms within a kind to read the
effect of each channel.

| arm      | query kind   | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 |
| -------- | ------------ | ---- | ----- | ----- | ------ | ----- | ------- |
| both     | **all**      | 4820 | 42.1% | 61.5% | 75.4%  | 0.533 | 0.587   |
| keywords | **all**      | 4820 | 42.3% | 61.8% | 75.9%  | 0.536 | 0.59    |
| none     | **all**      | 4820 | 44.0% | 63.5% | 77.5%  | 0.553 | 0.607   |
| variants | **all**      | 4820 | 43.7% | 63.3% | 76.8%  | 0.549 | 0.602   |
| both     | `code`       | 897  | 56.1% | 76.8% | 85.3%  | 0.673 | 0.718   |
| keywords | `code`       | 897  | 57.0% | 77.9% | 85.4%  | 0.68  | 0.723   |
| none     | `code`       | 897  | 60.6% | 80.4% | 89.1%  | 0.714 | 0.758   |
| variants | `code`       | 897  | 59.4% | 79.7% | 89.1%  | 0.706 | 0.752   |
| both     | `concept`    | 2240 | 27.4% | 48.3% | 67.9%  | 0.4   | 0.467   |
| keywords | `concept`    | 2240 | 27.5% | 48.4% | 68.6%  | 0.402 | 0.47    |
| none     | `concept`    | 2240 | 27.3% | 48.1% | 67.4%  | 0.399 | 0.465   |
| variants | `concept`    | 2240 | 27.1% | 47.9% | 66.3%  | 0.394 | 0.459   |
| both     | `identifier` | 1683 | 54.1% | 70.9% | 80.3%  | 0.636 | 0.677   |
| keywords | `identifier` | 1683 | 54.2% | 71.2% | 80.5%  | 0.637 | 0.678   |
| none     | `identifier` | 1683 | 57.3% | 75.0% | 84.7%  | 0.672 | 0.715   |
| variants | `identifier` | 1683 | 57.3% | 75.0% | 84.3%  | 0.672 | 0.714   |

![MRR by repo](mrr_by_repo.png)

## Per-kind breakdown

Retrieval quality for each target chunk kind (`symbol_kind`),
aggregated across repos, languages and provenances.

| symbol_kind     | n   | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | not found |
| --------------- | --- | ----- | ----- | ------ | ----- | ------- | --------- |
| `class`         | 659 | 68.1% | 86.9% | 93.3%  | 0.778 | 0.817   | 6.7%      |
| `function`      | 619 | 65.1% | 85.0% | 93.7%  | 0.759 | 0.803   | 6.3%      |
| `method`        | 440 | 51.8% | 75.5% | 93.2%  | 0.656 | 0.723   | 6.8%      |
| `variable`      | 765 | 53.9% | 73.1% | 87.7%  | 0.652 | 0.706   | 12.3%     |
| `doc_section`   | 554 | 44.4% | 63.0% | 75.3%  | 0.55  | 0.599   | 24.7%     |
| `comment`       | 448 | 26.6% | 50.2% | 67.6%  | 0.403 | 0.469   | 32.4%     |
| `test_function` | 60  | 20.0% | 40.0% | 78.3%  | 0.351 | 0.453   | 21.7%     |
| `raw_chunk`     | 60  | 25.0% | 40.0% | 50.0%  | 0.339 | 0.378   | 50.0%     |
| `fragment`      | 582 | 20.6% | 39.5% | 56.4%  | 0.321 | 0.379   | 43.6%     |
| `statement`     | 291 | 14.4% | 40.5% | 65.6%  | 0.304 | 0.389   | 34.4%     |
| `config_key`    | 342 | 21.3% | 29.5% | 41.5%  | 0.272 | 0.306   | 58.5%     |

![MRR by target kind](mrr_by_kind.png)

## Target × request shape

MRR for each target kind sliced by request shape (`query_kind`) —
which kinds search finds well, and via which kind of query.

| symbol_kind     | concept | identifier | code  |
| --------------- | ------- | ---------- | ----- |
| `class`         | 0.673   | 0.838      | 0.871 |
| `comment`       | 0.312   | 0.515      | 0.408 |
| `config_key`    | 0.141   | 0.349      | 0.605 |
| `doc_section`   | 0.441   | 0.687      | 0.672 |
| `fragment`      | 0.18    | 0.446      | 0.493 |
| `function`      | 0.622   | 0.799      | 0.941 |
| `method`        | 0.473   | 0.733      | 0.869 |
| `raw_chunk`     | 0.251   | 0.569      | 0.335 |
| `statement`     | 0.214   | 0.305      | 0.474 |
| `test_function` | 0.238   | 0.264      | 0.516 |
| `variable`      | 0.433   | 0.803      | 0.856 |

## Search latency

| repo                 | search P50 | search P95 |
| -------------------- | ---------- | ---------- |
| **all repos**        | 3992 ms    | 8157 ms    |
| `anthropics__skills` | 3964 ms    | 8411 ms    |
| `astral-sh__uv`      | 4275 ms    | 9138 ms    |
| `badlogic__pi-mono`  | 3742 ms    | 7136 ms    |
| `django__django`     | 4009 ms    | 8110 ms    |
| `rbtr__rbtr`         | 3795 ms    | 7350 ms    |

## Per-language breakdown

Aggregated across all repos for each language present in the sample.

| language     | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | median rank | not found |
| ------------ | ---- | ----- | ----- | ------ | ----- | ------- | ----------- | --------- |
| `bash`       | 476  | 58.2% | 78.2% | 89.9%  | 0.694 | 0.745   | 1           | 10.1%     |
| `css`        | 364  | 67.3% | 82.4% | 93.1%  | 0.76  | 0.802   | 1           | 6.9%      |
| `go`         | 47   | 21.3% | 51.1% | 70.2%  | 0.388 | 0.465   | 2           | 29.8%     |
| `html`       | 186  | 30.1% | 46.2% | 60.8%  | 0.402 | 0.452   | 2           | 39.2%     |
| `java`       | 62   | 29.0% | 61.3% | 80.6%  | 0.471 | 0.552   | 2           | 19.4%     |
| `javascript` | 568  | 47.5% | 70.6% | 82.2%  | 0.601 | 0.655   | 1           | 17.8%     |
| `json`       | 229  | 18.3% | 27.9% | 41.0%  | 0.249 | 0.287   | 2           | 59.0%     |
| `markdown`   | 284  | 36.6% | 56.7% | 70.1%  | 0.48  | 0.534   | 1           | 29.9%     |
| `plaintext`  | 60   | 25.0% | 40.0% | 50.0%  | 0.339 | 0.378   | 1           | 50.0%     |
| `python`     | 1087 | 49.0% | 69.9% | 83.9%  | 0.61  | 0.666   | 1           | 16.1%     |
| `rst`        | 144  | 29.9% | 42.4% | 59.0%  | 0.383 | 0.432   | 1           | 41.0%     |
| `ruby`       | 49   | 36.7% | 59.2% | 81.6%  | 0.51  | 0.583   | 2           | 18.4%     |
| `rust`       | 265  | 41.5% | 63.8% | 77.4%  | 0.538 | 0.595   | 1           | 22.6%     |
| `sql`        | 86   | 40.7% | 59.3% | 82.6%  | 0.529 | 0.6     | 2           | 17.4%     |
| `toml`       | 92   | 26.1% | 33.7% | 37.0%  | 0.303 | 0.32    | 1           | 63.0%     |
| `typescript` | 720  | 42.1% | 63.9% | 81.7%  | 0.55  | 0.614   | 1           | 18.3%     |
| `yaml`       | 101  | 15.8% | 29.7% | 45.5%  | 0.252 | 0.3     | 2           | 54.5%     |

## Per-provenance breakdown

Aggregated across all repos and languages for each provenance.

| provenance  | n    | Hit@1 | Hit@3 | Hit@10 | MRR   | NDCG@10 | median rank | not found |
| ----------- | ---- | ----- | ----- | ------ | ----- | ------- | ----------- | --------- |
| `body`      | 1422 | 55.7% | 77.1% | 87.6%  | 0.675 | 0.725   | 1           | 12.4%     |
| `concept`   | 2124 | 26.7% | 47.3% | 66.5%  | 0.392 | 0.457   | 2           | 33.5%     |
| `docstring` | 512  | 54.9% | 76.2% | 83.4%  | 0.662 | 0.705   | 1           | 16.6%     |
| `name`      | 762  | 62.9% | 74.8% | 85.0%  | 0.7   | 0.736   | 1           | 15.0%     |

![MRR by provenance](mrr_by_provenance.png)

## Truncation impact

MRR breakdown by whether the target chunk's embedding was truncated
to fit the context window.

| embedding | n     | MRR   |
| --------- | ----- | ----- |
| full      | 19080 | 71.1% |
| truncated | 200   | 64.7% |
