# Reranker tuning report

## Parameters

- **`reranker_pool`** — how many fusion candidates enter
  the cross-encoder reranker. Larger pools give the
  reranker more candidates to promote but cost more
  latency.
- **`reranker_blend_weight`** — blend between fusion and
  reranker scores: `score = w * fusion + (1 - w) * reranker`.
  `0.0` = pure reranker, `1.0` = pure fusion (no reranking
  effect).

## Grid results

| pool | blend | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % | hit@10 % | miss % | p50 ms | p95 ms |
| ---- | ----- | --------- | ------ | ------- | ------- | ------- | -------- | ------ | ------ | ------ |
| 80   | 0.25  | 785       | 0.598  | 0.6477  | 49.6    | 67.3    | 80.4     | 19.6   | 8708   | 14527  |
| 50   | 0.25  | 785       | 0.5952 | 0.6412  | 49.8    | 67.0    | 78.5     | 21.5   | 6045   | 11063  |
| 80   | 0.5   | 785       | 0.5802 | 0.6314  | 48.3    | 64.3    | 79.4     | 20.6   | 8708   | 14527  |
| 50   | 0.5   | 785       | 0.5778 | 0.6272  | 48.3    | 64.2    | 78.3     | 21.7   | 6045   | 11063  |
| 80   | 0.0   | 785       | 0.575  | 0.6288  | 46.0    | 66.0    | 79.6     | 20.4   | 8708   | 14527  |
| 50   | 0.0   | 785       | 0.5723 | 0.6234  | 46.1    | 65.9    | 78.2     | 21.8   | 6045   | 11063  |
| 20   | 0.25  | 785       | 0.5531 | 0.59    | 47.0    | 61.8    | 70.4     | 29.6   | 2742   | 5095   |
| 20   | 0.5   | 785       | 0.5463 | 0.5843  | 46.5    | 61.0    | 70.2     | 29.8   | 2742   | 5095   |
| 50   | 0.75  | 785       | 0.5391 | 0.5884  | 44.6    | 59.4    | 74.5     | 25.5   | 6045   | 11063  |
| 80   | 0.75  | 785       | 0.5379 | 0.5866  | 44.6    | 59.1    | 74.1     | 25.9   | 8708   | 14527  |
| 20   | 0.0   | 785       | 0.5298 | 0.5713  | 43.6    | 60.5    | 69.9     | 30.1   | 2742   | 5095   |
| 20   | 0.75  | 785       | 0.5247 | 0.5663  | 44.2    | 57.7    | 69.7     | 30.3   | 2742   | 5095   |
| 20   | 1.0   | 785       | 0.4543 | 0.4979  | 37.2    | 50.7    | 63.7     | 36.3   | 2742   | 5095   |
| 50   | 1.0   | 785       | 0.4543 | 0.4979  | 37.2    | 50.7    | 63.7     | 36.3   | 6045   | 11063  |
| 80   | 1.0   | 785       | 0.4543 | 0.4979  | 37.2    | 50.7    | 63.7     | 36.3   | 8708   | 14527  |

## Per-provenance breakdown

| provenance | pool | blend | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % |
| ---------- | ---- | ----- | --------- | ------ | ------- | ------- | ------- |
| body       | 50   | 0.25  | 230       | 0.7223 | 0.7677  | 61.7    | 81.7    |
| body       | 80   | 0.25  | 230       | 0.7173 | 0.765   | 60.9    | 81.3    |
| body       | 50   | 0.5   | 230       | 0.7165 | 0.7631  | 61.7    | 78.7    |
| body       | 80   | 0.5   | 230       | 0.7156 | 0.7633  | 61.7    | 78.3    |
| body       | 20   | 0.25  | 230       | 0.7002 | 0.7427  | 60.0    | 78.7    |
| body       | 20   | 0.5   | 230       | 0.6982 | 0.7401  | 60.4    | 77.4    |
| body       | 50   | 0.75  | 230       | 0.6979 | 0.7479  | 59.6    | 77.8    |
| body       | 80   | 0.75  | 230       | 0.697  | 0.748   | 59.6    | 77.4    |
| body       | 20   | 0.75  | 230       | 0.6855 | 0.7293  | 59.1    | 77.0    |
| body       | 50   | 0.0   | 230       | 0.6414 | 0.7025  | 50.4    | 76.1    |
| body       | 20   | 0.0   | 230       | 0.6372 | 0.6951  | 50.4    | 74.8    |
| body       | 80   | 0.0   | 230       | 0.6293 | 0.6924  | 48.7    | 74.8    |
| body       | 20   | 1.0   | 230       | 0.588  | 0.6371  | 49.1    | 66.5    |
| body       | 50   | 1.0   | 230       | 0.5879 | 0.637   | 49.1    | 66.5    |
| body       | 80   | 1.0   | 230       | 0.5879 | 0.637   | 49.1    | 66.5    |
| concept    | 80   | 0.0   | 230       | 0.4599 | 0.5178  | 34.8    | 52.2    |
| concept    | 50   | 0.0   | 230       | 0.4292 | 0.4788  | 33.0    | 49.1    |
| concept    | 80   | 0.25  | 230       | 0.3632 | 0.4322  | 23.9    | 43.9    |
| concept    | 50   | 0.25  | 230       | 0.3433 | 0.4029  | 23.0    | 42.2    |
| concept    | 20   | 0.0   | 230       | 0.3362 | 0.3603  | 28.3    | 37.4    |
| concept    | 80   | 0.5   | 230       | 0.3151 | 0.3868  | 19.6    | 38.7    |
| concept    | 50   | 0.5   | 230       | 0.3053 | 0.3711  | 19.6    | 37.4    |
| concept    | 20   | 0.25  | 230       | 0.2743 | 0.3145  | 18.7    | 34.3    |
| concept    | 20   | 0.5   | 230       | 0.2576 | 0.3006  | 17.4    | 32.2    |
| concept    | 50   | 0.75  | 230       | 0.2236 | 0.2826  | 13.0    | 26.1    |
| concept    | 80   | 0.75  | 230       | 0.2231 | 0.2812  | 13.0    | 26.1    |
| concept    | 20   | 0.75  | 230       | 0.2123 | 0.2629  | 13.0    | 24.3    |
| concept    | 20   | 1.0   | 230       | 0.154  | 0.1981  | 8.7     | 18.7    |
| concept    | 50   | 1.0   | 230       | 0.154  | 0.1981  | 8.7     | 18.7    |
| concept    | 80   | 1.0   | 230       | 0.154  | 0.1981  | 8.7     | 18.7    |
| docstring  | 50   | 0.0   | 125       | 0.7637 | 0.8028  | 65.6    | 85.6    |
| docstring  | 80   | 0.0   | 125       | 0.757  | 0.7978  | 64.8    | 85.6    |
| docstring  | 50   | 0.25  | 125       | 0.7557 | 0.8006  | 64.8    | 84.0    |
| docstring  | 80   | 0.25  | 125       | 0.7557 | 0.8006  | 64.8    | 84.0    |
| docstring  | 50   | 0.5   | 125       | 0.7312 | 0.7795  | 62.4    | 80.8    |
| docstring  | 80   | 0.5   | 125       | 0.7312 | 0.7795  | 62.4    | 80.8    |
| docstring  | 50   | 0.75  | 125       | 0.6861 | 0.7407  | 57.6    | 73.6    |
| docstring  | 80   | 0.75  | 125       | 0.6861 | 0.7407  | 57.6    | 73.6    |
| docstring  | 20   | 0.25  | 125       | 0.6856 | 0.7203  | 60.0    | 75.2    |
| docstring  | 20   | 0.0   | 125       | 0.6817 | 0.7175  | 58.4    | 77.6    |
| docstring  | 20   | 0.5   | 125       | 0.6673 | 0.7061  | 57.6    | 73.6    |
| docstring  | 20   | 0.75  | 125       | 0.645  | 0.6886  | 55.2    | 68.8    |
| docstring  | 20   | 1.0   | 125       | 0.5376 | 0.5888  | 44.0    | 58.4    |
| docstring  | 50   | 1.0   | 125       | 0.5376 | 0.5888  | 44.0    | 58.4    |
| docstring  | 80   | 1.0   | 125       | 0.5376 | 0.5888  | 44.0    | 58.4    |
| name       | 50   | 0.25  | 200       | 0.6384 | 0.67    | 57.5    | 68.0    |
| name       | 50   | 0.5   | 200       | 0.6359 | 0.6701  | 57.0    | 68.0    |
| name       | 80   | 0.5   | 200       | 0.6349 | 0.6682  | 57.0    | 67.5    |
| name       | 80   | 0.25  | 200       | 0.6322 | 0.6652  | 56.5    | 67.5    |
| name       | 20   | 0.5   | 200       | 0.6282 | 0.6551  | 57.0    | 67.5    |
| name       | 50   | 0.75  | 200       | 0.6273 | 0.6615  | 55.5    | 67.5    |
| name       | 80   | 0.75  | 200       | 0.6244 | 0.6559  | 55.5    | 67.0    |
| name       | 20   | 0.75  | 200       | 0.6241 | 0.6511  | 56.0    | 67.0    |
| name       | 20   | 0.25  | 200       | 0.6216 | 0.6498  | 56.5    | 65.5    |
| name       | 20   | 1.0   | 200       | 0.5939 | 0.6259  | 52.0    | 64.5    |
| name       | 50   | 1.0   | 200       | 0.5939 | 0.6259  | 52.0    | 64.5    |
| name       | 80   | 1.0   | 200       | 0.5939 | 0.6259  | 52.0    | 64.5    |
| name       | 50   | 0.0   | 200       | 0.538  | 0.5864  | 44.0    | 61.0    |
| name       | 20   | 0.0   | 200       | 0.5341 | 0.5801  | 44.0    | 60.0    |
| name       | 80   | 0.0   | 200       | 0.5311 | 0.5777  | 44.0    | 59.5    |

## Per-kind breakdown

| kind       | pool | blend | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % | p50 ms |
| ---------- | ---- | ----- | --------- | ------ | ------- | ------- | ------- | ------ |
| code       | 50   | 0.25  | 135       | 0.7591 | 0.7906  | 68.9    | 80.7    | 6399   |
| code       | 80   | 0.25  | 135       | 0.7507 | 0.7859  | 67.4    | 80.0    | 9349   |
| code       | 50   | 0.5   | 135       | 0.7475 | 0.7799  | 68.1    | 78.5    | 6399   |
| code       | 80   | 0.5   | 135       | 0.7471 | 0.7812  | 68.1    | 77.8    | 9349   |
| code       | 20   | 0.25  | 135       | 0.7329 | 0.7639  | 65.9    | 78.5    | 2892   |
| code       | 20   | 0.5   | 135       | 0.7318 | 0.7612  | 66.7    | 77.8    | 2892   |
| code       | 50   | 0.75  | 135       | 0.7307 | 0.7671  | 65.9    | 77.8    | 6399   |
| code       | 80   | 0.75  | 135       | 0.7291 | 0.7674  | 65.9    | 77.0    | 9349   |
| code       | 20   | 0.75  | 135       | 0.724  | 0.7552  | 65.9    | 77.8    | 2892   |
| code       | 50   | 0.0   | 135       | 0.6573 | 0.7142  | 52.6    | 77.0    | 6399   |
| code       | 20   | 0.0   | 135       | 0.6558 | 0.7061  | 53.3    | 77.0    | 2892   |
| code       | 20   | 1.0   | 135       | 0.6484 | 0.685   | 57.8    | 69.6    | 2892   |
| code       | 50   | 1.0   | 135       | 0.6484 | 0.685   | 57.8    | 69.6    | 6399   |
| code       | 80   | 1.0   | 135       | 0.6484 | 0.685   | 57.8    | 69.6    | 9349   |
| code       | 80   | 0.0   | 135       | 0.6466 | 0.7045  | 51.1    | 76.3    | 9349   |
| concept    | 80   | 0.0   | 269       | 0.4604 | 0.519   | 34.6    | 52.0    | 9142   |
| concept    | 50   | 0.0   | 269       | 0.4345 | 0.4859  | 33.1    | 49.8    | 6248   |
| concept    | 80   | 0.25  | 269       | 0.3743 | 0.4439  | 24.9    | 45.4    | 9142   |
| concept    | 50   | 0.25  | 269       | 0.3577 | 0.4192  | 24.2    | 44.2    | 6248   |
| concept    | 20   | 0.0   | 269       | 0.3472 | 0.3759  | 28.3    | 39.0    | 2769   |
| concept    | 80   | 0.5   | 269       | 0.3296 | 0.4015  | 20.8    | 40.1    | 9142   |
| concept    | 50   | 0.5   | 269       | 0.3216 | 0.3884  | 20.8    | 39.4    | 6248   |
| concept    | 20   | 0.25  | 269       | 0.2942 | 0.3366  | 20.4    | 36.4    | 2769   |
| concept    | 20   | 0.5   | 269       | 0.2777 | 0.323   | 19.0    | 34.2    | 2769   |
| concept    | 50   | 0.75  | 269       | 0.2433 | 0.3062  | 14.1    | 28.6    | 6248   |
| concept    | 80   | 0.75  | 269       | 0.241  | 0.3018  | 14.1    | 28.3    | 9142   |
| concept    | 20   | 0.75  | 269       | 0.2306 | 0.2836  | 14.1    | 26.8    | 2769   |
| concept    | 20   | 1.0   | 269       | 0.1669 | 0.2148  | 9.3     | 20.8    | 2769   |
| concept    | 50   | 1.0   | 269       | 0.1669 | 0.2148  | 9.3     | 20.8    | 6248   |
| concept    | 80   | 1.0   | 269       | 0.1669 | 0.2148  | 9.3     | 20.8    | 9142   |
| identifier | 50   | 0.25  | 381       | 0.7048 | 0.745   | 61.2    | 78.2    | 5747   |
| identifier | 80   | 0.25  | 381       | 0.7018 | 0.7427  | 60.6    | 78.2    | 7883   |
| identifier | 50   | 0.5   | 381       | 0.6986 | 0.7417  | 60.6    | 76.6    | 5747   |
| identifier | 80   | 0.5   | 381       | 0.6979 | 0.7406  | 60.6    | 76.6    | 7883   |
| identifier | 50   | 0.75  | 381       | 0.68   | 0.7243  | 58.5    | 74.5    | 5747   |
| identifier | 80   | 0.75  | 381       | 0.6798 | 0.7236  | 58.5    | 74.5    | 7883   |
| identifier | 20   | 0.25  | 381       | 0.6721 | 0.7073  | 59.1    | 73.8    | 2658   |
| identifier | 20   | 0.5   | 381       | 0.6703 | 0.706   | 58.8    | 74.0    | 2658   |
| identifier | 20   | 0.75  | 381       | 0.6618 | 0.6989  | 57.7    | 72.4    | 2658   |
| identifier | 50   | 0.0   | 381       | 0.6395 | 0.6882  | 53.0    | 73.2    | 5747   |
| identifier | 80   | 0.0   | 381       | 0.6305 | 0.6796  | 52.2    | 72.2    | 7883   |
| identifier | 20   | 0.0   | 381       | 0.6142 | 0.6615  | 50.9    | 69.8    | 2658   |
| identifier | 20   | 1.0   | 381       | 0.5885 | 0.6315  | 49.6    | 65.1    | 2658   |
| identifier | 50   | 1.0   | 381       | 0.5885 | 0.6315  | 49.6    | 65.1    | 5747   |
| identifier | 80   | 1.0   | 381       | 0.5885 | 0.6315  | 49.6    | 65.1    | 7883   |

## Latency-aware selection

MRR rises with pool size, but so does latency (p50 is a function of
pool only). For each kind and overall, the cheapest (smallest-pool)
config whose MRR is within a tolerance of that scope's best, and the
MRR given up for it. Choose a pool per your latency budget; the config
is applied manually.

| kind       | tol % | pool | blend | MRR    | p50 ms | MRR vs best |
| ---------- | ----- | ---- | ----- | ------ | ------ | ----------- |
| code       | 0.5   | 50   | 0.25  | 0.7591 | 6399   | 0.0         |
| code       | 1.0   | 50   | 0.25  | 0.7591 | 6399   | 0.0         |
| code       | 2.0   | 50   | 0.25  | 0.7591 | 6399   | 0.0         |
| code       | 3.0   | 50   | 0.25  | 0.7591 | 6399   | 0.0         |
| code       | 5.0   | 20   | 0.25  | 0.7329 | 2892   | 0.0262      |
| concept    | 0.5   | 80   | 0.0   | 0.4604 | 9142   | 0.0         |
| concept    | 1.0   | 80   | 0.0   | 0.4604 | 9142   | 0.0         |
| concept    | 2.0   | 80   | 0.0   | 0.4604 | 9142   | 0.0         |
| concept    | 3.0   | 80   | 0.0   | 0.4604 | 9142   | 0.0         |
| concept    | 5.0   | 80   | 0.0   | 0.4604 | 9142   | 0.0         |
| identifier | 0.5   | 50   | 0.25  | 0.7048 | 5747   | 0.0         |
| identifier | 1.0   | 50   | 0.25  | 0.7048 | 5747   | 0.0         |
| identifier | 2.0   | 50   | 0.25  | 0.7048 | 5747   | 0.0         |
| identifier | 3.0   | 50   | 0.25  | 0.7048 | 5747   | 0.0         |
| identifier | 5.0   | 20   | 0.25  | 0.6721 | 2658   | 0.0327      |
| all        | 0.5   | 50   | 0.25  | 0.5952 | 6045   | 0.0028      |
| all        | 1.0   | 50   | 0.25  | 0.5952 | 6045   | 0.0028      |
| all        | 2.0   | 50   | 0.25  | 0.5952 | 6045   | 0.0028      |
| all        | 3.0   | 50   | 0.25  | 0.5952 | 6045   | 0.0028      |
| all        | 5.0   | 50   | 0.25  | 0.5952 | 6045   | 0.0028      |

## Per-slug breakdown (highest-MRR config: pool 80, blend 0.25)

| slug               | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % |
| ------------------ | --------- | ------ | ------- | ------- | ------- |
| anthropics__skills | 216       | 0.6394 | 0.6898  | 53.2    | 71.8    |
| astral-sh__uv      | 185       | 0.56   | 0.6118  | 44.9    | 64.9    |
| badlogic__pi-mono  | 110       | 0.5985 | 0.6575  | 49.1    | 67.3    |
| django__django     | 171       | 0.556  | 0.5951  | 48.5    | 59.6    |
| rbtr__rbtr         | 103       | 0.6483 | 0.7008  | 52.4    | 74.8    |

## Per-language breakdown (highest-MRR config: pool 80, blend 0.25)

| language   | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % |
| ---------- | --------- | ------ | ------- | ------- | ------- |
| bash       | 93        | 0.7603 | 0.8026  | 67.7    | 80.6    |
| css        | 80        | 0.8073 | 0.8412  | 73.8    | 85.0    |
| go         | 13        | 0.4274 | 0.5097  | 23.1    | 61.5    |
| html       | 50        | 0.4715 | 0.5267  | 36.0    | 50.0    |
| java       | 15        | 0.5889 | 0.6262  | 46.7    | 73.3    |
| javascript | 60        | 0.7163 | 0.7704  | 58.3    | 83.3    |
| json       | 75        | 0.3048 | 0.3521  | 22.7    | 34.7    |
| markdown   | 75        | 0.5597 | 0.615   | 44.0    | 65.3    |
| plaintext  | 30        | 0.4317 | 0.4895  | 30.0    | 53.3    |
| python     | 80        | 0.7658 | 0.8078  | 67.5    | 85.0    |
| rst        | 45        | 0.4172 | 0.4596  | 35.6    | 44.4    |
| ruby       | 13        | 0.4918 | 0.5405  | 38.5    | 53.8    |
| rust       | 20        | 0.6222 | 0.7021  | 45.0    | 75.0    |
| sql        | 20        | 0.6262 | 0.7032  | 50.0    | 70.0    |
| toml       | 20        | 0.3944 | 0.4301  | 35.0    | 45.0    |
| typescript | 60        | 0.7261 | 0.7741  | 60.0    | 85.0    |
| yaml       | 36        | 0.3481 | 0.4235  | 22.2    | 44.4    |

## Run metadata

| field             | value   |
| ----------------- | ------- |
| queries evaluated | 785     |
| configs evaluated | 15      |
| elapsed           | 14557 s |

## Sample distribution

| slug               | language   | provenance | n_queries |
| ------------------ | ---------- | ---------- | --------- |
| anthropics__skills | bash       | body       | 5         |
| anthropics__skills | bash       | concept    | 5         |
| anthropics__skills | bash       | docstring  | 5         |
| anthropics__skills | bash       | name       | 5         |
| anthropics__skills | css        | body       | 5         |
| anthropics__skills | css        | concept    | 5         |
| anthropics__skills | css        | docstring  | 5         |
| anthropics__skills | css        | name       | 5         |
| anthropics__skills | go         | body       | 5         |
| anthropics__skills | go         | concept    | 5         |
| anthropics__skills | go         | docstring  | 1         |
| anthropics__skills | go         | name       | 2         |
| anthropics__skills | html       | body       | 5         |
| anthropics__skills | html       | concept    | 5         |
| anthropics__skills | html       | docstring  | 5         |
| anthropics__skills | html       | name       | 5         |
| anthropics__skills | java       | body       | 5         |
| anthropics__skills | java       | concept    | 5         |
| anthropics__skills | java       | name       | 5         |
| anthropics__skills | javascript | body       | 5         |
| anthropics__skills | javascript | concept    | 5         |
| anthropics__skills | javascript | docstring  | 5         |
| anthropics__skills | javascript | name       | 5         |
| anthropics__skills | json       | body       | 5         |
| anthropics__skills | json       | concept    | 5         |
| anthropics__skills | json       | name       | 5         |
| anthropics__skills | markdown   | body       | 5         |
| anthropics__skills | markdown   | concept    | 5         |
| anthropics__skills | markdown   | name       | 5         |
| anthropics__skills | plaintext  | body       | 5         |
| anthropics__skills | plaintext  | concept    | 5         |
| anthropics__skills | python     | body       | 5         |
| anthropics__skills | python     | concept    | 5         |
| anthropics__skills | python     | docstring  | 5         |
| anthropics__skills | python     | name       | 5         |
| anthropics__skills | rst        | body       | 5         |
| anthropics__skills | rst        | concept    | 5         |
| anthropics__skills | rst        | name       | 5         |
| anthropics__skills | ruby       | body       | 5         |
| anthropics__skills | ruby       | concept    | 5         |
| anthropics__skills | ruby       | name       | 3         |
| anthropics__skills | typescript | body       | 5         |
| anthropics__skills | typescript | concept    | 5         |
| anthropics__skills | typescript | docstring  | 5         |
| anthropics__skills | typescript | name       | 5         |
| astral-sh__uv      | bash       | body       | 5         |
| astral-sh__uv      | bash       | concept    | 5         |
| astral-sh__uv      | bash       | docstring  | 5         |
| astral-sh__uv      | bash       | name       | 5         |
| astral-sh__uv      | css        | body       | 5         |
| astral-sh__uv      | css        | concept    | 5         |
| astral-sh__uv      | css        | docstring  | 5         |
| astral-sh__uv      | css        | name       | 5         |
| astral-sh__uv      | html       | body       | 5         |
| astral-sh__uv      | html       | concept    | 5         |
| astral-sh__uv      | json       | body       | 5         |
| astral-sh__uv      | json       | concept    | 5         |
| astral-sh__uv      | json       | name       | 5         |
| astral-sh__uv      | markdown   | body       | 5         |
| astral-sh__uv      | markdown   | concept    | 5         |
| astral-sh__uv      | markdown   | name       | 5         |
| astral-sh__uv      | plaintext  | body       | 5         |
| astral-sh__uv      | plaintext  | concept    | 5         |
| astral-sh__uv      | python     | body       | 5         |
| astral-sh__uv      | python     | concept    | 5         |
| astral-sh__uv      | python     | docstring  | 5         |
| astral-sh__uv      | python     | name       | 5         |
| astral-sh__uv      | rst        | body       | 5         |
| astral-sh__uv      | rst        | concept    | 5         |
| astral-sh__uv      | rst        | name       | 5         |
| astral-sh__uv      | rust       | body       | 5         |
| astral-sh__uv      | rust       | concept    | 5         |
| astral-sh__uv      | rust       | docstring  | 5         |
| astral-sh__uv      | rust       | name       | 5         |
| astral-sh__uv      | toml       | body       | 5         |
| astral-sh__uv      | toml       | concept    | 5         |
| astral-sh__uv      | toml       | docstring  | 5         |
| astral-sh__uv      | toml       | name       | 5         |
| astral-sh__uv      | yaml       | body       | 5         |
| astral-sh__uv      | yaml       | concept    | 5         |
| astral-sh__uv      | yaml       | docstring  | 5         |
| astral-sh__uv      | yaml       | name       | 5         |
| badlogic__pi-mono  | bash       | body       | 5         |
| badlogic__pi-mono  | bash       | concept    | 5         |
| badlogic__pi-mono  | bash       | docstring  | 5         |
| badlogic__pi-mono  | bash       | name       | 5         |
| badlogic__pi-mono  | css        | body       | 5         |
| badlogic__pi-mono  | css        | concept    | 5         |
| badlogic__pi-mono  | css        | docstring  | 5         |
| badlogic__pi-mono  | css        | name       | 5         |
| badlogic__pi-mono  | javascript | body       | 5         |
| badlogic__pi-mono  | javascript | concept    | 5         |
| badlogic__pi-mono  | javascript | docstring  | 5         |
| badlogic__pi-mono  | javascript | name       | 5         |
| badlogic__pi-mono  | json       | body       | 5         |
| badlogic__pi-mono  | json       | concept    | 5         |
| badlogic__pi-mono  | json       | name       | 5         |
| badlogic__pi-mono  | markdown   | body       | 5         |
| badlogic__pi-mono  | markdown   | concept    | 5         |
| badlogic__pi-mono  | markdown   | name       | 5         |
| badlogic__pi-mono  | typescript | body       | 5         |
| badlogic__pi-mono  | typescript | concept    | 5         |
| badlogic__pi-mono  | typescript | docstring  | 5         |
| badlogic__pi-mono  | typescript | name       | 5         |
| django__django     | bash       | body       | 5         |
| django__django     | bash       | concept    | 5         |
| django__django     | bash       | docstring  | 5         |
| django__django     | bash       | name       | 5         |
| django__django     | css        | body       | 5         |
| django__django     | css        | concept    | 5         |
| django__django     | css        | docstring  | 5         |
| django__django     | css        | name       | 5         |
| django__django     | html       | body       | 5         |
| django__django     | html       | concept    | 5         |
| django__django     | html       | docstring  | 5         |
| django__django     | html       | name       | 5         |
| django__django     | javascript | body       | 5         |
| django__django     | javascript | concept    | 5         |
| django__django     | javascript | docstring  | 5         |
| django__django     | javascript | name       | 5         |
| django__django     | json       | body       | 5         |
| django__django     | json       | concept    | 5         |
| django__django     | json       | name       | 5         |
| django__django     | markdown   | body       | 5         |
| django__django     | markdown   | concept    | 5         |
| django__django     | markdown   | name       | 5         |
| django__django     | plaintext  | body       | 5         |
| django__django     | plaintext  | concept    | 5         |
| django__django     | python     | body       | 5         |
| django__django     | python     | concept    | 5         |
| django__django     | python     | docstring  | 5         |
| django__django     | python     | name       | 5         |
| django__django     | rst        | body       | 5         |
| django__django     | rst        | concept    | 5         |
| django__django     | rst        | name       | 5         |
| django__django     | yaml       | body       | 5         |
| django__django     | yaml       | concept    | 5         |
| django__django     | yaml       | docstring  | 1         |
| django__django     | yaml       | name       | 5         |
| rbtr__rbtr         | bash       | body       | 5         |
| rbtr__rbtr         | bash       | concept    | 5         |
| rbtr__rbtr         | bash       | docstring  | 3         |
| rbtr__rbtr         | json       | body       | 5         |
| rbtr__rbtr         | json       | concept    | 5         |
| rbtr__rbtr         | json       | name       | 5         |
| rbtr__rbtr         | markdown   | body       | 5         |
| rbtr__rbtr         | markdown   | concept    | 5         |
| rbtr__rbtr         | markdown   | name       | 5         |
| rbtr__rbtr         | python     | body       | 5         |
| rbtr__rbtr         | python     | concept    | 5         |
| rbtr__rbtr         | python     | docstring  | 5         |
| rbtr__rbtr         | python     | name       | 5         |
| rbtr__rbtr         | sql        | body       | 5         |
| rbtr__rbtr         | sql        | concept    | 5         |
| rbtr__rbtr         | sql        | docstring  | 5         |
| rbtr__rbtr         | sql        | name       | 5         |
| rbtr__rbtr         | typescript | body       | 5         |
| rbtr__rbtr         | typescript | concept    | 5         |
| rbtr__rbtr         | typescript | docstring  | 5         |
| rbtr__rbtr         | typescript | name       | 5         |
