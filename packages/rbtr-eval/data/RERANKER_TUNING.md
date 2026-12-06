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
| 80   | 0.25  | 785       | 0.5902 | 0.6374  | 49.3    | 65.9    | 78.6     | 21.4   | 9065   | 15496  |
| 50   | 0.25  | 785       | 0.5806 | 0.6251  | 48.7    | 65.0    | 76.4     | 23.6   | 6313   | 11285  |
| 80   | 0.5   | 785       | 0.576  | 0.6264  | 47.8    | 63.8    | 78.6     | 21.4   | 9065   | 15496  |
| 80   | 0.0   | 785       | 0.5688 | 0.6216  | 45.5    | 66.1    | 78.6     | 21.4   | 9065   | 15496  |
| 50   | 0.5   | 785       | 0.5679 | 0.6153  | 47.3    | 63.2    | 76.4     | 23.6   | 6313   | 11285  |
| 50   | 0.0   | 785       | 0.5578 | 0.6081  | 44.7    | 64.8    | 76.4     | 23.6   | 6313   | 11285  |
| 20   | 0.25  | 785       | 0.5488 | 0.5833  | 47.4    | 60.3    | 69.0     | 31.0   | 2886   | 5336   |
| 80   | 0.75  | 785       | 0.5406 | 0.5991  | 43.4    | 60.8    | 78.6     | 21.4   | 9065   | 15496  |
| 20   | 0.5   | 785       | 0.54   | 0.5766  | 46.2    | 60.3    | 69.0     | 31.0   | 2886   | 5336   |
| 50   | 0.75  | 785       | 0.5305 | 0.5863  | 42.7    | 59.6    | 76.4     | 23.6   | 6313   | 11285  |
| 20   | 0.0   | 785       | 0.5262 | 0.5664  | 43.8    | 59.7    | 69.0     | 31.0   | 2886   | 5336   |
| 20   | 0.75  | 785       | 0.5073 | 0.5515  | 41.9    | 56.8    | 69.0     | 31.0   | 2886   | 5336   |
| 80   | 1.0   | 785       | 0.4985 | 0.5664  | 38.1    | 56.4    | 78.6     | 21.4   | 9065   | 15496  |
| 50   | 1.0   | 785       | 0.4838 | 0.5498  | 37.2    | 54.6    | 76.4     | 23.6   | 6313   | 11285  |
| 20   | 1.0   | 785       | 0.4475 | 0.5047  | 34.9    | 49.8    | 69.0     | 31.0   | 2886   | 5336   |

## Per-provenance breakdown

| provenance | pool | blend | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % |
| ---------- | ---- | ----- | --------- | ------ | ------- | ------- | ------- |
| body       | 80   | 0.25  | 230       | 0.7191 | 0.7603  | 62.2    | 79.6    |
| body       | 50   | 0.25  | 230       | 0.7187 | 0.76    | 62.2    | 79.6    |
| body       | 50   | 0.5   | 230       | 0.7187 | 0.7601  | 62.2    | 80.0    |
| body       | 80   | 0.5   | 230       | 0.7176 | 0.7592  | 62.2    | 78.7    |
| body       | 20   | 0.5   | 230       | 0.7106 | 0.7485  | 62.2    | 78.7    |
| body       | 20   | 0.25  | 230       | 0.7101 | 0.7482  | 62.2    | 77.8    |
| body       | 80   | 0.75  | 230       | 0.6855 | 0.7347  | 57.8    | 77.4    |
| body       | 50   | 0.75  | 230       | 0.6771 | 0.7284  | 56.5    | 77.0    |
| body       | 20   | 0.75  | 230       | 0.6694 | 0.7172  | 56.5    | 75.7    |
| body       | 20   | 0.0   | 230       | 0.662  | 0.7119  | 54.8    | 75.7    |
| body       | 50   | 0.0   | 230       | 0.6474 | 0.706   | 51.7    | 75.7    |
| body       | 80   | 1.0   | 230       | 0.644  | 0.7027  | 52.6    | 73.5    |
| body       | 80   | 0.0   | 230       | 0.6423 | 0.7022  | 50.9    | 75.2    |
| body       | 50   | 1.0   | 230       | 0.6312 | 0.6927  | 51.3    | 72.2    |
| body       | 20   | 1.0   | 230       | 0.5892 | 0.6548  | 47.4    | 66.1    |
| concept    | 80   | 0.0   | 230       | 0.4552 | 0.5023  | 35.2    | 54.3    |
| concept    | 50   | 0.0   | 230       | 0.4152 | 0.4555  | 31.7    | 50.4    |
| concept    | 80   | 0.25  | 230       | 0.395  | 0.4553  | 28.7    | 47.0    |
| concept    | 50   | 0.25  | 230       | 0.3648 | 0.4162  | 26.5    | 44.3    |
| concept    | 80   | 0.5   | 230       | 0.3492 | 0.4198  | 23.5    | 40.4    |
| concept    | 50   | 0.5   | 230       | 0.3227 | 0.3836  | 21.7    | 37.4    |
| concept    | 20   | 0.0   | 230       | 0.31   | 0.3321  | 26.1    | 35.2    |
| concept    | 80   | 0.75  | 230       | 0.2864 | 0.3708  | 16.1    | 34.8    |
| concept    | 20   | 0.25  | 230       | 0.2855 | 0.3133  | 23.0    | 33.0    |
| concept    | 50   | 0.75  | 230       | 0.2652 | 0.3385  | 15.2    | 31.7    |
| concept    | 20   | 0.5   | 230       | 0.2572 | 0.2917  | 19.1    | 31.3    |
| concept    | 80   | 1.0   | 230       | 0.2323 | 0.3288  | 9.6     | 28.3    |
| concept    | 20   | 0.75  | 230       | 0.2107 | 0.2559  | 13.0    | 26.1    |
| concept    | 50   | 1.0   | 230       | 0.2097 | 0.2945  | 9.6     | 24.3    |
| concept    | 20   | 1.0   | 230       | 0.1599 | 0.2157  | 7.8     | 17.8    |
| docstring  | 50   | 0.25  | 125       | 0.7793 | 0.818   | 68.8    | 84.8    |
| docstring  | 80   | 0.25  | 125       | 0.7793 | 0.818   | 68.8    | 84.8    |
| docstring  | 50   | 0.0   | 125       | 0.7721 | 0.8132  | 66.4    | 86.4    |
| docstring  | 80   | 0.5   | 125       | 0.7708 | 0.8112  | 68.0    | 84.0    |
| docstring  | 50   | 0.5   | 125       | 0.7706 | 0.8109  | 68.0    | 84.0    |
| docstring  | 80   | 0.0   | 125       | 0.7637 | 0.8069  | 64.8    | 86.4    |
| docstring  | 20   | 0.25  | 125       | 0.7381 | 0.7676  | 66.4    | 80.0    |
| docstring  | 20   | 0.5   | 125       | 0.7341 | 0.7642  | 66.4    | 79.2    |
| docstring  | 80   | 0.75  | 125       | 0.7306 | 0.7803  | 62.4    | 80.8    |
| docstring  | 50   | 0.75  | 125       | 0.7293 | 0.7791  | 62.4    | 80.8    |
| docstring  | 20   | 0.0   | 125       | 0.7291 | 0.7612  | 64.0    | 82.4    |
| docstring  | 20   | 0.75  | 125       | 0.7012 | 0.7389  | 61.6    | 76.8    |
| docstring  | 80   | 1.0   | 125       | 0.6717 | 0.7352  | 54.4    | 75.2    |
| docstring  | 50   | 1.0   | 125       | 0.6465 | 0.7157  | 51.2    | 73.6    |
| docstring  | 20   | 1.0   | 125       | 0.5966 | 0.6581  | 48.0    | 67.2    |
| name       | 80   | 0.5   | 200       | 0.5522 | 0.596   | 46.5    | 61.0    |
| name       | 50   | 0.5   | 200       | 0.5497 | 0.5929  | 46.5    | 60.5    |
| name       | 80   | 0.25  | 200       | 0.5481 | 0.5928  | 46.0    | 60.0    |
| name       | 20   | 0.5   | 200       | 0.5477 | 0.5892  | 46.5    | 60.5    |
| name       | 80   | 0.75  | 200       | 0.5476 | 0.5922  | 46.5    | 59.0    |
| name       | 20   | 0.25  | 200       | 0.5475 | 0.589   | 46.5    | 59.0    |
| name       | 50   | 0.25  | 200       | 0.5456 | 0.5897  | 46.0    | 59.5    |
| name       | 50   | 0.75  | 200       | 0.5426 | 0.5872  | 46.0    | 58.5    |
| name       | 20   | 0.75  | 200       | 0.5407 | 0.5836  | 46.0    | 58.0    |
| name       | 80   | 1.0   | 200       | 0.5288 | 0.5775  | 44.0    | 57.5    |
| name       | 50   | 1.0   | 200       | 0.5277 | 0.5755  | 44.0    | 57.5    |
| name       | 20   | 1.0   | 200       | 0.522  | 0.5688  | 43.5    | 57.0    |
| name       | 80   | 0.0   | 200       | 0.4929 | 0.5502  | 39.0    | 56.5    |
| name       | 20   | 0.0   | 200       | 0.4919 | 0.5466  | 39.0    | 55.5    |
| name       | 50   | 0.0   | 200       | 0.4848 | 0.5429  | 38.0    | 55.5    |

## Per-kind breakdown

| kind       | pool | blend | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % | p50 ms |
| ---------- | ---- | ----- | --------- | ------ | ------- | ------- | ------- | ------ |
| code       | 80   | 0.25  | 135       | 0.7342 | 0.7701  | 65.9    | 78.5    | 9802   |
| code       | 50   | 0.25  | 135       | 0.7332 | 0.7693  | 65.9    | 78.5    | 6640   |
| code       | 50   | 0.5   | 135       | 0.7255 | 0.7636  | 64.4    | 78.5    | 6640   |
| code       | 80   | 0.5   | 135       | 0.7242 | 0.7626  | 64.4    | 77.0    | 9802   |
| code       | 20   | 0.25  | 135       | 0.723  | 0.7564  | 65.2    | 77.8    | 3143   |
| code       | 20   | 0.5   | 135       | 0.7188 | 0.7533  | 64.4    | 77.8    | 3143   |
| code       | 80   | 0.75  | 135       | 0.6974 | 0.742   | 60.7    | 76.3    | 9802   |
| code       | 50   | 0.75  | 135       | 0.6972 | 0.7418  | 60.7    | 76.3    | 6640   |
| code       | 20   | 0.75  | 135       | 0.6964 | 0.7361  | 61.5    | 75.6    | 3143   |
| code       | 80   | 1.0   | 135       | 0.6768 | 0.7259  | 58.5    | 74.1    | 9802   |
| code       | 20   | 0.0   | 135       | 0.6645 | 0.7127  | 54.8    | 77.8    | 3143   |
| code       | 50   | 1.0   | 135       | 0.6623 | 0.7148  | 56.3    | 73.3    | 6640   |
| code       | 50   | 0.0   | 135       | 0.6511 | 0.708   | 51.9    | 77.0    | 6640   |
| code       | 80   | 0.0   | 135       | 0.6499 | 0.7069  | 51.9    | 76.3    | 9802   |
| code       | 20   | 1.0   | 135       | 0.6416 | 0.6934  | 54.8    | 70.4    | 3143   |
| concept    | 80   | 0.0   | 264       | 0.4493 | 0.4969  | 34.5    | 53.0    | 9339   |
| concept    | 50   | 0.0   | 264       | 0.4183 | 0.4591  | 32.2    | 49.6    | 6359   |
| concept    | 80   | 0.25  | 264       | 0.3962 | 0.4554  | 28.8    | 46.6    | 9339   |
| concept    | 50   | 0.25  | 264       | 0.3699 | 0.4214  | 26.9    | 44.3    | 6359   |
| concept    | 80   | 0.5   | 264       | 0.3542 | 0.4229  | 23.9    | 40.9    | 9339   |
| concept    | 50   | 0.5   | 264       | 0.331  | 0.3912  | 22.3    | 38.3    | 6359   |
| concept    | 20   | 0.0   | 264       | 0.3218 | 0.3452  | 26.9    | 36.7    | 2897   |
| concept    | 20   | 0.25  | 264       | 0.2959 | 0.3253  | 23.5    | 34.1    | 2897   |
| concept    | 80   | 0.75  | 264       | 0.2946 | 0.3764  | 17.0    | 35.2    | 9339   |
| concept    | 20   | 0.5   | 264       | 0.271  | 0.3062  | 20.1    | 32.6    | 2897   |
| concept    | 50   | 0.75  | 264       | 0.2707 | 0.3441  | 15.5    | 32.2    | 6359   |
| concept    | 80   | 1.0   | 264       | 0.244  | 0.337   | 11.0    | 29.2    | 9339   |
| concept    | 50   | 1.0   | 264       | 0.22   | 0.3038  | 10.6    | 25.4    | 6359   |
| concept    | 20   | 0.75  | 264       | 0.2197 | 0.2667  | 13.6    | 26.9    | 2897   |
| concept    | 20   | 1.0   | 264       | 0.169  | 0.2265  | 8.3     | 19.3    | 2897   |
| identifier | 80   | 0.5   | 386       | 0.6758 | 0.718   | 58.3    | 74.9    | 8472   |
| identifier | 50   | 0.5   | 386       | 0.6748 | 0.7166  | 58.3    | 74.9    | 6143   |
| identifier | 80   | 0.25  | 386       | 0.6724 | 0.7155  | 57.5    | 74.6    | 8472   |
| identifier | 50   | 0.25  | 386       | 0.6713 | 0.7141  | 57.5    | 74.4    | 6143   |
| identifier | 20   | 0.5   | 386       | 0.6615 | 0.6996  | 57.8    | 73.1    | 2821   |
| identifier | 20   | 0.25  | 386       | 0.6607 | 0.6992  | 57.5    | 72.0    | 2821   |
| identifier | 80   | 0.75  | 386       | 0.6541 | 0.7014  | 55.4    | 72.8    | 8472   |
| identifier | 50   | 0.75  | 386       | 0.6498 | 0.6975  | 54.9    | 72.5    | 6143   |
| identifier | 20   | 0.75  | 386       | 0.6378 | 0.6817  | 54.4    | 70.7    | 2821   |
| identifier | 80   | 0.0   | 386       | 0.6221 | 0.677   | 50.8    | 71.5    | 8472   |
| identifier | 50   | 0.0   | 386       | 0.6205 | 0.6751  | 50.8    | 71.0    | 6143   |
| identifier | 20   | 0.0   | 386       | 0.6176 | 0.6664  | 51.6    | 69.2    | 2821   |
| identifier | 80   | 1.0   | 386       | 0.6101 | 0.6676  | 49.5    | 68.9    | 8472   |
| identifier | 50   | 1.0   | 386       | 0.6017 | 0.6604  | 48.7    | 68.1    | 6143   |
| identifier | 20   | 1.0   | 386       | 0.5701 | 0.6291  | 46.1    | 63.5    | 2821   |

## Latency-aware selection

MRR rises with pool size, but so does latency (p50 is a function of
pool only). For each kind and overall, the cheapest (smallest-pool)
config whose MRR is within a tolerance of that scope's best, and the
MRR given up for it. Choose a pool per your latency budget; the config
is applied manually.

| kind       | tol % | pool | blend | MRR    | p50 ms | MRR vs best |
| ---------- | ----- | ---- | ----- | ------ | ------ | ----------- |
| code       | 0.5   | 50   | 0.25  | 0.7332 | 6640   | 0.0011      |
| code       | 1.0   | 50   | 0.25  | 0.7332 | 6640   | 0.0011      |
| code       | 2.0   | 20   | 0.25  | 0.723  | 3143   | 0.0112      |
| code       | 3.0   | 20   | 0.25  | 0.723  | 3143   | 0.0112      |
| code       | 5.0   | 20   | 0.25  | 0.723  | 3143   | 0.0112      |
| concept    | 0.5   | 80   | 0.0   | 0.4493 | 9339   | 0.0         |
| concept    | 1.0   | 80   | 0.0   | 0.4493 | 9339   | 0.0         |
| concept    | 2.0   | 80   | 0.0   | 0.4493 | 9339   | 0.0         |
| concept    | 3.0   | 80   | 0.0   | 0.4493 | 9339   | 0.0         |
| concept    | 5.0   | 80   | 0.0   | 0.4493 | 9339   | 0.0         |
| identifier | 0.5   | 50   | 0.5   | 0.6748 | 6143   | 0.0011      |
| identifier | 1.0   | 50   | 0.5   | 0.6748 | 6143   | 0.0011      |
| identifier | 2.0   | 50   | 0.5   | 0.6748 | 6143   | 0.0011      |
| identifier | 3.0   | 20   | 0.5   | 0.6615 | 2821   | 0.0144      |
| identifier | 5.0   | 20   | 0.5   | 0.6615 | 2821   | 0.0144      |
| all        | 0.5   | 80   | 0.25  | 0.5902 | 9065   | 0.0         |
| all        | 1.0   | 80   | 0.25  | 0.5902 | 9065   | 0.0         |
| all        | 2.0   | 50   | 0.25  | 0.5806 | 6313   | 0.0096      |
| all        | 3.0   | 50   | 0.25  | 0.5806 | 6313   | 0.0096      |
| all        | 5.0   | 50   | 0.25  | 0.5806 | 6313   | 0.0096      |

## Per-slug breakdown (highest-MRR config: pool 80, blend 0.25)

| slug               | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % |
| ------------------ | --------- | ------ | ------- | ------- | ------- |
| anthropics__skills | 216       | 0.6334 | 0.684   | 52.8    | 69.9    |
| astral-sh__uv      | 185       | 0.5918 | 0.6319  | 50.8    | 65.9    |
| badlogic__pi-mono  | 110       | 0.6102 | 0.6714  | 48.2    | 70.0    |
| django__django     | 171       | 0.5186 | 0.5566  | 45.0    | 56.1    |
| rbtr__rbtr         | 103       | 0.5939 | 0.6477  | 47.6    | 68.9    |

## Per-language breakdown (highest-MRR config: pool 80, blend 0.25)

| language   | n_queries | MRR    | NDCG@10 | hit@1 % | hit@3 % |
| ---------- | --------- | ------ | ------- | ------- | ------- |
| bash       | 93        | 0.7879 | 0.8181  | 73.1    | 80.6    |
| css        | 80        | 0.8179 | 0.8437  | 76.2    | 86.2    |
| go         | 13        | 0.4495 | 0.5466  | 23.1    | 53.8    |
| html       | 50        | 0.4113 | 0.4705  | 30.0    | 44.0    |
| java       | 15        | 0.5133 | 0.6028  | 26.7    | 80.0    |
| javascript | 60        | 0.7799 | 0.8216  | 68.3    | 86.7    |
| json       | 75        | 0.3227 | 0.375   | 24.0    | 36.0    |
| markdown   | 75        | 0.3848 | 0.4398  | 28.0    | 44.0    |
| plaintext  | 30        | 0.4761 | 0.5387  | 33.3    | 60.0    |
| python     | 80        | 0.7606 | 0.7999  | 68.8    | 81.2    |
| rst        | 45        | 0.2948 | 0.3405  | 22.2    | 31.1    |
| ruby       | 13        | 0.6692 | 0.7138  | 53.8    | 76.9    |
| rust       | 20        | 0.6097 | 0.6812  | 45.0    | 80.0    |
| sql        | 20        | 0.6572 | 0.7259  | 55.0    | 70.0    |
| toml       | 20        | 0.5667 | 0.575   | 55.0    | 60.0    |
| typescript | 60        | 0.7196 | 0.7772  | 56.7    | 88.3    |
| yaml       | 36        | 0.379  | 0.4362  | 25.0    | 50.0    |

## Run metadata

| field             | value   |
| ----------------- | ------- |
| queries evaluated | 785     |
| configs evaluated | 15      |
| elapsed           | 15320 s |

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
