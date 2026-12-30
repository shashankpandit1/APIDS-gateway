# Benchmark & Verification Results

Two generations of results live in this folder:

- **Banking backend (current, 2026-12-28).** The protected API is the Apex Core Banking service. These numbers come from `python results/run_banking_eval.py offline|harness|latency` on one Windows 11 laptop, single uvicorn worker per service, `ML_MODE=monitor`.
- **E-commerce shop (earlier, up to 2026-12-07).** The earlier mock shop API, plus the HPC runs on C-DAC PARAM-Rudra. These are kept as historical measurements. The HPC scripts and their CSVs (`hpc/`, `hpc_scaling.csv`, `gpu_vs_cpu_train.csv`, `array_train.csv`) are not in this folder.

## 1. Banking backend (current)

**Active model:** `model_20261228_0824_35` (`models/model_20261228_0824_35_rf.onnx`). RF threshold `0.7306`, trained `2026-12-28T08:24:39Z` by the in-gateway trainer from 152 clean audit `ALLOW` rows, 34 rule-verified audit blocks, 379 attack seeds and the 10,000-row replay sample.

### 1.1 Attacker harness: direct vs through the gateway (`attack_harness.csv`)

29 checks across 6 suites.

| Outcome | Direct to backend (:8001) | Through gateway (:8000) |
|---|---|---|
| VULN (attack succeeded) | 18 | 14 |
| BLOCKED by gateway | – | 7 |
| PASS (backend resisted) | 11 | 8 |
| RATE_LIMITED (not evaluated) | 0 | 0 |

The 7 the gateway blocks:

- 403 (APIDS rules): SQLi, command/code injection, LDAP, SSRF, XXE.
- 413 (NIDS size limit): the payload bomb.
- 429 (NIDS rate limit): the request flood.

The 14 still vulnerable through the gateway are authorization and business-logic flaws: BOLA/IDOR, BFLA, excessive data exposure, missing auth on transfers, credential stuffing, replay, `alg=none` JWT, no HSTS, HPP, unauthenticated account opening, card exposure, enumeration, shadow API and CSRF. Those requests are well-formed, so they are out of scope for a payload-inspecting gateway and must be fixed in the backend.

### 1.2 Gold regression set (`banking_model_comparison.csv`)

`datasets/gold_eval.jsonl` has 204 rows: 120 banking normals and 84 attacks (SQLi, XSS, command injection, traversal, code injection, LDAP, SSRF; 43 of them URL- or double-URL-encoded). Its payloads and its normal-traffic vocabulary are disjoint from the training seeds and from the attacker's normal-traffic generator.

| Model | Mode | Precision | Recall | FPR |
|---|---|---|---|---|
| rules only | – | 1.0000 | 0.9881 | 0.0000 |
| `model_v3` (shipped, shop-trained) | ML only | 0.6557 | 0.9524 | 0.3500 |
| `model_v3` | rules OR ML | 0.6667 | 1.0000 | 0.3500 |
| `model_20261228_0824` (retrained, default options) | rules OR ML | 0.6614 | 1.0000 | 0.3583 |
| **`model_20261228_0824_35`** (retrained, reviewed ML-flagged rows included) | ML only | 0.9048 | 0.9048 | 0.0667 |
| **`model_20261228_0824_35`** | **rules OR ML** | **0.9130** | **1.0000** | **0.0667** |

Retraining from the gateway's own logs cut the deployed false-positive rate on banking traffic from **35.0% to 6.7%** with recall unchanged at 1.0. A default retrain, which excludes requests the old model had flagged, could not fix it: those flagged requests were exactly the legitimate deposits and transfers it got wrong.

### 1.3 Layer ablation for the active model (`banking_layer_ablation.csv`)

| Layer | Precision | Recall | FPR | Command-injection recall | Encoded-attack catch rate |
|---|---|---|---|---|---|
| rules only | 1.0000 | 0.9881 | 0.0000 | 0.9333 | 0.9767 |
| ML only | 0.9048 | 0.9048 | 0.0667 | 0.8000 | 0.9535 |
| rules OR ML | 0.9130 | 1.0000 | 0.0667 | 1.0000 | 1.0000 |

Exactly one gold attack evades the rules: a double-URL-encoded `| whoami` in a query string. The ML layer scores it 0.905 and flags it, which is what lifts pipeline recall to 1.0. One example is a thin basis for judging the ML layer's own value (see the limitations in the report).

### 1.4 Forgetting check on the frozen shop gold set (`legacy_shop_comparison.csv`)

| Model | Mode | Recall | FPR |
|---|---|---|---|
| rules only | – | 1.0000 | 0.0000 |
| `model_v3` | rules OR ML | 1.0000 | 0.0625 |
| `model_20261228_0824_35` | rules OR ML | 1.0000 | 0.3125 |

The banking model still catches every shop attack, partly because it keeps the 220 generic shop attack seeds in training. However, it flags 31% of legitimate *shop* product searches. A model specialises to the API it protects, which is why retraining is per-deployment.

### 1.5 Gateway latency overhead (`latency_banking.csv`)

300 sequential `GET /api/accounts?limit=5` after 20 warm-up requests, one keep-alive client.

| Target | p50 | p95 | p99 |
|---|---|---|---|
| Direct backend (:8001) | 1.390 ms | 2.044 ms | 2.608 ms |
| Full 4-layer gateway (:8000) | 6.853 ms | 9.102 ms | 9.696 ms |
| **Added overhead** | **+5.463 ms** | +7.058 ms | +7.088 ms |

### 1.6 Retraining runs (`trainer_runs.csv`)

| Time (UTC) | Candidate | Options | Decision |
|---|---|---|---|
| 07:03 | `model_20261228_0703` | shop gold set | Rejected: graded on shop traffic it had never seen |
| 08:14 / 08:21 | `…0814`, `…0821` | banking gold set, ML-only gate | Rejected |
| 08:22 | `…0821` | reviewed ML-flagged rows included, ML-only gate | Rejected on ML-only recall (0.905 vs 0.952) although FPR fell 0.35 → 0.067 |
| 08:24 | `model_20261228_0824` | default, pipeline gate | Promoted (no worse than `model_v3`) |
| 08:24 | `model_20261228_0824_35` | reviewed ML-flagged rows included, pipeline gate | **Promoted**: FPR 0.358 → 0.067, recall 1.0 |

### 1.7 Test suite

`pytest`: **101 passed, 1 skipped** (the `MODSEC_DIR` external-dataset test is skipped when unset).

## 2. E-commerce shop backend (earlier measurements)

- **Held-out gateway detection (`model_comparison.csv`, 160 shop requests):**
  - `model_v3`: Precision `0.9756`, Recall `1.0000`, F1 `0.9877`, FPR `0.0250`.
  - `baseline_v2`: Precision `0.6154`, Recall `1.0000`, F1 `0.7619`, FPR `0.6250`.
- **Layer ablation (`layer_ablation.csv`):** rules only P/R `1.0000`/`1.0000`, FPR `0.0000`; ML only and rules OR ML P `0.9756`, R `1.0000`, FPR `0.0250`.
- **Latency (`latency_overhead.csv`):** direct p50 `1.427 ms`, gateway p50 `7.932 ms` (`+6.504 ms`).
- **Throughput (`gateway_throughput.csv`, Locust, 100 users):** `85.46 req/s` (1 worker) to `230.75 req/s` (8 workers), `0.0000` error rate. Not re-measured on the banking backend.
- **Real-traffic ModSec holdout (`real_traffic_eval.csv`, 20,730 legit / 9,163 SQLi):** rules only FPR `0.0002`, SQLi recall `0.4291`; `model_v3` ML only FPR `0.6686`.
- **IsolationForest Day 1 / Day 2 (`iforest_day1_day2.csv`):** Day 2 normal FPR `0.2833`, so it stays disabled.
- **HPC (PARAM-Rudra):**
  - Strong scaling over 2M rows: `59.27 s` on 1 node to `9.56 s` on 10 nodes (`6.20x`, efficiency `0.62`).
  - Training: GPU XGBoost `0.88 s` vs CPU XGBoost `3.79 s` vs CPU RF `36.64 s`.
  - SLURM 10-task array: makespan `187.6 s` (`6.67x`).
