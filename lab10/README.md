# Machine Learning Lab 10 — Deployment and MLOps

A complete, reproducible CPU-first deployment of the Lab 7 Fashion-MNIST
`BaselineCNN`: FastAPI inference service, pytest suite with a 1,000-image
regression gate, Locust load tests, PSI drift monitoring, a retraining policy,
and GitHub Actions CI.

All commands below are run **from the repository root** (`Machine-Learning/`).

---

## 1. Project overview

| Item | Value |
| --- | --- |
| Served artifact | `lab07/checkpoints/baseline_teacher.pt` (tracked, reused in place) |
| Architecture | `BaselineCNN` — 1,011,866 parameters, FP32 |
| Verified accuracy | **0.9016** (9,016 / 10,000 official Fashion-MNIST test images) |
| Regression threshold | **0.8816** = 0.9016 − 0.02 (absolute accuracy units) |
| Measured 1,000-image accuracy | **0.9170** (917 / 1,000) |
| Input | normalized `float32` grayscale image, shape `(28, 28)`, values in `[-1.0, 3.0]` |
| Output | 10 softmax class probabilities + predicted class + confidence |
| Class order | 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot |
| Runtime | Python 3.11.8, PyTorch 2.3.1 CPU, Apple M2 (no GPU/MPS) |

The service returns probabilities, so logits are converted with `torch.softmax`.
The model is loaded once in the FastAPI lifespan and never inside `/predict`.

---

## 2. Architecture

```text
                        ┌────────────────────────────────────────────┐
POST /predict ─────────►│ FastAPI + Pydantic validation              │
(JSON 28×28)            │ shape · float · finite · range · structure  │
                        └───────────────┬────────────────────────────┘
                                        │ float32 (1,1,28,28)
                                        ▼
                        ┌────────────────────────────────────────────┐
                        │ BaselineCNN (eval, inference_mode)         │
                        │ logits → softmax → 10 probabilities        │
                        └───────────────┬────────────────────────────┘
                                        │
                     ┌──────────────────┴───────────────────┐
                     ▼                                      ▼
          JSON response (class, probs,           lab10/logs/requests.jsonl
          confidence, latency)                   hash · prediction · stats

Fashion-MNIST train ──► fixed PSI reference ──┐
                                              ├──► PSI ──► alert if PSI > 0.2
saved/simulated window ──► fixed histogram ───┘            │
                                                           ▼
                                              lab10/logs/monitoring.jsonl
```

Online latency includes HTTP parsing, JSON serialization, Pydantic validation,
thread-pool dispatch and request logging; it is therefore not identical to the
offline inference numbers measured in Lab 9.

The drift branch is a separate batch pipeline: request telemetry is written by
the API, but PSI evaluation is triggered by `scripts/simulate_drift.py`, not by
every live request.

---

## 3. Repository structure

```text
lab10/
├── README.md
├── requirements.txt
├── locustfile.py                  # Locust scenario for POST /predict
├── src/
│   ├── config.py                  # paths, thresholds, normalization constants
│   ├── model.py                   # artifact loading, validation, softmax inference
│   ├── schemas.py                 # Pydantic request/response models
│   ├── monitoring.py              # JSONL logging, histograms, PSI, DriftMonitor
│   ├── data.py                    # deterministic Fashion-MNIST loading
│   └── app.py                     # FastAPI application factory + lifespan
├── scripts/
│   ├── build_drift_reference.py   # reference histogram from the train split
│   ├── simulate_drift.py          # reproducible drift scenarios + alert logs
│   ├── evaluate_regression.py     # 1,000-image regression measurement
│   └── run_load_tests.py          # starts uvicorn, runs Locust at 1/10/50/100
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_api.py
│   ├── test_monitoring.py
│   └── test_regression.py
├── logs/
│   ├── requests.jsonl             # successful prediction records (evidence)
│   └── monitoring.jsonl           # drift evaluations and alerts (evidence)
├── results/
│   ├── drift_reference.json
│   ├── drift_simulation.json
│   ├── regression_results.json
│   ├── load_test_results.csv
│   └── load_test_summary.json
├── reports/
│   ├── report.md                  # full academic report
│   └── load_test_report.md        # generated Locust report
└── plots/
    └── load_test_latency.png
```

---

## 4. Setup

The repository already contains a Python 3.11 virtual environment used by
Labs 7–9. Reuse it; do not upgrade PyTorch.

```bash
python3.11 -m venv .venv          # only if .venv does not exist
source .venv/bin/activate
pip install -r lab10/requirements.txt
```

Fashion-MNIST is read from `lab03/data/` when present. Otherwise the scripts
download it into `lab10/data/` (git-ignored).

---

## 5. Running the API

```bash
.venv/bin/python -m uvicorn lab10.src.app:app --host 127.0.0.1 --port 8000
```

The model loads during startup. For reproducible latency, the service sets
`torch.set_num_threads(1)` by default; override with `LAB10_TORCH_THREADS`.

### `GET /health`

```bash
curl -s http://127.0.0.1:8000/health | .venv/bin/python -m json.tool
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_id": "baseline_fp32_baselinecnn",
  "architecture": "BaselineCNN (Lab 7 teacher, FP32)",
  "artifact_path": "lab07/checkpoints/baseline_teacher.pt",
  "uptime_seconds": 1.463
}
```

### `POST /predict`

Request body:

```json
{"image": [[0.0, 0.0, "… 28 values …"], "… 28 rows …"]}
```

The values must already be normalized with `mean=0.2860`, `std=0.3530`.
A ready-to-run client:

```bash
.venv/bin/python - <<'PY'
import requests, sys
sys.path.insert(0, ".")
from lab10.src.data import load_fmnist_split

image, label = load_fmnist_split(train=False, indices=[0], batch_size=1)
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"image": image[0].tolist()},
    timeout=10,
)
print("true label:", int(label[0]))
print(response.status_code, response.json())
PY
```

Successful response:

```json
{
  "predicted_class": 9,
  "class_probabilities": [0.0001, "… 10 finite values summing to 1 …"],
  "confidence": 0.9607,
  "model_id": "baseline_fp32_baselinecnn",
  "latency_ms": 14.997
}
```

Invalid shape, ragged rows, non-numeric values, NaN/infinity, out-of-range
values, missing fields, extra fields and malformed JSON all return **HTTP 400**
with `{"detail": "Invalid request", "errors": [...]}`. A `RequestValidationError`
handler maps FastAPI's default 422 to the required 400.

---

## 6. Tests

```bash
.venv/bin/python -m pytest lab10/tests -v
```

Measured result at the time of writing:

```text
43 passed, 2 warnings
```

Coverage:

- **Preprocessing** — shape, dtype, normalization formula, range, NaN/infinity
  rejection, malformed input, determinism, defensive copy.
- **API** — health, model loaded once, valid prediction, 10 probabilities,
  normalization of probabilities, direct-model agreement, wrong rows/columns,
  ragged input, NaN, infinity, range, non-numeric, missing/extra fields,
  malformed JSON, HTTP 400, safe request logging.
- **Monitoring** — PSI identity, brightness shift, zero bins, shape errors,
  reference serialization, JSONL alert records, 3-consecutive-day policy.
- **Regression** — exactly 1,000 images from indices `0…999` of the official
  test split, threshold check, realistic-accuracy check.

The regression test does **not** skip when the dataset or checkpoint is missing;
it raises an actionable error. Tests write logs to a temporary directory.

---

## 7. Regression validation

```bash
.venv/bin/python lab10/scripts/evaluate_regression.py
```

Output (`results/regression_results.json`):

| Field | Value |
| --- | --- |
| Test images | 1,000 (fixed test indices 0–999) |
| Correct | 917 |
| Measured accuracy | 0.9170 |
| Lab 8 reference accuracy | 0.9016 |
| Threshold | 0.8816 |
| Status | PASS |

The first 1,000 official test images are used deterministically. They are never
part of training or validation, so there is no train/test leakage.

---

## 8. Locust load testing

```bash
.venv/bin/python lab10/scripts/run_load_tests.py
```

The runner starts uvicorn on a free local port, waits for `/health`, runs Locust
for 20 seconds at **1, 10, 50 and 100 users** with spawn rates 1/5/10/20, saves
structured results, then terminates the server.

Measured results on the Apple M2 (single uvicorn process, torch threads = 1):

| Users | Requests | Failures | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 440 | 0 | 23.11 | 9 | 11 | 13 |
| 10 | 5,110 | 0 | 268.83 | 5 | 11 | 20 |
| 50 | 10,799 | 0 | 567.90 | 54 | 80 | 99 |
| 100 | 11,100 | 0 | 583.73 | 120 | 180 | 210 |

Evidence: [`results/load_test_results.csv`](results/load_test_results.csv),
[`results/load_test_summary.json`](results/load_test_summary.json),
[`reports/load_test_report.md`](reports/load_test_report.md),
[`plots/load_test_latency.png`](plots/load_test_latency.png).

Lab 9 offline PyTorch inference was p50 1.15 ms / p95 1.34 ms / p99 1.51 ms.
The online service adds HTTP, JSON, validation, logging and queueing overhead.

---

## 9. Monitoring and drift detection

### Request log

Every successful prediction appends one line to `logs/requests.jsonl`:

```json
{"timestamp":"2026-12-08T14:42:44+00:00","input_hash":"47e4…f379","prediction":9,
 "confidence":0.9607,"latency_ms":14.997,"input_mean":-0.3361,"input_std":0.7632,
 "pixel_histogram_counts":[...],"pixel_histogram":[...]}
```

Raw images are never logged. The hash makes duplicate detection possible, while
mean, standard deviation and a 40-bin histogram make distribution monitoring
possible.

### Reference distribution

```bash
.venv/bin/python lab10/scripts/build_drift_reference.py
```

Builds `results/drift_reference.json` from all 60,000 training images with the
same normalization. Fixed bin edges `[-1.0, 3.0]`, 40 bins.

### Drift simulation

```bash
.venv/bin/python lab10/scripts/simulate_drift.py
```

Measured:

| Window | PSI | Alert (> 0.2) |
| --- | ---: | --- |
| In-distribution (500 test images) | 0.0019 | No |
| Brightness shift `+0.5` | 10.2020 | **Yes** |
| Contrast reduction `×0.5` | 11.6347 | **Yes** |
| Brightness shift `-0.5`, clipped to range | 10.2552 | **Yes** |

The three shifted windows above are evaluated on three consecutive simulated
dates (2–4 December 2026). The daily alert sequence is derived directly from
those measured PSI records, not hardcoded:

```text
days:   2026-12-02  2026-12-03  2026-12-04
alerts: true        true        true
```

The alert evidence is in [`logs/monitoring.jsonl`](logs/monitoring.jsonl), and
the structured summary in [`results/drift_simulation.json`](results/drift_simulation.json).

**Live monitoring limitation:** the API records per-request telemetry (hash,
mean, standard deviation, histogram), but it does **not** aggregate requests
into windows or invoke `DriftMonitor` online. PSI evaluation is a separate,
reproducible batch pipeline over saved windows. Continuous live drift alerting
is therefore not claimed.

PSI formula:

```text
PSI = Σ_i (P_i − Q_i) · ln(P_i / Q_i)
```

with zero bins clipped to `ε = 1e-6` and both vectors renormalized. Alert when
`PSI > 0.2`.

---

## 10. Retraining policy

Retraining is recommended when **either** condition holds:

1. PSI drift alert for **3 consecutive days** (`consecutive_alert_days`).
2. Accuracy drop **greater than 5% relative** from the verified baseline
   `0.9016`, i.e. accuracy below **0.85652**.

The 5% is interpreted as a relative drop, not percentage points; this is stated
explicitly and is not silently changed. Accuracy is measured on a labelled
holdout of at least 1,000 images using the same official test split protocol.
Retraining never happens automatically: a human owner reviews the drift report,
approves the data snapshot, retrains, and the candidate must pass the regression
gate (`accuracy ≥ 0.8816`) plus the full test suite before rollout.

Full policy and debt analysis: [`reports/report.md`](reports/report.md).

---

## 11. CI

Workflow: [`.github/workflows/lab10-ci.yml`](../.github/workflows/lab10-ci.yml)

- Triggers on every push, pull request and manual dispatch.
- Python 3.11, cached pip dependencies, CPU-only PyTorch wheel.
- Caches Fashion-MNIST under `lab10/data`.
- Runs `python -m pytest lab10/tests -v`.
- Manual `workflow_dispatch` input `simulate_failure=true` adds a final step
  that deliberately exits 1 **after** the tests, demonstrating a red run without
  leaving normal CI broken.

The workflow was validated locally as YAML, but no remote GitHub Actions run was
triggered because the branch was not pushed. To produce both required runs:

1. Push `feature/lab10-deployment-mlops`.
2. Open **Actions → Lab 10 CI → Run workflow** and run once with
   `simulate_failure=false`; copy the green run URL.
3. Run again with `simulate_failure=true`; copy the red run URL. The tests pass
   first and the final demonstration step fails by design.

---

## 12. Reproducing all experiments

```bash
# 1. tests (includes the 1,000-image regression gate)
.venv/bin/python -m pytest lab10/tests -v

# 2. model artifact + regression evidence
.venv/bin/python lab10/scripts/evaluate_regression.py

# 3. drift reference and simulation
.venv/bin/python lab10/scripts/build_drift_reference.py
.venv/bin/python lab10/scripts/simulate_drift.py

# 4. live API
.venv/bin/python -m uvicorn lab10.src.app:app --host 127.0.0.1 --port 8000

# 5. load test (starts and stops its own server)
.venv/bin/python lab10/scripts/run_load_tests.py
```

---

## 13. Deployment status and limitations

- The service is a runnable **local** deployment. No hosting provider or
  credentials were configured, so no public URL is claimed.
- Single uvicorn process, no authentication, no rate limiting, no TLS —
  appropriate for a course prototype, not for public production traffic.
- The model is selected from the existing Lab 7 artifact; no retraining was
  performed and Labs 1–9 were not modified.
- PSI monitors the input pixel distribution only. It cannot detect concept drift
  or accuracy loss without labels.
- No continuous live drift alerting: the API writes request-level telemetry and
  `DriftMonitor` is run by the separate drift-evaluation script, not by an
  in-process window aggregator or scheduler.
- Load-test numbers are from one Apple M2 machine and one 20-second run per
  level; they are indicative, not a capacity guarantee.
