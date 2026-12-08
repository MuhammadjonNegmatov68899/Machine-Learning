# Lab 10 — Deployment and MLOps: Technical Report

**Author:** Muhammadjon Negmatov

**Repository:** `MuhammadjonNegmatov68899/Machine-Learning`

**Branch:** `feature/lab10-deployment-mlops`

**Date:** 8 December 2026

All measured numbers in this report were produced on the local Apple MacBook
Air M2 (8-core CPU, 8 GB unified memory, macOS, CPU-only). Values that are
calculated from other values are labelled as such; design choices and
limitations are stated explicitly.

---

## 1. Introduction and objectives

Labs 7–9 produced a compressed Fashion-MNIST classifier and a detailed
performance audit, but the model existed only as offline checkpoints and
benchmark scripts. Lab 10 turns the best existing FP32 artifact into a running
inference service and adds the engineering controls expected around it:

1. Select and document the final model artifact.
2. Serve it through a validated FastAPI REST API.
3. Protect it with unit, API and accuracy-regression tests.
4. Measure behaviour under concurrent load.
5. Automate the tests in GitHub Actions.
6. Monitor inputs, detect distribution drift, alert, and define a retraining
   policy.
7. Commit the work without modifying Labs 1–9.

The official assignment defines the input as a normalized `float32` grayscale
image of shape 28×28, the output as 10 class probabilities, and the regression
gate as the Lab 8 accuracy minus 0.02 absolute accuracy units.

---

## 2. Final model artifact and schemas

### 2.1 Selection

The selected artifact is the tracked Lab 7 checkpoint:

```text
lab07/checkpoints/baseline_teacher.pt
```

It is the `BaselineCNN` teacher evaluated in Lab 8 as “Baseline (FP32)”. The
checkpoint is 12.2 MB on disk (it also contains optimizer state), is already
tracked by Git, and needs no conversion to satisfy the Lab 10 contract. It was
loaded by relative path rather than copied into `lab10/`, avoiding a duplicate
artifact and preserving a single source of truth.

Why this artifact:

- Highest verified test accuracy among the Lab 8 variants (90.16%).
- Native PyTorch, no quantization/runtime compatibility risk for a first
  service.
- The architecture code and dataset pipeline already exist in `lab07/src/`.
- It accepts exactly the assignment input: `(1, 1, 28, 28)` float32.
- No retraining was necessary or performed.

### 2.2 Architecture

`BaselineCNN` (`lab07/src/models.py`):

```text
Conv2d(1→64, 3×3) + ReLU
Conv2d(64→128, 3×3) + ReLU + MaxPool(2×2)
Conv2d(128→240, 3×3) + ReLU
Conv2d(240→288, 3×3) + ReLU + MaxPool(2×2) + AdaptiveAvgPool(1×1)
Flatten → Linear(288→128) + ReLU → Linear(128→10)
```

- Parameters: **1,011,866** (measured from the instantiated model).
- Output: raw logits of shape `(N, 10)`; the service applies softmax.
- Execution: `eval()` mode, parameters frozen, `torch.inference_mode()`.

### 2.3 Verified accuracy

The Lab 8 README reports 90.16%. This was verified rather than trusted: the
checkpoint was evaluated on all 10,000 official Fashion-MNIST test images using
the Lab 7 normalization.

| Measurement | Value |
| --- | ---: |
| Test images | 10,000 |
| Correct | 9,016 |
| Accuracy | **0.9016** |
| Checkpoint `val_acc` metadata | 0.9040 |

The checkpoint metadata stores a validation accuracy, not the test result; the
test accuracy used for the regression gate is the measured 0.9016.

### 2.4 Input/output contract

| Property | Value |
| --- | --- |
| Input shape | `(28, 28)` row-major |
| Input dtype | JSON numbers converted to `float32` |
| Normalization | `(x − 0.2860) / 0.3530` (Lab 7 constants) |
| Accepted range | `[-1.0, 3.0]` |
| Observed Fashion-MNIST range | approximately `[-0.8102, 2.0227]` |
| Output | `predicted_class`, `class_probabilities[10]`, `confidence` |
| Probability transform | `softmax(logits, dim=1)` |

Class order is the canonical Fashion-MNIST order:

| Index | Class | Index | Class |
| ---: | --- | ---: | --- |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

The accepted range is deliberately wider than the observed data range. It
covers small natural variation and allows drift simulations while still
rejecting corrupt values such as 42, NaN or infinity.

### 2.5 Regression threshold

```text
threshold = 0.9016 − 0.02 = 0.8816
```

This is an **absolute** accuracy difference, not a relative 2% reduction. The
distinction matters: a 2% relative drop would be 0.8836. The assignment wording
and the value used in code/tests are 0.8816.

---

## 3. FastAPI service implementation

### 3.1 Lifecycle

`lab10/src/app.py` exposes `create_app(settings)` and a module-level `app`. The
model is loaded once inside an `asynccontextmanager` lifespan:

```python
artifact = load_model_artifact(runtime_settings.model_path)
app.state.artifact = artifact
```

`/predict` only reads `app.state.artifact`; it never opens the checkpoint. This
keeps request latency independent of disk I/O and makes the health endpoint a
true readiness check.

### 3.2 Endpoints

| Endpoint | Behaviour |
| --- | --- |
| `GET /health` | `status`, `model_loaded`, `model_id`, `architecture`, artifact path, uptime. Does not reload the model. |
| `POST /predict` | Validates one image, runs inference, logs the request, returns class/probabilities/confidence/latency. |
| `GET /docs` | FastAPI's generated OpenAPI UI (framework default). |

### 3.3 Validation and HTTP 400

Pydantic validates the body as `list[list[float]]` and an additional validator
enforces:

- exactly 28 rows and 28 values per row (ragged matrices rejected);
- numeric values only;
- all values finite (NaN and ±infinity rejected);
- all values within `[-1.0, 3.0]`;
- no missing or extra top-level fields.

FastAPI normally returns HTTP 422 for body-validation failures. The application
registers a `RequestValidationError` handler that returns **HTTP 400** with a
structured error list, matching the assignment. Malformed JSON also routes
through this handler.

### 3.4 Response integrity

Before returning, the service asserts that there are 10 finite probabilities in
`[0, 1]` summing to 1 within `1e-5`. A violation produces HTTP 500 rather than a
silently invalid response. Measured valid requests summed to
`1.00000004–1.00000010` in float32/JSON representation.

### 3.5 CPU-first design

- No CUDA/MPS imports or requirements.
- `torch.set_num_threads(1)` by default to avoid oversubscription when uvicorn
  dispatches synchronous endpoints to its thread pool. Controlled by
  `LAB10_TORCH_THREADS`.
- Synchronous `def predict` so Starlette runs inference in worker threads
  instead of blocking the event loop.

---

## 4. Testing and regression results

### 4.1 Suite

Command:

```bash
.venv/bin/python -m pytest lab10/tests -v
```

Measured result:

```text
43 passed, 2 warnings
```

The two warnings are third-party deprecations from Starlette's form parser and
`anyio`, not Lab 10 failures.

| Area | Tests | Examples |
| --- | ---: | --- |
| Preprocessing | 13 | shape, dtype, normalization formula, range, NaN/inf, determinism |
| API | 15 | health, load-once, valid prediction, 10 probabilities, 400 cases, logging |
| Monitoring | 11 | PSI identity/shift/zero bins, JSONL alert, 3-day policy |
| Regression | 4 | exactly 1,000 images, threshold, realistic accuracy |
| **Total** | **43** | |

Tests use FastAPI `TestClient`; no live external server is required. Logs are
redirected to a pytest temporary directory so the committed evidence files are
not polluted.

### 4.2 Regression protocol

- Dataset: official Fashion-MNIST **test** split (`train=False`).
- Selection: fixed indices `0…999`; the selection is deterministic and not
  random. The test split is never used for training, so there is no leakage.
- Evaluation: batch inference, `argmax` of the same logits used by the service.
- Threshold: `0.9016 − 0.02 = 0.8816`.

| Field | Measured |
| --- | ---: |
| Images | 1,000 |
| Correct | 917 |
| Accuracy | **0.9170** |
| Lab 8 reference | 0.9016 |
| Threshold | 0.8816 |
| Result | **PASS** |

The 0.9170 value is higher than the full-test 0.9016 because it is a different
1,000-image subset; this is expected sampling variation, not an improvement of
the model. Evidence: `lab10/results/regression_results.json`.

The regression test fails with an actionable `FileNotFoundError` if the
checkpoint or dataset is unavailable. It is not marked `skip`.

---

## 5. Load testing methodology and results

### 5.1 Method

`lab10/scripts/run_load_tests.py`:

1. Allocates a free local port and starts one uvicorn process.
2. Polls `/health` until `model_loaded=true` (measured startup: 1.70 s).
3. Runs Locust headless for 20 s at 1, 10, 50 and 100 users.
4. Uses controlled spawn rates 1, 5, 10 and 20 users/s.
5. Collects Locust's aggregated CSV row, then terminates the server in a
   `finally` block.

The Locust task sends `POST /predict` with one of 20 fixed normalized test
images, waits 10–50 ms between requests, and validates that each response has
10 probabilities summing to 1. Every request therefore exercises the full path:
HTTP, JSON, Pydantic, inference and JSONL logging.

### 5.2 Measured results

| Users | Requests | Failures | Error rate | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 440 | 0 | 0.00% | 23.11 | 9 | 11 | 13 |
| 10 | 5,110 | 0 | 0.00% | 268.83 | 5 | 11 | 20 |
| 50 | 10,799 | 0 | 0.00% | 567.90 | 54 | 80 | 99 |
| 100 | 11,100 | 0 | 0.00% | 583.73 | 120 | 180 | 210 |

Total: 27,449 requests, 0 failures. These are the actual local outcomes; the
100-user level did not overwhelm the machine, though latency rose sharply and
throughput saturated around 580 RPS.

The non-monotonic 1→10 user p50 (9 ms → 5 ms) is an **observation**, not a
measured causal effect. Plausible but unverified hypotheses include connection
or thread-pool warm-up, CPU scheduling, operating-system noise and short-run
sampling variability. This experiment did not instrument those factors, so
none is asserted as the cause. Locust's `wait_time` controls request pacing and
is not part of the measured HTTP response time; it is not offered as an
explanation. CSV percentiles are rounded to whole milliseconds.

### 5.3 Comparison with Lab 9 offline inference

| Measurement | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
| Lab 9 offline PyTorch | 1.15 | 1.34 | 1.51 |
| Lab 10 online, 1 user | 9 | 11 | 13 |

Online latency is not expected to equal offline inference. The API adds HTTP
parsing, JSON serialization/deserialization, Pydantic validation, request
logging, thread-pool dispatch and response construction. At higher concurrency,
queueing on a single uvicorn process dominates.

Evidence: `results/load_test_results.csv`, `results/load_test_summary.json`,
`reports/load_test_report.md`, `plots/load_test_latency.png`.

---

## 6. GitHub Actions CI

Workflow: `.github/workflows/lab10-ci.yml`.

Configuration:

- Triggers: every `push`, every `pull_request`, and `workflow_dispatch`.
- Runner: `ubuntu-latest`, Python 3.11.
- CPU-only PyTorch installed from the official CPU wheel index before the
  remaining requirements.
- pip cache keyed on `lab10/requirements.txt`; Fashion-MNIST cache keyed on OS.
- Test command: `python -m pytest lab10/tests -v --durations=10`.
- No secrets, no absolute paths, no dependency on a local machine.

Failure demonstration:

```yaml
workflow_dispatch:
  inputs:
    simulate_failure:
      type: boolean
      default: false
```

The extra step runs only when manually dispatched with
`simulate_failure=true`. It prints an explanatory `::error::` and exits 1
**after** the test step, so the suite is proven green and the run is red for the
documented reason. Normal pushes never execute it.

**Status:** the YAML was parsed and validated locally. No remote Actions run was
executed because the branch was not pushed. Capturing the green and red run URLs
still requires `git push` and two manual dispatches; this requirement is not
claimed as completed.

---

## 7. Monitoring and request logging

Every successful prediction appends one JSON object per line to
`lab10/logs/requests.jsonl`:

```json
{"timestamp":"2026-12-08T14:42:44.881667+00:00",
 "input_hash":"47e4dcdf…c6f379",
 "prediction":9,
 "confidence":0.9607133865356445,
 "latency_ms":14.997,
 "input_mean":-0.33612772822380066,
 "input_std":0.7631984949111938,
 "pixel_histogram_counts":[...],
 "pixel_histogram":[...]}
```

Design choices:

- No raw image is stored. The SHA-256 hash supports duplicate/identical-request
  analysis without retaining user data.
- Mean, standard deviation and a fixed 40-bin histogram are stored so
  distribution drift can be computed later. A hash alone cannot measure drift.
- Appends are protected by a per-file `threading.Lock`; records are one line and
  compact JSON.
- A logging failure is caught and logged, but does not fail an otherwise valid
  prediction.
- The committed `logs/requests.jsonl` contains three real requests produced by
  the running service; load-test logs are written to a separate ignored file.

**Live monitoring scope:** the API writes request-level telemetry only. It does
not aggregate incoming requests into windows and does not invoke `DriftMonitor`
on live traffic. PSI evaluation is performed by the separate, reproducible
`simulate_drift.py` batch pipeline over saved/simulated 500-image windows.
Continuous online drift alerting is therefore not claimed or implemented.

---

## 8. Drift detection and simulation

### 8.1 Method

PSI was selected over the KS test because it is compact, has no distributional
assumptions, and works naturally with the fixed histogram already needed for
monitoring.

Reference:

- All 60,000 Fashion-MNIST **training** images.
- Same transform: `ToTensor` + `Normalize(0.2860, 0.3530)`.
- Fixed edges: 40 equal-width bins over `[-1.0, 3.0]`.
- Reference mean `0.000115`, standard deviation `1.000069`.
- Stored in `results/drift_reference.json` with counts, proportions and metadata.

Formula:

```text
PSI = Σ_i (P_i − Q_i) · ln(P_i / Q_i)
```

where `P` is the reference proportion, `Q` the observed proportion. Zero bins
are clipped to `ε = 1e-6`, then both vectors are renormalized. This avoids
division by zero and keeps PSI finite. Alert when `PSI > 0.2`.

### 8.2 Simulation

`scripts/simulate_drift.py` reads the first 500 official test images and
evaluates one unmodified baseline window plus three distinct shifted windows.
It does not modify the dataset or checkpoint.

| Window | Mean | Std | PSI | Alert |
| --- | ---: | ---: | ---: | --- |
| Unmodified test images | 0.025676 | 1.011050 | 0.001915 | No |
| Brightness shift `+0.5` | 0.525676 | 1.011050 | 10.202007 | **Yes** |
| Contrast reduction `×0.5` | 0.012838 | 0.505525 | 11.634745 | **Yes** |
| Brightness shift `−0.5`, clipped to range | −0.311491 | 0.880082 | 10.255182 | **Yes** |

The in-distribution window is far below threshold; all three shifted windows
are far above it. The contrast mean is `0.012838`. The large PSI values are
expected: global brightness and contrast changes move most of the pixel mass
across histogram bins.

Alert evidence (`logs/monitoring.jsonl`, four records):

```text
in_distribution                psi=0.001915 alert=False
brightness_shift_+0.5          psi=10.202007 alert=True
contrast_reduction_x0.5        psi=11.634745 alert=True
brightness_shift_-0.5_clipped  psi=10.255182 alert=True
```

The three-day sequence uses the three shifted windows on 2–4 December 2026:
`alerts=[True, True, True]`. These flags are derived directly from the recorded
PSI evaluations (`observed_psi=[10.202007, 11.634745, 10.255182]`), not
hardcoded. The retraining rule evaluates to `true`, while
`automatic_retraining=false` and `requires_human_approval=true`. The unmodified
baseline is deliberately excluded from the consecutive-day sequence.

---

## 9. Retraining policy

Trigger (logical OR):

1. **Drift:** PSI alert on three consecutive calendar days.
2. **Accuracy:** relative accuracy drop greater than 5% from the verified
   baseline.

Interpretation of the 5%: **relative**, because the assignment says “drop
greater than 5%” rather than “5 percentage points”. Baseline `0.9016`, so the
trigger is accuracy below `0.9016 × 0.95 = 0.85652`. This interpretation is
recorded in `results/drift_simulation.json` and is not changed silently.

Accuracy measurement:

- Labelled holdout of at least 1,000 images from the official test split, using
  the same preprocessing.
- Compare the same metric (top-1 accuracy) against the frozen baseline 0.9016.
- Production accuracy cannot be computed without labels; the policy therefore
  assumes a labelled feedback batch or a scheduled evaluation job. This is an
  explicit limitation, not an automated claim.

Approval process:

1. Monitoring raises an alert (PSI or accuracy).
2. On-call reviews the drift report, affected classes, data source and volume.
3. Data snapshot is frozen and versioned.
4. Retraining runs on a candidate branch; no production artifact is overwritten.
5. Candidate must pass the 43-test suite and the 1,000-image regression gate
   (`accuracy ≥ 0.8816`).
6. Human owner approves rollout; rollback artifact is retained.

No automatic retraining is implemented. A metric breach creates a
recommendation, not a deployment.

---

## 10. Hidden technical debt

### 10.1 Model artifact and version management

**What:** the service loads a mutable path
(`lab07/checkpoints/baseline_teacher.pt`) by relative path. The health response
exposes `model_id` and path, but not a content hash, training commit, dataset
version or creation timestamp. Replacing that file silently changes production
behaviour; two environments can claim the same `model_id` while serving
different weights. Rollback means restoring an old file by hand.

**Impact:** non-reproducible incidents, ambiguous audit trails, unsafe rollback,
and inability to prove which weights produced a historical prediction.

**Mitigation:** write the SHA-256 of the checkpoint into the artifact metadata
and every startup log; store immutable versioned artifacts (registry or
content-addressed directory); include model version in each request log;
promote by digest, not by path; keep the previous artifact for rollback.

### 10.2 Monitoring retention and unlabelled accuracy blindness

**What:** request logs grow without bound, contain per-request histograms, and
have no retention or aggregation policy. More importantly, PSI only observes
input pixels. It cannot detect concept drift, a changed class prior, or accuracy
loss, because labels are unavailable at request time. A model can remain
“in-distribution” by PSI while being wrong.

**Impact:** disk growth, slower log processing, privacy exposure over time, and
false confidence that “no drift alert” means “the model is healthy”. The 5%
accuracy rule cannot fire automatically in the current system.

**Mitigation:** add retention/rotation (for example 30 days raw, aggregates
longer), aggregate histograms into fixed windows, add label feedback or a
scheduled labelled evaluation job, monitor prediction/confidence distributions
and per-class rates, and route alerts to an owner with a runbook.

A third, smaller debt is dependency reproducibility: `requirements.txt` pins
direct dependencies but not transitive ones. A lock file or constraints file
would make CI and local environments bit-for-bit closer.

---

## 11. Limitations

- **No public deployment.** The service runs locally. No hosting credentials
  were configured, so no public URL is claimed and no external uptime exists.
- **No remote CI evidence.** The workflow is valid YAML and mirrors the local
  test command, but GitHub Actions has not run because the branch was not pushed.
- **Single process, no auth, no rate limiting, no TLS.** Suitable for a course
  prototype; not production-safe.
- **PSI is input-only.** It does not measure accuracy or concept drift.
- **No continuous live drift alerting.** The API emits request-level telemetry,
  but window aggregation and PSI evaluation are performed by the separate batch
  script; there is no in-process or scheduled live monitor.
- **Accuracy policy needs labels.** No automated labelling pipeline exists.
- **Load results are single-run.** One 20-second run per level on one M2 laptop;
  no confidence intervals, no multi-host scaling.
- **Test subset.** The regression suite uses the first 1,000 test images, not the
  full 10,000; the full-test accuracy 0.9016 remains the reference.
- **Locust percentile rounding.** CSV percentiles are whole milliseconds.
- **No drift scheduler.** Daily evaluation is represented by a simulated
  sequence, not a cron/airflow job.

---

## 12. Conclusion

The Lab 10 prototype meets the functional core of the assignment: the existing
90.16% FP32 model is served with a validated FastAPI contract, protected by 43
passing tests including a 1,000-image regression gate at 0.8816, measured under
1/10/50/100-user load with zero failures, and surrounded by request logging,
PSI drift detection, a demonstrated alert, and a human-approved retraining
policy. The regression measurement (0.9170) and all load/drift numbers are real
local results, not fabricated.

Two mandatory items remain outside what could be completed locally: a real
GitHub Actions green run and a real red `simulate_failure` run require pushing
the branch and capturing the Actions URLs; and a public deployment requires
hosting credentials. The local service, CI definition and deployment steps are
ready for both.

---

## 13. References

1. Course document: *Lab Manual: Labs 10* (Deployment and MLOps), 2026.
2. Reddi, V. J. et al. *Machine Learning Systems: Principles and Practices of
   Engineering Data*, Chapter 10: Model Optimizations (course reading).
3. PyTorch documentation — `torch.inference_mode`, `torch.softmax`,
   `torch.load`: https://pytorch.org/docs/stable/
4. FastAPI documentation — lifespan events, request validation, testing:
   https://fastapi.tiangolo.com/
5. Pydantic documentation — validators and model configuration:
   https://docs.pydantic.dev/
6. Locust documentation — headless mode and CSV output:
   https://docs.locust.io/
7. GitHub Actions documentation — workflow syntax and `workflow_dispatch`
   inputs: https://docs.github.com/actions
8. Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing
   Intelligent Credit Scoring* — common origin of the PSI threshold conventions.
