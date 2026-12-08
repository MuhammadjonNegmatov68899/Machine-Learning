# Lab 10 — Locust Load Test Report

- Service: `lab10.src.app:app` (`baseline_fp32_baselinecnn`)
- Host: `http://127.0.0.1:64445`
- Duration per level: 20s
- Scenario: `POST /predict` with one normalized 28×28 image per request
- Spawn rates (users/s): 1→1, 10→5, 50→10, 100→20

## Measured results

| Users | Requests | Failures | Error rate (%) | RPS | p50 (ms) | p95 (ms) | p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 440 | 0 | 0.0 | 23.113 | 9.0 | 11.0 | 13.0 |
| 10 | 5110 | 0 | 0.0 | 268.8326 | 5.0 | 11.0 | 20.0 |
| 50 | 10799 | 0 | 0.0 | 567.9028 | 54.0 | 80.0 | 99.0 |
| 100 | 11100 | 0 | 0.0 | 583.73 | 120.0 | 180.0 | 210.0 |

The 1-user p50 (9.0 ms) is higher than the 10-user p50 (5.0 ms). This is reported as an observation, not a measured causal effect. Possible causes include connection/thread-pool warm-up, CPU scheduling, operating-system noise and short-run sampling variability; this run did not instrument them. Locust `wait_time` controls request pacing and is not part of the measured HTTP response time.

## Comparison with offline Lab 9 inference

| Measurement | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
| Lab 9 offline PyTorch | 1.1479 | 1.3367 | 1.5050 |
| Lab 10 online API, 1 user | 9.0000 | 11.0000 | 13.0000 |

Online latency is not identical to offline model inference. It additionally includes HTTP parsing, JSON serialization/deserialization, Pydantic validation, request logging, thread-pool dispatch and response construction. The 1-user run is the closest comparison; higher concurrency adds queueing on the single uvicorn process.

## Observations

- All levels completed: True
- Total requests: 27449
- Total failures: 0
- Load was generated against the real service; no latency values were fabricated.
- The server was started and stopped by `lab10/scripts/run_load_tests.py`.

## Reproduction

```bash
.venv/bin/python lab10/scripts/run_load_tests.py
```
