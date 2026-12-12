# Final scoring: transfer (58 emails)

Simulated client engagement, synthetic data. Latency is provisional (shared laptop). Costs are
estimates from stated assumptions and measured tokens.

## Marks

| Mark | Result | Evidence |
|---|---|---|
| M1 | **NOT MEASURED** | `{"why": "no API answers on this split (amendment 004 \u00a73.3)"}` |
| M2 | **PASS** | `{"c": 0.46551724137931033, "b_star": "B5", "b_star_joint": 0.10344827586206896, "diff_points": 36.206896551724135, "interval": {"diff": 36.206896551724135, "lo": 22.413793103448278, "hi": 50.0}}` |
| M3 | **FAIL** | `{"arm": "D", "emails": 48, "joint": {"k": 20, "n": 48, "rate": 0.4166666666666667, "lo": 0.28849667689106706, "hi": 0.5571866782336797}, "urgent_recall": {"k": 1, "n": 2, "rate": 0.5, "lo": 0.09453120463920084, "hi": 0.9054687953607992}}` |
| M4 | **FAIL** | `{"d_joint": 0.4482758620689655, "c_joint": 0.46551724137931033, "d_p95_ms": 477.0048999998835, "c_p95_ms": 1949.3289000020013, "latency": "provisional"}` |
| M5 | **PASS** | `{"personal_data_emails_to_api": 0, "planted": 48, "detector_misses": 0}` |
| M6 | **NOT MEASURED** | `{"why": "no API latency on this split"}` |
| M7 | **NOT MEASURED** | `{"why": "needs a Message Batches run, not approved (amendment 004 \u00a73.4)"}` |

**Recommendation (decision rule):** No recommendation on this split (M1 not measured).

## Arms

| Arm | Run | Joint | Urgent recall | Safety recall | Intent macro-F1 |
|---|---|---|---|---|---|
| B0 | transfer | 13.8% (8/58; 95% CI 7.2–24.9) | 100.0% (2/2; 95% CI 34.2–100.0) | 100.0% (2/2; 95% CI 34.2–100.0) | 0.387 |
| B5 | transfer | 10.3% (6/58; 95% CI 4.8–20.8) | 100.0% (2/2; 95% CI 34.2–100.0) | 100.0% (2/2; 95% CI 34.2–100.0) | 0.472 |
| C | transfer | 46.6% (27/58; 95% CI 34.3–59.2) | 50.0% (1/2; 95% CI 9.5–90.5) | 50.0% (1/2; 95% CI 9.5–90.5) | 0.781 |
| D | transfer-q4 | 44.8% (26/58; 95% CI 32.7–57.5) | 50.0% (1/2; 95% CI 9.5–90.5) | 50.0% (1/2; 95% CI 9.5–90.5) | 0.757 |

## Cascade

- Small arm D, threshold 0.0; shares: rule 3.4%, local 96.6%, api 0.0%, human 0.0%
- Joint (person counted right): 44.8% (26/58; 95% CI 32.7–57.5)
- Joint (person counted wrong, lower bound): 44.8% (26/58; 95% CI 32.7–57.5)
- Urgent recall 50.0% (1/2; 95% CI 9.5–90.5); safety recall 50.0% (1/2; 95% CI 9.5–90.5)
- p95 477.0048999998835 ms (provisional)

## Cost per 1,000 emails (estimate)

| Scenario | API-only | Cascade | Cascade workflow |
|---|---|---|---|
| pessimistic | n/a | $8.8889 | $8.8889 |
| base | n/a | $1.3333 | $1.3333 |
| optimistic | n/a | $0.2222 | $0.2222 |

Urgent emails in the right queue within 5 minutes (simulated): 1/2

