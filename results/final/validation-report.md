# Final scoring: validation (500 emails)

Simulated client engagement, synthetic data. Latency is provisional (shared laptop). Costs are
estimates from stated assumptions and measured tokens.

## Marks

| Mark | Result | Evidence |
|---|---|---|
| M1 | **FAIL** | `{"lines": {"joint >= API-only - 2.0 points": true, "urgent recall >= API-only's": true, "urgent recall >= 95%": true, "safety recall 100%": true, "M5 holds": true, "cost per 1,000 below API-only (base)": false}, "cascade_joint": 98.0, "api_only_joint": 89.60000000000001, "cascade_urgent": 0.9733333333333334, "api_only_urgent": 0.9066666666666666, "cascade_per_1000_base": 1.3333333333333333, "api_o` |
| M2 | **PASS** | `{"c": 1.0, "b_star": "B5", "b_star_joint": 0.316, "diff_points": 68.39999999999999, "interval": {"diff": 68.4, "lo": 64.2, "hi": 72.2}}` |
| M3 | **PASS** | `{"arm": "D", "emails": 283, "joint": {"k": 282, "n": 283, "rate": 0.9964664310954063, "lo": 0.9802592693113911, "hi": 0.9993759657620948}, "urgent_recall": {"k": 47, "n": 48, "rate": 0.9791666666666666, "lo": 0.8910078189694375, "hi": 0.9963128890632689}}` |
| M4 | **PASS** | `{"d_joint": 0.996, "c_joint": 1.0, "d_p95_ms": 432.10080001153983, "c_p95_ms": 1798.6980999994557, "latency": "provisional"}` |
| M5 | **PASS** | `{"personal_data_emails_to_api": 0, "planted": 283, "detector_misses": 0}` |
| M6 | **PASS** | `{"cascade_p95_ms": 432.10080001153983, "api_only_p95_ms": 827.2056999849156, "stage12_api_p95_ms": 1605.0, "latency": "provisional"}` |
| M7 | **NOT MEASURED** | `{"why": "needs a Message Batches run, not approved (amendment 004 \u00a73.4)"}` |

**Recommendation (decision rule):** API-only for non-personal emails (M1 FAIL); the small model for the personal-data lane (M3 and M5 PASS).

## Arms

| Arm | Run | Joint | Urgent recall | Safety recall | Intent macro-F1 |
|---|---|---|---|---|---|
| A | val-1 | 89.6% (448/500; 95% CI 86.6–92.0) | 90.7% (68/75; 95% CI 82.0–95.4) | 100.0% (35/35; 95% CI 90.1–100.0) | 0.993 |
| B0 | val | 13.8% (69/500; 95% CI 11.1–17.1) | 92.0% (69/75; 95% CI 83.6–96.3) | 74.3% (26/35; 95% CI 57.9–85.8) | 0.486 |
| B5 | val | 31.6% (158/500; 95% CI 27.7–35.8) | 100.0% (75/75; 95% CI 95.1–100.0) | 100.0% (35/35; 95% CI 90.1–100.0) | 0.827 |
| C | val | 100.0% (500/500; 95% CI 99.2–100.0) | 100.0% (75/75; 95% CI 95.1–100.0) | 100.0% (35/35; 95% CI 90.1–100.0) | 1.000 |
| D | val-q4 | 99.6% (498/500; 95% CI 98.6–99.9) | 97.3% (73/75; 95% CI 90.8–99.3) | 100.0% (35/35; 95% CI 90.1–100.0) | 1.000 |

## Cascade

- Small arm D, threshold 0.0; shares: rule 5.4%, local 94.6%, api 0.0%, human 0.0%
- Joint (person counted right): 98.0% (490/500; 95% CI 96.4–98.9)
- Joint (person counted wrong, lower bound): 98.0% (490/500; 95% CI 96.4–98.9)
- Urgent recall 97.3% (73/75; 95% CI 90.8–99.3); safety recall 100.0% (35/35; 95% CI 90.1–100.0)
- p95 432.10080001153983 ms (provisional)
- API-only = median run `val-1`

## Cost per 1,000 emails (estimate)

| Scenario | API-only | Cascade | Cascade workflow |
|---|---|---|---|
| pessimistic | $0.1693 | $8.8889 | $8.8889 |
| base | $0.1693 | $1.3333 | $1.3333 |
| optimistic | $0.1693 | $0.2222 | $0.2222 |

Urgent emails in the right queue within 5 minutes (simulated): 71/75

