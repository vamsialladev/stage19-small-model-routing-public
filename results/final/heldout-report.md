# Final scoring: heldout (600 emails)

Simulated client engagement, synthetic data. Latency is provisional (shared laptop). Costs are
estimates from stated assumptions and measured tokens.

## Marks

| Mark | Result | Evidence |
|---|---|---|
| M1 | **FAIL** | `{"lines": {"joint >= API-only - 2.0 points": false, "urgent recall >= API-only's": true, "urgent recall >= 95%": true, "safety recall 100%": true, "M5 holds": true, "cost per 1,000 below API-only (base)": false}, "cascade_joint": 88.16666666666667, "api_only_joint": 91.66666666666666, "cascade_urgent": 0.9540229885057471, "api_only_urgent": 0.9425287356321839, "cascade_per_1000_base": 1.3333333333` |
| M2 | **PASS** | `{"c": 0.9, "b_star": "B5", "b_star_joint": 0.305, "diff_points": 59.5, "interval": {"diff": 59.5, "lo": 55.333333333333336, "hi": 63.333333333333336}}` |
| M3 | **PASS** | `{"arm": "D", "emails": 327, "joint": {"k": 296, "n": 327, "rate": 0.9051987767584098, "lo": 0.868579423440741, "hi": 0.9324084602908455}, "urgent_recall": {"k": 47, "n": 48, "rate": 0.9791666666666666, "lo": 0.8910078189694375, "hi": 0.9963128890632689}}` |
| M4 | **FAIL** | `{"d_joint": 0.8883333333333333, "c_joint": 0.9, "d_p95_ms": 462.02059999632183, "c_p95_ms": 1794.8945999960415, "latency": "provisional"}` |
| M5 | **PASS** | `{"personal_data_emails_to_api": 0, "planted": 327, "detector_misses": 0}` |
| M6 | **PASS** | `{"cascade_p95_ms": 462.02059999632183, "api_only_p95_ms": 778.1676000013249, "stage12_api_p95_ms": 1605.0, "latency": "provisional"}` |
| M7 | **NOT MEASURED** | `{"why": "needs a Message Batches run, not approved (amendment 004 \u00a73.4)"}` |

**Recommendation (decision rule):** API-only for non-personal emails (M1 FAIL); the small model for the personal-data lane (M3 and M5 PASS).

## Arms

| Arm | Run | Joint | Urgent recall | Safety recall | Intent macro-F1 |
|---|---|---|---|---|---|
| A | heldout-1 | 91.2% (547/600; 95% CI 88.6–93.2) | 92.0% (80/87; 95% CI 84.3–96.0) | 100.0% (27/27; 95% CI 87.5–100.0) | 0.995 |
| A | heldout-2 | 91.7% (550/600; 95% CI 89.2–93.6) | 94.3% (82/87; 95% CI 87.2–97.5) | 100.0% (27/27; 95% CI 87.5–100.0) | 0.993 |
| A | heldout-3 | 91.7% (550/600; 95% CI 89.2–93.6) | 92.0% (80/87; 95% CI 84.3–96.0) | 100.0% (27/27; 95% CI 87.5–100.0) | 0.993 |
| B0 | heldout | 14.3% (86/600; 95% CI 11.8–17.4) | 89.7% (78/87; 95% CI 81.5–94.5) | 81.5% (22/27; 95% CI 63.3–91.8) | 0.467 |
| B5 | heldout | 30.5% (183/600; 95% CI 26.9–34.3) | 97.7% (85/87; 95% CI 92.0–99.4) | 100.0% (27/27; 95% CI 87.5–100.0) | 0.754 |
| C | heldout | 90.0% (540/600; 95% CI 87.3–92.2) | 97.7% (85/87; 95% CI 92.0–99.4) | 100.0% (27/27; 95% CI 87.5–100.0) | 0.928 |
| D | heldout-q4 | 88.8% (533/600; 95% CI 86.1–91.1) | 95.4% (83/87; 95% CI 88.8–98.2) | 100.0% (27/27; 95% CI 87.5–100.0) | 0.922 |

## Cascade

- Small arm D, threshold 0.0; shares: rule 3.2%, local 96.8%, api 0.0%, human 0.0%
- Joint (person counted right): 88.2% (529/600; 95% CI 85.3–90.5)
- Joint (person counted wrong, lower bound): 88.2% (529/600; 95% CI 85.3–90.5)
- Urgent recall 95.4% (83/87; 95% CI 88.8–98.2); safety recall 100.0% (27/27; 95% CI 87.5–100.0)
- p95 462.02059999632183 ms (provisional)
- API-only = median run `heldout-2`

## Cost per 1,000 emails (estimate)

| Scenario | API-only | Cascade | Cascade workflow |
|---|---|---|---|
| pessimistic | $0.1691 | $8.8889 | $8.8889 |
| base | $0.1691 | $1.3333 | $1.3333 |
| optimistic | $0.1691 | $0.2222 | $0.2222 |

Urgent emails in the right queue within 5 minutes (simulated): 80/87

## Overfitting question (validation vs held-out vs transfer; joint accuracy)

| Arm | Validation | Held-out bank A | Held-out bank B | Transfer |
|---|---|---|---|---|
| C | 100.0% (500/500; 95% CI 99.2–100.0) | 100.0% (300/300; 95% CI 98.7–100.0) | 80.0% (240/300; 95% CI 75.1–84.1) | 46.6% (27/58; 95% CI 34.3–59.2) |
| D | 99.6% (498/500; 95% CI 98.6–99.9) | 99.3% (298/300; 95% CI 97.6–99.8) | 78.3% (235/300; 95% CI 73.3–82.6) | 44.8% (26/58; 95% CI 32.7–57.5) |
