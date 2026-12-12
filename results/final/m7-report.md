# Mark M7 (batch): **PASS**

Simulated client engagement, synthetic data. Measured by amendment 005 on the 600 held-out emails.

| Line | Holds |
|---|---|
| batch cost per 1,000 <= 60% of real time | yes |
| every request returned within 24 hours | yes |
| the workload holds no urgent email | yes |

- Cost per 1,000: batch $0.0846 vs real time $0.1691 (heldout-2); ratio 0.500 (limit 0.60). Batch spend $0.0507.
- Turnaround 138 s (limit 86,400); counts {'canceled': 0, 'errored': 0, 'expired': 0, 'processing': 0, 'succeeded': 600}.
- Workload (API-only for non-personal emails (cascade at threshold 1.01), local pass D): 257 emails to the API, 101 deferred, of which 0 urgent and 3 normal in the gold labels. The frozen cascade (threshold 0) defers 0.
- Joint accuracy: batch 91.7% (550/600; 95% CI 89.2–93.6), real time 91.7% (550/600; 95% CI 89.2–93.6); same label 594/600.
