# Video script (about 90 seconds)

First person, spoken by me, natural and conversational. Simulated client and synthetic data. Every number I say is a
measured number from a scored report; each one is in the Results Explorer (`explorer/`) with a Source button. If an AI
voice is used before I record my own, the video is labelled "AI-narrated" on screen and here.

Recorded from the Results Explorer only ($0: no model, no key). Latency comes from the free-machine re-run on
12 December (verification-log row 48). If anything on screen differs from this script, I say what it shows; the script
follows the screen, never the other way round.

## Shot list

| Time | Shot (tested input) | What I say |
|---|---|---|
| 0:00-0:06 | Title card: "Small model, fine-tuning, routing and batch · Stage 19 · simulated client, synthetic data" | "This is stage nineteen: could a small model, fine-tuned and run on a CPU, sort a hotel's guest emails instead of a big API model?" |
| 0:06-0:20 | Explorer, Overview: the three overfitting metrics | "I fine-tuned a small open model. On emails phrased like its training data it scored a hundred percent. On new phrasing, eighty. On real-style email from an earlier stage, forty-seven. It overfit." |
| 0:20-0:32 | Overview: the red "confident safety miss" box | "This one matters most. A guest wrote that a staff member was in their room. That's a safety emergency. The model called it a complaint, not urgent, with a confidence of 0.9997. A confidence threshold can't catch a model that is sure and wrong." |
| 0:32-0:46 | Marks tab: the held-out marks, then the transfer M3 row | "I wrote the pass marks before training. The cascade missed its accuracy mark and cost more than the API. Four-bit quantization missed its mark by a fraction of a point. And on real-style email, the personal-data lane failed too." |
| 0:46-0:56 | Overview: the decision rule line | "So the rule I registered says: use the API for ordinary emails. The small model was meant for emails with personal data, and it isn't ready for that yet." |
| 0:56-1:08 | Batch tab: turnaround, urgent held back, spend | "Batch did pass. Six hundred emails came back in a hundred and thirty-eight seconds, at half the real-time price, and none of the emails it would hold back were urgent." |
| 1:08-1:18 | Cost tab, then Latency tab | "At this volume the API costs seventeen cents per thousand emails, against about a dollar thirty-three for the cascade's server. On a free machine, the four-bit model takes about four hundred and fifty milliseconds per email at the ninety-fifth percentile, on a laptop processor." |
| 1:18-1:30 | Overview "Read these before the numbers", then one Source popover | "Every number here has a source button that quotes its log row. The honest answer was no, and that's the result I'm publishing. Thanks for watching." |

## Numbers said, and where each one comes from

| Said | Explorer figure | Stored file |
|---|---|---|
| A hundred percent / eighty / forty-seven | `fit-bank-a`, `fit-bank-b`, `fit-transfer` | `results/final/heldout-report.json` (`overfitting`), `results/final/transfer-report.json` |
| Confidence 0.9997 on the safety email | `safety-miss` | `results/runs/transfer-q4/D-transfer.jsonl` (entry `transfer-X04`) |
| Cascade missed its mark; 4-bit missed by a fraction of a point; personal-data lane failed on real-style email | `m1`, `m4` (1.2 points, limit 1.0), `t-m3` | `results/final/heldout-report.json`, `results/final/transfer-report.json` |
| Use the API for ordinary emails | `decision` | `results/final/heldout-report.json` (`recommendation`) |
| Six hundred emails, a hundred and thirty-eight seconds, half price, none urgent held back | `batch-turnaround`, `m7` (ratio 0.500), `batch-deferred-urgent` | `results/final/m7-report.json` |
| Seventeen cents vs about a dollar thirty-three per thousand | `cost-api`, `cost-cascade` | `results/final/heldout-report.json` (`cost.by_scenario.base`) |
| About four hundred and fifty milliseconds at the ninety-fifth percentile (449 ms), free machine | `lat-d` | `results/latency/lat-q4-free.json` (`all.p95`) |

Not said, on purpose: the arms table (A 91.7%, C 90.0%, D 88.8%) and the spend; both are in the Explorer.

## Notes for recording

- Laptop on mains. Close other apps; 1280×800 window; no personal bookmarks or tabs on screen.
- The Explorer runs locally: `python -m streamlit run explorer/streamlit_app.py` (no key, no model), or use the
  hosted one: https://stage19-small-model-routing-explorer.streamlit.app/ (live since 2026-12-13).
- Labels on screen at the end: "Simulated client engagement · synthetic data" and, if used, "AI-narrated".

## AI narration (used in docs/video/demo-ai-voice.mp4)

Until I record my own voice, the demo video (1:41) is narrated by an AI voice (Kokoro `af_heart`, local) and labelled "AI-narrated" on screen and here. It was recorded from a local run of the Stage 19 Results Explorer (the commit on main) with Playwright; the captions are the narration, timed to the voice. `/` marks a pause.

| Step | Narration |
|---|---|
| intro | Stage nineteen: made-up hotel data, stored results from real runs. / Could a small model, fine-tuned and run on a laptop processor, sort guest emails instead of a big API model? |
| overfit | I fine-tuned a small open model. / On familiar phrasing it scored a hundred percent; / on new phrasing, eighty; / on real-style email, forty-seven. / It overfit. |
| miss | The result that matters most: / a guest wrote that a staff member was in their room. / The model called it a complaint, not urgent, with a confidence of zero point nine nine nine seven. |
| source | Every figure has a Source button that quotes its log row. |
| decision | So the rule I wrote before training says: use the API. / The personal-data lane isn't ready. |
| marks | Every mark is shown as measured. / The cascade and four-bit quantization missed their marks, |
| marks_transfer | and on real-style email, so did the personal-data lane. |
| batch | Batch passed: / six hundred emails back in a hundred and thirty-eight seconds, at half price, / with no urgent email held back. |
| cost | The API costs about seventeen cents per thousand emails; / the cascade's server, about a dollar thirty-three. Both are estimates. |
| latency | On a free machine, the four-bit model takes about four hundred and fifty milliseconds per email, at the ninety-fifth percentile. |
| close | The honest answer was no, and that's what I'm publishing. |
