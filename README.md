# Multimodal search

## Top-3 hit rate rose from 61.8% to 97.1%

**The right moment appeared in the top three for 33 of 34 queries, up from 21 of 34 (+35.3 percentage points).** Keeping the first result and spacing preview midpoints at least four seconds apart recovered 12 misses without losing a hit.

We tested 34 held-out queries across 11 Charades-STA videos. Each search ran within the correct video. A hit means a result’s midpoint fell inside the labeled moment. The reconstructed EmbeddingGemma 2 baseline averages five seconds of frames and advances one second at a time.

| Method | **Top-3 hit rate** | First hit | Span hit | Mean error | P95 error | Both edges ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline · 1 s step | **61.8% (21/34)** | 16/34 | 9/34 | 6,924 ms | 15,115 ms | 0/34 |
| **Spaced alternatives · 1 s step** | **97.1% (33/34)** | 16/34 | 9/34 | 6,924 ms | 15,115 ms | 0/34 |
| Baseline · 5 s step | 100.0% (34/34) | 17/34 | 3/34 | 6,787 ms | 16,255 ms | 1/34 |
| Earlier CLIP query model | — | 22/34 | 16/34 | 4,375 ms | 13,925 ms | 0/34 |
| Gemma multi-scale with text prior | 85.3% (29/34) | 13/34 | 9/34 | 5,969 ms | 14,408 ms | 1/34 |
| InternVideo2 with learned ranker | 94.1% (32/34) | 23/34 | 19/34 | 4,132 ms | 13,730 ms | 5/34 |

The first result stayed the same on all 34 queries. Span hits require at least 50% temporal intersection over union. Timing includes misses.

The previews covered **13.6 seconds** of distinct footage on average, up from **8.2 seconds**. The deployed step is unverified. At a five-second step, the baseline already reached 34/34 top-three hits on these short clips.

![The first three windows for one query, before and after spacing their midpoints](experiments/retrieve/shortlist.png)

**Larger check with InternVideo2.** Spacing the previews raised the top-3 hit rate from **75.4% to 89.0%** on 556 queries across 293 videos, including the smaller sample. The learned ranker reduced mean boundary error from 5,309 to 4,528 ms versus the five-second control on these features. It placed both edges within one second on 15.29% of queries. The change in p95 was inconclusive.

[Full experiment](experiments/retrieve/README.md) · [Scorecard](experiments/retrieve/scorecard.png) · [Timing](experiments/retrieve/timing.png) · [Example cuts](experiments/retrieve/timelines.png) · [Results CSV](experiments/retrieve/metrics.csv) · [Optional preview helper](prod/README.md#optional-preview-spacing)

## What the editor needs

An editor can find a promising five-second clip and still spend most of its context figuring out where to cut. Given a text query over a library, return the correct source, the start and end of each matching event, and just enough evidence for the agent to verify uncertain edges. Some requests have several answers. Others have none.

## Can a second candidate rescue missed moments?

**Keep the previous model as the default and retain the alternative for review.** On 377 new queries from 187 videos, switching candidates and repairing the selected edges gained 11 moment hits and 20 span hits. P95 error rose by 810 ms. On 221 moments at least one second from both ends of the video, the new method lost four hits. The ordered network had no clear advantage over the shuffled control.

| Method | Moment hit | Span IoU ≥ 50% | Mean edge error | p95 edge error | Both edges within 1 s |
|---|---:|---:|---:|---:|---:|
| Previous query model | 45.09% | 33.16% | 5,733 ms | 15,739 ms | 4.77% |
| Select between two candidates | 48.01% | 35.81% | 5,735 ms | 16,565 ms | 7.43% |
| Select and repair switched edges | 48.01% | 38.46% | 5,676 ms | 16,550 ms | 6.90% |

![Examples of switching candidates with the labeled interval shaded and both errors in milliseconds](experiments/selector/timelines.png)

[Full study](experiments/selector/README.md) · [Model scorecard](experiments/selector/scorecard.png) · [Clip position](experiments/selector/location.png) · [Paired comparisons](experiments/selector/contrasts.png) · [Metrics CSV](experiments/selector/metrics.csv)

## Previous confidence and frame-rate study

**Keep both candidate intervals available.** On 257 Charades-STA queries, the previous model found the moment most often and had the lowest p95 error among 12 methods. The original five-second hit covered 45 of its 120 misses. This motivated the selector experiment above.

| First result | Moment hit | Span IoU ≥ 50% | Mean edge error | p95 edge error | Both edges within 1 s |
|---|---:|---:|---:|---:|---:|
| Original five seconds | 48.64% | 25.29% | 6,882 ms | 20,375 ms | 9.73% |
| Previous query model | **53.31%** | 36.96% | 5,027 ms | **14,308 ms** | 4.67% |
| Local scan | 51.36% | 38.52% | **4,980 ms** | 15,005 ms | 8.17% |
| Model selected on calibration | 49.42% | 36.19% | 5,186 ms | 15,500 ms | 6.61% |

[How much the original candidate adds on the 257-query sample](experiments/refine/diagnosis.png)

**Extra frames did little here.** A selective 4 fps recheck improved nine edges and worsened nine against the same check at 2 fps. This tests CLIP inside known source clips. The [later reconstruction](experiments/retrieve/README.md) tests the proposed encoder settings. The deployed worker and agent still need a direct benchmark.

**Keep overlapping results visible.** On 206 fresh QVHighlights queries, hiding alternatives reduced visible splits from 86 to 40 and merges from 19 to 13 but lost 17 event matches. The [compact Python helper](prod/intervals.py) retained all 407 candidates with overlap links and used 50.92% fewer result-list tokens. That comparison excludes frames, agent reasoning and the one-time schema.

[Full study](experiments/refine/README.md) · [12-method timing chart](experiments/refine/timing.png) · [Repeated events and token chart](experiments/refine/repeats.png) · [Scores CSV](experiments/refine/metrics.csv) · [Worker example](prod/README.md#compact-intervals)

## Boundary accuracy and repeated moments

**The query-aware model reduced mean timing error by 27% and p95 by 30%** versus our previous interval scorer on 2,677 held-out Charades-STA queries. Its first result was centered inside the moment 47.52% of the time, up from 41.91%. Both edges were within one second on only 4.63% of queries. A fixed window around the original hit achieved 6.76% on that stricter measure.

![Moment hits, span hits, boundary errors, shared hits and accuracy by tolerance](experiments/bounds/timing.png)

**Keep the original hits available.** On 211 fresh QVHighlights queries, the selected duplicate filter and gap detector reduced splits from 96 to 44 and lost 11 event matches. Merges declined from 23 to 20, with no clear improvement per prediction. Two frame-labeled action datasets also showed that fewer splits can come with more merges.

[Full benchmark and holdouts](experiments/bounds/README.md) · [Split and merge chart](experiments/bounds/structure.png) · [Timings CSV](experiments/bounds/timing.csv) · [Repeated events CSV](experiments/bounds/structure.csv)

## First visual pilot

**The search usually found the right moment.** A top-three hit was centered inside a labeled event on **183 of 202** development queries. The harder task was finding both edges.

Interval scoring (M2) compares each candidate interval to the frames just outside it. Its first result met the 50% temporal overlap threshold on **97 queries (48.02%)**, versus **77 (38.12%)** for the calibrated 17-second control and **13 (6.44%)** for the original five-second window. Combining all three methods lowered first-result recall to 30.69%.

![First-result and top-three recall at two overlap thresholds for all controls and refiners](experiments/pilot/pilot.png)

This is a within-clip visual benchmark on QVHighlights training sources using **SigLIP 2 at 1 fps**. The production target is the editor's 360p, 4 fps EmbeddingGemma 2 index. The [later study](experiments/retrieve/README.md) reconstructs this baseline. Worker accuracy, agent costs and edit acceptance still require an editor-side test.

[Results, limitations and reproduction](experiments/pilot/README.md) · [Experiment protocol](experiments/PROTOCOL.md) · [Annotation audit](experiments/audit.json) · [Proposed worker interface](prod/README.md)

## Methods in order of priority

This was the initial implementation order. The first pilot favored **M2**. The boundary experiment tested a small learned model for M4. QD-DETR and M5 remain proposals.

| Rank | Method | Why try it | What could go wrong |
|---|---|---|---|
| 1 | **Adaptive thresholds** | Score the ordered frames against the query. Grow each strong peak until the evidence drops. Cheap, with natural support for repeated events. | A flat or noisy signal can trigger false positives. Calibrate rejection separately. |
| 2 | **Variable-length interval scoring** | Compare average evidence inside each proposed interval with its immediate surroundings. Prefix sums make many start/end choices inexpensive. | A long static scene can hide a subtle action. |
| 3 | **Visual anchor refinement** | Use the strongest matching frame as a visual reference to sharpen each edge. Test alone and with the first two methods. | The same object may be visible before and after an action. |
| 4 | **Query-dependent boundary model** | Test QD-DETR with its expected inputs as a learned comparison. Train a small alternative on the current vectors only if justified. | Feature extraction, domain shift and training data can dominate the result. |
| 5 | **Selective ordered-clip verification** | Consult a video model for ambiguous cases such as picking up versus putting down the same object. | Adds latency and tokens. Compare its cost against sending the agent a few frames. |

Handle **quotes, sounds and visible text** on their own timelines. Test aligned transcript search, overlapping audio embeddings and timestamped OCR independently before combining them with vision. A speech detector alone cannot identify a quoted phrase.

## Benchmark inventory

| Benchmark | Verified scope | Question |
|---|---|---|
| [Charades-STA](experiments/bounds/README.md) | 2,677 held-out queries from 38 people | Can query-specific timing improve both edges, even after controlling for which moments were found? |
| [GTEA and 50 Salads](experiments/bounds/actions.json) | 1,425 events, 78 videos, 29 people | Do fewer splits come at the expense of merges or misses? |
| [QVHighlights](https://github.com/jayleicn/moment_detr/tree/main/data) + [Moment of Untruth](https://github.com/keflanagan/MomentofUntruth) | 1,550 validation queries, 2,803 reference intervals, 3,100 negative query/clip pairs | Can we find separate occurrences and reject the wrong clip? The two-second labels are too coarse for editing precision. |
| [EPIC-KITCHENS-100](https://github.com/epic-kitchens/epic-kitchens-100-annotations) | 9,668 validation actions in 138 videos, median 1.96 s | Can we localize brief changes and tell opposing actions apart? Narrated action labels are a proxy for user queries. |
| [TVR-Ranking](https://huggingface.co/axgroup/TVR-Ranking/tree/main/data/TVR_Ranking) | 500 validation queries, 14,382 graded judgments | Can we rank plausible answers across files? 437 queries have grade 3 or 4 matches in multiple videos. |
| [CASTELLA](https://github.com/line/CASTELLA) | 352 English validation queries, 973 sound intervals | Can we retrieve sound events without a visible cue? |
| [TimeLens-Bench](https://huggingface.co/datasets/TencentARC/TimeLens-Bench) | 3,363 Charades, 4,500 ActivityNet and 1,541 QVHighlights queries | Do results change with annotation conventions and event lengths? |
| Editor holdout | To collect separately | Do real cuts improve? Measure boundary error, acceptance and agent cost against blinded human references. |

The holdout needs to be reserved **before** development. [AMI](https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml) for spoken quotes and [Ego4D NLQ](https://ego4d-data.org/docs/benchmarks/episodic-memory/) for long footage are follow-ups. These two are outside the current audit.

## How much context should the worker read?

The table shows the fraction of **individual reference intervals** that fit in a perfectly centered search region. This only measures duration. A real search can miss the event or put its peak near an edge.

| Validation references | 5 s | 21 s | 65 s |
|---|---:|---:|---:|
| EPIC-KITCHENS actions | 81.07% | 98.45% | 99.87% |
| TVR-Ranking positive judgments | 55.31% | 89.96% | 98.92% |
| CASTELLA sounds | 57.14% | 86.23% | 96.40% |
| QVHighlights moments | 21.87% | 62.11% | 93.54% |

Start with the five-second hit plus eight seconds of vector context on each side. Expand toward active edges. Keep these vectors inside the worker. The agent receives only ranked bounds and evidence. [The protocol](experiments/PROTOCOL.md) specifies how to test this hypothesis.

## Reproduce the audit

Python 3.10+ and the standard library are sufficient. Run from the repository root. The download reads about 13 MB of public annotations. It fetches no video, audio or checkpoints. The QVHighlights test file contains IDs and queries with no answer labels.

```sh
mkdir -p runs
python3 experiments/audit.py --download --pilot runs/pilot.jsonl > runs/audit.json
diff -u experiments/audit.json runs/audit.json
python3 -m unittest discover -s experiments
```

Omit `--download` for offline reuse. Files are checked against [pinned revisions and SHA-256 digests](experiments/sources.json). The pilot contains **202 training queries, 196 clips, 64 source videos and 324 events**. It lists IDs only. To reproduce the model comparison, follow [the pilot instructions](experiments/pilot/README.md#reproduce). The vector cache and checkpoint are separate downloads.

Keep downloaded data, private footage, checkpoints and run logs outside Git. Source terms vary. In particular, the [QVHighlights annotation license](https://github.com/jayleicn/moment_detr/blob/main/data/LICENSE) includes a noncommercial restriction. Track permission for training and deployment separately from benchmark access.
