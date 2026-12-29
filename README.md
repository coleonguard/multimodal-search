# Multimodal search

**Problem.** An editor can find a promising five-second clip and still spend most of its context figuring out where to cut. Given a text query over a library, return the correct source, the start and end of each matching event, and just enough evidence for the agent to verify uncertain edges. Some requests have several answers. Others have none.

**First experiment.** Keep the existing 360p, 4 fps EmbeddingGemma 2 index. Replay the same five-second hits through three inexpensive boundary estimators. Measure how often the right occurrence is already in the top three before changing the encoder.

[Experiment protocol](experiments/PROTOCOL.md) · [Annotation results](experiments/audit.json) · [Proposed worker interface](prod/README.md)

## Methods in order of priority

This is an implementation ranking based on expected usefulness, reuse of existing vectors and cost. Model comparisons are pending.

| Rank | Method | Why try it | What could go wrong |
|---|---|---|---|
| 1 | **Adaptive thresholds** | Score the ordered frames against the query. Grow each strong peak until the evidence drops. Cheap, with natural support for repeated events. | A flat or noisy signal can trigger false positives. Calibrate rejection separately. |
| 2 | **Variable-length interval scoring** | Compare average evidence inside each proposed interval with its immediate surroundings. Prefix sums make many start/end choices inexpensive. | A long static scene can hide a subtle action. |
| 3 | **Visual anchor refinement** | Use the strongest matching frame as a visual reference to sharpen each edge. Test alone and with the first two methods. | The same object may be visible before and after an action. |
| 4 | **Query-dependent boundary model** | Test QD-DETR with its expected inputs as a learned comparison. Train a small alternative on the current vectors only if justified. | Feature extraction, domain shift and training data can dominate the result. |
| 5 | **Selective ordered-clip verification** | Consult a video model for ambiguous cases such as picking up versus putting down the same object. | Adds latency and tokens. Compare its cost against sending the agent a few frames. |

Handle **quotes, sounds and visible text** on their own timelines. Test aligned transcript search, overlapping audio embeddings and timestamped OCR independently before combining them with vision. A speech detector alone cannot identify a quoted phrase.

## Benchmarks in run order

| Benchmark | Verified scope | Question |
|---|---|---|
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

Omit `--download` for offline reuse. Files are checked against [pinned revisions and SHA-256 digests](experiments/sources.json). The pilot contains **202 training queries, 196 clips, 64 source videos and 324 events**. It lists IDs only. Next, obtain the corresponding [authorized media or precomputed features](https://github.com/jayleicn/moment_detr), cache the baseline hits and run the first three methods. A run with released CLIP features is a proxy for an EmbeddingGemma 2 run. No model accuracy or token savings have been measured yet.

Keep downloaded data, private footage, checkpoints and run logs outside Git. Source terms vary. In particular, the [QVHighlights annotation license](https://github.com/jayleicn/moment_detr/blob/main/data/LICENSE) includes a noncommercial restriction. Track permission for training and deployment separately from benchmark access.
