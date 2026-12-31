# Multimodal Search

Find a moment in a video from a text description. The Python worker indexes local footage once and returns ranked previews with start and end times, a peak frame and small regions to verify at each edge. It can also search frame vectors from an existing index.

[Choose a model](#choose-a-model) · [Python worker](prod/) · [See an example](#preview-example) · [Run the worker](#run-the-worker) · [Compare methods](#benchmark) · [Inspect the data](#training-and-test-data) · [Reproduce the results](#reproduce-the-results)

The worker searches one known video at a time. Use its results to inspect candidate cuts against the source. Cross-file search, audio retrieval, on-screen text and verification by the editing agent remain separate evaluation tasks.

## Choose a model

**For a commercial worker, pass `--profile commercial` or `profile="commercial"` on every search.** Profiles change how the worker ranks candidate intervals. Both use the same saved frame index.

| Option | Python | Model and training data | Use |
|---|---|---|---|
| [Commercial Multi](prod/rankers/commercial/) | `profile="commercial"` | [`multi-breakfast-fineart-v1`](prod/rankers/commercial/multi.json) · Breakfast Actions visual features and timings, FineART subtask durations | Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Include the [attribution](prod/rankers/commercial/README.md). |
| [Research Multi](prod/rankers/research/) | `profile="research"` | [`multi-charades-v1`](prod/rankers/research/multi.json) · original Charades-STA calibration | [Research and evaluation](prod/rankers/research/CHARADES-LICENSE.txt). Existing `mode="multi"` calls without a profile keep this behavior. |
| Fixed, default | `mode="fixed"` | Five-second cosine search, no fitted interval weights | No ranker files needed. |

The optional [EmbeddingGemma 2 encoder](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/daa72c51243991dfcaf9f9137d2c573d8f7790c0) is shared and unchanged under Apache 2.0. The commercial profile covers the data used for **interval ranking**. Its provenance does not extend to the encoder's pretraining corpus, other experiments or user footage.

[Production configuration](prod/README.md#ranker-profiles) · [Commercial training and held-out results](experiments/commercial/) · [Original research benchmark](#benchmark)

## Preview example

Five-second windows that start one second apart share four seconds of footage. A search can therefore return three high-scoring previews of almost the same action.

[![Three overlapping search results miss the labeled moment from 8.00 to 16.10 seconds. Spacing the previews keeps the first result and moves two midpoints inside the reference.](experiments/retrieve/shortlist.png)](experiments/retrieve/README.md)

In this example, the shaded region marks the labeled event from **8.00 to 16.10 seconds**. Each dot marks the midpoint of a returned window. The first preview starts at 17 seconds in both rows. Spacing the alternatives places the second midpoint at 15.5 seconds and the third at 8.5 seconds. The three previews cover 14 seconds of distinct footage, up from seven.

## Run the worker

Use Python 3.12 with FFmpeg and ffprobe on the worker's path. Run these commands from the directory containing [prod/](prod/). The model setup downloads the pinned ONNX files and tokenizer once. Indexing and search run locally.

```sh
python -m pip install -r prod/requirements.txt
python -m prod models
mkdir -p data
python -m prod index clip.mp4 data/clip_17.v3.npz --asset-id clip_17 --asset-version 3
python -m prod search data/clip_17.v3.npz "someone opens the door" --profile commercial
```

For a service, [reuse the encoder and index in Python](prod/README.md#python-worker). If you already have frame and query embeddings, [use the NumPy interface](prod/README.md#existing-embeddings) to skip model setup and decoding.

### Run the preview helper

Run this example from the repository root with Python 3.12. The [helper](prod/intervals.py) uses only the standard library. The example uses the windows above with illustrative scores.

```python
from prod.intervals import Hit, preview_ranks

hits = [
    Hit(17000, 22000, 0.94),
    Hit(16000, 21000, 0.92),
    Hit(15000, 20000, 0.91),
    Hit(13000, 18000, 0.86),
    Hit(6000, 11000, 0.79),
]

ranks = preview_ranks(hits, limit=3, min_gap_ms=4000)
print(ranks)  # [1, 4, 5]
```

Pass the full list in score order for one version of one video. Each `Hit` contains a start time, an end time and a score. Times are in milliseconds relative to the source. The end is exclusive.

The helper returns one-based ranks into the input list. It keeps the first result and accepts another only when its midpoint is far enough from every selected midpoint. Fewer than three results can qualify. For requests such as “find every occurrence,” retain the complete list and use [overlap links](prod/README.md#compact-intervals) to identify related candidates.

## How retrieval works

1. **Index frames.** The reconstructed baseline samples 360p video at 4 fps. EmbeddingGemma 2 produces a separate vector for each frame.
2. **Rank windows.** The [baseline search](experiments/retrieve/rank.py) averages 20 consecutive frame vectors per five-second window. It ranks windows by cosine similarity to the text query. The main comparison advances one second at a time.
3. **Select previews or estimate boundaries.** Preview spacing changes which alternatives the editor sees. The multi-scale method scores intervals from 2 to 24 seconds. The [learned ranker](experiments/retrieve/learned.py) also uses evidence near each boundary and estimates of event position and duration from the query.

The [worker](prod/search.py) implements spaced five-second previews and the two visual Multi profiles above. The boosted ranker, text priors and InternVideo2 projection in the historical study remain [research experiments](experiments/retrieve/).

## Commercial ranker evaluation

On [364 held-out action queries](experiments/commercial/results.json) from 92 Breakfast recordings and 13 unseen participants, Commercial Multi returned 115 first intervals with at least 50% temporal intersection over union, versus 97 for Research Multi. Top-three midpoint hits were 254 versus 255. Both edges landed within one second in 7 versus 13 cases.

This test used action examples from other people as queries against reduced visual features. It measures interval ranking on long recordings. See [the full comparison, timing errors and limitations](experiments/commercial/README.md).

**Text search check.** On one [separate FineART video](experiments/commercial/README.md#end-to-end-check) with seven similar commands, Commercial Multi found 2/7 in the top three, Research Multi found 1/7 and fixed found 0/7. All three missed every first choice. Verify previews before editing, especially for repeated actions.

## Benchmark

**Historical research results.** The following tables report the original Charades-STA experiments. The commercial profile was fitted separately and does not inherit these scores.

A **top-3 hit** means at least one of the first three preview midpoints falls inside the labeled event. A **first hit** applies the same test to the first result. A **span hit** requires the first interval to overlap the reference with a temporal intersection over union of at least 0.50.

Mean and P95 errors pool absolute start and end errors from every first result, including misses. The final column counts queries where both boundaries fall within one second of the reference.

### Paired comparison

All methods below used the same 34 held-out Charades-STA queries from 11 videos. The baseline follows the described indexing method. The deployed worker’s exact window step and model settings remain unverified.

| Method | Top-3 hit rate | First hit | Span hit | Mean error | P95 error | Both edges ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline, 1 s step | 61.8% (21/34) | 16/34 | 9/34 | 6,924 ms | 15,115 ms | 0/34 |
| Spaced previews, 1 s step | **97.1% (33/34)** | 16/34 | 9/34 | 6,924 ms | 15,115 ms | 0/34 |
| Baseline, 5 s step | 100% (34/34) | 17/34 | 3/34 | 6,787 ms | 16,255 ms | 1/34 |
| CLIP query model | — | 22/34 | 16/34 | 4,375 ms | 13,925 ms | 0/34 |
| Gemma multi-scale with text prior | 85.3% (29/34) | 13/34 | 9/34 | 5,969 ms | 14,408 ms | 1/34 |
| InternVideo2 with learned ranker | 94.1% (32/34) | 23/34 | 19/34 | 4,132 ms | 13,730 ms | 5/34 |

At a one-second step, spacing the previews recovered 12 missed moments and preserved all 21 previous hits. The paired increase was 35.3 percentage points (95% interval +14.8 to +52.6). The first result stayed unchanged. Average footage covered by the previews increased from 8.2 to 13.6 seconds. Actual viewing time was not measured.

With a five-second step, the baseline placed all 34 moments in the top three. Only three first results met the span threshold. The CLIP query model returns one interval, so its top-3 rate is omitted.

### Larger comparison

These methods use the same InternVideo2 video features and a fitted projection from CLIP text vectors. The 556-query sample includes the 34 queries above. The five-second control here uses InternVideo2 throughout.

| Method | Top-3 hit rate | First hit | Span hit | Mean error | P95 error | Both edges ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Five-second control | 75.36% | 64.21% | 37.95% | 5,309 ms | 17,245 ms | 8.99% |
| Spaced previews | **89.03%** | 64.21% | 37.95% | 5,309 ms | 17,245 ms | 8.99% |
| Multi-scale with text prior | 87.59% | 63.85% | 54.32% | 4,599 ms | 17,200 ms | 10.07% |
| Learned ranker | 87.59% | 67.45% | 52.88% | 4,528 ms | 16,490 ms | 15.29% |

Spacing the previews gained 83 top-3 hits and lost seven. The learned ranker reduced mean boundary error by 781 ms relative to the five-second control (95% interval 445 to 1,083 ms lower). The P95 change was uncertain. Even with the learned ranker, only 85 of 556 first results placed both boundaries within one second of the reference.

[![Share of queries with both boundaries inside each timing tolerance, with paired uncertainty intervals for mean and P95 error](experiments/retrieve/timing.png)](experiments/retrieve/results.json)

[All methods](experiments/retrieve/scorecard.png) · [Example boundaries](experiments/retrieve/timelines.png) · [Metrics CSV](experiments/retrieve/metrics.csv) · [Paired comparisons](experiments/retrieve/results.json)

## Training and test data

The splits below belong to the historical research benchmark. See the [commercial split and data credits](experiments/commercial/README.md) for the current production option.

| Charades-STA sample | Queries | Videos | Participants |
|---|---:|---:|---:|
| Training | 4,695 | 2,680 | 110 |
| Calibration | 1,552 | 808 | 35 |
| Held-out evaluation | 556 | 293 | 20 |
| Paired subset of the evaluation | 34 | 11 | 11 |

Training, calibration and evaluation used separate participants. The [reservation script](experiments/retrieve/panel.py) excludes videos from previous test rounds and normalized query duplicates. Some evaluation participants appeared in earlier tests on other footage. The [duplicate checks](experiments/retrieve/bridge.py) excluded four of 297 reserved videos.

The paired subset contains one clip per qualifying participant. Each clip lasts 12 to 28 seconds and has at least two queries. Three previews can cover much of a short recording. The study reports [results for interior events](experiments/retrieve/results.json) separately and estimates uncertainty with 2,000 paired bootstrap samples of whole participants. Annotation times may differ from an editor’s preferred cuts.

<details>
<summary>Additional datasets and reference durations</summary>

The [annotation audit](experiments/audit.json) measures the scope of benchmark datasets. The tables above use Charades-STA alone.

| Dataset | Scope | Evaluation task |
|---|---|---|
| [GTEA and 50 Salads](experiments/bounds/actions.json) | 1,425 events in 78 videos from 29 people | Splits, merges and misses |
| [QVHighlights](https://github.com/jayleicn/moment_detr/tree/main/data) and [Moment of Untruth](https://github.com/keflanagan/MomentofUntruth) | 1,550 validation queries, 2,803 reference intervals and 3,100 negative query–clip pairs | Repeated moments and queries with no match |
| [EPIC-KITCHENS-100](https://github.com/epic-kitchens/epic-kitchens-100-annotations) | 9,668 validation actions in 138 videos | Short actions and opposing movements |
| [TVR-Ranking](https://huggingface.co/axgroup/TVR-Ranking/tree/main/data/TVR_Ranking) | 500 validation queries and 14,382 graded judgments | Ranking matches across files |
| [CASTELLA](https://github.com/line/CASTELLA) | 352 English validation queries and 973 sound intervals | Sound events without visible cues |
| [TimeLens-Bench](https://huggingface.co/datasets/TencentARC/TimeLens-Bench) | 3,363 Charades, 4,500 ActivityNet and 1,541 QVHighlights queries | Sensitivity to annotation conventions |

Each percentage below is the share of labeled intervals short enough to fit entirely within a window of the given length, assuming perfect centering. This estimates how much context a worker may need before it can locate both boundaries.

| Validation references | 5 s | 21 s | 65 s |
|---|---:|---:|---:|
| EPIC-KITCHENS actions | 81.07% | 98.45% | 99.87% |
| TVR-Ranking positive judgments | 55.31% | 89.96% | 98.92% |
| CASTELLA sounds | 57.14% | 86.23% | 96.40% |
| QVHighlights moments | 21.87% | 62.11% | 93.54% |

</details>

## Reproduce the results

For Commercial Multi, follow the [independent retraining steps](experiments/commercial/README.md#reproduce). The training command reads only the pinned Breakfast and FineART files.

The [retrieval study](experiments/retrieve/README.md#reproduce) lists the dependencies, data preparation, model downloads and scoring commands for Python 3.12 and FFmpeg. The [calibration record](experiments/retrieve/lock.json) contains the chosen settings and input checksums. The repository includes aggregate results and figures. Full inference requires the external video and feature archives.

### Reproduce the audit

The annotation audit runs with Python 3.10 or newer and the standard library. Run from the repository root. The download retrieves about 13 MB of public annotations. Omit `--download` to reuse a populated cache.

```sh
mkdir -p runs
python3 experiments/audit.py --download --pilot runs/pilot.jsonl > runs/audit.json
diff -u experiments/audit.json runs/audit.json
python3 -m unittest discover -s experiments -p 'test_audit.py'
```

### Experiment archive

| Study | Evaluation | Resources |
|---|---|---|
| [Video moment retrieval](experiments/retrieve/README.md) | Preview spacing, video encoders and interval ranking | [Scores](experiments/retrieve/metrics.csv) · [Examples](experiments/retrieve/timelines.png) |
| [Candidate selection](experiments/selector/README.md) | Switching between two predictions and adjusting their edges on 377 queries | [Decisions](experiments/selector/timelines.png) · [Clip position](experiments/selector/location.png) · [Scores](experiments/selector/metrics.csv) |
| [Frame rate and verification](experiments/refine/README.md) | Selective 4 fps checks on 257 queries and repeated events on QVHighlights | [Timing](experiments/refine/timing.png) · [Repeated events](experiments/refine/repeats.png) · [Scores](experiments/refine/metrics.csv) |
| [Boundary estimation](experiments/bounds/README.md) | Timing on 2,677 queries and split and merge errors on three datasets | [Timing](experiments/bounds/timing.png) · [Split and merge errors](experiments/bounds/structure.png) |
| [Visual pilot](experiments/pilot/README.md) | Five-second retrieval and interval scoring on 202 development queries | [Comparison](experiments/pilot/pilot.png) · [Reproduction](experiments/pilot/README.md#reproduce) |

## Sources and use

The [evaluation protocol](experiments/PROTOCOL.md) describes the planned comparisons and holdout procedure. The [annotation audit](experiments/audit.json) and [source manifest](experiments/sources.json) record dataset coverage, revisions and checksums.

The visual retrieval study uses [Charades-STA](https://github.com/jiyanggao/TALL), [EmbeddingGemma 2](https://gemma.ai/models/embeddinggemma/model-card-v2/) and [cached InternVideo2 features](https://huggingface.co/datasets/cg1177/charade_sta_internvideo2_videoclip_1b_w1s/tree/2378c8a05383efdbfd39ed267006f25088712685). The [QVHighlights annotation license](https://github.com/jayleicn/moment_detr/blob/main/data/LICENSE) includes a noncommercial restriction. Review each source’s terms before training or deployment. Keep downloaded media, private recordings, model weights and run logs outside Git.
