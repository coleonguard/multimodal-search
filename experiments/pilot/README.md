# Finding the boundaries of a video moment

**Start with interval scoring (M2) on a diverse set of five-second hits.** The first hit's center was already inside an annotated moment for 175 of 202 queries. A fixed five-second answer could only reach 50% temporal intersection over union (IoU) on 44 queries even with perfect placement. The window and the event often have very different lengths.

We selected M2 on 95 calibration queries, then evaluated on 202 disjoint development queries. **M2 returned a qualifying first result on 97 queries, versus 77 with the calibrated 17-second control.** At IoU 0.50 the gain was **9.90 percentage points** (paired 95% interval +3.06 to +16.42). At IoU 0.70 the gain was **10.40 points** (+4.59 to +16.38). Top-three recall at 0.50 improved by only 0.99 points (−4.15 to +6.28). That difference is inconclusive.

![Paired comparison of first and top-three recall for each method](pilot.png)

[Full results](results.json) · [Calibration and sweep](lock.json) · [Failure counts](diagnostic.json) · [Cache check](check.json) · [Reproduce](#reproduce)

## Method comparison

All methods below receive the same top ten raw windows, spaced on a one-second grid. Recall, mean IoU and mean average precision (mAP) are percentages. Matches count distinct reference moments out of 324 across the whole output list. Per-query recall and per-event coverage answer different questions.

| Method | Top 1 @.50 | Top 3 @.50 | Top 1 @.70 | Top 3 @.70 | Mean IoU | mAP50 | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Five-second baseline | 6.44 | 10.89 | 0.99 | 1.98 | 19.78 | 4.28 | 43 |
| Baseline with deduplication | 6.44 | 11.39 | 0.99 | 3.47 | 19.78 | 4.62 | 40 |
| Fixed 17 seconds | 38.12 | 57.92 | 13.37 | 28.22 | 41.88 | 38.73 | 123 |
| M1 · Threshold | 22.28 | 28.71 | 8.42 | 11.88 | 30.08 | 19.22 | 73 |
| **M2 · Interval contrast** | 48.02 | 58.91 | 23.76 | 32.18 | 48.27 | 44.81 | 131 |
| M3 · Visual anchor | 36.63 | 51.98 | 15.35 | 23.76 | 40.84 | 34.72 | 114 |
| M1 + M2 | 24.26 | 29.21 | 7.92 | 11.88 | 30.88 | 20.50 | 74 |
| M1 + M3 | 28.71 | 39.11 | 12.87 | 18.32 | 36.22 | 25.21 | 90 |
| M2 + M3 | 44.06 | 52.97 | 23.27 | 30.69 | 45.71 | 39.80 | 123 |
| M1 + M2 + M3 | 30.69 | 41.58 | 15.35 | 19.31 | 36.61 | 27.51 | 96 |

**What the first three results cover.** M2 found a qualifying event at rank one on 97 queries and at ranks two or three on another 22. Ranks four through ten added no new successful queries. Of the remaining 83 queries, 75 had a top-ten seed center inside a labeled moment. Eight lacked even that. This makes the conversion from hits into intervals the first place to investigate.

**Repeated events.** Across 63 queries with more than one moment, adding visual anchors to M2 increased mAP50 from 29.65% to 33.84%, while lowering overall first-result recall from 48.02% to 44.06%. Treat that subset result as exploratory.

## Does the shortlist matter?

Each row uses the same M2 parameters. Stride is the time between initial five-second window starts. The frame count is the mean number of distinct one-second samples covered by the worker's reads. It is a measure of local context, separate from agent tokens.

| Stride | Context | Top 1 @.50 | Top 3 @.50 | Top 1 @.70 | Top 3 @.70 | Frames | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 s | 5 s | 3.96 | 7.43 | 0.99 | 1.98 | 18.94 | 27 |
| 1 s | 21 s | 46.53 | 57.92 | 23.27 | 33.66 | 43.06 | 129 |
| 1 s | 65 s | 48.51 | 55.45 | 24.75 | 28.71 | 84.72 | 115 |
| 1 s | Adaptive | 48.02 | 58.91 | 23.76 | 32.18 | 43.50 | 131 |
| 5 s | 5 s | 3.47 | 8.42 | 1.49 | 2.48 | 49.97 | 42 |
| 5 s | 21 s | 46.53 | 64.36 | 22.77 | 37.13 | 90.27 | 167 |
| 5 s | 65 s | 49.01 | 61.39 | 25.74 | 32.67 | 129.75 | 131 |
| 5 s | Adaptive | 52.48 | 69.80 | 28.71 | 43.07 | 90.69 | 177 |

With a five-second stride, the top ten cover more distinct regions. Adaptive M2 then reached **52.48% top-one and 69.80% top-three recall** at IoU 0.50, with over twice the local frame coverage. Potential splits rose from 79 to 164 and potential merges from 22 to 40. This is a secondary comparison. Keep the primary result separate and retest the wider spacing on fresh sources at a matched frame budget.

## Read the edges before trusting a cut

On the **108 events** matched by both M2 and the fixed 17-second control, mean absolute end error improved by 1.32 seconds. The p95 start error worsened by 1.35 seconds.

| Same 108 events | Mean start | p95 start | Mean end | p95 end |
|---|---:|---:|---:|---:|
| Fixed 17 s | 2,963 ms | 8,650 ms | 4,556 ms | 13,000 ms |
| M2 | 2,806 ms | 10,000 ms | 3,232 ms | 11,000 ms |

Among all 324 events, M2 matched 131 and missed 193. Just four matched both edges within 500 ms. **Treat the outputs as candidate ranges requiring verification.** The label grid is two seconds and the frame grid is one second. Subsecond thresholds collapse to exact agreement on these grids. In particular, odd-length fixed intervals can never hit both even-second boundaries exactly. The error units allow comparison with future editor tests but do not imply millisecond precision.

The warm M2 step took 2.786 ms median and 9.165 ms p95 per query on precomputed scores. This is only local postprocessing. No agent was run.

## Next experiment

Keep the encoder fixed. Compare top-ten retrieval with a five-second stride against one-second retrieval with overlap suppression **before** selecting ten candidates. Match the number of worker-side frame reads. Test longer candidate durations and local start/end verification on the 4 fps editor index. Measure candidate quality on new sources, then measure the actual number of viewed frames, agent input tokens, p95 errors and blind cut acceptance. Include absent queries and audio separately before considering deployment.

## What we measured

**Question.** Given a text query and a clip known to contain the answer, can the worker turn a shortlist of five-second hits into useful start and stop times? This is visual, within-clip localization. It cannot establish library-wide ranking, rejection of absent events, agent token savings, audio performance or frame-accurate edit quality.

### Inputs and separation

- **Labels.** Use the original [QVHighlights training annotations](https://github.com/jayleicn/moment_detr/tree/b7e553ac3b0c898ee6b85e03ee507c064eab89ca/data), including all disjoint intervals. No official validation or test labels entered this experiment.
- **Visual features.** [The Hugging Face cache](https://huggingface.co/datasets/shaunmarvell/qvhighlights-1fps/tree/cd31e6ce6a55d8018b35a142f0e20a770ce5be94) supplies 1,152-dimensional SigLIP 2 frame vectors at 1 fps. Read only the selected clips, check the timestamps, convert fp16 to fp32 and L2-normalize. Ignore the mirror's alternate annotations. The reader extracts two tensor buffers directly and never loads Python pickles.
- **Text.** Use the [Google tokenizer](https://huggingface.co/google/siglip2-so400m-patch14-384) and [matching ONNX export](https://huggingface.co/onnx-community/siglip2-so400m-patch14-384-ONNX). Strip and lowercase each query, add no prompt, tokenize to 64 positions with EOS and right padding, take the pooled text vector and L2-normalize. [Preparation code](prepare.py) pins revisions and SHA-256 values. We kept the encoder weights frozen. For a spot check we re-encoded nine cached JPEGs from nine different sources. Each was closest to its own timestamp in the corresponding clip. The minimum cosine was 0.999979.
- **Pilot.** Keep the original 64 sources selected by [the deterministic audit](../audit.py). All 202 queries across 196 clips were available, including 63 multi-event queries. Four clips had an extra sample beyond their labeled duration. We dropped those samples.
- **Calibration.** Select 32 more training sources by the same hash ordering after excluding pilot sources and exact case-folded query matches. In 19,600 cross-split clip pairs, flag cosine similarity of mean visual vectors ≥0.98 or at least 10 distinct identical frame vectors. One pair scored 0.981557. Conservatively exclude that whole calibration source, removing five queries. The remaining 95 queries cover 31 sources and 247 events. Two calibration clips were missing the final second. We kept their original labels and left the last second unfilled. This [screen](leakage.py) cannot rule out every reupload.
- **Selection.** Choose each component's settings on calibration by first-result recall at IoU 0.50, breaking ties with recall at 0.70 and then mean IoU. Reuse those settings for all combinations. Select the best refiner using the same rule. Freeze the control width separately. [The lock](lock.json) records the complete sweep and hashes of the code, available clips and feature files before pilot scoring. A post-run fix adjusted the separate single-frame diagnostic to request the full context width. The replay reproduced every calibration score and all 2,020 primary ranked lists byte for byte. Keep this pilot for development. A further iteration needs fresh footage to confirm generalization.

### Search and refinement

1. **B0** ranks the cosine between the query and the normalized sum of the unit frame vectors in each five-second window. Use a one-second stride, include the last full window and break ties chronologically. Use the same top ten hits for every refiner. A separate run tests a five-second stride. **NMS** removes duplicate hits with IoU ≥0.50. **Fixed** centers a constant-width interval on each hit, shifts it inside clip limits and removes duplicates. Calibration chose 17 seconds from eight widths.
2. The default context adds eight seconds on each side of a hit. Extend an edge one second at a time while the mean of its two inside samples meets the original region's 60th percentile. Stop at a clip edge or 30 seconds beyond the hit on each side. Compare with fixed contexts of 5, 21 and 65 seconds. The local frame count is the union of requested context ranges per query. Frame scores are precomputed for the whole clip in this harness.
3. **M1** starts at the strongest smoothed sample in a hit. Calibration picked a three-sample median filter, the local 85th percentile to start and the 50th to grow. **M2** enumerates every local interval containing the strongest query sample. Prefix sums give the mean inside and the mean of the available flanks. Center at the local median, subtract 0.75 times the outside mean from the inside mean, scale by `sqrt(length / (length + 30))`, and restore the median. Calibration chose one-second flanks. Average the proposal score with the original hit score. **M3** equally weights standardized text similarity and similarity to the anchor frame. Maximize the summed evidence above the local 40th percentile around that anchor.
4. With M1 + M2, score M1's proposed span with M2. With M3 after another method, allow each edge to move up to four seconds, keeping the peak inside. Apply the same duplicate suppression after each complete method. The short list can yield fewer than ten results. Flat neighborhoods are skipped. Calibrated rejection needs negative examples.

### Scoring

- Times are half-open intervals on a one-second grid. Top-k recall counts a query once if any of the first k predictions meets the IoU threshold with any reference. Temporal IoU is the overlap duration divided by the union duration. Mean IoU uses the first result's best overlap, including zeros. The seed diagnostic checks centers, any overlap and whether an entire reference fits inside a read. A separate oracle centers one seed per reference using its label, solely to estimate localization difficulty.
- Per-event errors use maximum-total-IoU one-to-one matching over each returned list with a minimum IoU of 0.50. Common-match errors compare the same references. A potential split links one reference to multiple predictions. A merge links one prediction to multiple references. A link requires at least half of the shorter duration to overlap. These are diagnostic counts. Duplicate raw windows inflate split counts. AP50 uses greedy assignment to unmatched references at each rank, sums precision on hits and divides by all references, including missed events. Report the mean over all queries and over multi-event queries separately.
- Intervals for paired differences use 5,000 whole-source bootstrap resamples with seed 29, recomputing query-weighted rates. Timing is a warm CPU microbenchmark on an AMD EPYC 9V74 with single-threaded BLAS. Randomize query and method order, discard a warm-up pass and time three repetitions. Timings include local refinement and duplicate removal. They exclude text encoding, search, frame scoring, disk, network, media decoding and agent calls.

## Reproduce

Use Python 3.12 from the repository root. The main download is about 4.46 GB. The optional visual consistency check adds about 0.86 GB and nine JPEGs. Review the dataset terms before downloading. Public availability alone does not establish commercial usage rights.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/pilot/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover -s experiments
python -m experiments.pilot.prepare --download
python -m experiments.pilot.verify --download
python -m experiments.pilot.run tune
python -m experiments.pilot.run evaluate
python -m experiments.pilot.diagnose
python -m experiments.pilot.plot
```

Drop `--download` to reuse cached assets. Local output in `runs/` includes the availability manifest, paired vectors, per-query predictions, calibration lock, aggregate scores and chart. The evaluator checks the frozen local inputs before scoring. CPU, numerical library and runtime differences can change hashes or close ties. Keep the data and raw traces out of Git.
