# Can confidence scores and extra frames improve the cut?

**Keep the previous query-aware model for now.** Among 12 methods, it had the highest moment accuracy and lowest p95 error on a fresh sample. The new model selected on calibration put five more intervals within one second of both edges, but missed ten more moments. A 4 fps recheck helped as many edges as it hurt. None of the tested methods reduced both mean and p95 error against the previous model.

**Next experiment.** Give a selector the previous prediction and the original five-second hit. Compare ordered frames around the two candidates when they disagree. Keep both available to the editor. Test selection on new sources against always choosing the first result. Measure first-result accuracy, mean and p95 error, extra frame views and agent tokens. Leave automatic cuts and duplicate suppression off.

[Timing CSV](metrics.csv) · [Paired results and confidence intervals](results.json) · [Calibration record](lock.json) · [Repeated events](#repeated-events-and-the-agent-response) · [Reproduce](#reproduce)

## First-result accuracy

We scored **257 new queries from 139 videos and 44 people** on a subset of the official Charades-STA test split. All 139 videos passed the duplicate screen. We give each method the correct source clip. A moment hit places the predicted midpoint inside the reference. A span hit requires at least 50% temporal intersection over union. Timing error includes each predicted start and end, even on misses.

![All 12 methods, timing tolerance curves and shared moment errors](timing.png)

The previous query model is **Query** in the CSV. **Tail** scores each boundary independently and penalizes large misses. It was selected before scoring. Here are the paired changes for Tail relative to Query. The 95% intervals resample whole participants, keeping their queries together.

| Metric | Query | Tail | Change | 95% interval for change |
|---|---:|---:|---:|---:|
| Moment hit | 137/257 | 127/257 | −3.89 pp | −8.43 to 0.00 pp |
| Span hit | 95/257 | 93/257 | −0.78 pp | −5.33 to +4.01 pp |
| Mean edge error | 5,026.7 ms | 5,186.2 ms | +159.5 ms | −35 to +368 ms |
| p95 edge error | 14,307.9 ms | 15,500.0 ms | +1,192.1 ms | −6 to +2,293 ms |
| Both edges within 500 ms | 4/257 | 4/257 | 0.00 pp | −1.94 to +1.96 pp |
| Both edges within 1 s | 12/257 | 17/257 | +1.95 pp | −1.65 to +5.34 pp |

Tail gained 12 moment hits and lost 22. On the **115 shared hits**, mean edge error barely changed (2,146.1 to 2,145.7 ms) and p95 increased from 5,040 to 5,910 ms. Neither primary timing comparison establishes an improvement. The local scan had the lowest observed mean (4,980 ms), but increased p95 by 697 ms. This is an exploratory comparison among several methods.

**Label sensitivity.** Twenty-five references extended beyond the time covered by the coarse vectors. We retained them in the main scores. On the remaining 232, mean error still rose from 4,820 to 4,990 ms and p95 from 13,349 to 15,100 ms. For 163 references at least one second from both clip edges, joint one-second accuracy fell from 4.91% to 4.29%. Milliseconds describe agreement with these labels. They do not establish the precision of a human edit.

## What drives p95?

![Share of error associated with missed moments and potential coverage of an original five-second backup](diagnosis.png)

For Query, 120 missed moments accounted for 75.22% of total absolute error and all 26 edges at or above p95. For Tail, the corresponding numbers were 130 misses, 79.54% of the error and 28 of 28 edges. A midpoint miss can reflect incorrect placement, duration or an entirely different occurrence. These data cannot distinguish those causes.

**Two-candidate coverage.** In a post-hoc diagnostic the original five-second proposal covered 45 of Query's 120 misses. Showing both would add 257 candidates. A perfect selector could find a moment on 182/257 queries. Seventy-five would still have no midpoint hit. Each metric below asks whether one complete candidate succeeds, with a separate best choice for each metric. These are upper bounds. No agent made those choices.

| First result and backup policy | Added candidates | Either hits moment | Either hits span | Either within 1 s on both edges |
|---|---:|---:|---:|---:|
| Query alone | 0 | 53.31% | 36.96% | 4.67% |
| Query plus original when distinct | 257 | 70.82% | 52.14% | 13.62% |
| Tail alone | 0 | 49.42% | 36.19% | 6.61% |
| Tail plus original on uncertain queries | 150 | 60.31% | 43.97% | 9.73% |
| Tail plus original when distinct | 256 | 64.20% | 48.25% | 15.56% |

## Do extra frames help?

The confidence scores separated easier and harder boundaries. Of 230 low-confidence edges, 8.26% were within one second, compared with 33.80% of the other 284. The finer scan used extra vectors on 150 queries. It read an average of 11.22 extra vectors per query over the full set (p95 of 26), on top of 62.32 coarse vectors on average.

**Nine edges improved and nine got worse.** Compared with a matching 2 fps recheck, 4 fps changed 18 edges on 16 queries. Mean error increased 2.92 ms (95% interval −5.64 to +12.59 ms) and p95 increased 35 ms (0 to +600 ms). The number of queries with two edges within a second fell by one. No midpoint or span classifications changed.

This is a controlled, within-clip CLIP comparison with simulated selective reads. The editor's 360p EmbeddingGemma 2 index, live decoder and agent were outside this run. Repeat the comparison on that index before changing its frame rate.

## Earlier development sample

We replayed the previous 2,677 queries separately. The direction of the mean and moment effects changed on fresh videos, so these two samples should stay separate.

| Method | Moment | Span | Mean ms | p95 ms | Both ≤ 500 ms | Both ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Query | 47.52% | 34.70% | 5,581.4 | 15,565.4 | 1.31% | 4.63% |
| Tail | 49.42% | 36.20% | 5,533.9 | 15,700.0 | 2.39% | 7.25% |

## Repeated events and the agent response

![Coverage, split and merge errors, and tokens per result list](repeats.png)

The new [QVHighlights](https://github.com/jayleicn/moment_detr/tree/main/data) sample has 206 queries, 369 labeled events and 67 queries with multiple answers. It tests how we return results, independently of the single-answer timing experiment. We held the [previous M2 scorer](../pilot/README.md) and the 1 fps SigLIP 2 index fixed.

**Protect the alternatives.** Link each result to the earlier group leader with the largest overlap covering at least 25% of the shorter interval. Retain the original rank for every hit. We compared keeping the first one, two or three hits visible before grouping the rest. Every expanded list was identical to the original list, including the order of ties.

Showing only the leaders while protecting the top result hides 71 proposals, including 17 matches. The top-three success rate fell 5.34 percentage points (95% interval −8.67 to −2.46, paired resampling over 64 sources). The visible split count fell from 86 to 40 and visible merges from 19 to 13. These are presentation effects. Restoring all rows restores the original errors too. A single proposal spanning two references still needs better segmentation.

**Shorter representation.** After observing this tradeoff, we measured the serialized response size for the same candidates. A [standalone Python helper](../../prod/intervals.py) encodes each row as `[start_ms, end_ms, score]` with an optional fourth integer for the related result's one-based rank. An enclosing response must specify the asset and version. All 407 results survived encoding and decoding in order, and the helper matched the experiment's grouping.

| Result list | Visible hits | Tokens per query | Change |
|---|---:|---:|---:|
| Objects with repeated field names | 407 | 47.17 | Baseline |
| Group leaders with alternate counts | 336 | 40.80 | −13.51% |
| Ranked rows | 407 | 22.47 | −52.38% |
| Ranked rows with overlap links | 407 | 23.16 | −50.92% |

This measures minified JSON, using `o200k_base`, identical times and the same scores rounded to four decimal places in all representations. The helper itself preserves supplied score precision. A shared schema costs 29 additional tokens once per session. For one short query that setup can consume all the savings. The benchmark excludes tool envelopes, footage, inference and agent reasoning. We have not measured how well an agent follows the compact format.

[Full repeat metrics](repeats.json) · [Token counts](compact.json) · [Worker example](../../prod/README.md#compact-intervals)

## Method and holdout

### What changed in the timing model?

1. **Preserve existing proposals.** Recompute five-second hits, the interval scorer (M2), the fixed 7.4-second window and the previous query-aware regression model (Query) on identical coarse inputs. Keep all four available. The previous model's estimates reproduced on the development replay.
2. **Learn boundary evidence.** Score start and end positions at half-second intervals. Reverse local time for end positions so a positive offset points into the action. Use local similarity, visual changes, location relative to the original hits and text-derived timing priors. Estimate the text priors out of fold using five participant groups. The fitting set contributes 146,982 candidate edges, with one randomly rotated quarter of the grid per query. Two gradient-boosted classifiers estimate proximity within one second and whether the boundary lies at or before the position in the oriented timeline.
3. **Decide each edge separately.** Gate keeps Query unless an existing proposal leads by 0.20 in the proximity score. Median integrates the direction scores to estimate absolute-error risk. Local and Scan reward proximity within two seconds of Query or across the full clip respectively. Balanced pulls low-confidence edges toward an estimated mean. Tail adds a penalty for estimated errors beyond 18 seconds, the rounded calibration p95 of Query, and a small cost for moving away from Query. If the selected edges cross or leave less than half a second, the decoder falls back to an intact interval. The [BMN paper](https://arxiv.org/abs/1907.09702) motivated confidence scoring. These are lightweight classifiers using frozen features.
4. **Choose on calibration only.** We expanded the comparison during calibration after seeing a tradeoff between tight hits and large misses. The search tried 116 parameter settings across five families. The final guard requires mean and p95 no higher than Query and midpoint and span accuracy at least as high on calibration. Among eligible models, [the objective](policy.py) prioritizes joint edge accuracy. **Tail** passed with a narrow p95 margin of 17 ms. We froze the choice, settings, input checksums and read policy before evaluating the new sample. [Lock and all calibration scores](lock.json)
5. **Measure extra frames.** Flag each selected edge below the median calibration confidence (0.121). The 2 fps and 4 fps checks start from the same prediction and flags. Both search within ±1.5 seconds, penalize movement by 0.025 per second and require a gain above 0.01. The 4 fps arm adds the interleaved quarter-second positions. Each candidate uses up to 1.75 seconds of local context on either side. We precomputed the full 4 fps video once to enable a paired comparison. Only the requested additional vectors enter the finer scan. Read counts deduplicate within each query and describe a simulated selective read, without measuring live decoding speed.

### Which sources were held out?

- **Fitting and calibration.** Reuse the [previous split](../bounds/README.md) with 4,695 fitting queries from 110 participants and 1,552 calibration queries from 35 others. The earlier 2,677 scored queries are a separate development replay. They contribute no fitting or calibration labels. This is a follow-up study informed by the earlier aggregate results.
- **Fresh language sample.** Use the official [Charades-STA](https://github.com/jiyanggao/TALL) test annotation file via [VideoMind](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset/blob/main/charades_sta/charades_sta_test.txt), [participant metadata](https://ai2-public-datasets.s3.amazonaws.com/charades/Charades.zip) and a [pinned Charades 480-pixel video archive](https://huggingface.co/datasets/linxxx3/Charades_v1_480/tree/c70dca6f8edd3e8b9c0f7ba861de42441159b7e5/Charades). Exclude wording from the valid training annotations after lowercasing and removing punctuation. Per eligible test participant, take up to four videos by SHA-256 order of `edge-v1:<video_id>`. Keep every remaining query on those videos. Check for matching file hashes and cosine similarity ≥0.98 to any training video mean. The sample is a subset of the public test split. An earlier audit inspected alternative TimeLens annotation statistics on Charades. Keep these results as development evidence for future changes.
- **Visual comparison.** The [training vectors](https://huggingface.co/datasets/HungNguyen29/charades-sta-features/tree/928b6e0cd739b703080689547c25da17acbca576) use CLIP ViT-B/32 at 2 fps. For fresh clips, FFmpeg samples time zero and every 250 ms, preserving aspect ratio in a 224-pixel square. [CLIP ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523/onnx) provides full-precision visual and half-precision text weights. The coarse stream starts at 250 ms with a 500 ms stride. Text vectors agreed with cached counterparts above 0.99999 cosine on 63 training examples. The [visual check](verify.json) across eight fitting videos found a median same-index cosine of 0.931. Of 40 frames, the nearest reference frame among all eight clips belonged to the correct clip 32 times. Within the correct clip, the exact index was nearest 16 times. Different transcodes and nearly static frames can affect this comparison. Every method uses the same new coarse stream, but transfer from the training cache is imperfect.
- **Fresh repeated moments.** Exclude all prior QVHighlights pilot, calibration and repeat sources, plus exact case-folded query duplicates. Reserve the next 64 training sources by the previous hash order. All 203 clips were available. Three clips had an extra terminal sample that we trimmed. Two were short by one second of features and kept their full reference intervals. The largest cosine similarity to a prior clip mean was below 0.956. No pair shared more than one distinct identical frame vector. The two-second label spacing is unsuitable for the fine timing check.

### Scoring

A moment hit puts the midpoint of the first prediction inside the half-open reference. A span hit requires temporal intersection over union ≥0.50. Pool the two absolute edge errors from every query, including retrieval misses, for mean and p95. Joint accuracy requires **both** errors within the stated tolerance. Shared-hit comparisons restrict to the same queries where both midpoints were inside. This is a conditional timing diagnostic. The [CSV](metrics.csv) includes individual start and end errors, and sensitivity checks for labels within feature support and at least one second from either clip edge.

For repeated events use one-to-one matching at IoU ≥0.50. Each split is a reference linked to several proposals and each merge is a proposal linked to several references, where any link must cover half the shorter interval. Split counts include duplicate predictions. A top-three success requires one match in the first three results. We used 2,000 paired participant bootstrap draws for differences in language metrics and 5,000 source draws for QVHighlights top-k differences. In [results.json](results.json) each delta array holds the point difference and its lower and upper 95% limits. Resampling keeps model parameters fixed.

## Reproduce

Use Python 3.12 and FFmpeg on the path. Run from the repository root. The first block prepares the earlier benchmark inputs on a clean checkout. Skip commands whose caches already exist. This comparison does not require GTEA or 50 Salads. Review dataset restrictions before downloading. The QVHighlights annotations have a noncommercial license.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/pilot/requirements.txt -r experiments/bounds/requirements.txt -r experiments/refine/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m experiments.bounds.language --download
python -m experiments.bounds.regression
python -m experiments.pilot.prepare --download
python -m experiments.bounds.fresh --download
```

The new data loader reads the pinned archive directory and selected members via HTTP ranges. It checks archive names, CRCs, decoded sizes and model digests. The 16.34 GB source archive stays remote. A sparse temporary file stores the archive directory at its ZIP64 offset. Video encoding caches only visual features and media hashes. The optional compatibility check re-reads eight fitting videos. Adjust `--workers` for CPU and memory.

```sh
python -m experiments.refine.corpus --download --workers 4
python -m experiments.refine.text --download
python -m experiments.refine.features
python -m experiments.refine.verify
python -m experiments.refine.reserve --download
python -m experiments.refine.edges
python -m experiments.refine.policy
python -m experiments.refine.run freeze
python -m experiments.refine.run predict
python -m experiments.refine.score
python -m experiments.refine.groups
python -m experiments.refine.compact
python -m experiments.refine.plot
python -m unittest discover -s experiments
```

The published [lock](lock.json) uses repository-relative paths for portability. All 22 checksums and the selected parameters are unchanged from the local freeze. The scorer verifies prediction digests. Prediction refits the classifiers and checks exact agreement on the local calibration curves. This avoids loading serialized Python models. Numerical libraries and decoder versions can affect hashes across environments. The tokenizer may fetch its public vocabulary on the first run. Local outputs go to `runs/refine/`. Only the benchmark code, aggregate reports, model selection record and charts belong in version control.
