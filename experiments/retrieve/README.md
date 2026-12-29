# Video moment retrieval

## Top-3 hit rate rose from 61.8% to 97.1%

**The right moment appeared in the top three for 33 of 34 queries, up from 21 of 34 (+35.3 percentage points).** Keeping the first result and spacing preview midpoints at least four seconds apart recovered 12 misses without losing a hit.

We tested 34 held-out queries across 11 Charades-STA videos. Each search ran within the correct video. A hit means a result’s midpoint fell inside the labeled moment. The reconstructed EmbeddingGemma 2 baseline averages five seconds of frames and advances one second at a time.

The alternatives covered 13.6 seconds of distinct footage on average, up from 8.2. A five-second step already found all 34 moments in the baseline’s top three. The deployed step is unknown.

[Paired scorecard](scorecard.png) · [Backup choices](shortlist.png) · [Timing accuracy](timing.png) · [Examples](timelines.png) · [Metrics CSV](metrics.csv) · [Paired intervals and subgroups](results.json) · [Calibration lock](lock.json)

![Direct and larger-panel retrieval accuracy with timing errors](scorecard.png)

## Results on the same 34 queries

| Method | **Top-3 hit rate** | First hit | Span hit | Mean error | P95 error | Both edges ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline · 1 s step | **61.8% (21/34)** | 16/34 | 9/34 | 6,924 ms | 15,115 ms | 0/34 |
| **Spaced alternatives · 1 s step** | **97.1% (33/34)** | 16/34 | 9/34 | 6,924 ms | 15,115 ms | 0/34 |
| Baseline · 5 s step | 100.0% (34/34) | 17/34 | 3/34 | 6,787 ms | 16,255 ms | 1/34 |
| Earlier CLIP query model | — | 22/34 | 16/34 | 4,375 ms | 13,925 ms | 0/34 |
| Gemma multi-scale with text prior | 85.3% (29/34) | 13/34 | 9/34 | 5,969 ms | 14,408 ms | 1/34 |
| Gemma matched frames | 88.2% (30/34) | 15/34 | 11/34 | 6,144 ms | 14,408 ms | 1/34 |
| Gemma joint video | 97.1% (33/34) | 15/34 | 10/34 | 6,282 ms | 14,408 ms | 2/34 |
| InternVideo2 with five-second pooling | 76.5% (26/34) | 23/34 | 15/34 | 5,229 ms | 15,600 ms | 1/34 |
| InternVideo2 with text prior | 94.1% (32/34) | 21/34 | 19/34 | 4,109 ms | 13,600 ms | 2/34 |
| InternVideo2 with learned ranker | 94.1% (32/34) | 23/34 | 19/34 | 4,132 ms | 13,730 ms | 5/34 |

Only the top-3 column considers alternatives. Span hits require temporal intersection over union of at least 0.50. We processed all 1,041 Gemma frames, 133 joint blocks and 34 queries across 11 videos from 11 participants. All direct videos passed both duplicate checks. A 250 ms stride found 20 top-three hits and removing the query prefix found 21. These sensitivity runs are in the [CSV](metrics.csv).

**Backup spacing helped retrieval.** Using four seconds of midpoint separation gained 12 top-three hits and lost none against a one-second stride. The paired gain was 35.3 percentage points, with a 95% interval of +14.8 to +52.6. The average union of the three windows grew from 8.2 to 13.6 seconds. A five-second step already placed a midpoint inside all 34 events but achieved 50% span overlap in its top three on only 12 queries. Evenly spaced proposals with no query information achieved 27 midpoint hits in three tries. These short videos reward coverage.

**The preselected Gemma alternative lost first hits.** Multi-scale search with text timing priors gained five and lost eight against the baseline with a one-second step. The mean change was −954 ms (95% interval −2,305 to +661). The observed p95 fell by 708 ms. The matched joint-video comparison yielded 15 first hits for each method. It offers little evidence that joint encoding alone improves the first recommendation.

**InternVideo2 is worth a larger paired test.** Its learned variant gained nine first hits and lost two against the baseline with a one-second step. The +20.6 percentage point difference has a wide interval of −6.3 to +44.1. Simply pooling the new video vectors for five seconds also found 23 first hits. The ranker’s clearer contribution was better span placement. First-result span hits went from 15 to 19 against that same-feature control. The earlier CLIP query model found 22 first hits. Among 23 interior queries, the earlier model found 15, the new ranker 14 and the baseline 10. The comparison includes different training pipelines, and the small sample cannot establish an encoder winner.

## Larger study on 556 queries with InternVideo2

| Method | First hit | Top-three hit | Span hit | Mean error | P95 error | Both edges ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Five-second control | 64.21% | 75.36% | 37.95% | 5,309 ms | 17,245 ms | 8.99% |
| Spaced backups | 64.21% | 89.03% | 37.95% | 5,309 ms | 17,245 ms | 8.99% |
| Multi-scale | 60.97% | 84.71% | 46.22% | 5,035 ms | 17,645 ms | 5.94% |
| Multi-scale with text prior | 63.85% | 87.59% | 54.32% | 4,599 ms | 17,200 ms | 10.07% |
| Learned ranker | 67.45% | 87.59% | 52.88% | 4,528 ms | 16,490 ms | 15.29% |

- **Shortlist.** Spacing backups gained 83 top-three hits and lost seven. Coverage rose by 13.7 points (95% interval +9.9 to +17.3). The list represented 13.8 seconds on average versus 7.8. Merely spreading eight-second proposals evenly achieved 79.32% top-three coverage, with just 25.90% first hits. A text timing prior alone had 42.09% first hits.
- **Span placement.** The preselected multi-scale rule with a text prior gained 91 span hits while losing two net first hits. Mean error fell by 710 ms (95% interval 334–1,084 ms lower). P95 changed by just −45 ms.
- **First recommendation.** The learned ranker gained 46 first hits and lost 28, a net +3.24 points (95% interval +0.18 to +6.47). It placed both edges within a second on 85 queries, up from 50. Mean error fell by 781 ms (95% interval 445–1,083 ms lower). The p95 change of −755 ms has an interval of −2,000 to +2,100 ms.
- **Away from clip edges.** On 324 interior queries the learned ranker had 193 first hits versus 182 with five-second pooling. Mean error fell from 5,717 to 4,935 ms, and p95 from 16,600 to 15,965 ms. Spaced backups improved top-three hits from 229 to 288. Of all 556 annotations, 471 were fully covered by the feature timeline. The [full results](results.json) give both sensitivity checks.

**Next decision.** Verify the deployed stride and compare full ranked lists on long takes. If adjacent windows crowd out other actions, try the [opt-in preview helper](../../prod/README.md#optional-preview-spacing) and inspect only the top choice unless verification fails. The strongest test of practical benefit will hold the viewing budget fixed and count correct verified cuts, viewed frames and agent tokens. Keep the existing first result until that comparison is available.

## What the measures mean

- **First hit.** The midpoint of the first answer falls inside the annotation, including its start and excluding its end. A long interval can pass this check while giving the editor poor cuts.
- **Top-three hit.** At least one of up to three complete proposals passes the same midpoint check. This measures what a reviewer could find by inspecting the list. An agent can still choose the wrong one. Each method ranks its own proposals. The earlier Query regressor returns just one.
- **Span hit.** The intersection covers at least 50% of the union of a prediction and the reference. Raising this threshold to 70% is a separate column in the CSV.
- **Timing.** Mean and p95 pool the absolute start and end errors in milliseconds over all first predictions, including misses. Both-edge accuracy requires both errors for the same interval to meet the tolerance. Signed errors in the examples are predicted time minus reference time.
- **Review coverage.** The union of the proposed intervals counts overlapping footage once. It is a measure of how much footage the shortlist represents. We did not run the editing agent, count its tokens or measure inspection latency.

![Shortlist comparison, including one complete set of ranked results](shortlist.png)

![Both-edge accuracy across tolerances and uncertainty on paired changes](timing.png)

![Reference intervals, retrieval curves, alternative cuts and signed errors](timelines.png)

## Three comparisons

### Reconstructed five-second baseline

We decoded [the pinned Charades videos](https://huggingface.co/datasets/linxxx3/Charades_v1_480/tree/c70dca6f8edd3e8b9c0f7ba861de42441159b7e5/Charades) with FFmpeg at 4 fps, starting at zero, preserving aspect ratio inside 640 × 360. The [EmbeddingGemma 2](https://gemma.ai/models/embeddinggemma/model-card-v2/) [quantized ONNX export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/daa72c51243991dfcaf9f9137d2c573d8f7790c0) uses the 70-token image budget here. We resampled to 528 × 288, yielding 66 visual tokens per frame, and produced a separate unit vector with 768 components for each frame. The retrieval query uses the prefix <code>task: search result | query: </code> with a trailing space. We sorted by cosine similarity to the mean of each group of 20 consecutive vectors. The last full window is included even if the stride misses it. Ties prefer the earlier window.

The encoder family, input resolution, frame rate and pooling width come from the description of the system. The exact deployed checkpoint, token budget, stride, normalization, query formatting and tail handling were unavailable. We report this as a reconstruction. Separate one-change checks use a 250 ms step, a five-second step, or the same query without a prefix. The main step is one second. The spaced variant preserves the best hit, then scans the ranked list and keeps midpoints at least four seconds from every previous selection.

To rerun the pooling comparison on normalized vectors from the worker, supply one matrix with one row per frame and the corresponding text vector.

```python
from experiments.retrieve.rank import fixed_windows

raw = fixed_windows(frame_vectors, text_vector, fps=4, stride_s=1)
spaced = fixed_windows(frame_vectors, text_vector, fps=4, stride_s=1, gap=4)
```

The arrays contain start and end times in seconds in rank order. A missing slot is represented by two NaNs. Use the actual timestamps and worker outputs when comparing variable-frame-rate sources.

### Joint encoding versus independent frames

The video branch of the same model processes four frames together per two-second block at 2 fps with no audio or timestamp text. We used alternating samples from the 4 fps stream, retaining the final incomplete block. The matched control averages the independently encoded versions of those same frames within each block and normalizes the result. The interval search and text priors are identical across the two arms. Comparing joint encoding to all 4 fps individual frames would change sampling and pooling at the same time.

### Larger feature study

The [InternVideo2](https://arxiv.org/abs/2403.15377) arm uses a [third-party cache labeled VideoCLIP-1B, one second](https://huggingface.co/datasets/cg1177/charade_sta_internvideo2_videoclip_1b_w1s/tree/2378c8a05383efdbfd39ed267006f25088712685). The archive supplies video features only. We fit a ridge regression from centered CLIP text embeddings to the difference between the annotated interval’s average vector and the full clip’s average vector. The target weights account for fractional overlap with each bin. This evaluates the published features **with our text projection**. The original model’s text encoder and preprocessing were not independently reproduced. The cache duration differed from the original metadata by at most 790 ms on retained clips. Each feature row represents one second here. Do not infer subsecond ground-truth precision from the reporting units.

The five-second control in this panel averages five normalized video vectors and advances by one second. It tests the pooling rule on these features. Only the small, paired study includes EmbeddingGemma 2. We also report the InternVideo2 methods on the common queries there. These two samples overlap and cannot be added together.

## Which algorithms were tested?

| Name in CSV | Query-time computation |
|---|---|
| Baseline, StrideQuarter, Stride5, Plain | Reconstructed frame search with changes to stride or query format |
| Diverse, IV5Diverse | Preserve the best five-second proposal and space out backups |
| Fixed8, CLIP5, Query | Eight-second Gemma windows, the previous 2 fps CLIP five-second search, or the [earlier Query model](../bounds/README.md) |
| Uniform, PriorOnly | Duration-only locations or timing estimates from text and duration alone |
| Multi | Search several durations with visual evidence and a duration penalty |
| MultiPrior | Add the text-based estimate of likely timing and length |
| Learned | Train a tree ensemble to score candidate intervals |
| Matched, Joint | Pooled frames or joint video on the same two-second clock, using MultiPrior |
| MatchedLearned, JointLearned | The same comparison with the learned ranker |
| IV5, IV-MultiPrior, IV-Learned | InternVideo2 with the fitted projection on the paired queries. The larger panel uses IV5, MultiPrior and Learned |

All multi-scale methods consider widths of 2, 3, 5, 8, 12, 16 and 24 seconds capped at the available duration, with one-second strides and an extra tail window. They compute the mean standardized query similarity inside each candidate and the mean in the adjacent three seconds on either side, using the available flanks. The visual score scales the inside mean by the square root of the ratio between duration and eight seconds and subtracts a penalty for deviation from eight seconds. The combined rule first subtracts one quarter of the flank evidence, uses the text-based duration penalty and adds one quarter of the standardized timing prior at the midpoint. The priors are ridge estimates of log duration and occupancy at 32 positions. They can exploit biases in short clips. Every multi-scale method uses the same four-second midpoint separation for backups.

We searched 27 visual settings and 135 combined settings on calibration participants. The objective follows the [earlier study](../selector/README.md) and rewards midpoint hits, span hits and joint one-second hits while penalizing mean and p95 error. We fixed the combined rule as the primary alternative in both panels before reading held-out scores. The direct test transfers settings from the larger feature study without tuning on Gemma examples.

The learned ranker uses 22 properties of each candidate, including query evidence at its edges, timing estimates and distance to the peak. Each of five folds recomputes the text mapping and priors on other fitting participants after removing duplicate normalized phrases. Each training query contributes up to 48 evenly indexed candidate rows. The target rewards midpoint hits, temporal overlap and good cuts. It penalizes mean error and mistakes beyond 15 seconds. A 90-tree gradient boosting model ranks the results. Its training features are always out of fold.

## Holdout and scope

1. The [previous split](../bounds/README.md) supplies 4,695 fitting queries from 110 people and 1,552 calibration queries from 35 other people. The [Charades-STA test annotations](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset/blob/main/charades_sta/charades_sta_test.txt) use different people from both. Some appeared in previous **test** rounds on other footage. The underlying pretrained models may have seen public data.
2. We excluded all [earlier](../refine/README.md) and [selector](../selector/README.md) video reservations and normalized query strings, plus normalized phrases in the training archive. We used valid intervals to determine eligibility. Test timestamps never enter the search or selection functions.
3. For the CPU-intensive direct comparison, we chose one eligible 12–28 s video with at least two queries per qualifying participant, using the lowest SHA-256 digest of <code>retrieve-v1:&lt;video_id&gt;</code>. This favors shorter videos with multiple labels. For the larger round we kept up to 20 clips per person in the same order, giving priority to the direct subset. Of 738 eligible videos, 441 were left unused. The samples are for within-clip, single-reference visual search.
4. We screened exact feature hashes and mean-vector cosine ≥ 0.98 against the training archive, both previous reservations and earlier retained videos. This excluded four of 297 videos and nine queries. The direct comparison additionally screened file hashes and CLIP similarity using the original archives. We took no replacements. The 556 retained queries cover 293 clips from 20 participants.
5. The predictor verifies the locked code and input hashes. Each panel saves predictions and their hashes before the scoring code loads the references. Methods use the same test queries, half-open reference convention and metrics within each comparison. The 95% intervals use 2,000 paired bootstrap resamples of whole participants, recomputing percentiles from the pooled errors. They condition on the trained models. Secondary comparisons are exploratory, with no multiple-testing adjustment.
6. We left reference times unchanged even when they extend outside the index. The CSV includes all, fully covered and interior-only results. Interior requires clearance of at least one second at each end of the video. The common panel uses the 4 fps timeline for these subsets. Different branches use their own available final bin. Save this reservation as development data for future experiments.

## Reproduce

Use Python 3.12 and FFmpeg. Run from the repository root. Check the upstream data and model terms before downloading. The commands use existing caches when available. Full reproduction prepares previous sources for duplicate screening. Original videos are decoded temporarily. No video, raw queries, embedding vectors or model weights are published here.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/pilot/requirements.txt -r experiments/bounds/requirements.txt -r experiments/refine/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

# Skip these five commands if the earlier study caches are present.
python -m experiments.bounds.language --download
python -m experiments.refine.corpus --download --workers 4
python -m experiments.refine.text --download
python -m experiments.refine.features
python -m experiments.selector.reserve --download --workers 4

python -m experiments.retrieve.assets --download

python -m experiments.retrieve.panel
python -m experiments.retrieve.bridge
python -m experiments.retrieve.learned
python -m experiments.retrieve.calibrate
python -m experiments.retrieve.predict broad
python -m experiments.retrieve.gemma --workers 4
python -m experiments.retrieve.predict direct
python -m experiments.retrieve.measure
python -m experiments.retrieve.plot
python -m unittest discover -s experiments
```

The asset cache defaults to <code>data/retrieve/</code>. Override with <code>RETRIEVE_CACHE</code>. The Gemma pass saves eight-frame chunks so it can resume on CPU. Run artifacts go to <code>runs/retrieve/</code>. Clear that cache if changing checkpoints or sampling. Exact floating point values may differ across systems.
