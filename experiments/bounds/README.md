# Finding the moment and placing the cut

**Can the editor return tighter start and end times while keeping separate occurrences available?** We tested those questions separately. A single annotated span supports a timing comparison. It cannot establish that a second proposal is a genuine repeat. We used two more tests with repeated events for that.

**Recommendation.** Keep the original hits available for verification. Use the query-aware estimate to propose a region to inspect. A fixed window around the original hit still wins at a tight tolerance. Suppression reduces duplicates but loses real occurrences. Leave automatic cutting and destructive filtering off.

[Timing by method and subset](timing.csv) · [Repeated events](structure.csv) · [Paired comparisons](diagnostics.json) · [Reproduce](#reproduce)

## 1. Text search and boundary accuracy

![Moment accuracy, interval accuracy, timing errors and both-edge tolerance curve on Charades-STA](timing.png)

The first result is scored within a known positive clip. A **moment hit** puts its midpoint inside the labeled half-open interval. A **span hit** requires temporal IoU of at least 0.50, where IoU is the duration of intersection divided by the duration of union. An interval may contain the right instant and still run far too long.

**Timing** pools the absolute start and end errors, in milliseconds. The primary score includes both errors for every prediction, even for the wrong moment. **Both within 1 s** counts a query only if *each* edge is within 1,000 ms. A low mean alone can reward guessing the middle of the clip.

| Charades-STA holdout | Moment hit | Span hit | IoU ≥ 0.70 | Mean ms | p95 ms | Both ≤ 500 ms | Both ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original five seconds | 44.23% | 22.97% | 8.70% | 7,574 | 22,300 | 2.02% | 5.60% |
| Previous interval scorer (M2) | 41.91% | 26.86% | 10.38% | 7,675 | 22,100 | 1.23% | 2.73% |
| Snap to visual changes | 41.76% | 25.81% | 10.09% | 7,643 | 21,835 | 1.12% | 2.32% |
| Clip length alone | 27.79% | 17.22% | 6.76% | 7,312 | 14,890 | 0.64% | 2.09% |
| Fixed 7.4 s around hit | 44.83% | 32.84% | 15.91% | 7,352 | 22,035 | 1.83% | **6.76%** |
| Visual median model | 43.78% | 30.03% | 11.17% | 6,233 | 16,598 | 0.82% | 3.03% |
| Half fixed, half query-aware | 47.03% | 33.25% | 14.94% | 6,083 | 17,457 | 1.12% | 4.59% |
| **Query-aware model** | **47.52%** | **34.70%** | 15.32% | **5,581** | **15,565** | 1.31% | 4.63% |

The model gained **525** midpoint hits and lost **375** relative to M2. Both found **747**. Both missed **1,030**. The full comparison covers [12 methods, each edge separately, and sensitivity checks](timing.csv). The [tolerance curve](tolerances.json) reports the fraction with both edges inside each threshold from 0 to 10 seconds.

### How much of the improvement comes from more accurate cuts?

| Same queries for each pair | Queries | M2 mean → query mean | M2 p95 → query p95 | Both within 1 s |
|---|---:|---:|---:|---:|
| Every first result | 2,677 | 7,675 → 5,581 ms | 22,100 → 15,565 ms | 2.73 → 4.63% |
| Both midpoints inside | 747 | 3,052 → 2,145 ms | 7,600 → 5,502 ms | 7.10 → 10.17% |
| Both spans meet IoU 0.50 | 388 | 2,165 → 1,684 ms | 6,200 → 4,355 ms | 11.34 → 11.08% |
| M2 midpoint inside, regardless of new result | 1,122 | 3,150 → 3,778 ms | 7,900 → 11,013 ms | 6.51 → 6.77% |

The shared-hit rows isolate timing on easier cases. They are conditional diagnostics. The last row deliberately favors the baseline and exposes a risk of moving a good hit. The query-aware model preserves 66.58% of those midpoint hits. This is why a second proposal is useful.

For all queries, the mean **start** error fell from 7,219 to 5,423 ms and the mean **end** error fell from 8,132 to 5,740 ms. A pure clip-length predictor gets an even lower p95 than the chosen model, with only 27.79% moment hits. Optimizing p95 alone would make search less useful.

| Query-aware minus M2 | Change | Paired 95% interval |
|---|---:|---:|
| Moment hit | +5.60 pp | +2.12 to +9.39 pp |
| Span hit | +7.84 pp | +5.13 to +10.90 pp |
| Mean boundary error | −2,094 ms | −2,479 to −1,723 ms |
| p95 boundary error | −6,535 ms | −7,858 to −5,185 ms |
| Both within 1 s | +1.91 pp | +0.62 to +3.79 pp |
| Mean on shared midpoint hits | −907 ms | −1,156 to −714 ms |
| p95 on shared midpoint hits | −2,098 ms | −2,745 to −1,780 ms |

Intervals resample entire participants 2,000 times with the same draw for both models. Differences use unrounded scores. Percentage points are abbreviated pp. The intervals describe variation across held-out people with fitted models fixed.

## 2. Split and merge errors

![Event coverage, extra predictions, splits, merges and F1 for text search and frame-labeled actions](structure.png)

Assign intervals one-to-one by maximum total IoU, with eligibility at 0.50. Count unassigned references as **misses** and unassigned predictions as **extras**. Event F1 is twice the number of matches divided by the total number of predictions and references.

Separately, link any two intervals that overlap by at least half the shorter duration. A **split** counts one reference linked to multiple predictions. A **merge** counts one prediction linked to multiple references. The action benchmark also requires identical classes. These diagnostics include overlapping duplicates and can coincide with misses or extras. They cannot be added to obtain a total error count.

### Multiple answers to a text query

We reserved **211 new queries from 64 sources** in [QVHighlights](https://github.com/jayleicn/moment_detr/tree/main/data), including 81 queries with multiple answers. A query can pass the top-three test by finding one answer while missing other occurrences. The repeat column counts individual matches among the 272 reference events on multi-answer queries.

| Method | Top 1 IoU ≥ 0.50 | Top 3 IoU ≥ 0.50 | Repeats found | Matches / 402 | Splits | Merges | Event F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | 51.18% | 61.61% | 79 | 157 | 96 | 23 | 37.83% |
| Top result only | 51.18% | 51.18% | 41 | 108 | 0 | 16 | 35.24% |
| Suppress overlaps | 51.18% | 57.82% | 76 | 147 | 43 | 20 | 38.99% |
| **Suppress and split at dips** | **50.71%** | **57.82%** | **76** | **146** | **44** | **20** | **38.62%** |
| Best binary sequence | 51.66% | 56.40% | 62 | 134 | 17 | 15 | 39.30% |

Calibration chose **Valleys**, which suppresses overlapping proposals then splits an interval if two strong peaks surround a sustained drop in text similarity. It removed 63 extra predictions at the cost of 11 matches. Top-three success dropped 3.79 pp (95% interval −6.73 to −1.39). The sequence model returned no answer for 15 positive queries. It failed the calibration coverage requirement.

**Splits fell reliably. The evidence for fewer merges is weak.** Paired resampling of 64 source videos over 5,000 draws gives 12.94 fewer splits per 100 labeled events (95% interval 9.47 to 16.93 fewer). Merges fell from 23 to 20 as predictions fell from 428 to 354. Per 100 predictions, merges actually rose from 5.37 to 5.65 (change +0.28, interval −0.58 to +1.02). F1 changed by +0.79 pp (−1.00 to +2.50). [All rankings and settings](multi.json) · [Source checks and intervals](diagnostics.json)

### Repeated actions with frame labels

The separate action experiment asks whether a decoder can follow successive labeled activities. It uses **1,425 events in 78 videos from 29 participants**, with no text input. All methods see identical visual class scores. This test does not estimate natural-language retrieval accuracy.

| Decoder | Found | Missed | Extra | Splits | Merges | Event F1 | Both ≤ 500 ms¹ | Shared mean² | Shared p95² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw frame predictions | 359 | 1,066 | 14,475 | 620 | 8 | 4.42% | 7.44% | 1,777 ms | 8,667 ms |
| Smooth scores | 539 | 886 | 1,014 | 50 | 29 | 36.20% | 6.81% | 1,270 ms | 5,175 ms |
| Penalize switches | 514 | 911 | 441 | 11 | 33 | 43.19% | 8.21% | 1,315 ms | 5,683 ms |
| Allow visual changes | 523 | 902 | 483 | 11 | 37 | 43.03% | 8.28% | 1,292 ms | 6,408 ms |
| Move to transitions | 523 | 902 | 502 | 11 | 37 | 42.69% | 7.79% | 1,293 ms | 6,408 ms |
| **Selected by fold** | 519 | 906 | 431 | 8 | 38 | 43.71% | 7.86% | 1,317 ms | 6,242 ms |

¹ Matches with both edges within tolerance divided by all 1,425 references. ² Same 288 events matched by all original decoders. Different methods can match different events. On *all* 519 matches for the selected decoder, mean error was 2,257 ms and p95 was 9,610 ms. [All per-method and per-corpus metrics](actions.json)

Smoothing had the best timing on shared matches. The selected decoder removed more splits, at the cost of extra merges. A follow-up [gap repair](repair.py) restored an intervening class when its score led for long enough. It reduced merges from 38 to 36, increased splits from 8 to 18 and reduced event F1 from 43.71% to 42.35%. It was designed **after** seeing aggregate results. Its [scores](repair.json) are exploratory, even though it still chose parameters on separate calibration participants. Leave it off.

## 3. Data, fitting and holdout procedure

### Charades-STA

- **Inputs.** [TALL](https://github.com/jiyanggao/TALL) annotations via the [training mirror](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset/blob/main/charades_sta/charades_sta_train.txt), participant IDs from [Charades](https://ai2-public-datasets.s3.amazonaws.com/charades/Charades.zip), and [paired CLIP ViT-B/32 features](https://huggingface.co/datasets/HungNguyen29/charades-sta-features/tree/928b6e0cd739b703080689547c25da17acbca576). Both cache partitions originate from the original training annotations. The official test is reserved. The frozen encoder's pretraining overlap is unknown.
- **Alignment.** Exclude four reversed spans from 12,408 rows before assigning consecutive text IDs. Verify full coverage, normalized text vectors, the 250 ms initial frame center and 500 ms sampling interval. All 1,152 repeated query strings have consistent text vectors. This catches ordering errors without independently verifying every unique phrase.
- **Resolution.** Of 24,808 valid endpoints, 24,806 fall on a 100 ms grid. Human annotation uncertainty is unknown. Cached frames are 500 ms apart. We kept 343 reference ends beyond the feature timeline (up to 1.5 s) unchanged. On the other 2,334 queries, M2 and Query average 7,657 and 5,139 ms respectively. On the 1,641 spans at least a second from either edge, the corresponding means are 7,589 and 5,007 ms.
- **Split.** Sort participants by SHA-256 of `bounds-v1:<participant>`. Reserve the first fifth for evaluation and the next fifth for calibration. Fit on the rest. Prefer holdout, then calibration, then fitting when removing identical source hashes, near-duplicate videos (cosine of mean features ≥0.98) and repeated wording across sets (case-folded words, punctuation removed). This excludes two videos and 3,480 query rows in total. [Split hashes and calibration scores](language.json)

| Partition after exclusions | Participants | Videos | Queries |
|---|---:|---:|---:|
| Fit | 110 | 2,680 | 4,695 |
| Calibration | 35 | 808 | 1,552 |
| Held out | 38 | 1,169 | 2,677 |

**Methods.** Recompute the top ten five-second hits with a one-second stride and run [M2](../pilot/README.md) at 2 Hz, keeping durations in seconds. Compare local visual change peaks, a fixed window of the training median duration (7.4 s) at the highest-ranked hit, and a half-step toward that duration at M2's center. Project predictions inside the available timeline with at least 500 ms duration.

Fit separate gradient-boosted start and end regressors. Compare absolute and squared losses, residual corrections and a control using clip length alone. Features include M2 bounds, seed timing and scores, 24 samples of the query similarity curve and 24 samples of frame changes across the full clip. **Query** adds text-derived estimates of relative edges, log duration and activity in eight time bins. Learn these by ridge regression in five participant-disjoint folds inside fitting, then refit on all fitting participants for calibration and evaluation. **Blend** averages Query and the fixed window. **Local** caps the change relative to that window at two seconds per edge.

The candidate list expanded during calibration. Before holdout scoring, we selected the smallest `mean + 0.25 × p95` among eligible variants within two percentage points of M2 or better on both midpoint and span hit rates. The original five seconds and clip-length-only control were ineligible. A second choice prioritized span hits while also protecting five-second midpoint accuracy. Calibration chose Query and Blend respectively. [Prediction code](regression.py) freezes the estimates and file hashes before [scoring](evaluate.py).

### QVHighlights

Exclude every source from the original 64-source pilot and 32-source calibration pool, plus identical case-folded queries. Use the [same deterministic selection](../audit.py) for 64 fresh training sources. All 208 clips were present. Three lack the final second of features. Retain all references. The maximum mean-vector cosine with prior clips was 0.9524 or less and the maximum number of identical distinct frame vectors per pair was one. These checks cannot rule out every reupload.

Use frozen SigLIP 2 features at 1 Hz and the original [M2 settings](../pilot/lock.json). The two-second labels support a check for multiple events only. [Calibration](multi.py) uses the previous 95 queries from 31 sources. Prefer at least 95% of M2 matches, 90% of its multi-event matches and no more than three percentage points of top-one loss. Then reward event F1 and penalize splits, merges, extras and misses. Lock settings before evaluating the fresh sources.

- **Suppress** drops lower-ranked spans overlapping a retained result by at least 25% of the shorter duration.
- **Valleys** uses a 10% threshold, then can divide each result once at a dip of at least two seconds between strong peaks.
- **Path** fits a binary relevant/irrelevant sequence by dynamic programming, with a penalty per state change, then ranks positive runs intersecting a search seed.
- **TopOne** is a diagnostic. It cannot split a reference, but discards many real repeats.

### GTEA and 50 Salads

Use [GTEA](https://cbs.ic.gatech.edu/fpv/) (526 actions at 15 fps) and [50 Salads](https://discovery.dundee.ac.uk/en/datasets/50-salads/) (899 actions at 30 fps) with [GTEA](https://huggingface.co/datasets/dinggd/gtea) and [50 Salads](https://huggingface.co/datasets/dinggd/50salads) feature archives in [MS-TCN format](https://github.com/yabufarha/ms-tcn). The [ASRF paper](https://openaccess.thecvf.com/content/WACV2021/papers/Ishikawa_Alleviating_Over-Segmentation_Errors_by_Detecting_Action_Boundaries_WACV_2021_paper.pdf) motivates using transition evidence. We test lightweight decoders.

Preserve the [native frame rates](https://doi.org/10.1049/ell2.12678) for labels. Verify one 2,048-dimensional vector per frame and pool features to 5 Hz. Exclude background and preparation start/end classes when scoring. Use the four and five provided participant folds respectively. Each fold serves once as the outer test. Calibrate on the next fold and fit on the others. Verify no participant crosses partitions within a run. Pool each video's held-out prediction once. These are out-of-fold estimates. The small number of GTEA participants limits uncertainty estimates.

Fit a linear ridge classifier on pooled visual vectors and a separate boosted transition model on differences of neighboring feature averages. Compare framewise argmax, Gaussian smoothing, a constant switch cost, a switch cost reduced at likely transitions, and moving those boundaries to nearby transition peaks. Within each fold, pick settings and a decoder on calibration by averaging ordinary event F1 and F1 requiring both edges within 500 ms. Break ties with fewer splits and merges. The [pooled comparison](actions.json) resamples participants within corpus 2,000 times.

## 4. What to test next

Train a confidence model to choose between the original hit and the proposed interval, using out-of-fold predictions from fitting participants only. Check the original hit first when the proposals disagree. For ambiguous repeats, keep suppressed alternatives grouped under the main result so the agent can recover them without reading every frame. Test on new footage with editor-marked cut ranges and the actual 4 fps index. Require better joint edge accuracy at 500 and 1,000 ms without losing repeat recall. The present experiments measure visual localization on positive clips. Cross-file search, rejection of absent content, sound, agent cost and editorial acceptance remain unmeasured.

## Reproduce

Use Python 3.12 from the repository root. Review each dataset's terms before downloading. The [input manifest](assets.json) pins byte counts and SHA-256 values. Charades-STA requires about 386 MB, the action data 4.53 GB and the [pilot assets](../pilot/prepare.py) about 4.46 GB. Leave extra space for working files. No footage, feature tensors, per-query text or model weights are committed.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/pilot/requirements.txt -r experiments/bounds/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover -s experiments

# Single-span language timing
python -m experiments.bounds.language --download
python -m experiments.bounds.regression
python -m experiments.bounds.evaluate language

# Repeated actions with independent outer folds
for ds in gtea 50salads
do
  python -m experiments.bounds.data "$ds" --download
  python -m experiments.bounds.action "$ds"
done
python -m experiments.bounds.evaluate lock
python -m experiments.bounds.evaluate actions
python -m experiments.bounds.repair

# Multi-answer language search. Skip the first command if the pilot is prepared.
python -m experiments.pilot.prepare --download
python -m experiments.bounds.fresh --download
python -m experiments.bounds.multi tune
python -m experiments.bounds.multi evaluate

# Paired comparisons, PNG charts and CSV tables
python -m experiments.bounds.diagnostics
python -m experiments.bounds.plot
```

Use `BOUNDS_DATA` to relocate the Charades-STA and action downloads. The default is `data/bounds`. Omit `--download` for offline runs after caching. Generated outputs are in `runs/bounds/`. Hashes and numerical ties may vary across environments. The JSON reports include fitted settings and source or input checks. Intervals in `language.json`, `actions.json` and `diagnostics.json` are triples of estimated difference, lower limit and upper limit. Keep these samples as development evidence now that the results are visible.
