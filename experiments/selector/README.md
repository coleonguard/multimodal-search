# Choosing between two video moments

**Should the editor replace its first result when a five-second search hit looks better?** We tested six selectors and a separate boundary adjustment. Switching found eleven more moments in the full sample. The large errors got larger, and the improvement disappeared for events away from clip edges.

**Keep the existing model as the default.** Preserve the alternative for review. Test this on longer, independently annotated recordings with events away from clip boundaries before enabling automatic switching. The main opportunity is finding better candidates. On 140 queries, neither candidate's midpoint landed in the event.

[Scorecard](scorecard.png) · [Decision timelines](timelines.png) · [Clip position](location.png) · [Paired comparisons](contrasts.png) · [All metrics](metrics.csv) · [Detailed results](results.json) · [Reproduce](#reproduce)

## What changed?

We reserved 190 new Charades-STA videos with 383 queries. Duplicate screening excluded three videos and six queries. We scored all remaining **377 queries, 187 videos and 26 participants**. Participants are disjoint from fitting and calibration. They appeared in the previous test on other footage. We excluded earlier clips and normalized query duplicates.

| First prediction | Moment hit | Span hit | Mean edge error | p95 edge error | Both edges ≤ 1 s |
|---|---:|---:|---:|---:|---:|
| Previous model | 170/377 | 125/377 | 5,733 ms | 15,739 ms | 18/377 |
| Five-second hit | 179/377 | 105/377 | 7,203 ms | 22,035 ms | 30/377 |
| Combined selector | 181/377 | 135/377 | 5,735 ms | 16,565 ms | 28/377 |
| Selector and edge repair | 181/377 | 145/377 | 5,676 ms | 16,550 ms | 26/377 |

![Model comparison and fraction of queries within each timing tolerance](scorecard.png)

The full pipeline gained **2.92 percentage points** in moment accuracy (paired 95% interval +0.48 to +5.62) and **5.31 points** in 50% span overlap (+2.47 to +8.23). Mean error changed by −57 ms (−236 to +100). P95 rose by 810 ms (0 to +1,447). The mean reduction is uncertain. All 38 final edge errors at or above p95 came from misses.

On the 158 queries where both the previous and final midpoints hit, mean error went from 2,088 to 2,020 ms and p95 from 5,029 to 5,364 ms. The improvement in mean error came with larger errors in the worst cases even on these shared hits.

## Why clip position changes the recommendation

![Net hits and error changes by position in the indexed clip](location.png)

Nine of the eleven net extra hits came from the 55 references extending beyond the indexed timeline. A check against the source metadata found that 56 references also ran past the archive's stated duration. The indexed and stated lengths differed by at most 290 ms. Twelve references overran the index by more than a second, up to 1.5 s. We left all reference times unchanged.

- **Inside the index.** On 322 fully covered queries, the gain shrank to two net hits and mean error increased by 66 ms.
- **At least one second from both ends.** On 221 interior queries, the previous model hit 111 and the final system hit 107. Both matched 82 spans at 50% overlap. Mean error increased by 229 ms and p95 by 870 ms.

This is a sensitivity check on the locked predictions. The differences do not establish that clip position caused the gains. They limit what we can infer about editing a long take. [Position breakdown](location.json)

## Which decisions changed?

![Four representative timelines showing candidate midpoints, reference intervals and edge errors](timelines.png)

Of 377 requests, the candidates both hit on 112, only the previous one hit on 58, only the five-second one hit on 67, and neither hit on 140. Choosing perfectly between the unmodified intervals would yield **62.86%**. That is a ceiling for these two proposals on this sample.

The eight-second movement limit left 51 of 67 possible rescues eligible. The selector switched 113 times. It gained 24 hits and lost 13. In the other 76 switches the midpoint outcome stayed unchanged. Out of 125 cases with exactly one correct proposal, it picked that proposal 69 times.

After selection the edge regressors gained one hit and lost one, preserving the net gain of eleven. They moved 111 edges closer and 76 farther away. Relative to selection alone, repair reduced mean error by 59 ms (95% interval −84 to −31), added ten span hits, and lost two cuts with both edges within a second. Each timeline uses a real anonymized example selected by median magnitude of change within its group. Only the last example uses median midpoint distance.

## Did chronological order help?

![Participant bootstrap intervals for switching, edge repair, ordering, pooling and the movement limit](contrasts.png)

**We could not attribute the improvement to frame order.** The chronological network had 1.59 percentage points lower moment accuracy than the shuffled control (−3.92 to +0.89). The full pipeline was 1.59 points ahead of pooled evidence with the same repair (−0.74 to +4.08). Both intervals include zero. Even adjusting the previous estimate without switching produced 48.01% moment accuracy, with 37.40% span accuracy and 16,626 ms p95.

**The movement limit did protect against some large errors.** With unlimited switches and the same repair, p95 reached 17,816 ms. The limit reduced that by 1,266 ms (−3,100 to −224), with five fewer moment hits. P95 still exceeded the previous model's.

## What does it cost?

On a single CPU thread, a prepared request took **4.81 ms median and 11.36 ms p95** across 1,131 timed calls after warmup. All single-query outputs matched their batch predictions to one microsecond. This timing starts with the candidate tensors prepared. It excludes indexing, initial search, evidence gathering, network traffic and the agent. [CPU measurements](latency.json)

The pair uses 24.24 distinct cached vectors on average. The movement check can skip 88 comparisons, reducing the estimated requirement to 17.63 vectors per query. The benchmark gathered both candidates for every query to keep all controls comparable. A minimal JSON array of start and end milliseconds averaged 12.71 tokens for both candidates, 6.88 for the previous estimate and 6.82 for the final estimate with the o200k_base tokenizer. These counts exclude scores, asset metadata, views and reasoning. Keeping the second candidate costs about six additional timestamp tokens.

## Replaying previous benchmarks

These are development checks. We used earlier results to motivate the study and kept these queries separate from the new tests. Each replay uses its original baseline estimates. The same locked selector improved midpoint and span accuracy in both replays, and p95 error increased in both.

| Prior sample | Method | Moment hit | Span hit | Mean ms | p95 ms | Both ≤ 1 s |
|---|---|---:|---:|---:|---:|---:|
| 257 queries | Previous | 53.31% | 36.96% | 5,027 | 14,308 | 4.67% |
| | Select only | 56.81% | 40.08% | 4,955 | 15,341 | 9.34% |
| | Select and repair | 57.98% | 44.36% | 4,896 | 15,168 | 7.78% |
| 2,677 queries | Previous | 47.52% | 34.70% | 5,581 | 15,565 | 4.63% |
| | Select only | 50.39% | 35.23% | 5,659 | 16,450 | 6.05% |
| | Select and repair | 50.54% | 37.80% | 5,597 | 16,339 | 6.09% |

The original 70.82% estimate applied only to the 257-query sample. It counted a success if either proposal hit the moment. The selector recovered 21 of 45 opportunities and lost 12 existing hits on that sample. Repair added three net hits, for 149/257. The 2,677-query replay recovered 153 and lost 76 before repair, with a further four net hits from repair. These two samples are never pooled with the primary sample.

## How the comparison works

### Same proposals for every method

Each query starts with a source video known to contain the event. The first proposal is the [previous query-aware model](../bounds/README.md), called **Query** in the CSV. The other proposal is the best five-second visual match, called **Five**. The selector takes an entire proposal. A separate regressor can then adjust its edges.

Each interval gets four samples immediately before the start, eight spaced across its interior and four immediately after the end. Samples use the nearest 2 fps CLIP frame on a 250 ms phase. Frame indices are clipped to the video and a flag marks out-of-range requests. The two candidates share overlapping observations. A 24-dimensional projection of within-video changes is learned from fitting clips only. The input includes query similarity, normalized similarity, distance from the common visual context and projected visual states.

| CSV key | What it sees |
|---|---|
| Geometry | Proposal times, clip duration, overlap, displacement and text-derived timing priors. The proposals already use visual information. |
| Pool | Geometry plus averages, standard deviations and extrema of scalar frame evidence. Invariant to sample order. |
| OrderedTree | The pooled inputs plus chronological slots, differences between phases and changes near edges. |
| Shuffle | Temporal network trained and evaluated with the same observations randomly reordered within each candidate. We recompute differences after shuffling. |
| Temporal | Two shared temporal convolutions over each candidate followed by four pooled regions and a joint decision head. Input order is chronological. |
| Fusion | Equal-weight average of the ordered tree and neural advantage scores. |
| Final | The selected decision rule followed by the selected boundary adjustment. |

The tree estimates the five-second candidate's advantage over Query. Each neural model also predicts a midpoint hit and a span hit for each candidate. Training rewards midpoint hits (60%), span hits (18%) and a smooth timing score (22%, exponential decay with 5.5 s scale). The neural score averages the direct advantage and the weighted difference of predicted hit probabilities. Both network variants average three fixed initializations. The comparison of **Temporal** with **Shuffle** changes order during training and inference. It isolates chronology more closely than comparing unrelated architectures.

### Fitting and selection

- We reused 4,695 fitting queries from 110 participants and 1,552 calibration queries from 35 other participants. In each of five fitting folds, we regenerated the previous model's predictions without the held-out people or matching normalized query wording. Each fold held 939 queries. The text prior used another grouped split within the fitting side. The selector sees these out-of-fold predictions during training.
- The initial selection pass allowed arbitrary jumps. We added movement limits after observing the p95 cost on calibration. The final grid considered nine switch margins, midpoint limits of 4, 8 or 12 seconds or no limit, and five repair choices. A trial needed to switch on at least 5% of calibration queries. Across six methods, 680 combinations qualified. The primary comparison selected among the three ordered methods. The other three provided controls.
- The calibration rule favored trials with mean error at most 2% higher than Query, p95 at most 4% higher, and span hit rate down at most two percentage points. Within a tier we maximized moment percentage plus 0.35 times span percentage and 0.20 times joint one-second percentage, minus mean milliseconds divided by 180 and p95 milliseconds divided by 550. Those tradeoffs are experimental choices. A positive score difference alone cannot establish readiness for automatic cuts.
- **Locked policy.** Keep Query if the candidate midpoints differ by more than eight seconds. Otherwise switch only if Fusion predicts a positive advantage. Ties keep Query. On a switch, two regressors trained on five-second hits adjust the start and end by up to 1.5 seconds each. Clip to the available timeline and fall back to the intact proposal if the result is shorter than 500 ms. We also tested duration-only changes, adjustments on every prediction, and leaving both edges untouched.
- The main controls use identical thresholds and movement limits. A **Refined** suffix adds the same conditional repair. **UnlimitedCut** removes the movement limit. **QueryEdges** tries the regressor without ever switching candidates. The [calibration record](lock.json) stores the sample fingerprints, selected parameters, folds, input checksums and each family's best calibration configuration. The predictor verifies the lock, fits the models again, checks every calibration decision and saves predictions before scoring.

### Data and interpretation

We use the [Charades-STA annotations](https://github.com/jiyanggao/TALL) via the [VideoMind mirror](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset/blob/main/charades_sta/charades_sta_test.txt), [Charades participant metadata](https://ai2-public-datasets.s3.amazonaws.com/charades/Charades.zip), the [pinned video archive](https://huggingface.co/datasets/linxxx3/Charades_v1_480/tree/c70dca6f8edd3e8b9c0f7ba861de42441159b7e5/Charades) and the [previous CLIP pipeline](../refine/README.md#which-sources-were-held-out). It uses cached training vectors and freshly encoded evaluation frames. Training and test transcodes can differ. This experiment does not measure the editor's EmbeddingGemma 2 index, cross-file retrieval, multiple simultaneous answers, absent queries or agent decision quality.

From the official test annotation file, remove invalid intervals, earlier test videos and normalized phrases present in training or the last test sample. Reserve up to eight remaining videos per participant by SHA-256 order of `selector-v1:<video_id>`. Include all eligible queries on those videos. Screen media hashes and mean embedding cosine similarity at 0.98 against the training archive, previous test sample and earlier retained videos in this sample. Never replace exclusions. These people were held out from fitting and calibration but also appeared in the earlier study on other footage. The earlier study informed this experiment. The scored videos now belong to development for future work.

Timing is absolute error, pooling both edges on every first prediction, including wrong moments. A midpoint on the start counts and a midpoint on the end misses. Span accuracy requires intersection over union of at least 0.50. Joint accuracy requires **both** edges within tolerance. A shared hit means both methods' midpoints landed inside the same reference. The paired 95% intervals resample whole participants 2,000 times using the same draws for both methods and recompute p95 from the pooled edges. They exclude model retraining variability. Secondary comparisons have no multiple-testing adjustment. Milliseconds measure agreement with annotated times, which can differ from an editor's preferred cuts.

## Reproduce

Run from the repository root with Python 3.12, FFmpeg and a CPU build of PyTorch. Review the source terms before downloading. For an exact replay check we use the earlier study’s prediction cache. With a clean checkout, run the [preceding preparation and inference commands](../refine/README.md#reproduce) through the step that writes <code>runs/refine/test.npz</code> before starting the second block. This includes the earlier study’s QVHighlights input checks. With those caches available, only environment setup and the second block are needed. The fresh run downloads only the selected archive members and discards decoded pixels after embedding. No raw query text, video, frame vectors or model checkpoints are published.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/pilot/requirements.txt -r experiments/bounds/requirements.txt -r experiments/refine/requirements.txt -r experiments/selector/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
```

```sh
python -m experiments.selector.reserve --download --workers 4
python -m experiments.selector.proposals
python -m experiments.selector.evidence prepare
python -m experiments.selector.evidence previous
python -m experiments.selector.inference calibrate
python -m experiments.selector.inference freeze
python -m experiments.selector.inference predict
python -m experiments.selector.report
python -m experiments.selector.plot
python -m experiments.selector.location
python -m unittest discover -s experiments
```

All new artifacts go to `runs/selector/`. Models, the 2 fps sampling convention and data files are pinned in the source or recorded lock. Fresh scoring verifies saved prediction hashes. Library versions, CPU kernels and decoding differences may affect reproducibility across machines. Timing measurements vary between runs.
