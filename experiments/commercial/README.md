# Commercial Multi training and evaluation

This run produced [multi-breakfast-fineart-v1](../../prod/rankers/commercial/multi.json). The worker selects it with `profile="commercial"`. It scores the same candidate windows as the [research profile](../../prod/rankers/research/) and uses the existing frame index. Only the interval scorer was trained. Fitting and validation used no encoder weights, text mappings or fitted parameters from the Charades run. Both profiles use the same fixed window grid and preview spacing.

[Data credits and licenses](../../prod/rankers/commercial/README.md) · [Pinned downloads](data.py) · [Training](train.py) · [Validation trials](fit.json) · [Held-out evaluation](results.json)

## What the test measures

The Breakfast test asks the worker to locate an action from examples of that action recorded by other people. It uses the dataset's published Fisher vectors as frame features. Every method sees the same query vector and the same full recording. This tests the ranking stage independently of a language encoder. The percentages below cannot be transferred to free-text search with EmbeddingGemma 2.

| Method | Top-3 hit | First hit | Span hit | Mean IoU | Mean error | P95 error | Both edges ≤ 1 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 255/364 | 171/364 | 40/364 | 0.169 | 55,162 ms | 236,260 ms | 4/364 |
| Research Multi | 255/364 | 181/364 | 97/364 | 0.260 | 54,745 ms | 245,573 ms | 13/364 |
| Commercial Multi | 254/364 | 181/364 | 115/364 | 0.303 | 47,239 ms | 213,563 ms | 7/364 |

A hit means a preview midpoint falls inside the reference. A span hit requires temporal intersection over union (IoU) of at least 0.50 for the first result. The timing columns pool absolute start and end errors for **all** first results, including misses. The worker selects up to three previews at least four seconds apart by midpoint. Long recordings and misses can produce errors of minutes. These intervals are suggestions for review.

Commercial Multi gained 18 span hits, lost one top-three hit and returned six fewer intervals with both edges within one second. The paired span-hit difference was +4.95 percentage points (95% interval +1.55 to +8.03). The top-three difference was −0.27 points (−2.30 to +2.05). [Paired estimates](results.json) resample the 13 test participants with replacement 2,000 times, keeping all of each person's queries together. The small number of people limits precision.

## Data separation

Both sources are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [model notice](../../prod/rankers/commercial/README.md) lists creators, pinned sources and transformations.

| Breakfast partition | Participant IDs | People | Recordings | Non-silence actions | Queries |
|---|---|---:|---:|---:|---:|
| Fit | P29–P54 | 26 | 219 | 1,112 | 827 |
| Choose settings | P16–P28 | 13 | 112 | 532 | 398 |
| Frozen test | P03–P15 | 13 | 92 | 471 | 364 |

- We used `cam01` only, so simultaneous camera views cannot cross splits. We read the supplied `s1` features at 15 Hz, sampled them at 4 Hz and replaced empty tracking samples with the closest nonempty vector. We used the published transformation as supplied. The split covers our own fitting and evaluation, without an independent audit of upstream preprocessing.
- We treated the one-based inclusive coarse annotations as half-open intervals. Ten recordings with more than one second of discrepancy between the final annotation and feature timeline were excluded before fitting or validation. [The fit record](fit.json) lists them. No held-out recordings failed this rule.
- For each action, we subtracted the recording's mean vector from its action mean and normalized the difference. We averaged examples within each training person and then across people. A training query always excludes its own person. Validation and test queries use only training prototypes. We score labels occurring once in the recording and having an available prototype. This is a closed set of action labels. The benchmark does not measure repeated events, absent queries or unseen actions.
- FineART supplied 6,789 subtask durations from 381 episodes in data shards 070, 140 and 210. We read the timestamp list once per episode, measuring each subtask until the next start or the episode end at 30 Hz. Only the median enters fitting. Shard 000 is reserved for the separate video check.

## How the weights were learned

The center is the geometric mean of the two training medians, 16.00 s for Breakfast and 8.60 s for FineART. This gives both sources equal weight in log duration. For a candidate of duration `d`, the [worker](../../prod/ranking.py) computes the following score.

```text
r = d / center_s
score = (mean - contrast × flank) × r^alpha - penalty × |log(r)|
```

`mean` is the average standardized frame similarity inside the candidate. `flank` is the average up to three seconds before and after the candidate, using available frames only. The candidate grid uses 2, 3, 5, 8, 12, 16 and 24 seconds, a one-second stride and a window ending at the last sample for each length. A short source caps window lengths.

[Training](train.py) fits nonnegative ridge coefficients on mean evidence, contrast with neighboring frames and log-duration distance. It centers each query's features and IoU targets before fitting and weights each query equally. It divides the scores by the fitted mean coefficient to preserve ranking. The 15 combinations of exponent and regularization were compared by mean first-result IoU on validation participants. The winner used `alpha=0.75` and ridge 0.03. The four exported values are all the worker needs.

[Testing](evaluate.py) verifies the frozen model and prototype digests before loading test recordings. The research profile is loaded only for comparison after selection. The new ranker reproduced byte for byte in a separate directory containing only the commercial training inputs and code.

## Reproduce

Run from the repository root with Python 3.12. The download command retrieves approximately 1.3 GB. All training and test inputs are checked by SHA-256. Recorded outputs use Linux x86-64 with one BLAS thread. A different numerical stack can change floating-point results and the strict replay check will reject a changed artifact.

```sh
python -m pip install -r experiments/commercial/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest experiments.commercial.test_fit experiments.test_profiles
python -m experiments.commercial.data --download
python -m experiments.commercial.train
cmp runs/commercial/multi.json prod/rankers/commercial/multi.json
cmp runs/commercial/fit.json experiments/commercial/fit.json
python -m experiments.commercial.evaluate
diff -u experiments/commercial/results.json runs/commercial/results.json
```

The trainer writes to `runs/commercial/` and leaves production untouched. The evaluation also requires the research JSON for the comparison. The local `queries.npz` holds only evaluation prototypes. Keep it and the source archives out of deployments.

## End-to-end check

[FineART episode 0](smoke.json) contains six similar candle-holder placements and a return to the home position. We encoded all 86.567 seconds of the overhead view at 4 Hz (347 frame vectors) and all seven human-written commands with the worker's pinned EmbeddingGemma 2 adapter. Each method searched the entire recording. The saved and in-memory indexes gave identical metrics.

| Method | Top-3 hit | First hit | Span hit | Mean error | P95 error |
|---|---:|---:|---:|---:|---:|
| Fixed | 0/7 | 0/7 | 0/7 | 51,317 ms | 79,107 ms |
| Research Multi | 1/7 | 0/7 | 0/7 | 33,645 ms | 55,410 ms |
| Commercial Multi | 2/7 | 0/7 | 0/7 | 40,788 ms | 58,305 ms |

The first three commands refer to distinct placements. Their peak frame similarities all occurred between 59.5 and 62.25 seconds, well after those actions. Changing window lengths left that retrieval error in place. One video can expose a failure mode but cannot establish general text-search quality. No parameters were adjusted after this check.

```sh
python -m pip install -r prod/requirements.txt
python -m prod models
python -m experiments.commercial.data --download --smoke
python -m experiments.commercial.evaluate --smoke prod/models
diff -u experiments/commercial/smoke.json runs/commercial/smoke.json
```

FFmpeg and ffprobe must be on the path. Source recordings, encoder weights and per-frame embeddings stay out of Git.
