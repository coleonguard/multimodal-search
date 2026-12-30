# Multi · research profile

Use `profile="research"` or `--profile research` for `multi-charades-v1`. Existing calls with `mode="multi"` alone select this profile for compatibility.

[multi.json](multi.json) preserves the previous worker's visual rule. It uses the [Charades-STA calibration](../../../experiments/retrieve/lock.json) on 1,552 queries with InternVideo2-derived similarities. The worker applies those settings to frame similarities from its own encoder. It has no dependency on the experimental text projections or boosted ranker.

**Research and evaluation only under the published terms.** The Allen Institute for Artificial Intelligence restricts for-profit use of Charades and its derivatives. See [the included terms](CHARADES-LICENSE.txt), from `Charades/license.txt` in the [original archive](https://ai2-public-datasets.s3.amazonaws.com/charades/Charades.zip). Exclude this directory from commercial builds. Use the independently fitted [commercial profile](../commercial/) for the worker.
