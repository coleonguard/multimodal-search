# Multimodal search worker

Search one video from a text query. Keep the `prod/` package on the worker's Python path. For commercial builds, use the [commercial profile](#ranker-profiles) and include only its ranker directory. The worker returns candidate intervals for an editor to verify against the source. It runs independently of the experiments and training data.

## Ranker profiles

Use the same NPZ index for every option. Set `profile` on the search call, after indexing.

| Search option | Model | Source and scope |
|---|---|---|
| `--profile commercial` | [`multi-breakfast-fineart-v1`](rankers/commercial/multi.json) | Multi fitted on Breakfast Actions and FineART. Keep the [CC BY 4.0 credits](rankers/commercial/README.md) with the model. |
| `--profile research` | [`multi-charades-v1`](rankers/research/multi.json) | Original Multi calibration on Charades-STA. [Research and evaluation only](rankers/research/). |
| No options or `--mode fixed` | Five-second pooling | Uses no calibrated ranker. |

`--profile` implies `--mode multi`. For compatibility, `--mode multi` **without a profile selects research**. Combining a profile with `--mode fixed` raises an error. `Gemma.search`, `VideoIndex.search` and `VideoIndex.ranked` all accept `profile="commercial"` or `profile="research"`.

For a commercial-only package, copy `prod/*.py`, `prod/requirements.txt` and the whole `prod/rankers/commercial/` directory into a fresh worker tree. Keep the directory names. The following example builds that tree from the repository root.

```sh
mkdir -p build/commercial/prod/rankers
cp prod/*.py prod/requirements.txt build/commercial/prod/
cp -R prod/rankers/commercial build/commercial/prod/rankers/
```

The [loader](ranking.py) reads only the requested JSON, verifies its SHA-256 before use and caches it per process. A missing or modified file raises an error. The worker never switches profiles on failure. Restart the process when replacing a model. The shared EmbeddingGemma 2 export is separately licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The [training report](../experiments/commercial/) covers the interval scorer.

## Search pipeline

The worker decodes the video once per asset version. Each search embeds the query text and compares it with the indexed footage. The editor uses the original video to verify the suggested cuts.

```mermaid
flowchart TD
  subgraph ingest["1 · Index once"]
    direction LR
    video("Source video") --> sample("Sample at 4 fps") --> frames("Embed each frame") --> index[("NPZ index")]
  end
  subgraph search["2 · Score intervals"]
    direction LR
    load("Saved index") --> vectors("Frame vectors") --> mode{"Mode"}
    query("Text query") --> text("Query vector") --> mode
    mode --> fixed("Default · 5 s windows")
    mode --> multi("Multi · commercial or research")
  end
  subgraph review["3 · Review matches"]
    direction LR
    rank("Rank by score") --> pick("Pick up to 3 previews") --> output("Return JSON") -.-> editor("Verify in editor")
  end
  ingest --> search --> review

  classDef input fill:#133D5D,stroke:#133D5D,color:#fff
  classDef data fill:#007769,stroke:#007769,color:#fff
  classDef step fill:#EEF4FA,stroke:#86A3BA,color:#123551
  classDef main fill:#E1F6F1,stroke:#3D9D8E,color:#075C52
  classDef phase fill:#F9FCFE,stroke:#A6BFCF,color:#123551
  class video,query,editor input
  class index,output data
  class sample,frames,vectors,text,mode,multi,rank,pick step
  class load,fixed main
  class ingest,search,review phase
  linkStyle default stroke:#58788E,stroke-width:1.5px
```

[Open the full-size PNG diagram](pipeline.png)

1. **Index once.** [EmbeddingGemma 2](encoder.py) produces one vector per sampled frame. The NPZ file holds the vectors and versioned metadata. The source video stays out of the index.
2. **Score intervals.** [VideoIndex](search.py) builds five-second windows in memory at one-second steps when the index is created or loaded. By default it ranks them by cosine similarity to the query. The optional `multi` mode scores several lengths using individual frame similarities.
3. **Review matches.** The [preview selector](intervals.py) keeps the best interval and adds up to two alternatives. By default all selected midpoints are at least four seconds apart. The [JSON response](#results-and-controls) gives the editor each interval’s bounds, score, peak frame time and two short ranges to inspect.

### Entry points

| Input you already have | Entry point | Runtime |
|---|---|---|
| Local video and text | [Gemma.index and Gemma.search](encoder.py) | FFmpeg, ffprobe, NumPy, ONNX Runtime and tokenizers |
| Frame and text vectors in the same embedding space | [VideoIndex](search.py) | NumPy |
| Ranked time intervals | [preview_ranks and pack](intervals.py) | Python standard library |

## Local setup

Use Python 3.12. Install FFmpeg and ffprobe on the import worker. Run from the directory containing `prod/`.

```sh
python -m pip install -r prod/requirements.txt
python -m prod models
mkdir -p data
python -m prod index clip.mp4 data/clip_17.v3.npz --asset-id clip_17 --asset-version 3
python -m prod search data/clip_17.v3.npz "someone opens the door" --profile commercial
```

Only the `models` command requests model files over the network. It downloads about 542 MB from the [pinned EmbeddingGemma 2 export](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/daa72c51243991dfcaf9f9137d2c573d8f7790c0) and checks file sizes and SHA-256 digests against [models.py](models.py). Review the model terms before deployment. For an offline worker, run setup on a connected machine and copy `prod/models/` alongside the source. Keep the two ONNX graphs, their external tensor files and the tokenizer together. All three commands accept `--models PATH` for an existing cache.

Use a new output path for each asset version. The CLI refuses to replace files. Querying the saved index needs neither the source video nor FFmpeg. The CLI writes JSON to standard output for indexing and search. Invalid inputs and failed decodes exit with an error.

## Python worker

Keep the model and frequently used indexes in memory across jobs. The encoder lazily loads each verified model once per instance. The search process loads the text path only.

```python
from prod.encoder import Gemma
from prod.search import VideoIndex

model = Gemma()

# Import job
index = model.index("clip.mp4", asset_id="clip_17", asset_version=3)
index.save("data/clip_17.v3.npz")

# Query worker, possibly on a separate machine
index = VideoIndex.load("data/clip_17.v3.npz")
result = model.search(index, "someone opens the door", profile="commercial")
print(result["profile"], result["ranker_id"])
for hit in result["matches"]:
    print(hit["start_ms"], hit["end_ms"], hit["evidence"]["peak_ms"])
```

Import streams the first video track in batches of up to eight frames. It uses 4 fps, a 640 × 360 canvas and the 70-token image input used by the [retrieval study](../experiments/retrieve/README.md). Search reuses the pooled vectors. Rebuild the index when the source, encoder or sampling changes.

The index stores float32 frame embeddings and versioned metadata, about 42 MiB per hour at 4 fps with 768 dimensions. It contains no source media, filenames or query text unless you put them in an ID. Use opaque IDs, control access to embeddings and delete stale indexes. Only process worker-controlled files. The caller manages asset permissions, paths and version checks.

## Existing embeddings

Use this path to reuse the editor's existing encoder. Pass a matrix of shape `[samples, dimensions]` and a query vector of shape `[dimensions]`. Each row represents a uniform sample starting at time zero. The worker normalizes vectors and builds the pooled index once.

```python
import numpy as np
from prod.search import VideoIndex

# Synthetic example with a matching five-second middle section
frames = np.repeat([[0, 1], [1, 0], [0, 1]], 20, axis=0)
index = VideoIndex(frames, asset_id="clip_17", asset_version=3, step_ms=250)
result = index.search([1, 0])
first = result["matches"][0]
assert (first["start_ms"], first["end_ms"]) == (5000, 10000)
```

Set `step_ms` to the interval between samples. It must evenly divide 1,000 ms. Use `duration_ms` to trim a partial final sample to its exact end. Without it, a vector index uses the full final bin. File import checks the video duration with ffprobe and uses it when consistent with the last bin. Supply the source duration explicitly when the container metadata is unreliable. Time zero is the first decoded video frame. Apply the source offset when mapping to a larger timeline.

## Results and controls

The response contains `asset_id`, `asset_version`, `encoder`, `step_ms`, `duration_ms`, `mode` and `matches`. Multi also returns `profile` and `ranker_id` so a caller can log which weights produced each result. The following fixed-mode match uses the synthetic input.

```json
{
  "rank": 1,
  "start_ms": 5000,
  "end_ms": 10000,
  "score": 1.0,
  "evidence": {"kind": "visual", "peak_ms": 5000},
  "verify_ms": [[4750, 5250], [9750, 10250]]
}
```

Times are source-relative integer milliseconds. Intervals include the start and exclude the end. The rank refers to the full list before preview spacing. The peak is the most similar sampled frame inside the interval. Each verification range extends one sample to either side of an edge, clipped to the source. Inspect the original footage before making a cut. A millisecond timestamp can still be several seconds from the intended edit.

| Python option | CLI option | Default | Effect |
|---|---|---|---|
| `limit` | `--limit` | 3 | Maximum number of returned previews |
| `min_gap_ms` | `--min-gap-ms` | 4000 | Minimum separation between all selected midpoints. Set to zero to see the unspaced ranking. |
| `mode` | `--mode` | `fixed` when no profile is given | Five-second or variable-length windows |
| `profile` | `--profile` | Unset | Select `commercial` or `research`. Sets Multi mode. |
| `min_score` | `--min-score` | None | Omit lower scores. An empty list is possible with a threshold. |

The fixed mode ranks five-second windows by cosine similarity to the pooled frame vectors. It advances one second at a time and includes the last full window. A shorter video yields one interval. Multi scores 2, 3, 5, 8, 12, 16 and 24 second intervals on the same one-second grid. It standardizes frame similarities within this query and video. The commercial model also discounts matches in the three seconds on either side. Its learned duration reference of 11.73 seconds is a preference. A sufficiently strong short or long match can win. The research profile uses an eight-second reference. Each profile has its own score scale, so retune `min_score` when switching. Scores do not estimate probabilities. Without a threshold, even an unrelated query produces candidates. Calibrate rejection on representative footage before relying on it.

## Optional preview spacing

The default search keeps the top hit, then scans the full ranking for alternatives at least four seconds from each selected midpoint. Fewer than three may qualify. Spacing changes the alternatives and preserves the first interval. For repeated events, iterate over `index.ranked(query_vector)` to keep every candidate.

If another service already produces ranked intervals, the standalone helper applies the same rule without re-encoding or reranking.

```python
from prod.intervals import Hit, preview_ranks

hits = [Hit(0, 5000, 0.94), Hit(1000, 6000, 0.93), Hit(4000, 9000, 0.85)]
assert preview_ranks(hits) == [1, 3]
```

## Compact intervals

Pass a short page of ranked hits from one asset version to the optional [interval helper](intervals.py). Keep asset identity and version in the enclosing response.

```python
from prod.intervals import Hit, link_overlaps, pack, unpack

hits = [Hit(6250, 7750, 0.84), Hit(6000, 8250, 0.81), Hit(32000, 33500, 0.70)]
rows = link_overlaps(hits)
payload = pack(rows)
assert unpack(payload) == rows
```

```json
[[6250,7750,0.84],[6000,8250,0.81,1],[32000,33500,0.7]]
```

Each row contains start milliseconds, end milliseconds and score. The optional fourth number points to an earlier one-based rank on the same page. The helper links each hit to the earlier group leader with the greatest overlap covering at least 25% of the shorter interval. Ties favor the earliest leader. This comparison is quadratic in page length. Use `pack(hits)` alone when links are unnecessary. The [response study](../experiments/refine/README.md#repeated-events-and-the-agent-response) measures token use and coverage.
