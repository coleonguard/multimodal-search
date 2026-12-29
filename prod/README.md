# Proposed worker interface

Proposed API with a [standalone interval helper](#compact-intervals). The [boundary experiments](../experiments/bounds/README.md) support returning candidate intervals for verification. Precise automatic cuts and repeat handling still need evaluation on the editor’s index.

**Import.** Keep the original on the client. Index time-stamped frame and audio vectors with an asset ID and version. Check whether the existing service retains the individual vectors. Five-second averages alone cannot recover frame order. If only averages exist, re-embed the shortlisted regions locally or rebuild the index. Treat embeddings, OCR and transcripts as sensitive. Keep verbatim text local when required.

**Search.** Return a compact ranked list. Express times as source-relative milliseconds on half-open intervals. Preserve the media timebase internally. This example shows an uncertain visual result for a pickup action.

```json
{
  "matches": [
    {
      "asset_id": "clip_17",
      "asset_version": 3,
      "start_ms": 6250,
      "end_ms": 7750,
      "evidence": {"kind": "visual", "peak_ms": 7000},
      "verify_ms": [[6000, 6500], [7500, 8000]]
    }
  ],
  "next_cursor": null
}
```

Start with three distinct matches per page. Offer continuation for requests such as “every clap.” A hard three-result limit could recover at most 66.7% of the 973 labeled CASTELLA validation occurrences, even if it ranked perfectly. Return an empty list when the evidence supports no match. Report missing media, stale versions or decode failures as errors.

**Verify.** Use the original file to inspect flagged edges at native resolution. At 4 fps, independent samples are 250 ms apart. A short change can fall entirely between them. Try one frame on either side of each edge before escalating to a short clip. Keep any extra editing handles separate from the detected event.

Keep the eventual inference code independent of experiment dependencies. Store any learned weights as separate model files.

## Compact intervals

[intervals.py](intervals.py) is an optional standard-library helper for a ranked list within **one asset and version**. The enclosing response carries identity, version, pagination and any verification metadata separately. The worker still decides which candidates to retrieve. This helper keeps their order and all supplied scores. It does not infer boundaries or deploy a service.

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

Explain this row format once in the tool definition. Each row gives start milliseconds, end milliseconds and score. A fourth number points to the one-based rank of an earlier related result on the same page. Use the same half-open time convention as the index. Keep every occurrence visible. A link suggests overlap and leaves the decision about duplicates to the caller.

`link_overlaps` returns a copy and recomputes links from scratch. It compares each candidate against earlier group leaders and links it to the greatest overlap covering at least 25% of the shorter span. Ties go to the earliest leader. This quadratic step is intended for short ranked lists. Pass `hits` directly to `pack` when links are unnecessary.

The [response benchmark](../experiments/refine/README.md#repeated-events-and-the-agent-response) compares token counts and event coverage. The helper has no third-party dependencies and has not been connected to the running editor.

## Optional preview spacing

For a single-moment query, keep the top hit and try two alternatives with midpoints at least four seconds apart. Run this on the full score-ordered list **within one asset version** before truncating it for display. The helper returns one-based ranks so the original list, scores and overlap links remain intact.

```python
from prod.intervals import Hit, preview_ranks

hits = [Hit(0, 5000, 0.94), Hit(1000, 6000, 0.93), Hit(4000, 9000, 0.85)]
preview = preview_ranks(hits)  # [1, 3]
```

The [matched experiment](../experiments/retrieve/README.md) found more correct moments among the first three options. Those options covered more footage. Up to three ranks are returned, and fewer can qualify. For requests seeking every occurrence, keep the entire list available. This is an opt-in utility. The running editor has not been changed.
