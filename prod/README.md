# Proposed worker interface

Design sketch only. The [boundary experiments](../experiments/bounds/README.md) support returning candidate intervals for verification. Precise automatic cuts and repeat handling still need evaluation on the editor’s index.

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
