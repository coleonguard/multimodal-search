# Evaluation plan

The first decision is whether better boundaries can reduce the agent’s work while keeping usable cuts. The [annotation audit](audit.json) and [first visual pilot](pilot/README.md) are complete. The pilot uses a proxy encoder, with calibration and evaluation on disjoint parts of training. This plan also covers the later production comparison.

## 1. Reserve evaluation data

- **Development.** The pilot takes the 64 lowest SHA-256 hashes of `pilot-v1:<source_id>` from QVHighlights train, then all queries and clips for those sources. Use the [README commands](../README.md#reproduce-the-audit) to generate the ID list. Log missing media and failed decodes. Freeze an availability manifest before comparing methods. Report exclusions and do not silently substitute easier examples.
- **Public benchmarks.** Use the official training data for fitting, validation for choices, and untouched test splits once for confirmation. Treat releases whose labels have already been inspected as diagnostic. The [audit](audit.py) checks disjoint source IDs between all three QVHighlights splits using the unlabeled test manifest, and between CASTELLA train and validation. Source IDs cannot catch reuploads. Fingerprint near-duplicates when media is available.
- **Cross-release leakage.** All 1,511 QVHighlights-TimeLens clips also occur in QVHighlights validation. Compare annotation sensitivity on those clips. Never use one to train a model evaluated on the other. Keep all captions, negatives, translations and edits of a source together. For datasets with shared candidate videos across official splits, label the evaluation as query-held-out. Measure transfer to new footage separately.
- **Editor holdout.** Before tuning, reserve entire projects from distinct creators, sessions and near-duplicate groups. Use authorized footage and keep it private. Start with a development set of 100 requests. Build a separate blind panel covering visible states, ordered actions, exact speech, sound, on-screen text, mixed requests, repeats and verified absences. Include near misses such as reversing an action or changing one word. Size the final panel from development variance and source-group correlation. A small pilot cannot establish a two-point difference.

Two editors independently mark all valid intervals on the native presentation clock, then mark acceptable cut ranges separately. Record disagreement and adjudicate before seeing predictions. Keep editorial handles out of semantic boundaries. For “all” queries, label every occurrence. For “first” and “last,” include distractors from the same take.

## 2. Reconstruct the baseline and diagnose misses

Record checkpoint revision, resolution, preprocessing, sample timestamps, query prefix, vector dimensions, normalization, pooling, window stride, partial windows, similarity metric and candidate count. Confirm the actual worker settings. The [EmbeddingGemma 2 card](https://gemma.ai/models/embeddinggemma/model-card-v2/) documents a default of 1 fps for video inputs, so verify that the 4 fps path actually supplies four independent frame embeddings per second. Store source-relative presentation times for variable-frame-rate media.

Keep two controls. **B0** returns the existing five-second hits unchanged. **B1** runs the current agent with its normal viewing tools and records its final cuts. Compare search accuracy with B0 and end-to-end quality and cost with B1. If the existing worker is unavailable, label any reimplementation as a proxy and leave B1 savings unreported. Record the actual stride when known. Test 1 s and 5 s strides separately if unknown.

For the pilot, search within each labeled source clip. QVHighlights does not exhaustively label other videos. Use TVR-Ranking for cross-file results. Cache the top 10 raw hits, scores and ordered frame vectors per query. Measure the fraction of queries where a hit in the correct source has its center inside a reference at ranks 1, 3 and 10. Also report any intersection and full containment after expansion. Run a diagnostic with an ideal seed at the reference midpoint to isolate boundary errors. Exclude this diagnostic from end-to-end scores.

**Decision.** If the target is missing even from the first 10 hits, investigate candidate retrieval with shorter windows, a max-frame score and modality-specific retrieval. If it is present but poorly bounded, concentrate on the refiners. Run these branches separately so we can attribute improvements.

## 3. Compare five approaches

Keep the same seeds, frame timestamps, query representation, expansion limits and output policy in the local comparison. Log added feature extraction in every arm. At 4 fps, 21 seconds covers about 84 vectors. Start with that region, expand toward active edges up to 65 seconds total, then mark any still-open edge for verification. Test 5, 21 and 65 seconds fixed alongside adaptive growth. Combine overlapping reads but preserve separate peaks.

| ID | First implementation | Technical reference |
|---|---|---|
| M1 | Compute text-to-frame cosine similarity. Compare no smoothing with a short median filter. Start on a high threshold and continue to a lower one. Fit a separate absolute rejection gate so even a flat curve can return nothing. | [REZE](https://arxiv.org/abs/2608.04480) converts clip scores to intervals. Our cheaper scores use existing embeddings. |
| M2 | Enumerate start/end sample pairs around peaks. With cumulative sums, score the mean inside, subtract the mean in neighboring flanks, and retain an absolute relevance term. Compare fixed flanks with length-scaled ones. | [AutoLoc](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Zheng_Shou_AutoLoc_Weakly-supervised_Temporal_ECCV_2018_paper.php) motivates inside/outside contrast. [SPR](https://github.com/Ranking-VMR/SPR) and [CONE](https://aclanthology.org/2023.acl-long.445/) motivate refining a shortlist. |
| M3 | For each peak, compare nearby frames with the anchor frame. Refine using local visual continuity, retaining query evidence. Test identity-preserving changes and cuts that interrupt a continuing event. | [Banditakkarakul et al., CVPRW 2026](https://openaccess.thecvf.com/content/CVPR2026W/GRAIL-V/papers/Banditakkarakul_Towards_Robust_Zero-Shot_Video_Temporal_Grounding_CVPRW_2026_paper.pdf) |
| M4 | Use a compatible QD-DETR checkpoint with its own feature pipeline. Keep its full-video reference run separate from the common-seed comparison. If promising, train a small boundary head on the chosen embeddings. | [QD-DETR](https://arxiv.org/abs/2303.13874) and [Lighthouse](https://github.com/line/lighthouse) |
| M5 | On the same unrefined hits, request an ordered sequence around the likely change. For the hybrid, trigger only on conflicting boundaries, direction-sensitive verbs or ambiguous evidence. Compare a four-frame check, a short clip and no verification. Count every verifier call. | [Retrieve then ground on long footage](https://arxiv.org/abs/2606.12300) |

For a reproducible first pass, test seed thresholds at the 85th and 95th percentiles of local scores, growth thresholds at the 50th and 70th, and smoothing over one or three samples. Retain the raw score for rejection. At 4 fps, compare 0.5 s, 1 s and 2 s flanks in M2. Select on validation at the same recall constraint, then freeze parameters.

Run M1–M3 independently. Compare M1 proposals reranked by M2, then M1 and M2 each refined with M3, then all three. Freeze the cheapest competitive combination before adding M4 or M5. For the learned branch, compare visual training only, audio training only where compatible, and a joint or late-fusion variant. Keep split identities fixed and report three training seeds. Never fit on test annotations.

## 4. Add modalities one at a time

| Request | First evidence | Control |
|---|---|---|
| Exact quote | Search normalized timed ASR words. Align the first and last matching words using [WhisperX](https://www.isca-archive.org/interspeech_2023/bain23_interspeech.pdf). Speech boundaries can supply utterance context. | Use AMI word times as a proxy. They are forced-aligned. Do not use a reference transcript as the searchable ASR output. |
| Sound | Score overlapping audio snippets against text and segment the score curve. Compare with a [trained audio detector](https://arxiv.org/abs/2409.15672). | Use [CASTELLA](https://github.com/line/CASTELLA). Count the 352 English validation caption records actually present. Header counts sum to 357. |
| Text on screen | Group adjacent OCR hits and refine the first and last visible frame locally. | Use verified title cards and near-spelling distractors in the editor set. |
| Mixed evidence | Merge candidates by timestamp and calibrated rank. Enforce “before,” “after” and “while” explicitly. | Remove one channel at a time. Include mismatched audio and visual events. |

Use [Moment of Untruth](https://github.com/keflanagan/MomentofUntruth) for per-clip rejection. All 1,550 in-domain negatives pair an existing positive query with another clip. They cannot establish absence from the entire corpus. Keep a separate library of verified no-match requests. [Ego4D access](https://ego4d-data.org/docs/start-here/) requires an agreement. Use its NLQ task later for long-video stress tests.

## 5. Score and decide

- **Retrieval.** For positive queries, report top-1 and top-3 recall at temporal IoU 0.50 and 0.70, where IoU is overlap duration divided by union duration. Use the official [TVR-Ranking evaluator](https://github.com/Ranking-VMR/TVR-Ranking) for graded nDCG@10 at both thresholds. The corpus includes unjudged pairs. Avoid treating all of them as verified negatives.
- **Boundaries.** Within a source, match predictions to references one to one by maximum total IoU at or above a fixed 0.50 cutoff. Report per-method and common-match mean and p95 absolute start and end error in milliseconds. Also report the fraction of all reference events with both edges within 250 and 500 ms, counting misses as failures. Use native-time references for precision claims. Count potential splits when multiple predictions overlap a reference and merges when one prediction overlaps multiple references. Require at least 50% of the shorter interval to overlap for each link. Track misses, false accepts on absent queries and multi-event average precision separately.
- **Cost.** Record total model input tokens across the agent and verifier, decoded frames, viewed frames, tool calls, p50/p95 latency, indexing time and storage per media hour. Report warm and cold runs separately. On identical requests, freeze the agent version, prompt and budgets, randomize execution order and count retries and failures. Separate token counts from frame counts.
- **Release decision.** Target at least 50% lower median input tokens than B1 on positive requests. Require no more than a two-percentage-point reduction in blind cut acceptance, no worse p95 edge error and no increase in false accepts. A cut requires the correct occurrence and both edges inside accepted ranges. Score complete sets on “all” requests. Report paired 95% bootstrap intervals by source group. If the data cannot support the decision, report the result as inconclusive.

Lock the configuration, dataset versions, candidate manifest and evaluation code before one final test run. Publish aggregate comparisons with failure counts and cost curves. Only a validated implementation belongs in [prod](../prod/).
