# 033. Choose TransNetV2 and Medoid-Based Keyframe Extraction

**Date:** 29/10/2026  
**Status:** Under review

## Context

Issue #23 requires extracting representative keyframes from videos selected in Issue #21.

The output must follow the `dataset/keyframes/vid_XXXX/<frame_index>.png` structure, preserve unique frame IDs, export shot boundaries and keyframe metadata, and log processing failures.

## Decision

Use a two-stage approach:

1. **Shot boundary detection:** Use pretrained TransNetV2 to detect video shot boundaries and generate `.scenes.txt` files.
2. **Representative keyframe extraction:** Use a custom OpenCV-based algorithm to select frames within each detected shot.

The keyframe extraction algorithm:

- Divides shots into temporal windows of approximately 45 seconds.
- Samples candidate frames at approximately 2-second intervals and includes each window's midpoint.
- Converts sampled frames into low-resolution grayscale descriptors (96 × 54).
- Calculates Mean Absolute Difference (MAD) between sampled frames.
- Selects the medoid as the primary representative frame.
- Optionally selects a second frame when its visual difference exceeds the configured threshold.
- Filters near-duplicate selections and exports original-resolution PNG images.

The script also exports shot boundaries, keyframe metadata, and processing logs as CSV files.

**Implementation:** [board2vec-keyframe-extraction](https://github.com/Tyrhonn/board2vec-keyframe-extraction)

## Alternatives Considered

- **Fixed-interval sampling:** Simple to implement, but may generate redundant frames.
- **One keyframe per shot:** Produces fewer frames, but may miss content changes within long shots.
- **Content-aware whiteboard change detection:** Potentially more relevant to writing and erasing events, but requires additional implementation and validation.

## Trade-offs

**Advantages**
- Reuses a pretrained shot detection model without additional training.
- Handles long shots through temporal window sampling.
- Preserves source frame indices and original image resolution.
- Provides CSV metadata and processing logs for dataset preparation.

**Limitations**
- TransNetV2 detects shot transitions, not whiteboard writing or erasing events.
- MAD measures pixel-level differences rather than semantic content changes.
- Camera motion, lighting variations, and occlusion may affect frame selection.
- Temporal sampling may miss short-lived whiteboard content.
- The extraction algorithm has not been fully optimized or benchmarked for selection quality and computational efficiency.

## Validation

A functional smoke test was completed using a synthetic 90-frame video with two predefined shots.

**Verified:**
- Exported 2 valid PNG keyframes with the expected dimensions.
- Generated shot boundary, keyframe metadata, and processing log CSV files.
- Confirmed unique frame IDs and correct PNG/CSV counts.
- Confirmed that previously completed videos are skipped on subsequent runs.

**Pending validation:**
- Systematic testing on selected videos with scene transitions and continuous whiteboard recordings.
- Documenting missed whiteboard changes and unsuitable keyframes.
- Evaluating keyframe selection quality and processing performance.

## Conditions for Reconsideration

Revisit this approach when:
- Frequent occlusion, camera movement, or lighting variations significantly affect frame selection.
- Processing time or memory consumption exceeds project requirements.
- A more reliable content-aware keyframe selection method becomes available.

## References

- Souček, T., and Lokoč, J. (2020). *TransNet V2: An Effective Deep Network Architecture for Fast Shot Transition Detection*. https://arxiv.org/abs/2008.04838
- TransNetV2 official repository: https://github.com/soCzech/TransNetV2
- Keyframe extraction implementation: https://github.com/Tyrhonn/board2vec-keyframe-extraction
