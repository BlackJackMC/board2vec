# 004. Choose Evaluation Metrics for Pipeline Components

**Date:** 23/10/2026  
**Status:** Drafted/Under review/**Accepted**

## Context

BOARD2VEC contains multiple stages, from whiteboard detection to SVG generation. Each stage requires suitable metrics to evaluate its accuracy, reliability, and output quality.

The main evaluation challenges are:
- **Detection:** Correctly locating the whiteboard, content regions, and changes.
- **Rectification:** Correcting perspective while preserving image structure.
- **Classification:** Distinguishing handwriting from sketches.
- **Vectorization:** Preserving content and geometric shapes when converting images to SVG.
- **Composition:** Maintaining correct positions and content completeness in the final SVG.

## Decision

Use stage-level metrics and end-to-end checks rather than one combined score.

**Proposed metrics**
- **Detection and geometry:** region Precision, Recall, F1 and IoU; normalized board-corner error; landmark reprojection error.
- **Handwriting SVG:** symmetric Chamfer Distance, SVG validity, and element completeness.
- **Sketch SVG:** symmetric Chamfer Distance, optional Hausdorff Distance, SVG validity, and element completeness.
- **Full-board SVG:** alignment error, element completeness, SVG validity, and duplicate/overlap checks.
- **Pipeline:** end-to-end success rate, failure rate by stage, and median/p95 runtime.
- **Classification:** Macro-F1 and confusion matrix when handwriting/sketch classification is evaluated.

**Selection rationale**

These metrics cover detection quality, geometric accuracy, path similarity, output usability, and pipeline reliability. They can be measured separately to help locate failures. Chamfer Distance is suitable for comparing sampled paths; SVG validity and completeness check whether the result is usable and sufficiently complete. Pixel-boundary metrics are reserved for tasks with pixel masks and mask-level ground truth.

Use a fixed held-out test set and document reference annotations, matching thresholds, path-sampling interval, and success criteria. Experimental validation remains pending until the test set is annotated and evaluated.

## Trade-off

The proposed set gives useful stage-level diagnostics but needs labeled reference data and some manual annotation. Chamfer Distance does not measure semantic correctness; SVG validity alone does not guarantee visual quality. Full-board checks also need clear rules for completeness and unintended overlap. Report individual metrics instead of hiding these differences in a single score.

## Conditions for reconsideration

Revisit this decision when:
- a representative, labeled validation set becomes available;
- OCR or semantic correctness becomes a project requirement;
- the output changes from SVG paths to another representation;
- current metrics fail to distinguish meaningful quality differences; or
- a stable baseline enables threshold selection and regression testing.

## References

- Kota et al. (2020), “Automated Whiteboard Lecture Video Summarization by Content Region Detection and Representation.” https://doi.org/10.1109/ICPR48806.2021.9412386
- Korcynski (2026), “A Boundary-Metric Evaluation Protocol for Whiteboard Stroke Segmentation Under Extreme Imbalance.” https://doi.org/10.48550/arXiv.2603.00163
- W3C, *Scalable Vector Graphics (SVG) 2*. https://www.w3.org/TR/SVG2/
- scikit-learn, classification metrics. https://scikit-learn.org/stable/modules/model_evaluation.html
