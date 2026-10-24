# BOARD2VEC Vectorization Evaluation Metrics

**Status:** Drafted/**Under review**/Accepted  
**Scope:** Static whiteboard images, from content-region detection to the composed SVG output.

## 1. Candidate metrics

| Stage / output | Candidate metric | Reference data required | Strengths | Limitations |
|---|---|---|---|---|
| Content-region detection | Precision, Recall, F1, IoU | Manually annotated regions and a defined matching rule | Measures missed and incorrect regions | Depends on consistent annotations and overlap threshold |
| Whiteboard corners | Normalized corner error; detection success rate | Ground-truth corner coordinates | Measures geometric localization directly | Requires visible, unambiguous corners |
| Perspective correction | Landmark reprojection error | Corresponding landmarks on the source and rectified board | Measures geometric alignment | Requires matched landmarks; does not measure visual quality by itself |
| Handwriting SVG | Symmetric Chamfer Distance; SVG validity; element completeness | Reference stroke paths or annotated stroke masks, plus expected elements | Measures path similarity and whether output is usable | Chamfer Distance is sensitive to scale and sampling; completeness requires annotations |
| Sketch SVG | Symmetric Chamfer Distance; optional Hausdorff Distance; SVG validity | Reference sketch paths or masks | Measures shape similarity; Hausdorff highlights large outliers | Hausdorff is highly sensitive to a single outlier; neither metric measures semantic correctness |
| Full-board SVG | Element completeness; alignment error; SVG validity; duplicate/overlap checks | Board-level reference SVG or annotated regions, landmarks, and expected elements | Checks coverage, placement, and whether the file can be opened | Some checks need a manually defined expected-element list; visual correctness may require human review |
| Handwriting classification | Macro-F1 and confusion matrix | Labeled handwriting/sketch regions | Reveals performance for both classes | Requires a representative labeled set |
| End-to-end pipeline | Complete-output success rate; failure rate by stage; median and p95 processing time | Test images, stage logs, timing records, and a success definition | Summarizes reliability and speed | A single success score can hide stage-specific problems |

**Recommended initial set:** use region F1/IoU for detection, normalized corner error for board detection, Chamfer Distance plus SVG validity/completeness for handwriting and sketches, and alignment/completeness/validity checks for full-board SVGs. Report end-to-end success and runtime separately.

Boundary F1 and Boundary IoU are candidates only if the system produces pixel masks and pixel-level reference masks are available. They should not be used to score SVG paths directly.

## 2. Measurement

### Region detection

Match predicted regions to ground-truth regions using a fixed IoU threshold, specified before testing. Count each ground-truth and predicted region at most once.

$$
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN}
$$

$$
F_1=2\cdot\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}
$$

$$
\mathrm{IoU}=\frac{|P\cap G|}{|P\cup G|}
$$

Here, \(P\) is the predicted region and \(G\) is the ground-truth region.

### Geometry

For board corners, calculate the mean Euclidean distance between predicted and reference corners, then divide by the image diagonal so results are comparable across image sizes.

$$
E_{\mathrm{corner}}=\frac{1}{N D}\sum_{i=1}^{N}\|\hat{p}_i-p_i\|_2
$$

For rectification, report mean landmark reprojection error in pixels and, when useful, normalized by the rectified board diagonal.

### SVG path similarity

Sample points along predicted and reference paths at a consistent spacing. Calculate symmetric Chamfer Distance:

$$
CD(A,B)=\frac{1}{|A|}\sum_{a\in A}\min_{b\in B}\|a-b\|_2+
\frac{1}{|B|}\sum_{b\in B}\min_{a\in A}\|b-a\|_2
$$

Normalize distances by the reference board diagonal when comparing different image sizes. State the sampling interval and normalization method in every evaluation report. Use Hausdorff Distance only as an optional outlier-sensitive measure.

### SVG and full-board checks

- **SVG validity:** percentage of outputs that parse as SVG and render without errors.
- **Element completeness:** matched expected elements divided by the total expected elements. Define the matching rule before evaluation.
- **Alignment error:** mean distance between matched output landmarks and reference landmarks, normalized by board diagonal.
- **Duplicate/overlap checks:** record duplicate paths and unintended overlaps using documented rules; report counts rather than combining them into an undocumented score.
- **Classification:** report Macro-F1 and a confusion matrix for handwriting versus sketch.

## 3. Test data and procedure

1. Create a fixed, held-out set of representative whiteboard images. Include handwriting, sketches, mixed content, perspective distortion, glare, blur, and partial occlusion where available.
2. Annotate board corners, content regions, labels, and reference paths or masks required by the selected metrics. Record ambiguous cases.
3. Freeze metric definitions, thresholds, path-sampling interval, and SVG matching rules before running the test.
4. Run every test image through the same pipeline configuration. Save the input ID, configuration/version, per-stage output, metrics, runtime, and failure details.
5. Report each metric as mean and median; include IQR and worst case for error metrics. For success rates, report numerator and denominator. Break down results by content type and difficult-condition subset where sample size permits.
6. Do not compare scores across runs unless the test set and metric definitions are unchanged.

## 4. Failure recording

Record one row per image and failed stage, with these fields:

- `image_id`, `pipeline_version`, `stage`, `content_type`
- `failure_category` (for example: board not detected, region missed, class confusion, path missing, invalid SVG, alignment error)
- `severity` (`blocking` or `degraded`)
- `metric_value` and expected/observed result, where applicable
- `notes` and a path to the saved output or evidence

Count a pipeline run as an **end-to-end success** only when the expected full-board SVG is generated, parses successfully, and passes the agreed minimum completeness and alignment checks. Publish this definition alongside the results.

## 5. References

1. Kota et al. (2020), “Automated Whiteboard Lecture Video Summarization by Content Region Detection and Representation,” *ICPR*. https://doi.org/10.1109/ICPR48806.2021.9412386
2. Korcynski (2026), “A Boundary-Metric Evaluation Protocol for Whiteboard Stroke Segmentation Under Extreme Imbalance,” arXiv preprint. https://doi.org/10.48550/arXiv.2603.00163
3. Lin et al. (2014), “Microsoft COCO: Common Objects in Context.” https://doi.org/10.1109/ECCV.2014.91
4. Wang, Bovik, Sheikh, and Simoncelli (2004), “Image Quality Assessment: From Error Visibility to Structural Similarity.” https://doi.org/10.1109/TIP.2003.819861
5. W3C, *Scalable Vector Graphics (SVG) 2*. https://www.w3.org/TR/SVG2/
6. scikit-learn documentation, classification metrics. https://scikit-learn.org/stable/modules/model_evaluation.html

## 6. Limitations and review

Reference paths and completeness labels require manual annotation, which may be costly and subjective. Pixel-level segmentation metrics do not directly measure SVG path quality. Geometric metrics do not fully capture readability or semantic correctness, so a small human review is still needed for representative outputs.

Revisit this metric set when the project has a labeled validation set, changes its output representation, adds OCR or semantic understanding, or needs to compare against a production baseline.
