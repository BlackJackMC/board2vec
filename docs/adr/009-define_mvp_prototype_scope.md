# 009. Define the MVP scope for the November 8 prototype demo

**Date**: 28/10/2026  
**Status**: **Drafted**/Under review/Accepted

## Context
The long-term goal is to convert whiteboard content from video into SVG and update it as the board changes. This requires both image vectorization and temporal processing, including frame selection, occlusion handling, and tracking additions and erasures.

For the November 8, 2026 prototype demo, we need a bounded end-to-end workflow that validates the models selected in ADR-003 and the frontend/backend integration. Processing an entire video continuously would introduce additional dependencies before the image-to-SVG pipeline has been validated.

## Decision
We propose the following MVP workflow:

**Upload a short video → manually select a frame → convert whiteboard content to SVG → preview and download the result.**

### Included capabilities
- Upload and preview a video, seek to a timestamp, and select one frame for processing.
- Detect the whiteboard and correct its perspective using OpenCV.
- Detect content regions using **fine-tuned PSENet**, classify handwriting and sketches using zero-shot CLIP, and route them to InkSight or DeepSketch respectively.
- Map region vectors into a shared board coordinate system and compose a standalone SVG. Retain coordinate transforms for alignment with the source frame.
- Provide a React + Vite interface with processing status, source/result comparison, zoom/pan, and SVG download, backed by the Python/FastAPI monolith.
- Handle invalid uploads, missing whiteboards, empty boards, uncertain regions, and processing failures explicitly.

The video is an input source for selecting a still image. Each selected frame is processed independently; the MVP does not maintain a board state across frames. Vectorization adapters must produce SVG paths rather than embedding the original raster image as the result.

### Deferred capabilities
- Automatic keyframe selection and lecturer-action-based selection.
- Live camera input and realtime streaming.
- Continuous SVG updates, region tracking, and detection of additions or erasures over time.
- SVG editing and reconstruction of content hidden by the lecturer.

### Delivery and validation
Before accepting this ADR, the team will agree on supported video formats, maximum duration and file size, the demo environment, and measurable completion criteria. Record processing time and output quality on agreed samples without committing to realtime performance.

The demo must complete the included workflow using the actual pipeline, with a downloadable SVG that opens correctly and preserves the layout of supported content. Document failures and limitations. Keep a selected still-image input as a fallback for the demo; this fallback does not count as completion of the video workflow.

Record task owners, dependencies, and detailed acceptance checks in the linked implementation issues. Keep image processing independent of the upload interface so that future video and camera workflows can reuse it. Preserve per-region identifiers, geometry, labels, vectors, source timestamps, and coordinate transforms as the basis for later temporal processing.

## Trade-offs
- **Manageable integration scope:** Manual frame selection reduces temporal-processing work, while adding video upload and decoding still requires input limits and error handling.
- **Useful demonstration with limited automation:** The MVP demonstrates video-frame-to-SVG conversion, but does not validate automatic frame selection, continuous board reconstruction, or realtime readiness.
- **Reuse for later development:** The image pipeline and region outputs can be reused. Temporal matching, occlusion handling, update scheduling, and performance optimization remain additional work.
- **Model feasibility remains a dependency:** Fine-tuning PSENet and integrating InkSight/DeepSketch are required work. Choosing this scope does not establish that their quality or speed is sufficient; evaluation results must be reported.
- **Controlled demo coverage:** Short, clear videos make validation practical, but results must not be generalized to long recordings, moving cameras, or heavily occluded boards without further evaluation.
