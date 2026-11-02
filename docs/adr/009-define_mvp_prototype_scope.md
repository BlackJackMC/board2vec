# 009. Define the MVP Scope for Prototype Demo

**Date:** 29/10/2026

**Last updated:** 01/11/2026

**Status:** **Drafted** / Under Review / Accepted

## Context
The November 8 demo will validate the backend pipeline and the models selected in ADR-003 through API requests. To reduce scope, the MVP will process one selected frame instead of an entire video. Frontend development and frontend/backend integration are deferred.

## Decision
The MVP will follow this workflow:

**Upload video through the API → Submit a timestamp → Extract the selected frame → Convert whiteboard to SVG → Retrieve the SVG result.**

### In Scope
- Upload a short video through the API and extract a frame at a manually supplied timestamp.
- Detect and straighten the whiteboard using OpenCV.
- Detect content regions using **fine-tuned PSENet**, classify handwriting and sketches using **zero-shot CLIP**, and process them with **InkSight/DeepSketch**.
- Combine all vector results into one SVG while keeping their correct positions and sizes.
- Expose the pipeline through a **Python/FastAPI** backend with documented requests, result retrieval, and explicit processing status or errors.
- Handle invalid videos, missing or empty whiteboards, unclear regions, and processing errors.
- Define supported video formats, duration, and file-size limits; manage temporary files.
- Provide reproducible API examples, sample SVG outputs, processing-time measurements, and known limitations.

Each selected frame is processed separately. The final SVG must contain vector paths, not just an embedded image.

### Out Scope

- Frontend/UI development, video playback controls, interactive previews, zoom/pan, and frontend/backend integration.
- Automatic frame selection.
- Live camera and realtime processing.
- Continuous board updates and SVG editing.

### MVP Completion Criteria
- A supported video can be uploaded and a valid timestamp submitted through the documented API.
- The actual pipeline, including fine-tuned PSENet, produces a valid SVG with correctly placed regions on agreed samples.
- The SVG can be retrieved and opened in an external viewer for verification.
- Invalid inputs and pipeline failures return documented errors, and tests cover the complete API workflow.
- Setup instructions, model checkpoint references, evaluation results, and remaining limitations are documented.


## Trade-offs
- **Simpler workflow:** Manual frame selection reduces complexity, but video upload still needs to be handled.
- **Limited features:** The MVP shows frame-to-SVG conversion, not realtime or continuous processing.
- **Backend validation:** API-based demonstrations validate processing and integration between backend modules. User experience and frontend integration will require separate validation later.
- **Future development:** The image processing pipeline can be reused for more advanced features.
- **Model requirements:** PSENet, InkSight, and DeepSketch still need to be integrated and tested.
- **Testing limits:** Good results on short, clear videos do not guarantee the same results on longer or more difficult videos.
