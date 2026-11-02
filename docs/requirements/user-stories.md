# BOARD2VEC — MVP User Stories

**Date:** 02/11/2026  
**Status:** Drafted / Pending Review

## 1. Overview

The BOARD2VEC MVP demonstrates an end-to-end backend pipeline that converts whiteboard content from a manually selected video frame into a vector-based SVG document.

The MVP follows the workflow defined in ADR-009:

**Upload video through the API → Submit a timestamp → Extract the selected frame → Convert whiteboard content to SVG → Retrieve the SVG result.**

The prototype focuses on validating the selected processing models and their integration through a Python/FastAPI backend. Frontend development and frontend/backend integration are outside the current MVP scope.

This document defines the MVP user stories, priorities, and testable acceptance criteria.

## 2. User Stories

### US-01 — Upload a Video Through the API

**Priority:** Must-have

**User Story**

As an API user, I want to upload a supported video through the backend API, so that the system can use it as the input for whiteboard content conversion.

**Acceptance Criteria**

- Given a supported video file, when a valid upload request is submitted, the backend accepts the video and makes it available for subsequent frame extraction.
- Unsupported formats, invalid files, or videos exceeding documented limits are rejected with appropriate error responses.
- The backend manages temporary uploaded files according to its documented processing workflow.

### US-02 — Select and Extract a Video Frame by Timestamp

**Priority:** Must-have

**User Story**

As an API user, I want to specify a timestamp in an uploaded video, so that the system processes the frame corresponding to my selection.

**Acceptance Criteria**

- The API accepts a timestamp associated with an uploaded video.
- Given a valid timestamp, the backend extracts the corresponding frame for whiteboard processing.
- Invalid timestamps, including timestamps outside the video duration, produce documented error responses.
- The system processes the requested frame independently rather than automatically selecting another frame.
- The extracted frame can be passed to the whiteboard conversion pipeline.

### US-03 — Detect and Rectify the Whiteboard

**Priority:** Must-have

**User Story**

As an API user, I want the system to locate and straighten the whiteboard in the selected frame, so that its content can be processed in a consistent coordinate space.

**Acceptance Criteria**

- The backend applies the OpenCV-based whiteboard detection and perspective correction stage defined in ADR-009.
- When a whiteboard is detected successfully, the pipeline produces a rectified whiteboard image for subsequent processing.
- The transformation preserves the spatial relationships needed to position converted content correctly.
- If the whiteboard cannot be detected or rectified reliably, the system returns an appropriate processing outcome rather than reporting a successful conversion.

### US-04 — Detect and Process Whiteboard Content Regions

**Priority:** Must-have

**User Story**

As an API user, I want the system to identify and process handwriting and sketch regions on the whiteboard, so that the supported content can be converted into vector representations.

**Acceptance Criteria**

- The content detection stage uses the fine-tuned PSENet model specified in ADR-009.
- Detected content regions are classified as handwriting or sketches using zero-shot CLIP.
- Supported handwriting and sketch regions are routed to InkSight and DeepSketch, respectively, according to the defined processing pipeline.
- The pipeline preserves the information necessary to position the converted regions in the final whiteboard SVG.
- Empty, uncertain, or unsupported regions are handled according to documented processing rules.
- The integrated pipeline is tested using agreed reference samples and documented model checkpoints.

### US-05 — Generate a Vector-Based SVG

**Priority:** Must-have

**User Story**

As an API user, I want the processed whiteboard content to be combined into an SVG document, so that I can obtain a reusable vector representation of the selected frame.

**Acceptance Criteria**

- Given successfully processed content regions, the backend generates a syntactically valid SVG document.
- The resulting SVG contains vector paths representing the supported whiteboard content, rather than merely embedding the original raster image.
- Converted regions are combined into a single SVG.
- The SVG preserves the intended relative positions and sizes of supported content regions.
- Spatial accuracy and SVG validity are evaluated against the team's agreed reference samples and acceptance criteria.
- A failed conversion is not reported as a successful SVG result.

### US-06 — Retrieve the SVG Result Through the API

**Priority:** Must-have

**User Story**

As an API user, I want to retrieve the generated SVG through the backend API, so that I can save it and inspect it using an external SVG viewer.

**Acceptance Criteria**

- After successful conversion, the backend provides a documented method for retrieving the generated SVG.
- The retrieved result is a valid SVG document corresponding to the requested video frame.
- The SVG can be opened in a compatible external viewer for verification.
- If the result is unavailable or conversion has failed, the API returns an appropriate response rather than an invalid or misleading SVG.
- SVG retrieval does not require a frontend interface.

### US-07 — Monitor Processing Status and Handle Errors

**Priority:** Must-have

**User Story**

As an API user, I want to receive clear conversion outcomes and error information, so that I can determine whether my request succeeded, failed, or could not be completed as expected.

**Acceptance Criteria**

- The API provides documented processing outcomes and, where applicable, intermediate processing status.
- The API clearly distinguishes successful conversions from failed or incomplete processing requests.
- Invalid video inputs, invalid timestamps, missing or empty whiteboards, and pipeline failures produce documented outcomes.
- Expected content-related outcomes are distinguished from unexpected technical failures when sufficient information is available.
- Processing errors do not cause the system to report unsuccessful conversions as completed results.
- The documented API workflow includes tests for successful processing and representative failure cases.

## 3. MVP Scope Boundaries

The MVP processes each manually selected video frame independently, without tracking changes across frames.

The prototype validates the backend processing pipeline through API requests rather than a graphical user interface.

### In Scope

- Uploading a supported short video through the API.
- Manually specifying a timestamp and extracting the corresponding frame.
- Detecting and rectifying the whiteboard using OpenCV.
- Detecting content regions using fine-tuned PSENet.
- Classifying handwriting and sketches using zero-shot CLIP.
- Processing handwriting and sketches using InkSight and DeepSketch.
- Combining supported vectorized regions into a single SVG while preserving their spatial arrangement.
- Returning processing status, documented errors, and SVG results through the Python/FastAPI backend.
- Providing reproducible API examples, test results, processing-time measurements, and known limitations.

### Out of Scope

The following capabilities are not included in the current MVP:

- Frontend/UI development and frontend/backend integration.
- Video playback controls and interactive frame selection interfaces.
- Interactive SVG previews, zoom/pan controls, and side-by-side comparison interfaces.
- Automatic keyframe selection.
- Live camera input and real-time streaming.
- Continuous whiteboard updates and tracking of added or erased content.
- SVG editing.
- Reconstruction of whiteboard content occluded by the lecturer.

## 4. References

- ADR-009 — Define the MVP Scope for Prototype Demo.
- [Atlassian — User Stories](https://www.atlassian.com/agile/project-management/user-stories)
- [Agile Alliance — INVEST](https://agilealliance.org/glossary/invest/)
- [Atlassian — Definition of Done](https://www.atlassian.com/agile/project-management/definition-of-done)