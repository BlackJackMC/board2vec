# BOARD2VEC — MVP User Stories

**Date**: 1/11/2026  
**Status**: Drafted/Pending Review

## 1. Overview

The BOARD2VEC MVP enables users to upload a short video, manually select a frame, convert its whiteboard content into SVG, and preview, compare, and download the result.

This document defines user-facing requirements and acceptance criteria for the MVP.

## 2. User Stories

### US-01 — Upload and Preview a Video

**Priority:** Must-have

**User Story**

As a user, I want to upload and preview a video, so that I can locate the whiteboard content I want to convert.

**Acceptance Criteria**

- Given a supported video file, when the user provides it, the application loads it and displays a playable preview.
- The user can play or seek through the video before selecting a frame.
- If the file is invalid, unsupported, or cannot be decoded, the application displays an understandable error and prevents frame selection from that file.

### US-02 — Manually Select a Frame

**Priority:** Must-have

**User Story**

As a user, I want to seek through an uploaded video and manually select a frame, so that I can decide which whiteboard content should be converted.

**Acceptance Criteria**

- The user can seek to a desired timestamp in the uploaded video.
- The user can manually select a frame for processing.
- The selected frame is identifiable in the interface before conversion.
- The system processes the selected frame rather than an unrelated frame.
- Conversion cannot be started without a selected frame.

### US-03 — Convert Whiteboard Content to SVG

**Priority:** Must-have

**User Story**

As a user, I want to convert my selected whiteboard frame into SVG, so that I can obtain a vector representation of its content.

**Acceptance Criteria**

- When the user requests conversion, the selected frame is submitted for processing.
- A successful conversion produces a valid SVG document.
- The SVG contains vector paths representing supported whiteboard content rather than merely embedding the original raster image.
- The spatial arrangement of supported content is evaluated against the team's agreed reference samples and acceptance criteria.
- If conversion fails, the system does not present an unsuccessful result as a completed conversion.

### US-04 — View Processing Status

**Priority:** Must-have

**User Story**

As a user, I want to see the status of my conversion request, so that I know whether processing is underway, completed, or unsuccessful.

**Acceptance Criteria**

- The interface provides feedback when processing begins.
- The user is informed when processing completes successfully.
- If processing fails, the interface displays a failure state instead of indicating successful completion.

### US-05 — Preview the Generated SVG

**Priority:** Must-have

**User Story**

As a user, I want to preview the generated SVG, so that I can inspect the converted whiteboard content before downloading it.

**Acceptance Criteria**

- A successfully generated SVG can be displayed in the interface.
- The preview displays the SVG generated from the selected frame.
- An unavailable or invalid SVG is not presented as a successful preview.

### US-06 — Compare and Inspect Conversion Results

**Priority:** Must-have

**User Story**

As a user, I want to compare the original whiteboard frame with the generated SVG and inspect its details, so that I can evaluate the conversion result.

**Acceptance Criteria**

- The user can view both the selected source frame and the generated SVG for comparison.
- The user can zoom in and out of the SVG preview.
- The user can pan across the SVG preview to inspect different areas.

### US-07 — Download SVG

**Priority:** Must-have

**User Story**

As a user, I want to download the generated SVG, so that I can save and reuse the converted whiteboard content.

**Acceptance Criteria**

- After successful conversion, the user can download the generated SVG.
- The downloaded file is a valid SVG document that can be opened by a compatible viewer.
- The downloaded SVG corresponds to the result displayed in the preview.

### US-08 — Handle Missing or Uncertain Whiteboard Content

**Priority:** Must-have

**User Story**

As a user, I want to be informed when the selected frame contains no detectable whiteboard, no supported content, or uncertain detection results, so that I can understand the limitations of the conversion.

**Acceptance Criteria**

- If no whiteboard is detected, the user is informed that the selected frame cannot be converted as expected.
- If the detected whiteboard contains no supported content, the system communicates that outcome rather than presenting misleading conversion results.
- If the processing system identifies uncertain or unsupported regions, the user is informed that some content may not have been converted reliably.
- These outcomes are distinguished from unexpected technical failures when the processing system provides sufficient information.

## 3. MVP Scope Boundaries

The MVP processes each manually selected video frame independently, without tracking whiteboard changes across frames.

### Out of Scope

The following capabilities are not included in the current MVP:

- Automatic keyframe selection.
- Live camera input and real-time streaming.
- Continuous whiteboard updates and tracking of added or erased content.
- SVG editing.
- Reconstruction of whiteboard content occluded by the lecturer.

## 4. Open Decisions

The following items require confirmation by the team:

- Supported video formats, maximum video duration, and upload size.
- Demo environment, reference samples, and measurable SVG conversion acceptance criteria.
- Processing timeout and user-facing behavior when processing exceeds the expected duration.
- How empty whiteboards, unsupported content, and uncertain detection results are represented.
- API request/response contracts and SVG delivery format.

A selected still image may be used as a fallback during the demo. However, this fallback does not fulfill the required video-upload and manual-frame-selection workflow.

## 5. Review and Approval

**Reviewer:** @itsyippie  
**Review Status:** Pending Review

- [ ] All included MVP capabilities are covered.
- [ ] Every story follows the required user-story format.
- [ ] Each story has a priority and testable acceptance criteria.
- [ ] Error and exceptional cases are addressed.
- [ ] Stories remain consistent with the agreed MVP scope.
- [ ] Open decisions are reviewed with the team.
- [ ] Reviewer approval is recorded.

## 6. References

- ADR-009 — Define the MVP Scope for the Prototype Demo.
- [Atlassian — User Stories](https://www.atlassian.com/agile/project-management/user-stories)
- [Agile Alliance — INVEST](https://agilealliance.org/glossary/invest/)
- [Atlassian — Definition of Done](https://www.atlassian.com/agile/project-management/definition-of-done)