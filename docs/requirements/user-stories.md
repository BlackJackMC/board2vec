# BOARD2VEC — User Stories

**Date:**  04/11/2026  
**Status:** Draft / Pending Review

## 1. Overview

BOARD2VEC aims to make whiteboard content easier to read, preserve important information, and support timely updates during meetings.

This document defines the project's user stories, priorities, and acceptance criteria. The current MVP focuses on converting content from a selected video frame into a readable, reusable SVG document.

The scope of the current MVP is defined separately from the overall project requirements.

## 2. User Stories

### US-01 — Provide Whiteboard Content

**Priority:** Must-have

**User Story**

As a user, I want to provide whiteboard content for processing, so that I can obtain a reusable digital version of the information I need.

**Acceptance Criteria**

- The system accepts supported input through a documented method and makes it available for processing.
- Invalid or unsupported input produces a clear error response.
- Supported input types and limitations are documented.

### US-02 — Select Whiteboard Content

**Priority:** Must-have

**User Story**

As a user, I want to select a specific frame from a video, so that I can convert the whiteboard content I need.

**Acceptance Criteria**

- The workflow provides a documented way to identify or supply a selected video frame.
- The frame used for conversion corresponds to the user's selection.
- Invalid or unavailable frame selections produce a clear error response.
- The system does not silently substitute a different frame.

### US-03 — Obtain Readable Whiteboard Content

**Priority:** Must-have

**User Story**

As a remote meeting participant, I want whiteboard content to be easier to read, so that I can understand the information shared during the meeting.

**Acceptance Criteria**

- The system identifies and processes the whiteboard content in the selected frame.
- Perspective distortion is corrected when necessary.
- Supported handwriting and sketches remain recognizable in the processed result.
- Readability and content completeness are evaluated using agreed reference samples and criteria.
- If the system detects that content cannot be processed reliably, it reports the limitation.

### US-04 — Convert Whiteboard Content into SVG

**Priority:** Must-have

**User Story**

As a user, I want to convert whiteboard content into SVG, so that I can reuse it without relying on the original image.

**Acceptance Criteria**

- Successful conversion produces a valid SVG document.
- The SVG contains vector representations of supported content rather than only an embedded raster image.
- The converted content preserves its recognizable structure and relative layout.
- The resulting SVG is evaluated against agreed reference samples and criteria.

### US-05 — Save and Review the Result

**Priority:** Must-have

**User Story**

As a user, I want to save and inspect converted whiteboard content, so that I can review and reuse the information later.

**Acceptance Criteria**

- After successful conversion, the user can retrieve the SVG through a documented method.
- The retrieved SVG corresponds to the selected content.
- The SVG can be saved and opened in a compatible external viewer.
- The saved SVG remains usable independently of the original image.

### US-06 — Understand Processing Outcomes

**Priority:** Must-have

**User Story**

As a user, I want to know whether my whiteboard conversion was successful, so that I can understand the result and decide what to do next.

**Acceptance Criteria**

- The system clearly reports successful and unsuccessful processing outcomes.
- Invalid input, missing whiteboards, unsupported content, and processing failures produce understandable responses.
- When the system detects incomplete conversion, it does not present the result as fully successful.
- Processing status is provided when applicable.
- Successful and unsuccessful scenarios can be verified through tests.

### US-07 — View Whiteboard Updates

**Priority:** Must-have

**User Story**

As a remote meeting participant, I want to see whiteboard content updated as the meeting progresses, so that I can follow the discussion without missing new information.

**Acceptance Criteria**

- The system detects supported changes to whiteboard content.
- The displayed digital whiteboard updates when changes are detected.
- Unchanged content remains consistent between updates.
- Update delays are evaluated against agreed performance criteria.

### US-08 — Access Previous Whiteboard Content

**Priority:** Must-have

**User Story**

As a remote meeting participant, I want to access whiteboard content that has been erased, so that I can review information I missed during the meeting.

**Acceptance Criteria**

- Previously captured whiteboard content is preserved when it is later erased from the physical board.
- Users can access preserved content after it disappears from the physical board.
- Preserved content remains readable and corresponds to its captured state.
- The system does not claim to recover content that was never captured.

### US-09 — Navigate Whiteboard History

**Priority:** Should-have

**User Story**

As a user, I want to navigate through previous whiteboard states, so that I can review how the information changed during the meeting.

**Acceptance Criteria**

- Users can access available saved whiteboard states.
- Saved states are presented in a clear order.
- Users can select a previous state and view its content.
- The displayed content corresponds to the selected state.

### US-10 — Inspect Digital Whiteboard

**Priority:** Should-have

**User Story**

As a remote meeting participant, I want to zoom in and move around the digital whiteboard, so that I can read small details more easily.

**Acceptance Criteria**

- Users can zoom in and out of the displayed whiteboard.
- Users can pan across the whiteboard to inspect different areas.
- Content remains clear when zoomed in within the supported viewing range.
- Zooming and panning do not modify the saved whiteboard content.

## 3. MVP Scope

The current MVP focuses on processing whiteboard content from one manually selected video frame at a time and producing a reusable SVG result.

The supported input method and responsibility for frame extraction must be agreed upon before implementation and acceptance testing.

The priorities above describe the proposed importance of user needs to the overall project. They do not determine which stories must be delivered in the current MVP.

### Included in the Current MVP

- US-01 — Provide Whiteboard Content
- US-02 — Select Whiteboard Content
- US-03 — Obtain Readable Whiteboard Content
- US-04 — Convert Whiteboard Content into SVG
- US-05 — Save and Review the Result
- US-06 — Understand Processing Outcomes

The current MVP processes selected frames independently. It does not require continuous tracking of whiteboard changes.

### Not Included in the Current MVP

- US-07 — View Whiteboard Updates
- US-08 — Access Previous Whiteboard Content
- US-09 — Navigate Whiteboard History
- US-10 — Inspect Digital Whiteboard

These stories remain part of the overall project requirements but are not required for the current MVP.

Interactive video playback, automatic frame selection, live camera processing, SVG editing, and reconstruction of content hidden by obstructions are also outside the current MVP scope.

The scope may be revised as the project progresses.

## 4. References

- [Atlassian — User Stories](https://www.atlassian.com/agile/project-management/user-stories)
- [Agile Alliance — INVEST](https://agilealliance.org/glossary/invest/)
- [Atlassian — Definition of Done](https://www.atlassian.com/agile/project-management/definition-of-done)