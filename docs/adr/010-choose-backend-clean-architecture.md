# 010. Use Clean Architecture for the backend

**Date**: 30/10/2026
**Status**: **Drafted**/Under review/Accepted

## Context

The FastAPI backend must connect video and frame handling, ML models, SVG generation, and result retrieval. ADR-002 keeps the React/Vite frontend in a separate repository. For the revised MVP in ADR-009, we will focus only on the backend pipeline. We need clear code boundaries so team members can implement these parts independently.

## Decision

Organize the backend into four areas:

| Area | Responsibility |
| --- | --- |
| `src/api/` | FastAPI routes, input validation, HTTP responses |
| `src/application/` | Coordinate processing steps and handle failures |
| `src/domain/` | Data structures and rules independent of libraries |
| `src/infrastructure/` | Video, OpenCV, model, SVG implementations |

**Dependency rule:** Code depends inward: `api` and `infrastructure` can import from `application` and `domain`; `application` can import from `domain`. `domain` cannot import from the other areas. For example, an application workflow requests board detection through an interface, while an `infrastructure` adapter implements it with OpenCV. The API connects that adapter to the workflow when starting the service.

For the MVP in ADR-009, the flow is: upload video through the API → submit a timestamp → extract the selected frame → process the board → generate SVG → retrieve the result.

## Trade-offs

- Separating the areas adds interfaces and data conversion, so the initial implementation takes more work.
- Changes to a model or storage method stay mostly within `infrastructure`, reducing changes to API and workflow code.
- Keeping one backend service simplifies deployment, but video processing and ML models still share its runtime resources.
