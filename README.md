# meeting-intelligence-assistant

This repository is the backend of the project

## System architecture

The backend follows the proposed [Clean Architecture decision](docs/adr/010-choose-backend-clean-architecture.md):

| Area                  | Responsibility                          |
| --------------------- | --------------------------------------- |
| `src/api/`            | FastAPI endpoints and HTTP responses    |
| `src/application/`    | Coordinate processing workflows         |
| `src/domain/`         | Framework-independent data and rules    |
| `src/infrastructure/` | Video, model, SVG, and storage adapters |

Dependencies point inward: `api` and `infrastructure` use `application` and `domain`; `domain` does not depend on them. The planned MVP flow is **upload video → select a frame → generate SVG → preview/download**.
