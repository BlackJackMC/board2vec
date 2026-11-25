# 021. Implement the API Gateway runtime

**Date**: 25/11/2026  
**Status**: **Drafted**/Under review/Accepted

## Context

The API contract is defined in `docs/design/api.yml`, but the API Gateway has no HTTP runtime yet.

## Decision

- Use FastAPI for the HTTP API Gateway.
- Keep request handling in `apps/api_gateway/src/presentation` and board storage behind a repository in `apps/api_gateway/src/infra`.
- For local prototyping, keep board status in memory and return example upload/download URLs; neither data persistence nor real file transfer is implemented yet.
- Replace the prototype repository and URLs with MongoDB and Garage integrations before production use.

## Trade-offs

- Routes can be run and tested before infrastructure integration is complete.
- In-memory board data is lost when the server restarts.
- Placeholder URLs do not transfer real files.
