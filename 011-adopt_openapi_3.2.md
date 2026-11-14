# 011. Adopt OpenAPI 3.2 for service contracts

**Date**: 14/11/2026  
**Status**: **Drafted**/Under review/Accepted

## Context

- The API Gateway contract was written as OpenAPI 3.0.3, while the service-contract work in issue #52 requires OpenAPI 3.2.
- The microservice architecture needs machine-readable HTTP contracts so services can be developed and reviewed independently.
- Issue #52 requires explicit types, required/optional fields, string formats, applicable bounds, and success/client-error/server-error responses.
- Contract changes become costly after acceptance, so the specification and its validation tools must be agreed before the contracts are treated as stable.

## Decision

- Use the OpenAPI 3.2 specification for HTTP API contracts in this repository. The API Gateway contract at `docs/design/api.yml` declares `openapi: 3.2.0`.
- Keep each contract explicit about request/response schemas, required and optional fields, string formats, applicable limits, and HTTP responses.
- Validate contracts with tooling that supports OpenAPI 3.2. The current Gateway contract was validated with `openapi-spec-validator --schema 3.2`.
- Treat this ADR as the decision about the contract format only. Database selection, object storage, and Gateway-to-inference communication are separate architecture decisions and must be recorded separately when approved.

## Trade-offs

- A shared, machine-readable format makes service interfaces easier to review and validate.
- All contract validators and generators used by the team must support OpenAPI 3.2; older tools may reject the version or interpret schema features differently.
- Explicit schemas and compatibility review add work when changing API fields, but reduce ambiguity for service owners and clients.
- This decision does not approve the Gateway's business flow or service-to-service protocol; those remain subject to the relevant architecture decisions.

## References

- OpenAPI Initiative. (2025). *OpenAPI Specification v3.2.0*. [https://spec.openapis.org/oas/v3.2.0.html](https://spec.openapis.org/oas/v3.2.0.html)
- Python OpenAPI. *openapi-spec-validator CLI documentation*. [https://openapi-spec-validator.readthedocs.io/en/latest/cli.html](https://openapi-spec-validator.readthedocs.io/en/latest/cli.html)
