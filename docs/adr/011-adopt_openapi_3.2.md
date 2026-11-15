# 011. Adopt OpenAPI 3.2 for API gateway

**Date**: 15/11/2026  
**Status**: **Drafted**/Under review/Accepted

## Context

The API Gateway currently uses OpenAPI v3.0, but we are using OpenAPI v3.2.

## Decision

- Use OpenAPI 3.2 for service HTTP contracts.
- Define fields, validation rules, and status codes explicitly in `api.yml`.
- Keep database and service communication decisions in separate ADRs.

## Trade-offs

- Makes API contracts easier to read, review, and validate.
- Requires compatible tools, as older validators may not support OpenAPI 3.2.
- Detailed schemas take more effort to maintain but reduce misunderstandings.

## References

- OpenAPI Initiative. (2025). *OpenAPI Specification v3.2.0*. [https://spec.openapis.org/oas/v3.2.0.html](https://spec.openapis.org/oas/v3.2.0.html)
- Python OpenAPI. *openapi-spec-validator CLI documentation*. [https://openapi-spec-validator.readthedocs.io/en/latest/cli.html](https://openapi-spec-validator.readthedocs.io/en/latest/cli.html)