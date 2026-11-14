# 012. Choose a database for API Gateway board metadata

**Date**: 15/11/2026  
**Status**: **Drafted**/Under review/Accepted

## Context

- The API Gateway needs to persist board identifiers, upload metadata, processing status, and references to generated results across requests.
- These records have a defined structure and are read or updated by board ID and status.
- The Board2Vec repository does not yet configure a database for the API Gateway. The separate annotation tool has a MongoDB/Beanie integration whose connection and data-access patterns can be reused.
- The annotation tool's task model and claim/lease operations are specific to labeling and do not represent a board-processing record.
- Image and SVG files belong in object storage; the database should keep metadata and object keys, not file contents or expiring presigned URLs.

## Scope

- This decision covers durable board metadata and processing state owned by the API Gateway.
- It does not select object storage, message queue, or the database technology of other services.

## Decision

**Proposed:** use **MongoDB** for API Gateway board metadata and processing state during the MVP.
- Create a separate `boards` collection and board document for the board ID, filename, content type, size, processing status, input/result object keys, and timestamps. Do not reuse the annotation tool's `annotation_tasks` model or task endpoints.
- Define the board document with Beanie/Pydantic and MongoDB schema validation; add indexes for the agreed ID and status queries.
- Keep the database owned by the API Gateway. Other services should update board state through the service contract chosen for the inference pipeline, not by writing directly to Gateway collections.
- Generate presigned upload/download URLs when needed; do not persist them as durable object references.
- Use a Beanie/PyMongo Async-compatible stack for the new API. The annotation tool currently pins Motor, deprecated by MongoDB on 14 May 2026; do not copy that driver configuration unchanged.

## Alternatives considered

- **PostgreSQL:** A strong fit for structured board metadata and relational constraints, but no PostgreSQL integration exists in the repository. It would require adding a driver, database configuration, and migration workflow under the current deadline.
- **SQLite:** Simple for local development, but not the preferred shared database for a multi-service deployment.

## Trade-offs

- Reusing the annotation tool's MongoDB/Beanie patterns can reduce initial setup time, but the API still needs a new board document and board-specific use cases.
- The team must provide a MongoDB server and configure its connection; the annotation repository does not package a database server for this API.
- MongoDB schema validation can constrain stored document fields and values, but those rules must be explicitly configured and maintained.
- The existing Motor-based integration needs modernization; this adds an upgrade task and avoids carrying a deprecated driver into the new service.
- If board data later gains many relational dependencies, moving to PostgreSQL may require a data migration.

## References

- MongoDB, Inc. *MongoDB Manual: Schema Validation*. [https://www.mongodb.com/docs/manual/core/schema-validation/](https://www.mongodb.com/docs/manual/core/schema-validation/)
- MongoDB, Inc. *Migrate to PyMongo Async*. [https://www.mongodb.com/docs/languages/python/pymongo-driver/current/reference/migration/](https://www.mongodb.com/docs/languages/python/pymongo-driver/current/reference/migration/)
- Beanie. *Initialization*. [https://beanie-odm.dev/tutorial/initialization/](https://beanie-odm.dev/tutorial/initialization/)
- Board2Vec Annotation API database setup in the separate `b2v-annotator-main` folder: `src/backend/infra/database.py`.
- Board2Vec API Gateway contract. [`docs/design/api.yml`](../design/api.yml)
