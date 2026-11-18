# 012. Choose a database for API Gateway

**Date**: 15/11/2026  
**Status**: **Drafted**/Under review/Accepted

## Context

The API Gateway needs a database to store and manage board information, upload metadata, and processing status. Since the project does not have a database configured for the API Gateway yet, we need to choose one that fits the current requirements.

## Decision

**Proposed:** use **MongoDB** for API Gateway.
- The repository already has a MongoDB/Beanie setup in the annotation tool that we can use as a reference.
- Create a separate boards collection to store board IDs, filenames, file information, processing status, object keys, and timestamps.
- Use Beanie/Pydantic for the board model and add indexes for common queries.
- Keep the database managed by the API Gateway. Other services should update board status through the agreed API contract.
- Store object keys instead of file contents or presigned URLs.
- Use Beanie with PyMongo Async for the new API.

## Alternatives considered

- **PostgreSQL:** A good option for structured data, but the repository does not have an existing PostgreSQL setup. Adding one would take more time.
- **SQLite:** Easy to set up locally, but not ideal for a shared database in a multi-service environment.

## Trade-offs

- Reusing the existing MongoDB/Beanie setup saves initial development time, but we still need a new board model.
- The team needs to set up a MongoDB server and configure the connection.
- Schema validation and indexes need to be maintained.
- Moving to PostgreSQL later may require migrating existing board data.

## References

- MongoDB, Inc. *MongoDB Manual: Schema Validation*. [https://www.mongodb.com/docs/manual/core/schema-validation/](https://www.mongodb.com/docs/manual/core/schema-validation/)
- MongoDB, Inc. *Migrate to PyMongo Async*. [https://www.mongodb.com/docs/languages/python/pymongo-driver/current/reference/migration/](https://www.mongodb.com/docs/languages/python/pymongo-driver/current/reference/migration/)
- MongoDB setup reference `b2v-annotator`.  [https://github.com/BlackJackMC/b2v-annotator](https://github.com/BlackJackMC/b2v-annotator)