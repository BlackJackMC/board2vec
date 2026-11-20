# 014. Choose Communication Method for CRAFT Service

**Date**: 20/11/2026  
* **Status:** Accepted
* **Scope:** CRAFT Service 

## Context
The CRAFT service requires a highly optimized, low-latency communication method to exchange data with the application server. Traditional REST/HTTP with JSON payloads is too verbose and slow for this service's specific heavy workload.

## Decision
We decided to adopt **gRPC (Protocol Buffers v3)** as the internal communication protocol for the CRAFT service. The service contract is strictly defined via a `.proto` file (`craft.proto`). 

## Consequences
### Positive:
- **Maximum Throughput:** Binary serialization via Protobuf significantly reduces payload size and transmission latency compared to JSON.
- **Strict Contracts:** Enforces strongly-typed data structures for requests and responses, preventing schema mismatches across services.

### Negative:
- **Learning Curve:** Requires the team to learn Protobuf syntax and set up `protoc` compilers during development.
- **Debugging Complexity:** Binary payloads are harder to inspect manually compared to plain-text JSON.