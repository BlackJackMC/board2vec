# 015. Define the InkSight event contract

**Date**: 20/11/2026  
**Status**: **Drafted**/Under review/Accepted

## Context

InkSight is being separated into an independent service. Inference may take
long enough that the pipeline should not keep an HTTP or gRPC request open.

Issues #52 and #56 require a strict contract. Images must be referenced by an
identifier instead of being embedded as bytes or base64.

## Decision

- Use RabbitMQ and AsyncAPI 3.1.
- Store the contract at `packages/contracts/inksight.asyncapi.yml`.
- Use three events:
  - `inksight.vectorization.requested`
  - `inksight.vectorization.completed`
  - `inksight.vectorization.failed`
- Use UUID `image_id`; do not accept image bytes, base64, or URLs.
- Accept 1–64 handwriting regions per request.
- Each region contains a UUID and four ordered pixel-coordinate corners.
- Process each batch atomically; partial results are not published.
- Return one inline SVG per region, correlated by `region_id`.
- Use `correlation-id` to connect request and result events.
- Use `message-id` for idempotency and `trace-id` for tracing.
- Use persistent messages, manual acknowledgements, and at-least-once delivery.
- Reject schema-invalid messages to the dead-letter queue.
- Publish a failed event for processing errors, including an error code and
  `retryable` flag.
- Acknowledge a request only after publishing its completed or failed event.

### Contract limits

| Field | Limit | Reason |
|---|---:|---|
| UUID | 36 characters | Canonical UUID representation |
| Regions | 64 | Bounds worker workload and event size |
| Corners | Exactly 4 | A region is a quadrilateral |
| SVG | 1 MiB | Bounds one generated result |
| Error message | 2,000 characters | Bounds event and log size |

The region and SVG limits are service-defined and must be verified with
representative workload testing before this ADR is accepted.

## Alternatives considered

### Communication

| Option | Advantage | Disadvantage | Decision |
|---|---|---|---|
| REST | Simple | Caller waits; may time out | Rejected |
| gRPC | Strict and efficient | Caller still waits | Rejected |
| **RabbitMQ events** | Decoupled, buffered, retryable | Eventual consistency and duplicates | **Selected** |

### Image input

| Option | Advantage | Disadvantage | Decision |
|---|---|---|---|
| Bytes/base64 | No storage lookup | Large encoded message | Rejected |
| CDN URL | Direct download | Can expire; exposes storage | Rejected |
| **Image ID** | Small and storage-independent | Requires storage access | **Selected** |

### SVG output

| Option | Advantage | Disadvantage | Decision |
|---|---|---|---|
| Storage reference | Small event | Requires another lookup | Rejected |
| **Inline SVG** | Immediately usable | Completed event may be large | **Selected** |

### Batch outcome

| Option | Advantage | Disadvantage | Decision |
|---|---|---|---|
| Partial success | Preserves successful results | Complex retry semantics | Rejected |
| **All-or-nothing** | Simple deterministic outcome | Retry repeats all work | **Selected** |

## Trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| Async events | No waiting; independent scaling | More infrastructure and eventual consistency |
| At-least-once delivery | Reduces lost work | Duplicate handling is required |
| Multiple regions | Fewer events and model reuse | Larger workload per event |
| Inline SVG | No additional storage lookup | Events may become large |
| All-or-nothing | Simple result handling | Retry repeats successful work |

## References

- [Issue #52](https://github.com/BlackJackMC/board2vec/issues/52)
- [Issue #56](https://github.com/BlackJackMC/board2vec/issues/56)
- [AsyncAPI Specification](https://www.asyncapi.com/docs/reference/specification/latest)
- [RabbitMQ acknowledgements](https://www.rabbitmq.com/docs/confirms)
- [RabbitMQ dead-letter exchanges](https://www.rabbitmq.com/docs/dlx)
- [ADR 103](103-choose_communication_method_for_inference_pipeline.md)