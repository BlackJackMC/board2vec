# 015. Define the InkSight event contract

**Date**: 20/11/2026  
**Status**: **Drafted**/Under review/Accepted

## Context

InkSight is being separated into an independent service. Inference may take
long enough that the pipeline should not keep an HTTP or gRPC request open.

Issues #52 and #56 require a strict contract. Images must be referenced by an
identifier instead of being embedded as bytes or base64.

## Decision


- Use synchronous unary gRPC for communication with InkSight.
- Define the contract using Proto3 at
  `packages/contracts/inksight.proto`.
- Expose one RPC:
  `Vectorize(VectorizeRequest) returns (VectorizeResponse)`.
- Reference the rectified image using `image_id`.
- Accept one or more handwriting regions in each request.
- Represent each region using a unique `region_id` and four pixel-coordinate
  corners ordered top-left, top-right, bottom-right, and bottom-left.
- Return one inline SVG for every requested region.
- Use `region_id` to match each result with its requested region.
- Process the batch as one operation; partial results are not returned.
- Require callers to set an RPC deadline.
- Represent failures using gRPC status codes:
  - `INVALID_ARGUMENT` for an invalid request or region.
  - `NOT_FOUND` when `image_id` does not exist.
  - `FAILED_PRECONDITION` when the image cannot be processed.
  - `RESOURCE_EXHAUSTED` when a service limit is exceeded.
  - `UNAVAILABLE` when InkSight or storage is temporarily unavailable.
  - `DEADLINE_EXCEEDED` when processing exceeds the deadline.
  - `INTERNAL` for unexpected failures.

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

### Communication method

| Option | Advantage | Disadvantage | Decision |
|---|---|---|---|
| REST | Simple and widely supported | More HTTP and JSON contract details | Rejected |
| **Unary gRPC** | Strict types, code generation, efficient internal calls | Caller waits and must set a deadline | **Selected** |
| RabbitMQ events | Decoupled and buffered | More infrastructure and eventual consistency | Rejected |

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
| Unary gRPC | Strict contract and generated client/server code | Caller waits for inference |
| Use `image_id` | Small request without encoded image data | InkSight needs object-storage access |
| Process multiple regions | Reduces repeated calls and model loading | Request and response can become large |
| Inline SVG | No additional result lookup | Large SVGs increase response size |
| Pixel coordinates | Matches OpenCV and SVG processing | Image bounds require runtime validation |
| All-or-nothing batch | Simple result semantics | One invalid region fails the complete request |

## References

- [Issue #52](https://github.com/BlackJackMC/board2vec/issues/52)
- [Issue #56](https://github.com/BlackJackMC/board2vec/issues/56)
- [ADR 103](103-choose_communication_method_for_inference_pipeline.md)