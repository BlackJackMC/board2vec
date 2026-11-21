# 036. Define the DeepSketch API contract

Date: 20/11/2026  
Status: Drafted/Under review/Accepted

## Context

The team has agreed to migrate fully to synchronous gRPC for our service communication, and I agree that it’s simpler than building an asynchronous setup, whose benefits don’t justify the implementation complexity for our current scope.

## Decision
## Communication Decisions

- Use gRPC with Protocol Buffers (proto3).
- Use Unary Synchronous RPC with gRPC.
- Define the service contract in `deepsketch.proto`, consisting of the following components:

  - DeepSketchService: Defines the gRPC service exposed by DeepSketch.
  - VectorizeBatch: RPC method responsible for vectorizing multiple sketch regions in a single request.
  - BoardImage: Contains the input board image and its image format.
  - ImageFormat: Defines supported image formats, such as PNG and JPEG.
  - AABB: Represents an axis-aligned bounding box using `x`, `y`, `w`, and `h` coordinates.
  - SketchRegion: Identifies an individual sketch region using `region_id` and its AABB.
  - VectorizationOptions: Contains optional vectorization parameters, such as refinement and RDP simplification.
  - VectorizeBatchRequest: Contains the `request_id`, `task_id`, board image, sketch regions, and vectorization options.
  - RegionStatus: Indicates whether an individual region was successfully vectorized or failed.
  - RegionErrorCode: Defines error categories for region-level processing failures.
  - RegionError: Contains error details associated with a failed region.
  - RegionResult: Contains the `region_id`, processing status, generated SVG, and optional error information.
  - VectorizeBatchResponse: Returns the `request_id` and vectorization results for all submitted regions.
## Trade-offs

| Decision | Benefits | Costs / Risks |
|---|---|---|
| Asynchronous events | Do not block the pipeline | Require a message broker |
| At-least-once delivery | Reduces message-loss risk | Consumers must handle duplicates |
| Use `image_id` | Keeps requests small | Requires storage access |
| Use `svg_id` | Keeps results small | Requires SVG retrieval |
| Batch regions | Reduces event and model overhead | Requests may take longer |
| Separate outcome events | Provides strict schemas | Adds another routing key |
