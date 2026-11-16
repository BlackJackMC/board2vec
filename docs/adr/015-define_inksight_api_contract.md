# 015. Define the InkSight API contract  
**Date**: 15/11/2026  
**Status**: **Drafted**/Under review/Accepted  

## Context
The project is separating model inference components into independent services to avoid runtime dependency conflicts. InkSight currently receives image bytes and handwriting bounding boxes through an in-process adapter and returns one SVG for each box.  
Issues #52 and #56 require a strict OpenAPI 3.2 REST contract for InkSight. Images must be referenced by CDN URL or image_id rather than embedded or encoded in the request. 

## Decision
- Define the InkSight contract using OpenAPI 3.2 at `packages/contracts/inksight.openapi.yml`. 
- Endpoint for the inference pipeline to request handwriting vectorization: `POST /v1/vectorizations`.
- Reference the rectified input image using UUID `image_id` (Doesn't accept image bytes, base64, or image URLs). InkSight resolves the identifier through its object-storage adapter. 
- Accept one or more regions in each request. Each region has a unique UUID and exactly four pixel-coordinate corner ordered top-left, top-right, bottom-right, bottom-left.
- Return one inline SVG document for each requested region. The response uses `region_id` to correlate each result with its request region, and each SVG uses the rectified image coordinate system. 
- Represent errors using RFC 9457 Problem Details with the `application/problem+json` media type. 

### Contract limits *(Need to check and review)*

The contract currently proposes the following limits:

| Field | Proposed limit | Reason |
|---|---:|---|
| UUID identifiers | 36 characters | Canonical UUID representation contains 32 hexadecimal characters and four hyphens |
| Regions per request | 64 | Bounds the workload of one synchronous request; larger boards can be divided into multiple requests |
| SVG result | 1,048,576 characters | Prevents an individual SVG response from growing without a defined limit |
| URI reference | 2,048 characters | Defines a service-level limit for problem type and instance references |
| Problem title | 200 characters | Keeps error summaries short |
| Problem detail | 2,000 characters | Allows useful error information while limiting response and log size |

***Notes***: Except for the UUID length, these values are service-defined limits rather
than requirements from OpenAPI or RFC 9457. 

## Alternatives considered

### Image input
| Option | Advantages | Disadvantages | Decision | 
| --- | --- | --- | --- | 
| Image bytes/ base64 | No storage lookup | Large request; Encoding overhead | Rejected |
| CDN/ URLs | InkSight can download the images directly | URL can expire; exposes storage details | Rejected | 
| **Image ID** | Stable; Small payload; Storage-independent contract | InkSight needs a storage adapter | **Seclected** | 

### Regions per request
| Option | Advantages | Disadvantages | Decision | 
| --- | --- | --- | --- | 
| One region | Simple request and error handling | Requires multiple HTTP calls for one image | Rejected | 
| **Multiple regions** | Fewer HTTP calls; Model can be reused for all regions | Larger request and longer processing time | **Selected** | 

### Region coordinates
| Option | Advantages | Disadvantages | Decision | 
| --- | --- | --- | --- | 
| Normalized coordinates (`0-1`) | Independent of image size; Fixed boundaries | Requires conversion before OpenCV and SVG processing | Rejected | 
| **Pixel coordinates** | Matches the current pipeline, OpenCV, and SVG coordinate system | Maximum values depend on image dimensions | **Selected** | 

### SVG output

| Option | Advantages | Disadvantages | Decision |
|---|---|---|---|
| SVG ID | Smaller response; SVG can be stored independently | Requires an additional upload and download | Rejected |
| **Inline SVG** | Pipeline can immediately compose the final SVG | Response size is larger | **Selected** |

### Processing mode

| Option | Advantages | Disadvantages | Decision |
|---|---|---|---|
| Asynchronous job | Suitable for long-running inference | Requires job state, polling, or events | Rejected |
| **Synchronous request** | Simple contract; result returned directly | Request may take longer or time out | **Selected** |

## Trade-offs

| Decision | Benefits | Costs / Risks |
|---|---|---|
| Use `image_id` | Small request and stable storage reference | InkSight needs permission and an adapter to access object storage |
| Process multiple regions | Reduces HTTP calls and reuses the loaded model | Larger requests may take longer and can time out |
| Use pixel coordinates | Matches OpenCV, the current pipeline, and SVG coordinates | Maximum coordinate values depend on image dimensions and require runtime validation |
| Return inline SVG | The pipeline can compose the final SVG immediately | Responses can become large |
| Use synchronous processing | Simple request-response contract | The client must wait and long inference may reach HTTP timeouts |
| Limit each request to 64 regions | Bounds one synchronous request | Larger boards require batching and result aggregation |
| Limit each SVG result | Bounds individual response size | A valid SVG exceeding the limit will be rejected |
| Apply explicit error-field limits | Prevents unbounded error responses and logs | The selected values require team approval |

## References
- [Issue #56: update contract for InkSight](https://github.com/BlackJackMC/board2vec/issues/56)
- [Issue #52: update contracts for every service](https://github.com/BlackJackMC/board2vec/issues/52)
- [OpenAPI Specification 3.2](https://spec.openapis.org/oas/v3.2.0.html)
- [OpenAPI Format Registry](https://spec.openapis.org/registry/format/)
- [RFC 9457: Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457.html)
- [`InkSightModel`](../../apps/inference_pipeline/src/infra/inksight/svg.py)
- [`BoundingBox`](../../apps/inference_pipeline/src/domain/bounding_box.py)