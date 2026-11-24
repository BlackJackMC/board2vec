# 017. Choose the SigLIP2 service contract

**Date**: 20/11/2026
**Status**: **Drafted**/Under review/Accepted

## Context
Our project now follows a microservice architecture, so we need clear contracts so each microservice can be developed independently.

## Decision
We have decided to use synchronous communication through unary gRPC method for the SigLIP2 service. Input will contain image bytes and AABB regions, and output will return the classification label and scores for each region in the same RPC call. The service will crop each region from the supplied image and classify it as handwriting or sketch. The inference pipeline will use these labels to route handwriting regions to InkSight and sketch regions to DeepSketch for vectorization.

## Trade-offs
Unary gRPC simplifies result correlation and error handling. Pipeline waits for
each classification batch. Deadlines limit waiting, while retries and admission
control require implementation. Transport improvements need workload measurements.
