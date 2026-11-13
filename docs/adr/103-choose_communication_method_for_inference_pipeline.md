# 103. Choose communication method for inference pipeline

**Date**: 13/11/2026
**Status**: **Drafted**/Under review/Accepted

## Context
Inference pipeline handles all the time-consuming model-inference-related tasks. Therefore, the communication method for this module must be robust for maxxing out the inference speed.

We are considering **4 solutions** for this oversimplied flow: API Gateway initialize task -> Update status after complete to API Gateway:
- Fully synchronous: REST API in -> REST API out 
- Synchronous input + asynchronous output: REST API in -> Event out
- Asynchronous input + synchronous output: Event in -> REST API out
- Full asynchronous: Event in -> Event out

The solution is sorted ascending by speed and descending by architecture overhead. The system architecture of `pipeline_inference` is currently showing the 3rd solution.

## Decision
To Be Added

## Trade-offs
To Be Added