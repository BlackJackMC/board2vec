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
We have decided to let each service decide its own method. For inference pipeline service, we will use asynchronous input and the output will depend on other services.

## Trade-offs
Fully asynchronous communications will add significant architecture overhead that we do not have the resources to deal with. Therefore, we are sacrificing some runtime performance for development speed.