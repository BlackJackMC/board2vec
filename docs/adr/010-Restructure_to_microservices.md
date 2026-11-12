# 010. Restructure to microservices

**Date**: 12/11/2026
**Status**: Drafted/**Under review**/Accepted

## Context

In our last phase, we struggled with deploying the application mostly due to environments conflicts among different models. To tackle this issue, we have to change our architecture to microservice.

## Decision
Restructure current code base to new architecture:
```
board2vec/
├── apps/
│   ├── api_gateway/                       <-- Must follow Clean Architecture
│   │   ├── src/
│   │   │   ├── domain/
│   │   │   ├── app/
│   │   │   ├── infra/
│   │   │   └── presentation/
│   │   ├── tests/
│   │   └── ...
│   │
│   ├── inference_pipeline/                <-- Must follow Clean Architecture
│   │   ├── src/
│   │   │   ├── domain/
│   │   │   ├── app/
│   │   │   ├── infra/
│   │   │   └── presentation/
│   │   ├── tests/
│   │   └── ...
│   │
│   ├── craft/                             <-- Can be in any architecture
│   ├── inksight/                          <-- Can be in any architecture
│   ├── deepsketch/                        <-- Can be in any architecture
│   └── siglip2/                           <-- Can be in any architecture
│
├── packages/                              <-- Shared things used by the apps
│   ├── domain/                            <-- Shared business rules
│   ├── app/                               <-- Shared application interfaces
│   ├── infra/                             <-- Shared infrastructure
│   ├── contracts/                         <-- How services communicate with each other
│   └── ...
│
├── deploy/                                <-- Dockers, manifests, etc.
└── docker-compose.yml                     <-- Not needed for now
```
## Trade-off
This architecture may increase deployment and configuration complexity and require additional communication between services.
