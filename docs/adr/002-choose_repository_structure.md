# 002. Choose polyrepo instead of monorepo

**Date**: 20/10/2026  
**Status**: Drafted/Under review/**Accepted**

## Context
We are considering between monorepo or polyrepo for our repository structure.

Monorepo provides continuous and deeply integrated between frontend and backend development process. For example, a database schema can both be converted to interfaces for both frontend and backend.

On the other hand, polyrepo allows decoupled development process. One important benefit is that it will mitigate decision regression impact on the whole project. The API contract will now be the only thing coupled between frontend and backend.

## Decision
We chose **polyrepo**

## Trade-off
Because of our tech stack, monorepo advantages have little-to-none impact for our development process, while introduce management overhead. Therefore, we choose polyrepo for simplicity