# 301. Choose Beanie ODM

**Date**: 18/11/2026
**Status**: **Drafted**/Under review/Accepted

## Context
We need an Object-Relational Mapping (ORM) or an Object-Document Mapping (ODM) for Python, as well as a database schema. We are considering 2 options: 
- Prisma
- Beanie

## Decision
Because Prisma for Python is discontinued long ago (at Prisma v5, Prisma is now at v7), the only rational option is Beanie. So we choose Beanie. For the database schema, because we choose Beanie, we must design the schema in Python

## Trade-offs
To Be Added