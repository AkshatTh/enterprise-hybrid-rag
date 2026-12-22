# ADR-014: API Gateway Rate Limiting & Token Bucket Design

**Status:** Accepted  
**Date:** 2026-09-18  
**Deciders:** Edge Architecture Guild  

## Context

Previously, each API gateway replica enforced an in-memory fixed-window request limit. Clients exploited window boundary bursts to send nearly double the intended quota across distributed pods, causing backend timeouts (`HTTP-429` misreporting and `HTTP-503` cascading failures).

## Decision

Adopt a **distributed Redis-backed sliding-window / token-bucket limiter** at the Envoy edge layer with fail-open degradation limited to 5 seconds if Redis becomes unreachable.

## Quota Tiers

| Client Tier | Requests / Minute | Burst Capacity | Response Header on Throttle |
| :--- | :--- | :--- | :--- |
| Internal Service | 6000 | 300 | `Retry-After: 5` |
| Standard Partner | 600 | 60 | `Retry-After: 15` |
| Free Sandbox | 60 | 10 | `Retry-After: 60` |

## Consequences

- Eliminates boundary spike exploits across horizontal replicas.
- Introduces a ~1.2 ms p95 Redis RTT overhead per edge request, offset by pipelined Lua scripts.
- All rate-limit rejections MUST emit structured JSON containing `error_code: "RATE_LIMIT_EXCEEDED"` and `X-RateLimit-Remaining`.
