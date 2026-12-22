# ADR-019: OAuth2 & JWT Signing Key Rotation Architecture

**Status:** Accepted  
**Date:** 2026-10-04  

## Problem

Static symmetric HMAC secrets (`HS256`) forced synchronized restarts across 40+ microservices whenever a signing key rotated.

## Architecture Decision

Migrate all identity tokens to asymmetric **`RS256`** signed JWTs published through a versioned **JWKS** endpoint (`/.well-known/jwks.json`) with a mandatory **dual-key overlap window**:

1. **Key ID (`kid`) tagging:** Every issued token includes a `kid` header referencing the active RSA-2048 key.
2. **Overlap schedule:** Publish the new public key to JWKS 48 hours before signing with it, and keep the retired public key published for 24 hours after access tokens expire (access token TTL is 15 minutes; refresh token TTL is 7 days).
3. **Emergency revocation (`SEC_KEY_COMPROMISE`):** Purge the compromised `kid` from JWKS immediately and flush gateway JWKS caches via Kafka topic `security.jwks.invalidate`.

## Validation Rules

Downstream services must cache JWKS for at most 10 minutes, reject tokens with `alg: "none"`, and verify both `iss` and `aud` claims.
