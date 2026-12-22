# TLS Certificate Expiry & Rotation Runbook

**Owner:** Security Platform Team  
**Error Codes:** `TLS_HANDSHAKE_EXPIRED`, `CERT_MANAGER_CHALLENGE_FAILED`  

## Rotation Policy

Internal mTLS leaf certificates expire after 90 days and must be rotated automatically at least **14 days** before expiration. External edge certificates managed by `cert-manager` renew automatically at **30 days** remaining.

## Checking Certificate Expiry

```bash
echo | openssl s_client -servername api.internal.corp -connect api.internal.corp:443 2>/dev/null \
  | openssl x509 -noout -dates -issuer
kubectl get certificates -A -o wide
```

## Manual Renewal Procedure

When automatic renewal fails with `CERT_MANAGER_CHALLENGE_FAILED`, verify DNS-01 webhook IAM permissions and delete the stale Secret or trigger renewal via `cmctl`:

```bash
cmctl renew internal-ingress-tls -n ingress-system
kubectl describe order -n ingress-system
```

Never disable TLS verification (`verify=False` or `NODE_TLS_REJECT_UNAUTHORIZED=0`) in production as a workaround.
