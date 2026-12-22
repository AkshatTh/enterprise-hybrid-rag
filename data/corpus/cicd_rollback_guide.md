# CI/CD Progressive Rollout & Rollback Guide

**Owner:** Developer Productivity Engineering  
**Tooling:** GitHub Actions, Argo CD, Prometheus  

## Canary Promotion Stages

All Tier-0 services deploy using automated Argo Rollouts canary stages:

| Stage | Traffic Weight | Minimum Bake Time | Auto-Abort Trigger |
| :--- | :--- | :--- | :--- |
| Stage 1 | 5% | 5 minutes | HTTP 5xx rate > 0.5% |
| Stage 2 | 25% | 10 minutes | p99 latency > 450 ms |
| Stage 3 | 50% | 15 minutes | Error budget burn > 2x |
| Stage 4 | 100% | N/A | Manual sign-off for DB migrations |

## Emergency Rollback Commands

Roll back immediately if automated abort does not fire during a deployment regression:

```bash
argocd app rollback billing-api --revision <previous-healthy-rev>
kubectl argo rollouts abort billing-api -n prod
kubectl argo rollouts undo billing-api -n prod
```

## Database Migration Safety Rule

Destructive schema changes (dropping or renaming columns) must follow the **expand-and-contract** pattern across two separate releases so application rollback remains backward-compatible.
