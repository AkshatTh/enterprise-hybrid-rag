# Kubernetes CrashLoopBackOff & OOMKilled Runbook

**Owner:** Platform SRE Team  
**Service Tier:** Tier-0 / Tier-1  
**Last Reviewed:** 2026-11-12  

## Overview

Pods enter `CrashLoopBackOff` when the container exits repeatedly and kubelet applies exponential restart delays (10s, 20s, 40s, capped at 300s). In production clusters, roughly 60% of `CrashLoopBackOff` incidents stem from memory pressure (`OOMKilled`), missing ConfigMap keys, or failing liveness probes during cold start.

## Exit Code Reference Matrix

| Exit Code | Signal | Likely Root Cause | Primary Remediation | Escalation SLA |
| :--- | :--- | :--- | :--- | :--- |
| 137 | SIGKILL | Container exceeded cgroup memory limit (`OOMKilled`) | Raise `resources.limits.memory` by 25-50% or fix heap leak | 15 minutes |
| 143 | SIGTERM | Graceful shutdown exceeded `terminationGracePeriodSeconds` | Extend grace period and optimize drain hooks | 30 minutes |
| 1 | Uncaught Exception | Invalid env var, bad DB DSN, or runtime crash | Inspect previous container logs and secret mounts | 30 minutes |
| 126 | Permission Denied | Entrypoint binary is not executable | Rebuild image with `chmod +x` on entrypoint | 60 minutes |
| 127 | Command Not Found | Missing binary or bad `command` override | Verify `PATH` and container image tag | 60 minutes |

## Diagnostic Commands

Always inspect the **previous** terminated container instance rather than only the restarting pod:

```bash
kubectl describe pod <pod-name> -n <namespace> | grep -A 12 "Last State"
kubectl logs <pod-name> -n <namespace> --previous --tail=120
kubectl get events -n <namespace> --sort-by='.lastTimestamp' | tail -n 25
```

## Memory Limit Patching Procedure

When `Last State.Reason` equals `OOMKilled`, patch the deployment limit conservatively and monitor RSS usage over one full traffic peak before reducing replicas.

```yaml
resources:
  requests:
    memory: "1Gi"
    cpu: "500m"
  limits:
    memory: "2Gi"
    cpu: "1000m"
```

If a JVM service hits exit code `137`, ensure `-XX:MaxRAMPercentage=75.0` is set so heap does not fight off-heap native memory allocations.
