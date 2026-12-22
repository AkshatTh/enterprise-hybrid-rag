# PostgreSQL Streaming Replication Lag Runbook

**Owner:** Core Data Engineering  
**Error Codes:** `PG_LAG_CRITICAL`, `ERR_WAL_SEGMENT_REMOVED`  

## Symptoms & Thresholds

Replica read traffic is routed to standbys only when lag remains below SLO thresholds:

| Lag Tier | `replay_lag` Threshold | Automated Action | Page Policy |
| :--- | :--- | :--- | :--- |
| Healthy | < 5 seconds | Normal read-replica routing | None |
| Warning | 5 to 30 seconds | Alert posted to `#db-ops` | Business hours |
| Critical (`PG_LAG_CRITICAL`) | > 30 seconds | Shift reads back to primary pool | Immediate PagerDuty |
| Severe | > 120 seconds | Pause analytics batch jobs | SEV-1 bridge |

## Diagnostic SQL

Connect to the **primary** cluster node and query `pg_stat_replication`:

```sql
SELECT
  application_name,
  client_addr,
  state,
  sent_lsn,
  replay_lsn,
  write_lag,
  flush_lag,
  replay_lag
FROM pg_stat_replication
ORDER BY replay_lag DESC;
```

## Root Causes and Remediation

1. **Heavy read queries blocking WAL replay:** Increase `max_standby_streaming_delay` to `60s` and enable `hot_standby_feedback = on` only after verifying primary bloat limits.
2. **WAL segment eviction (`ERR_WAL_SEGMENT_REMOVED`):** Ensure every standby uses a dedicated physical replication slot (`pg_create_physical_replication_slot`) and raise `wal_keep_size` to `4096MB`.
3. **Storage IOPS saturation:** Compare `iostat -x 2` write await times on the standby volume against the primary.
