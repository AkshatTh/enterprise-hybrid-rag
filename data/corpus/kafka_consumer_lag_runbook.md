# Kafka Consumer Lag & Rebalance Runbook

**Owner:** Streaming Platform Team  
**Error Codes:** `KAFKA_LAG_HIGH`, `ERR_MAX_POLL_INTERVAL`  

## Overview

Consumer lag grows when producers emit events faster than a consumer group commits offsets. Sustained rebalance storms often accompany `ERR_MAX_POLL_INTERVAL`, where slow downstream processing prevents the consumer from calling `poll()` within `max.poll.interval.ms`.

## Diagnostic Commands

```bash
kafka-consumer-groups.sh --bootstrap-server broker-1:9092 \
  --describe --group order-fulfillment-v2
```

Check whether lag is evenly distributed across all partitions or concentrated on a single hot key.

## Tuning Parameters Table

| Parameter | Default | Recommended (Batch) | Purpose |
| :--- | :--- | :--- | :--- |
| `max.poll.records` | 500 | 100 | Caps records per poll so processing finishes on time |
| `max.poll.interval.ms` | 300000 | 600000 | Maximum gap before broker evicts consumer |
| `session.timeout.ms` | 45000 | 45000 | Heartbeat failure timeout |
| `partition.assignment.strategy` | RangeAssignor | CooperativeStickyAssignor | Minimizes stop-the-world rebalances |

## Mitigation Playbook

- If **all partitions** lag evenly, scale consumer replicas up to the topic partition count (never beyond partition count, as extra replicas remain idle).
- If **one partition** lags sharply, inspect message key cardinality to rule out skewed partitioning on a tenant ID.
- During poison-pill deserialization errors, divert failing offsets to the dead-letter queue topic `dlq.orders.v2` instead of blocking the partition head.
