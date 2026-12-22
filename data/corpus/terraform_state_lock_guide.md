# Terraform State Lock Recovery Guide

**Owner:** Cloud Infrastructure Team  
**Error Code:** `ERR_TF_STATE_LOCK`  

## Why State Locks Get Stuck

Terraform acquires a distributed lock in DynamoDB (`terraform-state-locks`) backed by an encrypted S3 state bucket before executing `plan` or `apply`. If a CI runner terminates abruptly mid-apply, the lock record remains orphaned and blocks subsequent runs with `ERR_TF_STATE_LOCK`.

## Safe Unlock Procedure

1. Confirm **no** active GitHub Actions workflow is modifying the same workspace.
2. Copy the exact `Lock ID` UUID printed in the error output.
3. Run force-unlock from an authenticated operator terminal:

```bash
terraform init
terraform force-unlock -force <LOCK_ID_UUID>
terraform plan
```

## Prohibited Actions

- Never delete rows directly from the DynamoDB lock table unless `force-unlock` fails twice and the Cloud Lead approves.
- Never share a single state file across unrelated environments (always isolate `dev`, `staging`, and `prod`).
