# Unity Catalog native candidate checkpoint custody

Existing owner screenshots show managed Default Storage and direct runner read/write grants, not proof of inherited ACL, current job identity, actual free storage capacity or provider fencing. Keep the existing research-state volume; no new volume needed. Parent checkpoint and old experiments are read-only and untouched.

## Design
- Worker trains only in owner-private Databricks scratch, unchanged POSIX guard.
- New scoped candidate payloads are written to unique physical object paths in the existing managed volume. Closed bytes are read back and SHA-256 verified. Orphan objects remain; no rename, chmod, hardlink, flock or online deletion on UC storage. Content-addressing is enforced by digest verification, not a cloud WORM claim.
- Full checkpoint bundle contains config, journal, research-memory and all scoped snapshot files including historical/orphan snapshots; replay restores only into empty job-private scratch. No public artifact or promotion.
- Managed Delta root registry provides a single conditional UPDATE guarded by expected root, row revision, current active run, fence and server-time expiry, with Serializable isolation. A stale writer may leave charged unreachable objects but cannot advance registered root; unknown DML outcomes require reconciliation. Capacity debit persists before any object write. No blind retries or garbage collection.

## Before deployment — owner / protected provider administrator only
1. Verify effective inherited UC permissions and the actual job principal; deny broad access, preserve existing access. Verify remaining **free** storage and compute allowance, no billing/upgrade/external object transfer. Supply independent admission proof.
2. Create a dedicated managed Delta table, only in the free workspace, under a narrow admin-controlled ACL. The following is a proposed schema, **not executed**:

```sql
CREATE TABLE workspace.default.vincent_candidate_root_registry (
 campaign STRING NOT NULL, root_sha STRING, fence BIGINT NOT NULL,
 owner_run STRING NOT NULL, revision BIGINT NOT NULL,
 remaining_bytes BIGINT NOT NULL, pending_ticket STRING, expires_at TIMESTAMP NOT NULL
) USING DELTA TBLPROPERTIES ('delta.isolationLevel'='Serializable');
```

3. Administrator must seed exactly one row per admitted immutable plan, initially NULL root and pending_ticket, validated capacity, monotonically increasing fence, authenticated registered run identity and expiry from authoritative provider lease. No automatic grant, seed or lease from the training worker. Table access must be scoped to a controlled writer capable of validating the protected provider lease, not a general SQL caller. Do not give arbitrary workers registry UPDATE authority without enforcing the same fencing contract. A provider administrator must resolve denied PREPARE for previous native experiment.
4. Real CPU-only diagnostic: verify Delta isolation and one-row seed, create public fixture bytes in a dedicated probe namespace, verify readback, stale-fence rejection and restore after independent session restart, and verify parent inventory unchanged. Reconcile exact job before any candidate admission.
5. The new run_durable_ticket bridge reserves a ticket in Delta before invoking the unchanged native worker; publish all campaign files including research memory after each committed ticket; require authoritative root update before acknowledging durable progress; on restart verify root, manifest, plan, parent and snapshot/optimizer/RNG state, hydrate fresh private scratch, then continue only missing tickets. Unresolved pending_ticket is never cleared automatically; administrator reconciles its provider run and committed evidence before permitting continuation. No model training until admission gate passes; independent retention and promotion remain separate.

Sources: https://docs.databricks.com/aws/en/volumes and https://docs.databricks.com/aws/en/optimizations/isolation/isolation-levels and https://docs.databricks.com/aws/en/pyspark/reference/classes/sparksession/sql . The actual provider must verify DML result schema and filesystem behavior; fixture success is not provider certification.
