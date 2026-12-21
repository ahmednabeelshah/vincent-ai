# Parallel checkpoint architecture — public-fixture reference

## Scope and invariants

- One immutable original parent; every candidate pins the parent digest, plan digest, and base promotion head (root plus generation). A later candidate can read a previously promoted base without modifying the parent.
- Each distinct job claims its own candidate lease. Leases are scoped to candidate ID and run, with expiry and monotonically increasing fence on recovery. Duplicate plan/base claims fail. Training is outside the database; there is no global training-duration lock.
- Each snapshot is immutable, content-addressed by a canonical manifest binding payload SHA-256, size, plan, parent, candidate, base and previous snapshot. The fixture transaction inserts bytes and updates only that candidate cursor atomically. A stale writer cannot clobber another revision.
- Promotion requires an explicit callback bound to operation, expected head, target root and receipt. The exact evaluated candidate root and base generation are checked again inside the transaction. Only one competing CAS can win; losing snapshots remain recoverable. No automatic rebasing or promotion.
- Rollback points to a previous committed root and increments generation (prevents ABA). No deletion, merging of arbitrary overlays or modification of original weights. Recovery uses only committed snapshots and validates digests; uncertain calls must be reconciled by reading the cursor, not blind retry.
- SQLite WAL/FULL on a shared local fixture file provides crash atomicity. It serializes *short metadata + bounded fixture-blob transactions*, not jobs. It is not a distributed registry, not a fit for UC/network-mounted SQLite, and does not prove storage reservation or provider durability. Run labels and approval callbacks are simulation inputs, not authenticated identities. File/database administrator is trusted; triggers are not an adversarial security boundary. Max fixture payload 128 KiB, per-candidate payload total 2 MiB, no global provider capacity guarantee. Wall-clock lease expiry is a fixture mechanism, not a provider-issued lease.

## Existing implementation mapping

The existing `DeltaRootRegistry`, `ManagedVolumeCAS`, `CampaignBundle` and signed custody gates on the native custody branches already implement per-campaign storage and conditional journal roots. Reuse them for actual native bytes rather than transferring this SQLite file. A reviewed provider migration must give each distinct candidate a unique campaign row (plan, original parent and run/fence), independent reserved quota, immutable objects, append-only qualified promotion history and a shared Serializable CAS promotion row. Provider authorization, independently verified receipts and actual free resource limits still apply. No live scheduler or provider configuration is modified here. Never combine two independently trained deltas merely because they share a parent; evaluate any combined candidate separately.

## Validation

The dedicated GitHub Actions workflow uses standard Linux CPU, Python stdlib, no model dependencies, no secrets, no cloud jobs. Separate spawned processes must coexist at a barrier with active candidate leases, then publish both snapshots. Separate competing same-candidate writers and competing promotions must produce exactly one success and one stale conflict. Additional tests cover duplicate plan, expiry/fencing, immutable parent and snapshots, exact approval and stale candidate, rollback, injected process death before commit, lost response after commit, corruption detection and fixture byte limits. A successful workflow establishes reference software behavior only, not actual model training, distributed provider concurrency, or power-loss guarantees. Read exact run logs before claiming tests passed.

## Verified result

**Verified CI:** exact implementation commit `46a2e0e905c7dcd628fe69f170b691787f236d46`, [parallel fixture run 50832574476](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50832574476), job 156883367704, 13/13 passed (1.629s, 26,288 KiB max RSS; Python 3.12.16 / SQLite 3.45.1). [Existing reviewed research run 50832574120](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50832574120) succeeded, archive checks and 12 Python tests passed; Node runner reported zero tests. No authorization or distributed-custody claim. [Machine-readable receipt](docs/research_intelligence/receipts/parallel-checkpoint-cas-20261221.json).

