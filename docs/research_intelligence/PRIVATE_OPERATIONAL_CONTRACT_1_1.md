# Integrated private execution and verifier — contract v1.1 (2026-12-18)

## Recovered admission (preliminary; actual run not yet terminal)

The earlier DENIED came from a malformed request identifier (33 rather than 32
hex characters). The current CPU route uses the first 32 characters of the
review digest, not the legacy standing-plan flags. No authorization bypass,
credential change, policy mutation or new deployment. Exact notebook reviewed
at d9ddbdbde27a571f886b5372fad12aba58c9d388; review workflow 50082228384, regressions
50082228416/50082228455; digest
aeb0daedca6516aaa1cd3779c5881f9ac3c220ea5f9fa6e21b59b0f0c9a66f3b.
Correct request identifier aeb0daedca6516aaa1cd3779c5881f9a.
Prepare READY and submit once returned registered=true, settings_verified=true,
accelerator CPU, paid_compute=false, zero job/task timeout (application guard
2100 seconds). Provider job 968102127439152, run 428409781880058, task
805499130943815. Independently read RUNNING, no quota signal. No training,
acceptance, quality result or full checkpoint claimed. Existing private route
remains exclusive; do not repeat or use legacy/GPU routes. Reconcile terminal
application result and idle registries before further admission. Next distinct
content history qualification source e49f452d9d43d9bfbf189ab36a81258101d4fd03,
review 50213594273, exact reviewed source only and no learning updates.

## Independently protected verifier implementation

`verification/private_science.py` is an offline, one-action-at-a-time service
that grades independently parsed generated and retention answers against
privately prepared expected answers, then submits a signed receipt to the
existing transactional acceptance ledger. The research authors never see
answers, raw results, alpha history or verdict feedback. It verifies separate
domain-bound data and execution authority envelopes, exact plan/parser/source/
admission/data binding, native parent topology, registered provider run receipt
IDs, every frozen arm and raw-output evidence digest, private actual/free CPU/
resource/custody/exact-continuation attestations. The independent authorities
must obtain and check the actual underlying artifacts; a signature authenticates
origin, not the truth of data. Authority keys must be under distinct principals.
No endpoint signs arbitrary researcher-provided JSON. No public or candidate
execution, no deployment, no automatic promotion.

Power design: private reserve requires a justified assumed paired effect,
win probability and minimum non-tie fraction. The bound accounts for existing
adaptive alpha, ten comparisons and two statistical conditions, with a 20%
joint type-II error allowance. It requires enough independent blocks under
those assumptions. It does not relax any existing gate. A 12-block wave may
be incapable of detecting a practically meaningful effect. Admit the full
independent training budget before reserving, or retain exploratory status.

### Owner-admin provisioning (only if existing private role separation is available)

1. Select a separately authorized, owner-controlled **private POSIX** execution
   context for the verifier (scoring is lightweight, not model training). The
   service requires an exclusive OS identity and a canonical owner-only directory;
   do not use public Actions, a shared researcher workspace, a mounted public
   repository, or a FUSE path as the SQLite ledger. Use a persistent private
   POSIX disk with durable SQLite WAL semantics. Keep researcher identity,
   verifier identity, data approval and execution-review authority separate.
2. Independently verify the provider's available permission controls. The
   execution reviewer needs read-only registered-job evidence (CAN VIEW where
   available), exact source/review/receipt access, and read access to protected
   raw evaluation output. For Unity Catalog volumes where supported: USE CATALOG,
   USE SCHEMA, READ VOLUME on the designated sealed input only, and WRITE VOLUME
   only on a distinct verifier receipt namespace if needed. Never grant candidate
   authors access to sealed inputs or verifier keys/ledger. Do not infer broad
   account-admin permissions or alter the existing CPU executor; verify live ACLs.
   Free Edition has restricted admin features and no account-level API; if
   separation is not genuinely possible, keep private acceptance HOLD.
3. Under the exclusive verifier account create an owner-only private directory
   (`umask 077; mkdir -m 700 /absolute/private/verifier` on an approved disk).
   Generate the 32-byte ledger secret there with
   `python -c "import secrets;open('ledger.key','xb').write(secrets.token_bytes(32))"`
   from that directory. Create **separate** 32-byte data/execution authority
   keys under their own protected identities; import copies into the verifier
   root by an approved private channel as `data.key`, `execution.key`; mode 0600.
   Never place any keys or sealed payloads in Git, chat, ordinary logs, or
   public runner secrets. Verify distinct principals and denial of research access.
4. Privately create owner-only policy.json with reviewed total_cpu_seconds,
   total_tokens and max_attempts, using actual admitted resource inventory.
   Freeze a complete plan with matching data audit and expected fixed-parser
   answers. Use the plan's SHA-256 canonical digest as filename prefix.
   `<id>.plan.json`, `<id>.data.json`, and later `<id>.execution.json`
   remain mode 0600. The data/execution envelopes are {payload, signature};
   signature = HMAC-SHA256(authority key, UTF8(schema + ":" + role + ":" +
   canonical JSON SHA256(payload))). Each authority verifies its underlying
   evidence independently before signing. Data authority must seal independent
   waves BEFORE evaluation; execution authority checks actual provider/source,
   free CPU/admission, exact restore, raw parser outputs and every arm.
5. From an exact reviewed integration checkout, with verifier-only identity:
   `python -m verification.private_science /absolute/private/verifier reserve <id>`
   then, only after independent private execution:
   `python -m verification.private_science /absolute/private/verifier finalize <id>`.
   Both return only opaque acknowledgement. A rejected or interrupted attempt
   burns its panel and alpha; the mutable strategy cannot read detailed results.
   Keep raw signed evidence and the private ledger available to independent review.
   This is a provisioning guide, not proof of a live verifier principal.
   No private role credentials are accessible through the current connector.

## Actual storage and checkpoint admission

Prior private release inventory: 10 immutable releases, 124 assets,
5,396,907,223 bytes; pinned parent release 484448688, 872,249,716 bytes.
This verifies existing objects, not remaining capacity or transfer budget.
The current Files/volume ACL readiness admitted the reviewed read-only model
job; it does not establish full-state CAS provider atomicity or capacity.

Official GitHub releases allow up to 1,000 assets per release, each below
2 GiB, without a stated aggregate release size or bandwidth cap
(https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
Private Actions quota and authenticated binary transfer are separate; no
private Actions dispatch or charge assumed. Databricks Free Edition has
account usage restrictions, no account-level API, and no custom storage
locations (https://docs.databricks.com/aws/en/getting-started/free-edition-limitations).
Files API docs warn that transfer may be charged and support individual uploads
up to 5 GiB with overwrite=false (https://docs.databricks.com/api/files/v2/upload-file).
Neither FUSE free space nor a tiny successful write proves account quota or zero
cost. Do not allocate a full checkpoint or test a large transfer to infer quota.

A conservative FP32 all-coefficient + two Adam moment envelope for 617426443
coefficients is 7,409,117,316 bytes before ancillary state, 14,818,234,632 bytes
for two un-deduplicated generations. Write+readback+restore of one undeduplicated
generation needs at least 22,227,351,948 transfer bytes plus manifest/overhead.
Actual serialized size depends on quantized banks/selected scopes. Measure
native manifest lengths, scratch and real account allowance before admission.

CAS v2 now tolerates valid short network reads, rejects transport manifests
inconsistent with the native generation, and provides publish_and_restore:
pre-admits full publication, verification readback, restore transfer and local
scratch before first write; commits immutable root, then exact byte restoration.
This is still not exact *native continuation*: the native Journal restores
model/optimizer counters and RNG and must verify a matched next optimizer
update. For operational use require fresh protected capacity report (real
remaining storage, reserve, transfer, objects, scratch, manifest allowance,
independent current private ACL and exclusive lease, create-if-absent semantics
and hard no-paid transfer), pinned digest and expiry. Owner must provide this
via approved provider evidence; without it, no CAS publication. Do not claim a
free allowance from general documentation or historical inventory. Existing
parent checkpoints protected; no deletion, overwrite, or transfer attempted.

## Gemini Phase 3

Coordinate through issue #14, not external LLM APIs. Use immutable
candidate commitments and development-only memory. Sealed verification,
independent provider audit and acknowledgement are distinct from discovery;
do not wire verdicts into adaptive rewards. Native content-history is a
zero-update architecture contract, not intelligence acquisition. Actual
challenge A/B/C/D qualification remains HOLD until matched training, retention,
heldout generalization, exact full-state continuation and independent admission.
