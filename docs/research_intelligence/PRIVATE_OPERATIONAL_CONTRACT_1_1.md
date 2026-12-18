# Integrated private execution and verifier — contract v1.1 (2026-12-18)

## Recovered admission (both private actual engineering runs terminal)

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
805499130943815. Independently verified provider TERMINATED/SUCCESS and actual application UNIFIED_DECISION_PROBE_COMPLETE; no quota signal. 58 source files verified, 4 threads, 545.750s app / 585.595s provider, 4,125,618,176B peak RSS; immutable parent unchanged, zero optimizer steps and acceptance unopened. 4 valid train-only pairs (8 decisions): 0/8 top-1, mean rank 39.375, 2/4 positive mean contrast, 0/4 both signed decisions correct; centered margin 0.0139478. These are train-only first-divergence measurements, not heldout generated learning. Receipt private-428409781880058.json. No repeat. After terminal reconciliation, subsequent distinct content-history source e49f452d9d43d9bfbf189ab36a81258101d4fd03, review 50213594273, fresh exact review + prepare READY, submitted once: job 10967164923369/run 697849198775270/task 621810098206578, registered and independently verified TERMINATED/SUCCESS, application UNIFIED_CONTENT_ACTUAL_ENGINEERING_COMPLETE, zero optimizer steps. 70 pinned source files, 4 CPU threads, 27 banks / 56 blocks, 16,642 new mechanism parameters, disabled and zero-initial enabled logits/loss/hidden/routing bitwise parent-identical, parent unchanged. 8/8 argmax-equal cached tokens against complete prefix reference; max logit absolute drift 6.67572e-6 and 5.72205e-6, peak model-job RSS 2,402,709,504 B, restore 3.527s, app 46.018s/provider 80.460s. Cached prefill+incremental decode vs reference: prefix8 1.775826s vs2.812238s = 1.584x, prefix12 1.784923s vs3.260381s = 1.827x. Two single-stream four-token audits only; full reference audit overhead is excluded from cached-path timings, not a universal speed or quality claim. Receipt private-697849198775270.json; retain distinct admission receipt. Existing private route remains exclusive; do not repeat or use legacy/GPU routes.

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

## Actual diagnostic interpretation and next candidate research
Actual centered signed contrast rose across the three layer-lens projections
(-0.08309, -0.01660, +0.01395), but all eight target tokens failed top-1. The
largest observed bank-output gradient norm was 0.76446, smallest 0.00378
(202.47x), bank index 23 had the largest gradient and negative signed
omission contribution -0.02109; bank index 17 had the greatest positive
omission contribution +0.02255. Observed Pearson association of gradient norm /
signed omission = -0.352, route weight / signed omission = +0.102 (descriptive
27 dependent banks, four train-only pairs). 14 positive and 13 negative
omission contributions; do not rank, prune or route banks solely by gradient
or gate weight. These actual omission interventions affect these contexts,
not generalized causal evidence. No learning, retention or speed superiority.

Next distinct actual intelligence pilot: preregister matched native CE versus
same complete answer CE + paired first-divergence centered contrast, plus
a shuffled-foil control preserving true answer targets and training tokens.
Use fresh eligible development prompts and retention audits, fixed parser,
independent train-family and semantic exclusion; never open acceptance.
Measure generated exact answers, correct token rank, paired signed margins,
per-family retention, training/inference CPU/RSS and exact optimizer clocks.
Require verified native content contract and authorized training/custody
admission; do not run from an unreviewed or moving branch. No scientific
qualification from selected train cohorts.

## Native Journal integration (verified public fixture)
`bridge/native_cas_journal.py` implements opt-in CASJournal and protected
append-only SQLite RootRegistry. A native checkpoint is registered only
after capacity admission, local native Journal verification, immutable
publication, byte-exact remote readback + independent local restore, native
schema/clock verification and exclusive-lease recheck. Registry append pins
step/root/previous atomically with expected-root semantics. A failure before
registration poisons the disposable trainer; reopen fresh scratch from last
registered root. Corruption can fall back to older pinned remote roots but
new publication is locked until independent rollback review. Provider and
capacity errors are never classified as corruption. Frozen buffers are
checked against the parent-bound digest and remain in the independently
verified immutable parent; full-mode promoted parameters and optimizer
moments are segmented local Journal state. RootRegistry requires persistent
private owner-only POSIX SQLite, not FUSE; actual deployment is not claimed.
The independent named-stream RNG envelope and data-cursor commitments remain
required for real full-state workloads. No private read/write or model update
through this adapter yet.

Public 54/54 pass on 3a7274e20f660c8955e9bc53f45da11e5838fc68, workflow
50233622296, 11+9+34 tests; eight new custody/verifier tests. Exact logs and
resource admission inspected. Scope public fixtures only. Separate targeted native pin workflow 50234634317/job154932559872 (source 87c0b3eb3202d82caa21d488f4d44bd0c57bf537) PASS 1/1, actual native graph fixture, registered root restore, exact weights/moments/clocks/torch RNG and next update, interrupted trainer poisoned, root conflict rejected. No repeat of the completed 54-test suite. Actual-model full-state persistent publication/restore remains HOLD.

## New matched decision-credit implementation
`vincent/neural_fusion/decision_credit.py` is an executable objective compatible
with native forward and Unified's scalar loss callback. It freezes the actual
unshifted input/label batch digest, identifies first differing assistant
content positions (uses prior causal logit), rejects EOS/padding, rejects
duplicate prompts and noncontiguous labels, and constructs a matched shuffled
foil control by permuting the same foil multiset across whole pairs without
changing answers. All three arms share complete native CE supervision, the
same number of contrasts, and identical accounted tokens; the additive weight
is preregistered .5 only for paired/shuffled arms. No claims about measured
training budget matching until actual execution. Call only on verified
train-only batches with reviewed tokenizer special IDs and separately admitted
fresh development/retention structure. Use
`engine.update(lambda m: credit_loss(m, ids, labels, plan, arm)[0])`
with admitted precision/scope/gradient budget and immutable parent. The actual
learning pilot is not submitted yet: requires full-state actual numeric
qualification, private storage and rights/independent cohort approval. Do
not open acceptance or interpret exploratory ranks as success. Targeted public objective-contract CI 50235220124/job154934508565 PASS 3/3 (source 89ca774c9a4a1f48eae81ea9c8191a7b6e43d018). Causal logit alignment, matched foil multiset, distinct finite gradients and bad-input rejection; no actual learning evidence.

Current private checkpoint repository independently refreshed: private true,
10 immutable published releases / 124 assets / 5396907223 bytes, no active
Actions artifacts, pinned original release 484448688 unchanged. Current
connector capability checkpoint caller scope verified/in token true but
checkpoint_permission_in_token false (separate direct checkpoint permission,
not required for the demonstrated CPU notebook path). General execute scope
verified and CPU policy admitted; the old standing_policy_configured and
zero_timeout_policy_configured flags remain false on the separate legacy
route and are not a reason to modify this working CPU route. No new provider
permissions, auth changes or manual actions were needed to run both actual
engineering workloads.

## Separate full-state actual numerical qualification (private run registered)
The remote storage/zero-transfer gate remains closed; this distinct notebook
uses only admitted private provider temporary scratch. It restores the
immutable original, promotes all 520 FP32 trainable tensors / 617426443
coefficients, performs one actual full-model stress optimizer step, writes a
segmented local Journal with all weights, two exact Adam states, clocks,
global+registered Python/NumPy/torch RNG and deterministic cursor, then
computes one reference next update. Fresh process restores the exact journal,
checks all state digests and executes the same next update. Actual synthetic
token stress, not intelligence learning; no private training corpus used,
checkpoint/transfer/promotion prohibited. Parent inventory guarded in both
processes. 24 GiB initial reference local scratch, 12 GiB restoration
scratch, live available RAM (including 6 GiB before original restore, 2 GiB
after promotion), exact four CPU threads and 2100s application deadline.
If resources unavailable or any numerical proof fails return HOLD, never
substitute synthetic weights or retry automatically. Ephemeral local
checkpoint is deleted only within its own temporary scratch on session exit;
immutable original and previous remote roots unaffected. No external
checkpoint publication or transfer. This enables actual local numerical
continuation evidence independent of remote capacity and independent
scientific learning gates. Entry notebooks/research/cpu_unified_full_local_continuation.py,
99 pinned source files, new runtime verification/full_state_local.py.
Exact source f5b9df722f166c3bd2cfcd8cec8a248869c4d436, pinned review CI50235924397/job154936793893 SUCCESS; review digest 8aea30d51c092f7b6ddcac96bfaac02f37f249a6c111c04c164110cff9ba9f75, entry hash 944f86ab767bf340998f64915548b259629c48af41119de703f73b1ae4b4d876. Fresh prepare READY and single submit registered job64021447070998/run468794554374217/task105268123664581 RUNNING, CPU, paid_compute=false, settings verified. Read terminal application result before further private execution. No remote durable write or current actual full-state numeric result claimed. Receipt private-468794554374217-admission.json.
