## Progressive native A10G campaign: one job, source ready for review (nothing submitted)

2026-12-22, Claude. Per the owner request to consolidate A1, A2 and A3 into one progressive native campaign. Full text: docs/research_intelligence/A10G_PROGRESSIVE_CAMPAIGN_20261222.md.

* Source: commit 987b957475ccb048af5e93f7383a3bfbe9a5da0c, notebooks/research/native_progressive_a10g_campaign_v1.py (sha256 8e753ceeaa19d16079289e7a6dc42f75aed8142620aeb957c19be451203b718a), review digest 7ccfabacba2f1b707168ec4fb0787029ea28fc4913b9d85a3ac50ebb17095159, request_id 7ccfabacba2f1b707168ec4fb0787029. Offline contracts run 51046616021 success (stand-in only).
* One job: startup gates (A10G admission, TF32 off, topology 617,426,443 / 73,586,059 / 27 banks / 56 blocks, CPU versus A10G FP32 parity of one real step, memory and throughput, horizon chosen from measured step time) then automatic training: adapter stage (steps 1 to 250) into all 73,586,059 trainable parameters, one optimizer and schedule, matched arms control, cdr, cdr_null, evaluation at 100, 250, 500, 1000 without restart, generated answer accuracy and retention judged, marker gated candidate custody, parent read only.
* Reuses the Codex device boundary byte for byte (device_runtime.py blob 4d0394da, unmodified, branch research/a10g-native-progressive-20261222 untouched). Does not touch the autonomous controller work or lane D.
* Not submitted. Needs one campaign level owner authorization naming request_id 7ccfabacba2f1b707168ec4fb0787029; also needs the reviewed research workflow run id for the exact commit (not readable by me), an optional custodian created candidate namespace, and the owner zero timeout policy or an explicit 18000 s timeout. GPU parity and capacity are unmeasured; a parity HOLD is possible.
* Lane C read only CPU notebook remains READY with pinned run 50990513534 (request_id 7dc34ada38bf7ae8bdf6c15a37a0c5b0), unsubmitted.

