# Native learning repair — Round 2 stopped by owner, 2026-12-16

No new experiment was run after the owner's stop instruction. This report recovers completed in-memory records from the actual local V9B execution. No learned weights, private corpus, raw prompts or generated responses are included.

## Exact answer accuracy
Native deterministic generation, original numeric parser, maximum 64 new tokens, stop on original EOS/end tokens. The selection panel and locked acceptance panel are distinct. The historical 12/176 and prior development 1/36 are Round 1 verified references, not rerun in Round 2.

| Arm | Selection (27) | Locked acceptance (36) | Selection paired wins/losses |
|---|---:|---:|---:|
| Frozen parent | 0 | 1 | 0/0 |
| Distilled output-head delta | 0 | Not evaluated | 0/0 |
| CE-only output-head delta | 0 | Not evaluated | 0/0 |
| Answer-focused output-head delta | 1 | Not evaluated | 1/0 |
| Three-layer readout | 2 | 1 | 2/0 |

Selected three-layer readout had zero paired wins and zero paired losses on all 36 locked acceptance items. Therefore no accepted intelligence gain. No candidate historical retention run or 1024-item acceptance run was completed. Selection gains must not be reported as independently validated improvements.

## Learning mechanism diagnostics
Two actual backward passes: layer activation gradient norms [0.1120637,0.0831889,0.0637154] and [0.1369461,0.0951380,0.0662239]; head gradient norms 1.5134741 and 1.6456325. Router primary/auxiliary gradient cosine by layer: [-0.1481394,0.0525758,-0.2315651] and [-0.1054112,0.0010627,-0.2612513]. All layers received gradients. Two of three routers conflicted on both probes, not evidence of total vanishing. Probe time 15.599 s.

## Output-head and intermediate-readout training
131 distinct training examples, 39 validation examples, 2992/1338 supervised tokens; registered retention examples mixed with disjoint arithmetic curriculum; exact prompt duplicates excluded. All three native layer representations captured; final native logit reconstruction exact. Four arms each 160 AdamW updates, seed 61216025, lr .001, weight decay .01, sample 192 supervised positions per step. One-layer delta 99,456 parameters; three-layer 298,368. All deltas actually updated and finite.

| Arm | KL | Answer weight | Validation CE | Validation token hits | Answer-token hits | Optimizer seconds |
|---|---:|---:|---:|---:|---:|---:|
| Parent | — | — | 1.888515 | 799/1338 | 211/314 | — |
| Distilled | 2 | 1 | 1.856351 | 808/1338 | 212/314 | 0.432821 |
| CE only | 0 | 1 | 2.001123 | 797/1338 | 208/314 | 0.207564 |
| Answer focused | 0 | 4 | 1.992869 | 800/1338 | 213/314 | 0.233121 |
| Three-layer | 0 | 4 | 2.275017 | 773/1338 | 206/314 | 0.562902 |

Single-layer integration exact; three-layer integration maximum absolute difference 1.9073486e-6, not bitwise equality. Distillation removal did not improve overall validation; answer emphasis and intermediate readout produced small selection gains but the selected readout did not generalize. No causal proof that imported components transfer reasoning.

## Native gradient repair — completed training, interrupted evaluation
Separate compositional curriculum: 24 training, 12 selection, 18 acceptance tasks. 66 repair records, 33 minibatches. Ordinary and conflict-projected arms each trained 33 updates (66 total) on copies of 11 final-layer attention/norm/router tensors plus output head, 58,880 trainable elements per arm. LR .0005 for layer and .001 for head, AdamW weight decay .01, primary CE + .2 KL, auxiliary weight .01. Ordinary: 127 negative cosine observations of 363, 34.322153 s optimizer/training time, first/last minibatch CE 4.334703/1.092787. Projected: 128/363, 33.757042 s, first/last minibatch CE 4.334703/1.092821. These CE values are different minibatches and do not establish improvement. Projection removes the negative primary-gradient component of the auxiliary gradient. Both arms finite. The owner stopped evaluation during its first joint decoding batch: zero complete answers for parent, ordinary or projected. No accuracy, rejection on accuracy, or promotion claim for these arms. No acceptance evaluation of the repair arms.

## Resource evidence
4-core CPU, 4 GiB limit; peak process RSS 3629.68 MiB (lifetime high-water mark). Feature extraction 150.860 s plus repair feature extraction 79.914 s. Selection native generation 540.258 s; locked acceptance 401.588 s; interrupted repair decode 213.739 s. Completed optimizer updates 706 (640 head/readout + 66 repair). Optimizer/training time 69.5156 s, excludes feature extraction. Recorded subtotal 1471.473 s (24.52 min), includes interrupted decoding compute, not a claim of 30–45 min continuous optimization. Dropping already-stopped rows preserved active logits exactly on the measured probe (12.265827 to 4.379141 s); no universal equivalence or speedup claim.

Original immutable checkpoint reused, no manual upload. Parent weights frozen for readout training and copied for functional repair, no permanent peer removal. Existing 27 banks and 56 expansion blocks preserved; Round 1 verified 645 original tensors. No new post-stop tensor audit or separate 29-dataset audit. No GPU, Databricks, paid compute, Vercel or Actions requested. No production modifications or promotion. One training seed; limited panels; no semantic leakage proof or global retention proof. Core recovered stateful implementation in bridge/local_native_round2_core.py is a code record, not a standalone tested reproduction driver. No extra experiments or tests were performed after the stop instruction.
