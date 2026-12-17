# Vincent Unified • engineering and learning results, 17 December 2026

**Disposition — preserve the 617,426,443-parameter private parent.** All new measurements used public fixtures. No private training, publication, external model access or new qualification. The [machine-readable evidence](unified-evidence-1217.json) contains job IDs, exact commits, configuration, resource limits, per-arm scores and timings. [First CPU comparison](cpu-50080543260.json) and [private entry review](decision-admission-1217.json) are separate records.

**Main result.** On fresh four-step graphs, repeating a prediction as the next query improved exact generation from 70 and 71 out of 128 to 128/128 in both seeds. The first mistake was a premature final value, followed by a stop. This is a structured inference result using unchanged synthetic weights. See experiment 11 below.

## Diagnosis from historical actual-model receipts

* [Baseline](baseline.json) runs 210780067783686 and 378105143250751 completed 16 updates each, both at 2/4 generated fit and 0/4 calibration. Full training took 973.271 vs 293.419 provider seconds. More trainable weights alone did not resolve these cases. Four cases cannot establish equivalence.
* [Foundation run 969885156175209](../round7/foundational-mastery-terminal.json) had 36/36 header hits but only 7/36 value hits. The parser extracted a wrong value on 11 of 12 generated answers. The 395 original trainable tensors all received nonzero gradients during microfit. Missing all gradients is unlikely. The objective can still reward formatting and shared token priors. The timed-out answer-only generation remains missing. [Rate run 219216786757687](../round7/actual-rate-terminal.json) lowered numeric calibration NLL from 6.032 to 4.938 but generated exact answers stayed at 0/2. This motivates testing prompt-conditioned decisions, rank across the full vocabulary and termination separately.
* Registry and evidence ledger match for 29 external datasets. Sixteen require upstream rights review, seven have custom or mixed terms, three lack licenses, and one each has availability, access or noncommercial holds. Zero are admitted for training. Preserve all registrations and verify revisions, rights, teacher origin and data overlap before use. The pinned training reference corpus of 30,509 rows and 2,069 validation rows are separate assets. No external shard or private corpus was loaded on public runners.

## Shared state and expansion

The opt-in [Unified engine](../../../experiments/vincent_unified/engine.py) promotes a disposable native graph once. Fast updates the original FP32 subset. Adaptive takes an explicit selection. Full updates every tensor. All frozen values remain FP32 after promotion, costing more RAM than quantized fast loading. No automatic selection or change to the authoritative loader.

On a 3,431,051-weight synthetic graph using all 27 banks and 56 blocks, six mixed updates matched the dense reference for loss, raw and clipped gradients, moments, clocks and weights. The first fast update matched the original quantized graph. There are 524 promoted tensors on the fixture vs 520 on the real inventory. Zero-output residual expansion adds 2 × width × rank coefficients per branch without a fixed parameter ceiling. The upper projection changed first, then the lower projection received a signal on the next full step. This demonstrates a trainable path. Actual retained intelligence and the value of expansion require independent evidence.

[Scratch snapshots](../../../experiments/vincent_unified/snapshot.py) bind the supplied parent and plan, Torch environment, buffers, graph, ranked branches, peer order, CPU RNG, scope and per-tensor state. The caller must commit the tokenizer, source, schedule and cursor rules into the plan digest. Reconstruct the same ranks before restore. Cuts after updates 2 and 3 with 397 and 526 initialized clocks respectively resumed exactly across chunk sizes. Snapshots are local experiments. They do not capture arbitrary Python or NumPy generators, external data loaders or private custody. On any failed update or restore discard the disposable instance because verification can fail after partial mutation.

## Performance findings

The first streaming rewrite took 0.427 vs 0.354 seconds median per optimizer update at the larger chunk size. Extra full-array validation cost outweighed fewer reads. The follow-up used extrema reductions and a separately budgeted in-memory gradient path. Run 50081030279 compared 10,682,423 random elements, four steps per arm and two opposite orders in fresh processes. All proof hashes matched, including independently read optimizer moments.

| Arm | Median optimizer s | Median capture + optimizer s | Max process peak RSS bytes |
|---|---:|---:|---:|
| BlockAdam | 0.23955 | 0.49031 | 620101632 |
| Stream with extrema | 0.23170 | 0.50074 | 609218560 |
| Resident gradients | 0.20339 | 0.31006 | 611999744 |

Resident gradients gave a **1.58×** step speedup on this fixture. Timing excludes proof reads. The streaming trials varied, so use them for capacity only. The resident path is optional, requires measured headroom and caps at 512 MiB. The real full graph needs 2,469,705,772 gradient bytes, above that cap. The measured speedup cannot be extrapolated to full training.

* Leave-one-bank-out replay reused unaffected layer inputs and bank outputs. It matched all logits bitwise for 27 omissions at four widths. Totals including hashes were 2.353 vs 1.078 seconds, a 2.18× improvement in the synthetic attribution test. Private measurement retains reference execution.
* Reentrant backward now has an opt-in differentiable boundary where frozen embeddings feed a trainable layer. It matched dense gradients, clipping, weights, clocks and moments through scopes of 167, 395, 524 and 1 tensors. Full forward/backward with capture took 0.080 vs 0.072 seconds. No speed claim.
* Reject projecting just one last row on first pass. FP32 logits differed in all five shapes by up to 5.96e-7. The 16/32-row alternatives matched sampled logits but saved little time. Preserve reference projection.

## What the synthetic learning experiments established

These small random native graphs generate unrestricted vocabulary tokens. A correct final value also requires the correct stop in the three-token tasks. The intermediate key is measured separately. Aliases are distractors. Panels reuse related contexts, and each follow-up incorporates earlier observations. Do not pool these scores as independent statistical evidence.

1. **Paired margins.** Seeds 410 and 817, 64 updates. Ordinary cross entropy and the paired margin solved 128/128 one-hop queries on crossed inputs per seed. Shuffled supervision gave 64/128. The unseen second lookup reduced CE to 64/128 both times and paired training to 64 and 67. New pointer tokens are also a confound. No standalone margin advantage.
2. **Intermediate supervision.** Same seeds, new balanced two-hop tasks and 192 updates per arm. Predicting the selected key gave 256/256 final answers on crossed examples in each seed. Fixed neutral and nuisance targets both gave 128/256. Forcing a wrong key reversed all 256 answers in the key arm. When both record groups were reversed, the key score fell to 64 and 29 while final scores were 192 and 227. Two errors can cancel.
3. **Record order.** Seeds 1211 and 991, 192 updates. The three-layout curriculum never trained on simultaneous reversal. All cells give generated final hits per seed out of 256.

| Training | Canonical | Facts reversed | Pointers reversed | Both reversed | Direct |
|---|---:|---:|---:|---:|---:|
| Fixed | 256 / 256 | 0 / 0 | 64 / 64 | 192 / 192 | 128 / 106 |
| Three layouts | 256 / 256 | 256 / 256 | 256 / 256 | 64 / 132 | 128 / 128 |
| Layouts + direct replay | 256 / 256 | 256 / 256 | 256 / 192 | 82 / 86 | 256 / 256 |

The fixed arm generated 256/256 correct keys on facts-only reversal but zero correct finals. That failure occurs after key selection. Replay helped direct queries without fixing the layout interaction. Direct queries were part of training, so this is a multi-task test.

4. **Invariant input.** The ordered and pooled record encoders each added 115,712 parameters. Pooling enforced invariance but both variants gave 128/256 at seed 363 and 256/256 at seed 709 on the reversed panel. Supplying the correct key recovered 256/256 at seed 363. Pooling did not reliably teach the lookup.
5. **Key attention.** A shared projection lets the requested symbol and previous generated token attend to all four visible records. With 96 updates, seeds 174 and 827 gave 256/256 on both-reversed examples, versus 96 and 126 with uniform attention. Direct queries dropped from 256/256 in both controls to 128 and 217. This attention benefits from a strong prior of matching identical embeddings. It uses a known record layout and cannot be assumed to work on free text.
6. **Query skip gate.** Interpolating between query and retrieved content restored direct cases to 256/256 in seeds 621 and 901, versus 192 and 128 without the gate. Each gated arm got all 256 first keys and final answers on each of eight panels. The same tokens always played the same roles. These perfect scores motivated the following challenge.
7. **Changing symbol roles.** The experiment at 0ca9eddd242dcf7f66f37c29efe404540976f773 draws four keys from eight. Their unordered set determines the split, with 38 training and 32 unseen sets. Each key can play either role. Models see all four direct and indirect questions per graph. A position-aware query gate is compared to the same gate supplied with attention mass over the fact slots. Training uses 192 updates. Each panel contains 128 graphs and 512 queries. The second panel collapses both pointer targets and both values. Seeds 341 and 913 achieved 512/512 exact three-token generations in both panels for both arms. Removing the extra mass term after training left all scores unchanged. **No advantage was demonstrated for that feature.** The result tests new symbol sets within one grammar, without claiming broad transfer.
8. **Length transfer.** Source 7f8ccdbe4f96667f46ba6770575b6b67834b74aa. Train only on pairs of disjoint two-edge chains, with one- and two-step questions. Test on one four-edge chain per graph with four possible starting keys. Edges are shuffled. Every test key set is unseen. Generation uses five unrestricted greedy calls for every prompt and requires a correct path followed by the stop token at the right position. There is no depth hint. Values and keys use disjoint token ranges. Query-conditioned attention is compared against uniform attention with equal initial graph hashes and 192 updates per arm.

| Steps required | Attention exact, seed 319 | Attention exact, seed 871 | Uniform exact, seed 319 | Uniform exact, seed 871 |
|---|---:|---:|---:|---:|
| 1 | 128 | 128 | 111 | 112 |
| 2 | 128 | 128 | 7 | 8 |
| 3 | 81 | 83 | 0 | 0 |
| 4 | 41 | 62 | 0 | 0 |

Each cell has 128 prompts. Both attention arms generated the right first token in all cases. At depth four, 87 and 66 generations stopped early. Every depth-three and depth-four miss included premature termination. Teacher forcing prior tokens did not increase complete path counts. This motivates a direct intervention on stopping. It does not establish that early stopping was the only source of error.

9. **Local stopping.** Source f422e130fb135e205f5509eded236595de1450a0. The follow-up trains a binary stopping score from the current query or last generated symbol. Adding the log-sum-exp of continuation logits to that score makes the softmax stop probability equal to its sigmoid. No output is forbidden, the correct path length is unavailable and the native model still predicts continuation content. The matched joint-vocabulary control has the same parameters with the extra score disabled. Both arms use the same 192 updates and two fresh seeds. The evaluation reuses the depth development panel, so it tests the mechanism, not independent acceptance.

| Steps | Joint, seed 401 | Local, seed 401 | Joint, seed 967 | Local, seed 967 |
|---|---:|---:|---:|---:|
| 1 | 128 | 128 | 128 | 128 |
| 2 | 128 | 128 | 128 | 128 |
| 3 | 104 | 96 | 99 | 62 |
| 4 | 66 | 70 | 68 | 18 |

All denominators are 128. The local score with ordinary argmax failed the consistency check. Even a stop probability below 0.5 can be greater than every individual continuation probability. The following comparison isolates this effect without changing learned weights.

10. **Binary stop decision, then token choice.** Source b887e81c2c00465f18d363720fbbac23b68269cf. For each of two new seeds the same locally trained model is evaluated twice, with matching state hashes. First take the maximum probability across the vocabulary. Then compare stopping to all continuations together at equal odds, taking the most probable continuation if it wins. The latter is an experimental decision rule, with the same greedy sequence evaluator, prefix and strict path-plus-stop criterion. It changes the scores used for the decision. It does not change the trained model or the official decoder. No tuning of the decision threshold. The new test generator denies every previously evaluated four-edge graph including all edge-order permutations. It still uses the same symbol sets and synthetic grammar.


| Steps | Joint argmax 1103 | Binary 1103 | Joint argmax 1327 | Binary 1327 |
|---|---:|---:|---:|---:|
| 1 | 128 | 128 | 128 | 128 |
| 2 | 128 | 128 | 128 | 128 |
| 3 | 82 | 82 | 108 | 108 |
| 4 | 45 | 45 | 85 | 85 |

Each denominator is 128. The two policies produced identical aggregate scores at all four depths for both seeds. Reject the probability dilution hypothesis as a sufficient explanation for these failures. The counts above describe any stop before the target length. They do not identify the first deviation.

11. **First error and repeated queries.** Source bf14acdf081aed3f085270a3da25a427ae76db13. Hold training fixed at 192 steps on one- and two-edge questions, use fresh seeds and exclude all 256 previously evaluated four-edge graphs, even if their records are reordered. The ordinary decoder appends each generated token. In the alternative, the same learned network receives the original graph with its query replaced by its own latest prediction. Both use five forward calls, unrestricted vocabulary, the same local stop head, strict path-plus-stop scoring and identical model hashes. Sequence lengths and therefore compute per call differ. This tests a structural assumption that the current symbol is sufficient state. It does not hold for arbitrary reasoning. The correct answer and desired path length are unavailable to the decoder. Report wins and losses on matched questions.

| Seed | Steps | Ordinary exact | Repeated query exact | Wins | Losses | First error was stop | First error was a premature value |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1481 | 1 | 128 | 128 | 0 | 0 | 0 | 0 |
| 1481 | 2 | 128 | 128 | 0 | 0 | 0 | 0 |
| 1481 | 3 | 95 | 128 | 33 | 0 | 0 | 33 |
| 1481 | 4 | 70 | 128 | 58 | 0 | 0 | 58 |
| 1567 | 1 | 128 | 128 | 0 | 0 | 0 | 0 |
| 1567 | 2 | 128 | 128 | 0 | 0 | 0 | 0 |
| 1567 | 3 | 98 | 128 | 30 | 0 | 0 | 30 |
| 1567 | 4 | 71 | 128 | 57 | 0 | 0 | 57 |

Each row covers 128 questions. The last two columns refer to the ordinary decoder. The first error was an early final **value** in every failure. The stop came later. This rules out the stop token itself as the initial failure in this comparison. Repeated querying repaired 91 cases in seed 1481 and 87 cases in seed 1567 without losing a previously correct case. Both variants used the same weights within each seed. Earlier positions and prior symbols differ between the two rollouts, so the test does not identify which history feature caused the shortcut.

**Decision.** Keep repeated queries as a candidate for state-sufficient structured tasks only. The effect is a decoding improvement on the synthetic grammar. It does not demonstrate new knowledge, long-text reasoning, actual-model transfer or trading accuracy. Before any integration, test a task where two histories arrive at the same symbol but require different outputs. Retain full history as a control and test an explicit learned state containing the necessary context. Evaluate jointly with retention and matched compute. Do not impose a universal query reset on Vincent.

## Private handoff and next decisions

Use [decision-admission-1217.json](decision-admission-1217.json) for the exact notebook identity. Source d9ddbdbde27a571f886b5372fad12aba58c9d388, reviewed research 50082228384 job 154405826276 (12 archived, 15 executor and 56 infrastructure tests), mode 50082228455 (3/3), decision contracts 50082228416 job 154405827735 (3/3). The earlier test on 50082054510 expected PermissionError while the native guard correctly refused a public call with ValueError. Only the test assertion changed. The refusal is still required.

The live research-cpu-v1 contract specifies an entry review with dependencies=[] for the request ID. Supplying experiments/ paths separately returned INVALID_ARGUMENT. The authenticated notebook digest was obtained using the specified empty list. CI checked all 57 Git blob pins and the separate runtime SHA-256. This verifies the source entry and local integrity checks. It does not grant execution approval.

The hourly coordinator retains exclusive submission. Refresh repository progress, exact source and both private registries first. Reconfirm free-only CPU admission, custody, live memory and scratch forecast, run budget and atomic duplicate protection. No private run or reservation was made here. The staged diagnostic has a 2,100-second application guard and uses up to eight gradient passes and 216 full reference omission forwards. Actual runtime remains unverified.

The [diagnostic](../../../experiments/vincent_unified/private_probe.py) verifies original inventory, screened training rows and validation exclusions, then pairs two prior training examples in each of four families. At the first different answer-value token it uses only the common answer prefix. It measures both directional preferences, centered margin, vocabulary rank, intermediate projections, activation gradient norms and effects of omitting each of the 27 banks. End-vs-content mismatches are excluded. Fewer than two usable pairs is a HOLD. Only aggregates leave the private run. This diagnostic measures conditional sensitivity on familiar inputs. It cannot establish new ability.

* Positive paired margins but poor absolute rank would prioritize readout and answer formation. Weak internal separation would prioritize representation and objective design. A gradient alone cannot establish inherited source knowledge. Compare actual omissions and preserve source order.
* Preserve the [supplementary coordination record](https://github.com/ahmednabeelshah/vincent-ai/issues/14) at 3613a12adf45d6e8a201c504512d4d2fdcfbf8b4, reconciled by 32b51377967fd8de64be35d6e81583ae46626d5c. Its small transition-table study and this native fixture have different inductive biases. No automatic merge. Compare primitive-first, verified joint and final-only learning on the same rights-cleared data and budget. Reserve a lineage-disjoint independent generation panel with retention and a fixed parser. Require no loss of previously correct retention cases.
* These adapters use explicit field offsets. They have no free-text or private checkpoint compatibility guarantee. Before integration, test changing grammar and noisy distractors, complete optimizer and checkpoint coverage for any new parameters, resource headroom and independent performance. No scaling decision from these synthetic results. Trading remains the first specialization, with separately admitted causal market data and costs. No trading strategy or market edge is inferred.

## Reproducibility

The linked CPU run is specific to its source revision. The review and mode workflows passed for the listed commits. The failed public refusal assertion and its correction are both retained. Standard GitHub-hosted Linux, pinned CPU dependencies, deterministic Torch 2.11.0 and an eight-minute timeout per experiment job.

| Source | Experiment | CPU run | Review | Modes |
|---|---|---|---:|---:|
| [ae30d0e1](https://github.com/ahmednabeelshah/vincent-ai/commit/ae30d0e1950bfedf5cb75c3c924be5cebffbc37f) | initial CPU | [50080543260](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50080543260) success | 50080541927 | 50080542895 |
| [da3ecbe0](https://github.com/ahmednabeelshah/vincent-ai/commit/da3ecbe0aaa76258f41a0e797f738abddbc0f528) | cpu | [50081030279](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50081030279) success | 50081030134 | 50081030429 |
| [16fb3fbb](https://github.com/ahmednabeelshah/vincent-ai/commit/16fb3fbb958ac50aa262c86eb10cd32e70f262a9) | one hop | [50081360813](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50081360813) success | 50081360771 | 50081360524 |
| [439456fb](https://github.com/ahmednabeelshah/vincent-ai/commit/439456fbe172498d6543fb6bbedb564856c77b3a) | supervision | [50081831459](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50081831459) success | 50081831170 | 50081831180 |
| [d36e8bc0](https://github.com/ahmednabeelshah/vincent-ai/commit/d36e8bc0640c4062dc41a43acb820691c906a4d9) | failed assertion | [50082054510](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50082054510) failure | 50082054342 | 50082054333 |
| [d9ddbdbd](https://github.com/ahmednabeelshah/vincent-ai/commit/d9ddbdbde27a571f886b5372fad12aba58c9d388) | attribution | [50082228416](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50082228416) success | 50082228384 | 50082228455 |
| [fab0240a](https://github.com/ahmednabeelshah/vincent-ai/commit/fab0240a9968cf8ac7d2efd36f32062398a13255) | order | [50082432939](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50082432939) success | 50082432831 | 50082432771 |
| [d5a28061](https://github.com/ahmednabeelshah/vincent-ai/commit/d5a280613dfb624897b28b5ac73af302fd81cf1a) | execution | [50082675342](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50082675342) success | 50082674666 | 50082674933 |
| [7dea9a31](https://github.com/ahmednabeelshah/vincent-ai/commit/7dea9a3106f72d9700dd5806e1aea87fffe321d5) | structured | [50083375951](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50083375951) success | 50083375620 | 50083375623 |
| [c62a322f](https://github.com/ahmednabeelshah/vincent-ai/commit/c62a322f1b344cf5d64041bd5fd5c9c470a453ba) | attention | [50083995633](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50083995633) success | 50083995412 | 50083995428 |
| [67dfbd72](https://github.com/ahmednabeelshah/vincent-ai/commit/67dfbd7279bb8cc987f388184105f3f3cfdb27e1) | gate | [50084790476](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50084790476) success | 50084790542 | 50084790281 |
| [0ca9eddd](https://github.com/ahmednabeelshah/vincent-ai/commit/0ca9eddd242dcf7f66f37c29efe404540976f773) | role transfer | [50115637800](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50115637800) success | 50115637556 | 50115637542 |
| [7f8ccdbe](https://github.com/ahmednabeelshah/vincent-ai/commit/7f8ccdbe4f96667f46ba6770575b6b67834b74aa) | depth transfer | [50116170971](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50116170971) success | 50116170814 | 50116171236 |
| [f422e130](https://github.com/ahmednabeelshah/vincent-ai/commit/f422e130fb135e205f5509eded236595de1450a0) | local termination | [50116712467](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50116712467) success | 50116712025 | 50116712477 |
| [b887e81c](https://github.com/ahmednabeelshah/vincent-ai/commit/b887e81c2c00465f18d363720fbbac23b68269cf) | binary decision | [50117266230](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50117266230) success | 50117265995 | 50117265847 |
| [bf14acdf](https://github.com/ahmednabeelshah/vincent-ai/commit/bf14acdf081aed3f085270a3da25a427ae76db13) | stationary queries | [50117686021](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50117686021) success | 50117687021 | 50117685803 |
