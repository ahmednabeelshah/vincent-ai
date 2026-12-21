# Corrected coding adapter campaign — 2026-12-21 IST

## Recovered evidence
Prior seven-model campaign 50711848844 terminal at Jobs layer, original source f315fb0e051e3556811b30bbd38032d2b2121ed4. Three admitted models completed inference, but all five task pairs failed before independent tests. Verified 7B and 14B receipts are preserved in docs/frontier_cpu/receipts; DeepSeek receipt artifact 17401722033 SHA-256 67fda601d17965abe7f5c5d30107567f56939df93d647a31b67642c01106c089 newly verified. DeepSeek actual model digest 63fb193b3a9b4322a18e8c6b250ca2e70a5ff531e962dbf95ba089b2566f2fa5, Q4_0, 19.204–21.362 decode tokens/s on 10 real structured edit requests, elapsed 158.98 s, peak sampled host used bytes 11,462,393,856 (not model RSS). Native tool probe HTTPError; historical HTTP status discarded. All 0/5 per route, no independent tests, no valid coding ranking. Prior 7B/14B speeds remain actual inference measurements; do not repeat historical throughput-only checks. Frontier component run 50713999075 job 156490772871 terminal SUCCESS, artifact 17402035026 SHA-256 e4d222418194c8f1cfd3c69b9d9e96590a25b298eeb1e93d0ca24a7d89188ff8; 16 tests, zero failure/error, 0.00598 s, no weights; actual component parity not actual model success.

## Root cause and repair
Aider: exact source line `read_context_bytes=0` passed to CodingConfig in original campaign, but retrieve_aider_context rejects anything below 1024. This is deterministic pre-inference ValueError, compatible with 0.52s, zero request and zero test receipts for every task/model. Reproduction test checks zero raises and corrected value 1024 works. Do not remove context safety policy. Engine now marks context stage before retrieval. Preserve sanitized process diagnostics in each task result, reject claimed Aider success without verified generation events.
 
Structured editor: previous `format:"json"` constrained only JSON syntax, then blindly indexed data["message"]["content"] and parsed top-level ["files"]. All 30 real calls gave KeyError, no test after edit. Historical receipts did not retain which index failed, so exact missing field is not recoverable; this is an established unsafe response-contract implementation, not evidence of model capability. Repair: use already contract-tested response_schema with explicit required file names, strictly validate each response and all requested paths and source, reject duplicate keys, invalid syntax/parent symlink, categorize precise missing message/content/files, keep contract failures per attempt. No parsing of arbitrary fallback code or silent acceptance. On test failure feed independent failure category back; do not weaken verifier. Tool calling native and schema-constrained portable fallback separately scored, exact allowlisted function+args only; native HTTP status persisted. Historical no-native-function behavior not converted into native success.

## New execution plan
- Narrow new branch, no changes to original completed campaign, frontier lineage or separate native 15-minute repair workflow. Reviewed CPU-only native admission, public standard runner, exact digest recheck, no GPU/paid compute/credentials/production.
- New focused tests reproduce invalid context and exercise mock response-schema failure, actual independent fixture test failure/recovery with mocked inference, native HTTP error and fallback; no model downloads for unit tests.
- One real 7B smoke task before expensive comparison, verified Aider edit with actual generation; structured editor receives deliberately wrong candidate on first test, then actual model repair using verifier feedback (injected failure separately recorded, not model failure). Actual tests and post-commit reruns, identical initial tree and verified structured tool execution. Gate fails closed, later matrix jobs skipped if not passed.
- Only if smoke passes, run the same five tasks on all three previously admitted exact immutable model digests, serial matrix, no repeat metadata discovery. Recheck actual capacity/digest before each pull. Test native tool separately, compare portable structured tool too. Actual quality, corrections, t/s, elapsed, peak host used and process RSS caveat. Do not conflate fixture results with genuine repo success; genuine security task independently verified and draft PR still required for final model selection.
- Retain four original capacity/quality holds (GPT-OSS-20B, Qwen3-Coder-30B, DavidAU-MTP, 80B Next), prior exact manifests and alternate method research. No forced quantization, over-capacity whole mmap, unverified hosts or repeated rejected configurations.
- Frontier mechanism registry 20 mechanisms preserved; advance structured editing first based on failure evidence, then CPU/runtime and exact prefix paired tests only after valid coding results. No native asset mutation or Qwen480 rerun. Proven source constraints remain controlling.

## Evidence requirements
A zero-pass workflow SUCCESS isn't a scientific success. Read actual immutable artifact with task-level statuses, precise failure category, real inference event, verifier pass and corrected-task receipt. Selection is pending; no new genuine repository patch or draft PR claimed at submission.

- Corrected campaign workflow [50716270347](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50716270347) observed IN_PROGRESS at source `5933dce3631999dc5c84349de680ec2886f12ec9`. Do NOT submit again. Inspect `adapter-smoke-result` exact receipt and test logs; comparison matrix automatically runs only if actual smoke gate passes, then inspect `corrected-seven-model-result-*`. No model selection or genuine draft PR claimed. Native 15-minute workflow untouched.


## Corrected matched model screen — run 50716270347

The smoke gate passed and the existing serial three-model matrix completed. Every model received the same five tasks, 4096-token context, 600-token edit budget, editor implementations, and independent verification commands; each task began from an identical tree. Model digest and artifact SHA-256 were captured per model. This is a five-task fixture screen only.

| Model / exact digest | Aider passes | Structured passes | Mean decode tok/s on successful edits (Aider / structured) | Peak host-used memory |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder 7B / `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364` | 3/5 | 3/5 | 3.42 / 3.60 | 6,593,191,936 B |
| Qwen2.5-Coder 14B / `9ec8897f747e246e970bc5cfdda85d22f1123dc2e3d34978a010a75968716849` | 3/5 | 3/5 | 3.06 / 3.52 | 11,806,048,256 B |
| DeepSeek-Coder-V2-Lite Q4_0 / `63fb193b3a9b4322a18e8c6b250ca2e70a5ff531e962dbf95ba089b2566f2fa5` | 1/5 | 2/5 | 10.35 / 14.85 | 13,506,551,808 B |

Peak memory numbers above are host-wide used bytes, not process RSS. All three models passed the same three cases only for Qwen: `checkpoint_bug`, `receipt_feature`, and `multifile_queue`. DeepSeek’s Aider pass was `multifile_queue`; its structured passes were `checkpoint_bug` and `receipt_feature`. Security-parent-symlink and reasoning-debug tasks failed for every candidate/route. Thus speed alone does not compensate for lower success, and DeepSeek is not ranked above Qwen.

All models passed the constrained structured tool-call probe; native model tool calling did not pass for any candidate. DeepSeek native call returned HTTP 400. The matrix did not test autonomous pull-request creation, real Vincent repository code, or controller integration. No candidate qualifies as a final autonomous coding model. Qwen2.5-Coder 7B is only the best provisional resource/performance screen candidate because it tied 14B’s 3/5 at lower host memory and higher speed; real-task and reliability gates remain open.

Artifact evidence:

- Run [50716270347](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50716270347), smoke artifact 17401933620 SHA-256 `2e9d7bab5d19ca9c6927a86670f18d520924d15fe9172289ecffb4c2a6e1833a`.
- 7B artifact 17403253701 SHA-256 `68a4fc21cb338ddd9a8552acf866ddb6633a8bdd49cec0e2fd95cc44df5f77a3`.
- 14B artifact 17403858549 SHA-256 `818fecd53808af27a398574c10048004ed229a3397898a9387c94788061ca400`.
- DeepSeek artifact 17404592354 SHA-256 `abfba1c42622b2a16319431c740acca76c8bc6b7691472179bce1df2a25be21a`.

The diagnostic-receipt follow-up is isolated on `research/coding-diagnostic-receipts-20261221`; focused run [50721448215](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50721448215) passed 19 tests. No actual real-repository task, draft PR, final model selection, or research-controller integration has been demonstrated.


### Smoke-gate evidence

The smoke artifact 17401933620 (SHA-256 `2e9d7bab5d19ca9c6927a86670f18d520924d15fe9172289ecffb4c2a6e1833a`) records `smoke_passed=true`. Qwen 7B/Aider made one actual inference request, changed `limits.py`, and passed the independent verifier and diff check. Structured editing was given a controlled invalid candidate; its independent test failed once, then one actual model correction passed the independent verifier and diff check. The structured smoke took two test runs total with one failed candidate. Both routes used the same initial tree. The structured tool protocol executed its allowlisted synthetic lookup; native tool-call support did not pass. This proves the repaired smoke path on a fixture, not an end-to-end task against Vincent’s real source tree.
