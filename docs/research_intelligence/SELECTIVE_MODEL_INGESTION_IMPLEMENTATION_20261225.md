# Selective model ingestion implementation

Date: 2026-12-25 UTC
Branch: `research/model-ingestion-selective-adapters-20261225`
Base: `0a13eff423c75667715708fecb7cc62be06e6c56`
Status: **Implementation primitives and synthetic tests added; real model import remains evidence-blocked**

## Implemented

- `vincent/model_ingestion/native_ingestion.py`: HTTP byte-range source requiring exact HTTP 206 + Content-Range; Safetensors header validation; dtype/shape/offset/non-overlap checks; axis-0 expert-slice extraction; source SHA-256 receipts; tensor-to-shard mapping validation. HTTP 200/full-file fallback is rejected.
- DeepSeek V4.1 FP4: E2M1 nibble decoder uses the official 16-entry lookup table and low-nibble-first ordering from [official inference/convert.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/convert.py). Scales are decoded only from explicitly declared E4M3/E8M0/F32 formats and applied per 32 K-elements. A selected expert's w1/w3/w2 packed weights and scale tensors can be range-read and mapped to Vincent gate/up/down slots.
- Qwen4: range extraction selects one expert from fused `gate_up_proj` and `down_proj` tensors; adapter splits gate/up and preserves supported BF16/FP16/FP32 source precision. Expected shapes are validated, not inferred or transposed silently.
- Paired activation bridge: ridge-regression affine fit requires disjoint, unique calibration/held-out sample IDs and reports held-out MSE/cosine.
- Candidate overlay: in-memory candidate requires a pinned parent-manifest byte string, hashes all tensors, counts logical coefficients, and is permanently marked non-promotable. It performs no checkpoint write.
- Matched experiment spec/gates: binds baseline/candidate to the same parent, dataset, evaluation panel, prompt set, seeds, token budget and CPU-hour budget; checks task accuracy, retention, interference, CPU-hours, wall time and peak RSS. Promotion remains disabled.

## Local verification

Command: `python -m unittest -v tests/test_native_ingestion.py`

Initial result: 10/10 passed. After cross-shard extraction and the DeepSeek split-weight/scale fixture were added, the latest local result is **13/13 passed** on CPU with PyTorch 2.10.0+cpu. `compileall` also passed. Tests cover range-only slice byte accounting, malformed/overlapping headers, Qwen fused extraction/splitting, DeepSeek E2M1 decoding and E4M3 scales, paired bridge held-out fit, split leakage rejection, isolated candidate metadata and fail-closed matched metrics.

These tests use synthetic fixtures. They do not validate real Qwen/DeepSeek payload bytes, source hashes, full model forward semantics, bank routing, retention, intelligence, or training speed. No automated GitHub Actions result is claimed yet.

## Checkpoint custody and source acquisition

- Exact authorized V9B custody object located: immutable release ID `484448688`, tag `v9b-bea9feceb327-4224272fc253c015191cfbe4`.
- Release asset metadata exposes `v9b-bundle.json` SHA-256 `4224272fc253c015191cfbe4066bd157938ea57f4fb5ed4fe734990582cc8207`, but the GitHub connector could not retrieve the asset payload. The manifest contents and immutable parent manifest therefore remain unverified.
- Other release `485707276` was observed but not read or used; it is outside the exact V9B read authorization.
- No DeepSeek bank identity, existing DeepSeek tensor mapping, or model-source manifest was recovered from accessible authorized custody. Do not infer a bank from external model names or report shape-derived coefficients as imported.
- The V9B exception authorizes read-only access to that exact release on free GitHub-hosted CPU runners until 2027-01-01 00:00 IST. No checkpoint bytes were read in this implementation session.

## Actual evidence

| Measure | Result |
|---|---:|
| Implementation files added | 3 |
| Synthetic CPU unit tests | 13 passed (latest local); 11 passed in last green CI run |
| Source model shards/tensors acquired | 0 / 0 |
| DeepSeek tensors imported | 0 |
| Qwen4 tensors imported | 0 |
| Imported logical coefficients | **0** |
| Source tensor SHA-256 receipts | None |
| Candidate banks created from real weights | 0 |
| Candidate checkpoint writes | 0 |
| Existing checkpoint reads/writes | 0 / 0 |
| Existing 27-bank inventory changes | 0 |
| Batch 3 changes/submissions | 0 / 0 |
| GPU / paid compute | 0 / 0 |
| Real functional, routing, interference, retention or intelligence tests | Not run |
| Real training-efficiency benchmark | Not run |

The reference inventory remains **27 banks / 617,426,443 semantic coefficients**. No 28th bank is claimed.

## Remaining blockers

1. Retrieve the exact authorized V9B bundle and immutable parent manifest through the approved custody channel; verify its SHA-256 and parent lineage.
2. Recover the actual DeepSeek peer ID and existing tensor-to-peer mapping, if one exists, from that manifest. The current public repository does not establish this identity.
3. Obtain a zero-cost, authorized way to access official model shard headers and selected byte ranges. The range reader is implemented but has not been exercised against Hugging Face model payloads in this session.
4. Run real tensor shape/hash/numerical checks, then build candidate overlays from source-derived tensors. Until then candidate counts remain zero.
5. Obtain paired source/student activations from an authorized source execution path; a tensor transplant or SVD basis alone does not prove functional retention.
6. Run matched 27-vs-28 native intelligence, retention, routing/interference and training-efficiency experiments on the existing authorized CPU lane after its H-004/H-006 and single-lane admission gates clear.
7. Obtain independent review and existing checkpoint CAS authorization before any promotion.

No existing 27-bank asset, Qwen480 reference, checkpoint, optimizer/RNG state, Batch 3 job, scheduler, deployment or custody policy was modified.


## Cross-shard correctness addendum (2026-12-25 UTC)

The Safetensors index may map fused Qwen4 gate/up and down projections to different shards (the audited layer-0 mapping does). The initial adapter incorrectly assumed both descriptors were in one shard. This was corrected before any real tensor access: `extract_indexed_tensor` resolves each tensor independently through the index weight_map and a per-shard `(HTTPRangeSource, SafetensorsIndex)` handle. Both Qwen4 fused projections and DeepSeek packed weight/scale pairs can now be read from separate shards. The Qwen4 test fixture now explicitly places the projections in two separate shard sources and confirms only the selected expert slices are read.

- Post-correction local CPU suite: 10/10 synthetic tests passed; compileall passed.
- GitHub Actions run `51748162999` passed the earlier implementation at head `6bdeac2df6b49bee78e1fb79b700609bd51eff9f`. This run predates the cross-shard correction. The updated PR head `91eb6fc31d9e5db5b1fd886f675c807505a45c05` has not yet received a corresponding CI run; do not describe the earlier success as validation of the latest commit.


## CI receipt addendum

- Selective ingestion Actions run [51748162999](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51748162999): SUCCESS, including CPU dependency installation, selective ingestion tests and compileall, at head `6bdeac2df6b49bee78e1fb79b700609bd51eff9f`. This is the initial implementation before the cross-shard resolver correction.
- Unified PR workflow [51748162989](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51748162989): SUCCESS for contracts and offline CPU-only validation. Live Inferaft, native continuation admission and live external-coding stages were skipped.
- Latest cross-shard correction was locally retested: 10/10 synthetic CPU tests and compileall passed. No CI run for that later head is currently recorded. Latest-head CI status is therefore **not yet verified**.


## DeepSeek cross-shard test extension

The fixture suite now also verifies that a DeepSeek packed `w1.weight` tensor and its `weight_scale_inv` scale can be resolved from two different Safetensors shards. The current local CPU suite is **11/11 passed** after this addition; compileall passed. This test is synthetic and does not validate the actual model index or payload bytes. The latest GitHub Actions run still predates the cross-shard correction and the added test.


## Matched metric contract extension

The experiment gate now requires and evaluates native-intelligence score, task accuracy, retention score, routing agreement, routing-load skew, interference score, CPU-hours, wall time and peak RSS. Missing metrics return INCOMPLETE; any quality, retention, routing or interference regression rejects; CPU-hours must improve and wall/RSS must not regress. Promotion remains hard-disabled pending independent review and checkpoint CAS. The local synthetic suite remains 11/11 passed after this change.


## CI syntax failure and correction

The later metric-contract CI run [51748923013](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51748923013) failed during import: a literal escaped newline was inserted into the required-metric list. This was corrected in `9d1587a46cd9f5790208c12550cfa3c79f59f8c6`; the test now asserts the routing metric contract in `afc15b57d9250804a3132dd0e4eb87b8d3abbf77`. Post-fix local verification is 11/11 synthetic CPU tests plus compileall. No latest-head CI result is yet available; the failed run remains a failure and is not represented as green.


## Latest-head CI green receipt

The corrected implementation head `90da2697b6c09a20c32fd3af3a1b231d0d222831` passed [Selective model ingestion CPU contracts run 51749155148](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51749155148). The `synthetic-cpu-contracts` job completed SUCCESS, including CPU-only dependency installation, all 11 synthetic tests and compileall. This is the first green run that includes the corrected matched-metric specification and cross-shard fixtures. Earlier run 51748923013 remains a recorded failure on the pre-fix syntax-error commit. The separate unified PR workflow 51749155204 was still in progress at this handoff; its live Inferaft and native continuation jobs were skipped.


## Unified PR workflow completion

[Unified PR workflow 51749155204](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51749155204) completed SUCCESS: contracts and offline CPU-only isolation/admission/publication checks passed. Inferaft live verification, native continuation admission, and live cycle/claim/propose/test/publish jobs were skipped. This is infrastructure/contract validation only; it is not evidence of real model ingestion, checkpoint access, or DeepSeek/Qwen functional compatibility.


## HTTP transport fixture extension

Added two local HTTP-server tests for the actual `HTTPRangeSource`: exact 206/Content-Range reads succeed, and a server that ignores Range and returns HTTP 200 is rejected. Latest local CPU suite is now **13/13 passed** with compileall. These tests exercise the HTTP transport contract against a local fixture, not Hugging Face's CDN or real model shard bytes. The latest green CI run 51749155148 predates these two additional tests; a new latest-head CI run is required.


## Latest 13-test CI green receipt

[Selective model ingestion CPU contracts run 51749556190](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51749556190) completed SUCCESS at code/test head `692cb641f1ec09014287473d6d2f37352cb19b5b`. The job installed pinned CPU-only PyTorch/NumPy, passed all 13 tests (including local HTTP 206 range acceptance and HTTP 200 full-response rejection), and passed compileall. This remains synthetic/local transport validation, not real model shard validation.


## Actual public-model tensor extraction receipt (2026-12-25 UTC)

**Verified by GitHub Actions run [51757199033](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51757199033), code head `e20e746bffbc66032df113f686e1241f93359d0b`.** The run passed 20 CPU tests, compileall, and the public model extraction script. It fetched only pinned config/index metadata and bounded HTTP byte ranges. No complete model shard or model checkpoint was downloaded.

### Pinned sources and extracted ranges

| Source | Immutable revision | Config SHA-256 | Safetensors index SHA-256 | Model bytes |
|---|---|---|---|---:|
| DeepSeek V4.1 Flash 1214 (MIT) | `8108c1f477ea07125394e8be834696f6f9b13cfe` | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` | `defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e` | 510,286,023,000 |
| Qwen4-35B-A3B (Apache-2.0) | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba` | `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947` | 113,646,523,896 |

- DeepSeek layer 0, expert 0: selected from `model-00003-of-00048.safetensors` (7,415,462,408 bytes). The HTTP reader fetched **19,059,760 bytes** (tensor payloads plus Safetensors header).
- Qwen layer 0, expert 0: fused `gate_up_proj` selected from `model-00011-of-00033.safetensors` (3,657,863,056 bytes); `down_proj` selected from `model-00012-of-00033.safetensors` (3,758,097,088 bytes). The reader fetched **4,196,848 + 2,097,856 = 6,294,704 bytes**.
- Total model-shard ranges fetched: **25,354,464 bytes**. No whole shard was downloaded. The raw selected tensor payloads account for 25,092,096 bytes; the balance is bounded header metadata.

### Actual extracted tensor evidence

DeepSeek's official flat source layout is `layers.{L}.ffn.experts.{E}.{w1,w2,w3}.weight` plus matching `.scale` tensors. The earlier attempted `model.layers...mlp...weight_scale_inv` path was wrong and failed closed; it was corrected against the actual official `weight_map`. The expert uses E2M1 FP4 nibbles, UE8M0 scales, block size 32 along K, and source `swiglu_limit=10.0`.

| DeepSeek projection | Packed I8 SHA-256 | UE8M0 scale SHA-256 | Decoded FP32 SHA-256 | Logical coefficients |
|---|---|---|---|---:|
| gate / w1 | `2705331f29b3390271162614bcb648752133d1fb1cf99006e083a5ae4244754d` | `2a1819c47f8ac8838d25f05c213377d87eff97deb0655bd73d90e7031a4e2942` | `1897433b886b3a1f4615bc719cba2905e5104a7fa51729e20d9ddb775fb89e1c` | 11,796,480 |
| up / w3 | `11ee277097b65e23ed159a906c09af0d9f0287aee44be6281d3b10522be74811` | `7a70926424f963e799b6222818975cf7e5b12df5d180f40669ef4bca5846f852` | `4b900a20a33253eb98ed0b59f4303f8fbc8509784984666de9011d3430b21e59` | 11,796,480 |
| down / w2 | `4876a5ac180aad5d6a83057a378d26843512dae7c9e8e6741f3b977f459207ef` | `494750f635f3556c92ca7db6e37219113f20875a74245b2635be25eccea3e0ce` | `5f2a74b4d8f356ade7bc1f8be26c30778a3ba6f25643460b7042ea8027ec7a35` | 11,796,480 |

DeepSeek's three decoded matrices were staged in the isolated candidate as BF16 (the E2M1 × power-of-two UE8M0 values are exactly representable in BF16):

- `gate_proj.weight`: `7668d99272fd22cab5f7e1a76822831d3a124519b2989752f88e9912dbd3a889`
- `up_proj.weight`: `57877eec83a96b1307e7db4b5212124a6694aa327c51b25df7168a02ee704633`
- `down_proj.weight`: `1664fc73729a8a487c6fa1cc6e8f33a48a1bf25e75d854bcec7000157950e6be`

Qwen's fused tensors were extracted across separate shards and split in the official gate-then-up order:

- Raw fused `gate_up_proj`: `c03b9964c6d474a463af26caabfc2dbdd97ff95eb196eba5a3357400b0ad9409`
- Raw fused `down_proj`: `f16463b89c4fecdf56cc288823d6720712624355f2ee428eb17259cf8b31b784`
- Candidate `gate_proj.weight`: `26bff5c43ac717034e139bf5c9fb9ef2ab88bbea259cfec862ef08bbc02638f9`
- Candidate `up_proj.weight`: `3093298aa09294c2827e73b75e5164dd8cbc6477b574bb4738000f5bfd6b5455`
- Candidate `down_proj.weight`: `d03a4a2cc4e50ec06283bcebe8a301d1963b5ead528ef498802b6816439b0e39`

### Candidate status and limits

- Two actual `CandidateBank` objects were constructed in RAM and populated with the six real candidate tensors: DeepSeek **35,389,440** logical coefficients; Qwen **3,145,728**; combined **38,535,168**. Both reference the pinned parent manifest digest `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661` and are hard-marked `promotable=false`.
- The runner discarded the candidate tensors at job end. No candidate weights/checkpoint were persisted. This is actual selective extraction and in-memory candidate staging, **not** a saved native bank, not functional 27→28 integration, and not an intelligence result.
- The immutable parent manifest bytes, V9B ZIP parts and exact existing DeepSeek peer mapping remain unavailable. The private parent digest is known, but cannot be used to validate the parent graph or replace its existing DeepSeek peer.
- The source tokenizer files and paired real activations were not loaded. Byte-span tokenizer alignment is now implemented for distinct token boundaries; activation calibration uses a dual ridge solver when sample count is smaller than feature dimension. These later changes are being validated by the current-head CI run; they are not covered by run 51757199033.
- The candidate branch supports DeepSeek's exact SwiGLU clamp and paired bridge offsets without changing legacy peer state-dict keys. It has synthetic tests, but no real parent/student activation pairs yet.
- No checkpoint writes, no Batch 3 changes, no GPU, no paid compute, no promotion. The 27-bank reference inventory remains unchanged.


## Latest full extraction and tokenizer CI receipt

[Selective model ingestion run 51758305854](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758305854) completed SUCCESS at head `0d1ae0e868c2ae0ec441317782ed77348179e5da`:

- **23/23 CPU tests passed**, including HTTP range rejection, FP4/E8M0 decoding, paired bridge calibration, BF16 inference, byte-span alignment, and dual ridge calibration.
- `compileall` passed.
- The script repeated actual DeepSeek and Qwen tensor extraction and in-memory candidate staging: **8 source payload tensors**, **6 candidate tensors**, **38,535,168 logical coefficients**, **25,354,464 bytes of selected shard ranges**.
- DeepSeek tokenizer JSON and official `encoding/encoding.py` were retrieved at the pinned revision. Tokenizer JSON SHA-256: `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`; prompt encoding SHA-256: `bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f`. On a 53-byte sample, 13 DeepSeek tokens aligned across 53 byte-overlap segments with exact byte coverage.
- Qwen4's pinned `tiktoken.model`, `tokenizer_config.json`, `tokenization_qwen4.py` and `encoding_qwen4.py` were retrieved. SHA-256 values: vocab `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`; tokenizer config `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15`; tokenizer code `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18`; chat encoder `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`. The tokenizer reported vocab size 248,320; on a 71-byte sample, 16 Qwen tokens aligned across 71 byte-overlap segments with exact byte coverage.
- These tokenizer tests use Vincent's byte-level fallback (`merges=[]`) because the actual checkpoint-owned Vincent merge artifact is in the unavailable private bundle. They validate cross-tokenizer byte-span alignment, not the final trained-vocabulary or control-token mapping. Qwen/DeepSeek control tokens remain deliberately outside this content-byte alignment and require explicit protocol mapping.

### CI governance repair

The separate notebook review workflow was failing on ordinary Python source changes because its path filter included every `**/*.py` and `**/*.ipynb`, while the job required a notebook digest trailer. It also attempted to hash a private `Vincent_V9B_R1.zip` that is absent from this checkout. The path scope now targets the intended immutable CPU notebooks, protected MCP inputs, the archive if present, and its own workflow. Workflow-only changes run a path-scope self-check. Archive integrity is skipped only when the private archive is absent; when present, the checksum and regression test still run.

- [Review workflow run 51758233049](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758233049): SUCCESS; workflow path-scope self-check and authorization/executor regression passed. Archive check was skipped because the private archive is absent.
- The failed pre-fix workflow runs remain failures in history; they are not relabelled as passes.

### Remaining hard boundary

The two in-memory candidate objects are not saved native banks. The exact parent manifest content and three V9B ZIP parts are not present in the current Library, and the connected Databricks token lacks checkpoint-file permission. Existing DeepSeek bank mappings, the actual Vincent merge artifact, real paired baseline/student activations, and checkpoint locations therefore remain unavailable. Do not replace the existing DeepSeek peer, persist a 28th bank, or promote either candidate until those inputs and scientific gates are satisfied.


## Final workflow state and branch protection

- [Unified continuous research run 51758313103](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758313103) completed SUCCESS at the same code head. Contracts, offline coding isolation/admission/output/publication/receipt passed. Native continuation admission, live Inferaft verification, live claim/cycle/propose/test/publish were skipped. No native checkpoint workflow ran.
- [Compiled artifact cache CPU contracts 51758312984](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758312984) completed SUCCESS.
- [Selective ingestion PR check 51758313033](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758313033) completed SUCCESS; the push check 51758305854 also passed.
- PRs [#120](https://github.com/ahmednabeelshah/vincent-ai/pull/120), [#121](https://github.com/ahmednabeelshah/vincent-ai/pull/121) and [#123](https://github.com/ahmednabeelshah/vincent-ai/pull/123) remain draft/open. No merge, deployment, checkpoint mutation or promotion was performed.
- Machine-readable candidate inventory: `docs/research_intelligence/NATIVE_BANK_CANDIDATE_INVENTORY_20261225.json`.


## Exact V9B custody blocker and minimum owner action

The private release metadata is readable, but the bundle bytes are not. Release: `ahmednabeelshah/vincent-checkpoints`, tag `v9b-bea9feceb327-4224272fc253c015191cfbe4`. The immutable parent manifest is `native_sampled_recovery_v9b/provenance_manifest.json`, SHA-256 `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`. The checkpoint's original verified files total 839,101,658 bytes.

GitHub release metadata exposes these six assets:

| Asset | Bytes | SHA-256 |
|---|---:|---|
| `v9b-bundle.json` | 3,654 | `4224272fc253c015191cfbe4066bd157938ea57f4fb5ed4fe734990582cc8207` |
| `v9b-part-000.bin` | 209,715,200 | `fb8d3b773dc8a7ed0026601a4a9c9fae31ef07edde8aa2ee1c4789bb785fa6a2` |
| `v9b-part-001.bin` | 209,715,200 | `676b60c924965e7bb88e85d65b64754850b33994044c936a331f064fe528919a` |
| `v9b-part-002.bin` | 209,715,200 | `4a25574d040d7be0cf95576118e1dc9aecf88a08885c2dd3181e18705b2317bb` |
| `v9b-part-003.bin` | 209,715,200 | `ee67f10e720b7c1fd3934bcda9a9ead6e2ae68566bdc55e983c5aca1c88a95f1` |
| `v9b-part-004.bin` | 33,385,262 | `d933b6f7e86a3f4ab252555f2d9facbeca652e5bb479b0fbbc1577abdacd35ab` |

The current Library listing contains eight files and only one archive, `Handoff.zip` (70,952,003 bytes); it contains academic Package/Claude archives, not the V9B bundle. None of the six release assets is present. The Databricks checkpoint authorization diagnostic confirms the connected token lacks checkpoint-file permission. Direct asset retrieval did not return bundle bytes. No alternate connector or permission boundary was bypassed.

**Minimum owner action:** restore visibility of these six existing Library assets, or reauthorize the existing Databricks MCP connector for read-only checkpoint-file access. No repackaging, new checkpoint, manual reconstruction, or permission bypass is needed. Once readable, use the existing `bridge/private_v9b_bundle.py unpack` verifier; it validates the immutable manifest, shard hashes, tokenizer/config/index, protected corpus pins, receipt and completion marker before any candidate is attached. No write to the original checkpoint is authorized by this recovery step.


## Actual-weight adapter smoke test (2026-12-25 UTC)

[Run 51759073182](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759073182) loaded the real extracted DeepSeek and Qwen candidate tensors into the production `HeterogeneousPeerBranch(kind="swiglu_expert_paired")`, computed source expert outputs with those weights, fitted deterministic synthetic input/output bridges, ran the branch, then zeroed the expert weights as a control. Both outputs were finite and measurably changed when the imported weights were enabled:

| Candidate | L2 contribution vs zeroed expert | Output SHA-256 | INT8 relative L2 quantization error (gate / up / down) |
|---|---:|---|---|
| DeepSeek 1214 | 0.51175636 | `6a7465935ef5a5fdbc23fcd9e9baca1798bf54d4c63dc8f6db4febd23b1967c8` | 0.00915 / 0.00916 / 0.00824 |
| Qwen4 | 0.28994787 | `0fb37ab299af506902d875763ca04ead33ee6ef303606ee8623bb020cf62096e` | 0.01149 / 0.01056 / 0.00841 |

Both were exercised with a small `d_model=16` fixture and synthetic paired activations. The source expert weights were real; the Vincent-side activation pairs were not. Held-out output cosine was only 0.286 for DeepSeek and 0.432 for Qwen4 (input cosine 0.720 and 0.730 respectively). This is a successful mechanical adapter/contribution smoke test, **not** an accepted calibration, not full native model integration, and not an intelligence result. The low held-out output alignment is evidence that the tiny synthetic calibration is inadequate; it must not be hidden or promoted. Real parent/student activations and representative evaluation data are required.

The full per-branch quantization, calibration and output receipts are in `docs/research_intelligence/NATIVE_BANK_CANDIDATE_INVENTORY_20261225.json`.


## Latest implementation CI and unified workflow

- [Selective ingestion push run 51759073182](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759073182) and [PR run 51759078634](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759078634) both completed SUCCESS at code head `5655d43f47a15728ab86529c6d0c135decd7851e`. They passed all 23 CPU tests, compileall, actual pinned model range extraction, tokenizer byte alignment, real-weight paired adapter load, and measurable output-vs-zeroed-expert checks.
- [Compiled artifact cache CPU run 51759078667](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759078667) completed SUCCESS.
- [Unified workflow 51759078633](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51759078633) completed SUCCESS for contracts and offline coding checks. Native continuation admission, live Inferaft, live claim/cycle/propose/test/publish were skipped. No native checkpoint workflow ran.
- Notebook review gate [51758233049](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51758233049) completed SUCCESS; it skipped the absent private archive and passed the workflow-scope self-check and authorization/executor regression.
- Implementation commit: `5655d43f47a15728ab86529c6d0c135decd7851e`. Implementation code/test head: `5655d43f47a15728ab86529c6d0c135decd7851e`; later report and handoff commits are in the same draft branch history. PRs #120, #121 and #123 remain draft/open; no merge.
