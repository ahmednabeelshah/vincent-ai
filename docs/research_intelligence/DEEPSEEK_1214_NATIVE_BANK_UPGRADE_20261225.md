# DeepSeek V4.1 Flash 1214 native-bank upgrade audit

Date: 2026-12-25 UTC  
Branch: `research/deepseek-1214-native-bank-audit-20261225`  
Audit base: `2fce7f2c24e9f4df8b9dbe31f8f06a87e4d227cf`  
Status: **BLOCKED before acquisition/import; no candidate or promotion**

## Executive finding

The public `main` tree does **not** contain an identifiable temporary DeepSeek V4.1 Flash native bank, a DeepSeek V4.1/1214 bank manifest entry, or a current neural-source inventory manifest. The current public code references `deepseek-v4.1-flash` only as the Inferaft external provider. The historical `handoff/deepseek-source-pack-20261215` manifest lists DeepSeek V3.1 and V3.2 as `weights_acquired: false` and `neural_integration: pending`; it does not identify a 1214 native bank. Therefore the requested replacement target cannot be bound to an exact peer ID, source revision, tensor set, or checkpoint location from available repository evidence.

This is not a safe point to guess a bank identity or mutate the 27-bank checkpoint. No source weights were downloaded, no checkpoint was read or written, no Batch 3 job was submitted or changed, and no bank was replaced.

## Official 1214 source verification

Official model: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214  
Resolved repository revision observed through Hugging Face model metadata: `1589ebaad349c28fa53ee02584ff0b48c1728522`  
Config file revision: `8108c1f`  
License: MIT; repository is public and not gated.  
Format: Safetensors, 48 weight shards.  
Reported parameter count: `763,205,315,794`.  
Reported total model-file size: `510,304,183,238` bytes (about 510.3 GB decimal).  
No weight files were acquired.

### Architecture and dimensions

The official `config.json` declares:

- Architecture/model type: `DeepseekV41ForCausalLM` / `deepseek_v41`.
- Text vocabulary: 129,280; hidden width: 5,120.
- 40 text layers; 64 attention heads; one KV head; head dimension 512.
- MoE intermediate width: 2,304.
- 384 routed experts, one shared expert, top-6 routed experts per token.
- Context length: 1,048,576 tokens.
- Dynamic FP8 quantization metadata, 32x32 weight blocks, `ue8m0` scales, FP4 expert storage.
- Vision configuration: 32 layers, hidden width 1,024, 16 heads.
- Engram conditional memory and DSpark next-token prediction components are also present in the text config.

The official inference implementation's `Expert` is a SwiGLU block with `w1: [2304, 5120]`, `w3: [2304, 5120]`, and `w2: [5120, 2304]`. A single routed expert therefore contains **35,389,440 scalar coefficients** before scale metadata. This is a shape-derived count, not an imported count.

### Tokenizer

The repository contains `tokenizer.json`, `tokenizer_config.json`, and the authoritative `encoding/encoding.py` implementation plus tests. The declared vocabulary is 129,280 with DeepSeek-specific BOS/EOS and multimodal/chat protocol tokens. Vincent's current `VincentNeutralTokenizer` is a separate lossless byte-level BPE tokenizer with its own special-token IDs. Replacing it with the DeepSeek tokenizer would require coordinated embedding, output-head, prompt-format, checkpoint and evaluation changes; a tokenizer swap is not part of a peer-expert transplant.

## Native integration compatibility

Current main source inspected:

- `vincent/neural_fusion/vincent_native/architecture.py`
- `vincent/neural_fusion/vincent_native/alignment_and_compression.py`
- `vincent/neural_fusion/vincent_native/tokenizer.py`
- `docs/AGENT_OPERATING_PROTOCOL.md`
- `docs/research/CPU_OPTIMIZATION_ROADMAP.md`
- `docs/research/INDEPENDENT_AI_VERDICTS.md`
- `AGENTS.md`, `HANDOFF.md`, and Issue #108.

The native architecture is model-neutral: it does not use an external source model as its backbone. Its `HeterogeneousPeerBranch` supports a `swiglu_expert` peer with generic `gate_proj.weight`, `up_proj.weight`, and `down_proj.weight` tensors and learned input/output bridges. Shape mapping for one DeepSeek expert is mechanically:

| DeepSeek inference tensor | Vincent peer tensor | Shape |
|---|---|---:|
| `w1.weight` | `gate_proj.weight` | [2304, 5120] |
| `w3.weight` | `up_proj.weight` | [2304, 5120] |
| `w2.weight` | `down_proj.weight` | [5120, 2304] |

This is a **candidate mapping only**, not an approved/imported mapping. The native peer loader currently stores per-channel INT8 or FP32 weights; it does not preserve DeepSeek's native FP4 block-scale representation. Its generic SwiGLU forward also does not currently reproduce the source's `swiglu_limit=10.0`, top-6 router weighting, 384-expert selection, or shared-expert path. The historical `PeerBlockBank` implementation and source manifest are not present on current `main`; do not treat historical branch code as current runtime support.

A tensor transplant without a functional bridge is not evidence of retained knowledge. Existing spectral bridge construction is a geometric basis initialization, not proof of functional alignment. The repository's own paired-anchor method requires paired source/student representations. Generating those representations for an internal DeepSeek layer would require a valid source execution path; downloading one isolated expert does not provide the preceding layers or the source activations. No such hidden-state dataset or authorized source execution receipt was found.

## Acquisition decision

Do not download the full 510.3 GB checkpoint. Selective extraction may be feasible only after the exact target bank and expert/layer IDs are established, and after the Safetensors index identifies the shard(s) containing those exact tensors. The tokenizer and source code are small metadata assets, but they do not unblock weight integration.

Before any tensor acquisition, the next candidate protocol must:

1. Recover the exact existing temporary-bank peer ID, revision, tensor mapping, parent checkpoint manifest and immutable storage location from authorized custody.
2. Verify the target bank's current tensor names, shapes, dtypes, checksums and original coefficient count without changing the parent.
3. Resolve the exact 1214 Safetensors index entries and shard IDs for the selected tensors; stream only those ranges or shards into a restrictive ephemeral candidate workspace.
4. Decode FP4 values with the matching block scales and verify source-to-decoded tensor hashes/shape/finite values. Do not silently substitute per-channel INT8 for exact source storage.
5. Add source-exact SwiGLU clipping and routing semantics or document and validate a bounded, explicit approximation.
6. Obtain paired source/student activations for bridge calibration, or prove an alternative alignment method on held-out functional tests. Random/SVD-only bridges do not satisfy this gate.
7. Build an isolated candidate overlay/checkpoint; compare against the unchanged current bank with matched prompts, seeds, data, compute, task accuracy, retention, interference, latency, RAM and CPU-hours.
8. Preserve all other 26 banks, original DeepSeek weights, immutable Databricks checkpoints and Batch 3. Require independent scientific acceptance and existing CAS promotion authorization before promotion.

## Evidence and status

| Item | Result |
|---|---|
| Official 1214 repo/license/config | Verified; MIT, public, ungated |
| Architecture/tokenizer metadata | Verified from official repository metadata/config |
| 1214 shard inventory | 48 shards; ~510.3 GB total |
| Existing temporary 1214 bank identity on current main | Not found |
| Current native model-source manifest | Not present on current main |
| Historical DeepSeek V3.1/V3.2 registry entries | Pending; weights not acquired |
| Tensor mapping | Candidate SwiGLU mapping identified; not yet verified against index |
| Source tensor acquisition | 0 tensors; 0 bytes |
| Imported tensors / coefficients | **0 / 0** |
| Candidate checkpoint | Not created |
| Tensor SHA-256 receipts | None; no source tensor bytes acquired |
| Existing checkpoint reads/writes | 0 / 0 |
| Batch 3 changes/submissions | 0 / 0 |
| Qwen or other-bank changes | 0 |
| Functional/interference/intelligence tests | Not run; no candidate/source activation path |
| CPU training benchmark | Not run; no candidate |

## Blockers requiring recovery from authorized custody

- Exact temporary DeepSeek bank ID, source model revision and tensor-to-peer manifest.
- Read access to the relevant existing checkpoint metadata/manifest and its immutable parent lineage. No checkpoint contents are copied into this repository.
- A zero-cost authorized method to produce source activations or a validated equivalent bridge target without a full 510.3 GB model acquisition.
- A reviewed FP4 decode/storage path and exact source semantics in the native peer runtime.
- The usual independent evaluation and candidate-promotion gates.

**Verdict:** do not replace or promote anything yet. The 1214 source is genuine and MIT-licensed, and one expert's mathematical tensor mapping is identifiable. The actual existing bank, compatible functional bridge, selective shard mapping and source activation evidence are not. Imported coefficient count remains zero. This is an evidence hold, not a rejection of DeepSeek 1214.
