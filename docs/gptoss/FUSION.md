# Vincent Fusion: integrating a dense 32B Qwen3-family model with the GPT-OSS-20B MoE

Status: **small-scale CPU feasibility prototypes only.** All results below come from
tiny, randomly initialised models (0.23M to 0.63M parameters) trained for a few hundred
steps on synthetic tasks, on CPU (`OMP_NUM_THREADS=1`). They are not full-scale results
and not GPU results. Full-scale requirements in section 6 are analytic estimates, not
measurements.

Code: `vincent/fusion/`. Tests: `tests/test_fusion_*.py` (58 tests, about 20 s on CPU).
Measured data: `docs/gptoss/results/fusion_cpu_experiments.json`, produced by
`python -m vincent.fusion.experiments` (`run_cpu_experiments()`, 382 s on CPU).

## 1. What "fusion" means here

Fusion builds **one network** (`FusedModel`, a single `nn.Module` with one state dict and
one checkpoint) whose forward pass mixes computation from both architectures. Both sides
are trained jointly by backpropagation. It is **not** output routing, voting or
ensembling. An oracle-routed ensemble appears only as a reference baseline.

The fused model's input and output space belongs to the *receiver*: its tokenizer and LM
head. In every experiment the receiver is the GPT-OSS-architecture model (MoE) and the
donor is the Qwen3-architecture model (dense). The API supports either direction and any
number of donors (tested with two donors of different families).

| Mechanism | Module | Identity at init |
|---|---|---|
| Gated additive bridge | `GatedAdditiveBridge`: the donor state of the last causally visible donor token goes through RMSNorm, then a linear projection, then `tanh(gate)` into the receiver residual | gate = 0, `torch.equal` with the receiver |
| Gated cross-attention bridge | `GatedCrossAttentionBridge`: receiver queries, donor keys/values, character-offset causal mask | gate = 0, exact |
| Expert transplantation | `TransplantedMoE`: donor dense MLP blocks (with the donor's post-attention RMSNorm) become extra experts behind in/out projections. `gated` mode adds a separate router head plus a zero output gate. `joint_topk` mode extends the router matrix with new rows (zero weights, bias -30) so the original top-k is unchanged | exact output and identical routing indices/weights (tested) |
| Layer interleaving | `InterleavedBlock`: a donor decoder block runs in its own norm, QK-norm and RoPE scheme on receiver positions, between `P_in`/`P_out`, through a zero residual gate | exact |

**Cross-tokenizer alignment** (`tokenization.causal_alignment`): receiver token `i`, whose
text ends at character `e_i`, may read only donor tokens whose text ends at or before
`e_i`. This keeps the fused model causal across different segmentations. A test confirms
that changing text after `e_i` leaves the fused logits at `i` bit-identical.

## 2. Compatibility analyzer: why averaging across these models is rejected

`compat.analyze_compatibility(a, b)` compares architecture descriptors from the
`ModelAdapter`s, tokenizer content hashes and the full state-dict shape signatures. It
returns a verdict per method. Weight-space methods (`weight_averaging`,
`task_arithmetic`, `permutation_aligned_merge`) need **every** check to pass.
`average_state_dicts`, `task_arithmetic` and `merge_members` raise
`IncompatibleMergeError` otherwise, with the reasons attached.

Full-scale verdict (`compat.analyze_full_scale()`). Exact shapes come from meta-device
instantiation, so no memory is allocated. GPT-OSS uses the vendored pinned config; the
dense side uses its published hyper-parameters.

| Check | Dense (Qwen3-family 32B) | MoE (GPT-OSS-20B) |
|---|---|---|
| parameters | 32,762,123,264 | 20,914,757,184 |
| hidden size / layers | 5120 / 64 | 2880 / 24 |
| heads (q / kv / head_dim) | 64 / 8 / 128 | 64 / 8 / 64 |
| MLP | dense SwiGLU, intermediate 25600 | 32 experts, top-4, softmax over top-k, clamped SwiGLU (7.0), expert biases |
| normalisation | RMSNorm + QK-norm | RMSNorm, no QK-norm |
| positions | RoPE, theta 1e6 | YaRN RoPE, theta 1.5e5 |
| attention | full, no sinks | attention sinks, alternating sliding (128) / full |
| tokenizer | 151,936 entries | 201,088 entries |
| state dict | 707 tensors | 411 tensors; 147 shared names, **0** with identical shape |

Result: weight averaging, task arithmetic and permutation-aligned merging are all
**refused**. Bridges, expert transplantation and layer interleaving (learned projections
5120 <-> 2880) are **allowed**. The reasons:

* **No one-to-one parameter correspondence.** Not a single tensor name has the same
  shape on both sides, so averaging is undefined, not merely lossy.
* **Different tokenizers.** Embedding row `k` names different strings in each
  vocabulary, so averaging embeddings or LM heads mixes unrelated tokens.
* **Different coordinate systems.** Even with matching widths, the hidden coordinates are
  produced by different norms (QK-norm vs none), positional encodings (RoPE 1e6 vs YaRN)
  and attention variants (sinks, sliding windows). Averaged weights would compute neither
  model's function. Permutation alignment only removes symmetries *within* one
  architecture and cannot map between two.
* **Different computation graphs.** A dense MLP has no counterpart to a 32-way router,
  and 64 layers have no counterpart to 24.

Weight-space alignment is offered only for compatible pairs: same family, shapes,
tokenizer hash, norm and positional scheme, for example two GPT-OSS fine-tunes.
`align_moe_experts` matches experts per layer, carrying their router rows, by Hungarian
assignment on weight correlation, then matches hidden units inside each expert (gate/up
column pairs plus down rows). `align_dense_mlp_neurons` does the same for dense SwiGLU
units. Tests show that random expert re-indexing is function-preserving and is recovered
exactly, including with unit permutations and 1e-4 noise. Task arithmetic additionally
requires an established common base (`common_base=True`).

Honest note on the weight-space experiment: two fine-tunes of the reversal specialist,
one with its experts randomly re-indexed, gave 100% reversal accuracy for naive
averaging, aligned averaging and aligned task arithmetic alike. The task is already
saturated and is apparently solved mainly by attention, so this experiment does **not**
discriminate between naive and aligned merging. Exact recovery of the permutation is
demonstrated by the unit tests, not by this experiment.

## 3. Hidden-state alignment

`alignment.align_models` pairs the two models' states at positions where both
tokenizations end at the same character (2,400 pairs on 300 shared texts). For every
layer pair it computes linear CKA and the held-out R² of ridge least squares in both
directions. It then picks a monotone layer correspondence by dynamic programming (the
DP is verified against brute force in tests) and fits linear and MLP projections for the
chosen pairs. The linear maps can initialise bridge and transplant projections
(`FusedModel.init_from_alignment`). Initialisation still leaves the fused model exactly
equal to the receiver, because the gates are zero.

Measured on the two trained tiny specialists (rows: MoE layers 0-1; columns: dense layers 0-3):

* CKA is very low everywhere: 0.019 to 0.043. Held-out linear R² is 0.09 to 0.20 for
  donor to receiver and 0.07 to 0.36 for receiver to donor.
* DP matching picks donor layer 0 for both receiver layers. An MLP projection overfits
  (train R² 0.65 vs held-out 0.22 / 0.07).
* Interpretation: two independently trained models on different tasks share little
  linearly decodable structure. Similarity-based layer matching chose the *least
  processed* donor layer, which is not the layer that carries the useful capability.
  The experiments therefore also bridge the donor's top layer into the receiver's top
  layer (`build_variants`). At full scale, layer choice should be driven by
  task-relevant probes, not by CKA alone.

## 4. Controlled CPU experiment

Setup (all numbers from the JSON):

* **Dense specialist (tiny Qwen3):** 4 layers, hidden 96, 337,632 parameters,
  character-level tokenizer. Trained 450 steps on `add`: digit-wise
  `(a_i + b_i) mod 10` of two 2-digit numbers, for example `M47+38=75`.
* **MoE specialist (tiny GPT-OSS):** 2 layers, hidden 64, 8 experts top-2, sinks,
  sliding/full, YaRN, 233,048 parameters. Tokenizer merges operators with digits
  (`M4|7|+3|8=|7|5`). Trained 300 steps on `rev`: reverse 4 letters, `Rabcd|dcba`.
* **Before fusion (held-out, 300 examples each):** the dense model scores 100% on add
  and 0% on rev; the MoE model scores 0% on add and 100% on rev.
* **Joint training:** 300 steps with one 32-example sub-batch per capability per step.
  Source parameters use LR 1e-3 and new fusion parameters 1e-2. Gradient clip 1.0.
  Separate per-capability gradients every 10 steps (every step for PCGrad).
* **Metric:** exact match over answer tokens under teacher forcing, which equals greedy
  exact match.

### 4.1 Results (held-out accuracy after joint training)

| Model | add | rev | Params | Fwd FLOPs (8 ex.) | Notes |
|---|---|---|---|---|---|
| **Fused: additive bridge** | **1.000** | **1.000** | 589,595 (2.53x receiver) | 70.6M (5.46x receiver) | donor's own head on add afterwards: 1.000 |
| Fused: additive bridge + PCGrad | 1.000 | 1.000 | same | same | 99 of 300 steps projected |
| Fused: additive bridge + gate L2 | 1.000 | 1.000 | same | same | smaller gates (max 0.12 vs 0.21) |
| Fused: additive bridge, sources frozen | 0.997 | 1.000 | 18,915 trainable | same | add loss 2.54: argmax right, badly calibrated |
| Fused: cross-attention bridge | 0.143 | 1.000 | 632,603 | 78.1M (6.04x) | still improving at step 300 |
| Fused: expert transplant (gated) | 0.023 | 1.000 | 504,670 | 56.2M (4.35x) | close to the receiver-alone result |
| Fused: layer interleave | 0.010 | 1.000 | 424,314 | 44.0M (3.40x) | no gain |
| Baseline: MoE alone, multitask, LR 1e-3 / 3e-3 | 0.007 / 0.027 | 1.000 | 233,048 | 12.9M | same 300 steps |
| Baseline: dense alone, multitask | 1.000 | 1.000 | 337,632 | 54.7M | same 300 steps |
| Baseline: param-matched MoE from scratch (5 layers) | 1.000 | 1.000 | 571,964 | 31.5M | 1,050 steps (= pretraining + joint budget) |
| Reference only: oracle-routed ensemble | 1.000 | 1.000 | 570,680 | n/a | not fusion; uses task tags |

What this shows, and what it does not:

* **Genuine capability transfer through a single network.** With the additive bridge,
  the MoE receiver's own LM head and tokenizer solve held-out add at 100%, a task the
  receiver alone does not learn in the same 300 steps (0.7% to 2.7%). Reversal is
  retained at 100%. The donor's own capability is retained too: its head still scores
  100% on add after joint training.
* **Fusion does not beat the strong unfused controls.** The dense model alone,
  fine-tuned on both tasks, reaches 100%/100% in the same 300 steps with fewer FLOPs.
  A parameter-matched MoE trained from scratch for the same total step budget also
  reaches 100%/100% at 45% of the fused model's forward FLOPs. On this toy problem
  fusion is a working mechanism, not an efficiency win.
* **Only the bridge transfers capability at this budget.** Transplanted MLPs and
  interleaved blocks reuse donor weights on *receiver* tokens. They never see the
  donor's own attention-based computation over its own tokenization, so they carry
  almost none of the skill. Cross-attention learns more slowly than the additive bridge
  (add loss 10.5 to 1.64, still falling at step 300).
* **Freezing the sources** (training only the 18,915 new parameters) gets the argmax
  right (99.7%) but leaves the frozen receiver head poorly calibrated (answer loss 2.54
  vs 0.03). It also shows the strongest gradient conflict (section 4.2).

### 4.2 Stability, gradient flow, interference

* **Stability:** 0 non-finite steps in every run. Maximum pre-clip gradient norm was
  23.5 for the bridge (33.4 for transplant), driven by the receiver's initial loss of
  10.5 on the unfamiliar task. The add probe loss for the bridge went
  10.52 -> 1.31 -> 0.35 -> 0.10 -> 0.05 -> 0.035 -> 0.031.
* **Gradient flow to both sides:** maximum per-group gradient norms in the bridge run
  were receiver 18.5, donor 6.5 and fusion 17.3. At init the donor's gradient is exactly
  zero, because `tanh(0) = 0` blocks it, and it opens once the gates move (tested). Final
  gate magnitudes were |tanh g| = 0.014 / 0.036 / 0.213; the top-layer bridge does most
  of the work.
* **Interference:** the cosine between add and rev gradients over the shared trainable
  parameters is near zero for full joint training (mean -0.011; 47% of sampled steps
  negative). With frozen sources it is strongly negative: mean -0.61, with 90% of steps
  conflicting, because both capabilities compete for the same few fusion parameters. The
  worst rise in rev probe loss during training was +0.004 for the bridge and +0.034 with
  frozen sources (accuracy stayed 100%). The `InterferenceMonitor` (thresholds: loss rise
  > max(0.05, 50%), accuracy drop > 5 points vs the MoE specialist) flagged **no**
  trained variant.
* **Mitigation:** PCGrad projected 99 of 300 steps and gave slightly lower final losses
  (add 0.027, rev 0.0006 vs 0.031 / 0.0009). Gate L2 kept the gates about 45% smaller at
  equal accuracy. With interference this low on the toy task, neither mitigation is
  shown to be *necessary*.
* **Adversarial gate drift:** forcing all bridge gates to 0.95 with untrained
  projections drops reversal from 100% to 0% (loss 0.003 -> 2.81). The monitor flags it
  (`any_interference: true`); with zero gates it reports no change.

### 4.3 Tokenizer-granularity stress case

The stress case gives the receiver a tokenizer with one token per two-digit string, so it
must emit both answer digits in a single step at `=`. The donor emits one digit per step.
Results:

* The additive bridge reaches only **9.3%** on add (receiver alone: 0.3%).
* A linear probe of the donor's state at `=` explains why. From layer 2 upward it decodes
  the first answer digit at 100%, but the second digit at chance (10% to 15%). Under the
  causal alignment that information does not yet exist on the donor side.

At full scale the two byte-level BPE vocabularies (151,936 vs 201,088 entries) segment
text differently, so the same limitation applies wherever one tokenizer merges what the
other emits in several steps.

### 4.4 Checkpoint and extensibility

* **Unified checkpoint** (`checkpoint.save_fused` / `load_fused`): one
  `fused.safetensors` file plus `manifest.json`. The manifest holds the format, fusion
  spec, member families/configs/tokenizers, source fingerprints, per-tensor
  shape/dtype/sha256, the file hash, projection tensor names and a self-hash. The
  trained bridge (96 tensors, 589,595 parameters, 2.39 MB) reloads **bit-exactly**
  (state dict and logits).
* **Refused on load:** edited spec, missing field, bad JSON, unknown format, tensor
  hash/shape mismatch, extra tensor, tampered weights, malformed spec, and a re-signed
  manifest with a changed architecture.
* **Extensibility:** a tiny Llama-family model fuses into the MoE receiver through all
  three mechanisms and is identical at init. A test registers a family that has no
  built-in adapter (Phi-3, with fused QKV and gate/up projections), fuses it, trains it
  jointly and round-trips the checkpoint. Another test fuses three members at once.

## 5. Feasibility-only vs demonstrated

Demonstrated at small scale on CPU:

* Single-module fusion of the two real architectures' *structures* (QK-norm/RoPE dense
  vs sinks/sliding/YaRN/top-k MoE), with exact identity at init.
* Causal cross-tokenizer alignment.
* Stable joint training with gradient flow to both sides.
* Capability transfer through an additive bridge, with retention of both sources.
* Interference measurement and mitigation hooks, bit-exact unified checkpoints, and
  correct refusal of weight-space merging.

Not demonstrated:

* Any benefit over strong unfused baselines.
* Behaviour at 32B/20B scale, with real pretrained representations, on natural data, or
  with long contexts.
* Incremental generation with two tokenizers. The donor must re-tokenize the growing
  text, and a BPE merge across the boundary can change its last tokens; this needs
  re-encoding of the trailing word plus donor KV-cache rollback. It is not implemented.
* MXFP4 expert weights inside the fused graph.
* Distributed training.

## 6. What full-scale fusion would need (analytic estimates)

Component sizes at full width (5120 <-> 2880):

| Component | Parameters | Relative |
|---|---|---|
| Additive bridge (RMSNorm + 5120->2880 linear + gate), per receiver layer | 14.75M | 24 layers: 354M = 1.7% of the MoE |
| Cross-attention bridge, per layer | 46.1M | 6 layers: 277M |
| Transplanted dense MLP (393.2M) + in/out projections (29.5M) | 422.7M per added expert | 17x one native GPT-OSS expert (24.9M); routed compute rises about 17x on tokens that pick it |
| Interleaved dense block (487.6M) + projections | 517M per block | |

Memory:

* **Inference (bridge fusion):** dense BF16 65.5 GB + MoE checkpoint 13.8 GB (MXFP4
  experts 10.15 GB + BF16 3.6 GB) + bridges 0.7 GB, about **80 GB of weights**, plus
  two KV caches. That means at least 2x 80 GB GPUs, or one 141 GB+ GPU.
* **Full joint training** (all of about 54B parameters trainable; BF16 weights and
  grads, FP32 master and Adam moments, 16 bytes/param): about **864 GB** before
  activations. That requires ZeRO-3/FSDP sharding over about 16x 80 GB GPUs, or offload,
  plus activation checkpointing.
* **Frozen sources, bridges trained** (354M trainable): optimizer state about 5.7 GB on
  top of about 80 GB of frozen weights. Backward through the MXFP4 experts needs
  dequantising kernels. This is the realistic first step; the CPU run shows it trades
  calibration and gradient conflict for cost.

Compute per token (2 x active non-embedding parameters):

* Forward: dense about 64 GFLOP, MoE about 7.2 GFLOP. A bridge-fused forward costs
  about 71 GFLOP, about **9.9x the MoE alone**. The CPU measurement for the same
  mechanism at toy width was 5.5x.
* Full joint training at about 3x forward is about 213 GFLOP/token, or 2.1e20 FLOP per
  1B tokens. At an assumed 40% utilisation of a 989 TFLOP/s BF16 accelerator, that is
  about 150 GPU-hours per 1B tokens.
* With a frozen donor (forward only through the dense model) it is about 86 GFLOP/token,
  about 60 GPU-hours per 1B tokens.

Data:

* Mixtures that exercise each source's distinctive capabilities, phrased so both
  tokenizations see the same text.
* Retention sets per source, so per-capability loss can be tracked (the
  `InterferenceMonitor` pattern).
* Task-relevant probes to choose bridged layer pairs (CKA alone chose poorly here).

How many tokens are needed is unknown and has to be measured. The toy needed about 19k
training sequences.

Decision criterion before investing at full scale: a fused model must beat (a) the
dense model alone fine-tuned on the same mixture and (b) the MoE alone fine-tuned on it,
at matched training compute, on held-out tasks. On the toy problem it matched (a) and
beat only (b).

## 7. Adding model families

`ModelAdapter` (in `vincent/fusion/adapters.py`) is the only interface the fused modules
use. It covers `hidden_size`, `layers`, `embedding`, `final_norm`, `lm_head`, `mlp`,
`post_attention_norm`, `is_moe`, `position_embeddings`, `layer_masks` / `mask_for`,
`rotary_module`, `layer_type`, `call_block`, `run` (manual stack with an `after_layer`
hook), `register_layer_hook`, `describe` (descriptor for the analyzer), `fingerprint`
and `build` (instantiate from a config at checkpoint load).

`HFDecoderAdapter` covers any Hugging Face decoder with the Llama-style layout.
Built-in families: `qwen3`, `gpt_oss`, `llama`, `mistral`. To add one:

```python
from vincent.fusion.adapters import HFDecoderAdapter, register_adapter

@register_adapter("phi3")
class Phi3Adapter(HFDecoderAdapter):
    model_types = ("phi3",)
    def describe(self, config):
        d = super().describe(config)
        d["mlp"] = {"kind": "dense_swiglu_fused_gate_up"}
        return d
```

Checklist for each new family:

1. **Register** the family and its HF `model_type`s.
2. **Verify the stack:** `adapter.run(model, ids)` must equal `model(ids).logits`
   bit-exactly (pattern in `tests/test_fusion_modules.py`).
3. **Describe it fully** in `describe`: norm variant, QK-norm, positional type/theta/
   scaling, attention variants (sinks, sliding window, local/global), MLP kind (dense,
   MoE expert count/top-k/router type), tokenizer. The analyzer's refusals are only as
   good as this descriptor.
4. **Override the special cases:** `embed` for embedding scaling, `layer_types` for
   per-layer attention patterns, `call_block` for non-standard block signatures, and
   `is_moe`, `mlp` and `post_attention_norm` for MoE or renamed modules.
5. **Add identity-at-init and checkpoint round-trip tests** (pattern in
   `tests/test_fusion_extensibility.py`).

Six further families and what each needs:

| Family | HF model_type | Adapter work |
|---|---|---|
| Phi-3 | `phi3` | registration only (tested); describe fused qkv/gate_up |
| Gemma 2/3 | `gemma2`, `gemma3_text` | `embed` multiplies by sqrt(hidden); describe (1+w) RMSNorm, pre/post norms, local/global layer_types, logit soft-capping in `head` |
| Mixtral | `mixtral` | `is_moe=True`; expert permutation alignment needs Mixtral parameter names; transplant target |
| Qwen2-MoE / Qwen3-MoE | `qwen2_moe`, `qwen3_moe` | `is_moe=True`; shared expert plus routed experts in `describe` |
| DeepSeek-V3 | `deepseek_v3` | MLA attention (latent KV) in `describe`; dense first layers then MoE; `layer_types`; transplant only on MoE layers |
| Granite / Falcon-family | `granite`, `falcon` | residual/embedding multipliers (`embed`, `call_block`); Falcon's parallel attention+MLP block needs a custom `call_block` |

`TransplantedMoE` currently assumes the GPT-OSS router/experts interface
(`router.weight/bias/top_k/num_experts`, `experts(x, idx, w)`). Transplanting into
another MoE family needs a small router/expert shim for that family. Bridges and
interleaving need no family-specific code.
