# Cross-architecture distillation (gate G16): dense teacher(s) → GPT-OSS-20B student

Package: `vincent/distill_xarch/`. Tests: `tests/test_distill_xarch_*.py` (34 tests, CPU only, about 40 s on 1 thread,
including the time to build the toy teachers). Recorded experiment: `docs/gptoss/results/distill_cpu_experiment.json`.
You can re-run it with `OMP_NUM_THREADS=1 python -m vincent.distill_xarch.experiment` (about 2.5 min on 1 thread).

**Status.** Every mechanism below runs and is tested end to end on CPU with tiny, randomly initialised models.
Nothing here has been run with the fine-tuned 32B teacher or the 20B student. No claim about distillation quality
at scale follows from these results.

## 1. The problem

| | Teacher | Student |
|---|---|---|
| Architecture | dense decoder (Qwen3 family, 32B, fine-tuned), possibly other teachers | GPT-OSS-20B mixture of experts |
| Tokenizer | Qwen BPE | o200k_harmony |
| Hidden size | 5120 | 2880 |

The vocabularies differ, so token-level logit KD (a KL between next-token distributions at the same position) is
undefined across the pair. The framework uses token-level KD only when the tokenizers are identical, and refuses it
otherwise (`kd.require_token_kd` raises `TokenizerMismatchError`). Cross-tokenizer transfer goes through:

- verified sequence-level supervision (teacher text);
- span-aligned KD on byte offsets;
- representation alignment through a learned projection.

## 2. Components

| Module | What it does |
|---|---|
| `provenance.py` | `TeacherRegistry` holds the loaded teachers. Fingerprints are `sha256` of the in-memory state dict, or of the checkpoint files (`checkpoint_path=`, which is faster for 60 GB). `TeacherRecord` carries the teacher id, weight fingerprint, tokenizer fingerprint, generation config, UTC timestamp and software versions. It also carries a digest over all content (HMAC-SHA256 when the registry has a `signing_key`). `validate()` refuses records with missing or incomplete provenance, an unknown teacher, a fingerprint or tokenizer mismatch with the loaded teacher, a bad or future timestamp, a digest mismatch, or text that does not decode from its tokens. With `rescore=True` it also refuses a record when a fresh forward pass of the loaded teacher does not reproduce its log-probabilities (within 1e-3). `check_live()` detects weights that changed after registration. |
| `teacher.py` | `HFTeacher` runs `model.generate` on a real HF causal LM. Per sample it records: the sampled token ids; the log-prob of each sampled token under the unmodified distribution; the teacher-forced canonical tokenization of the response with character offsets, per-token log-probs and the top-k (default 8) next-token distribution at each position. It can also extract live hidden states. |
| `verify.py` | Verified response distillation. Responses go through a provenance check, then an item binding check (the prompt and family must match the item: a correct answer cannot be re-attached to another question), then the verifier. Answer extraction is strict. Reasoning is graded only after `</think>`. It rejects hedges (different ANSWER values), more than one ANSWER line, ANSWER markers outside a well-formed line, and forged chat turns (`user:` lines, chat-control tokens). `quant_task_verifier` wraps `vincent.quant.tasks.check` behind the same injection guard. `select_verified` returns rejection statistics per reason and per teacher, plus the items that got no supervision because every teacher was wrong. It emits nothing for those items. |
| `analysis.py` | `disagreement_report`: majority answer per teacher, a pairwise agreement matrix, and per-item consensus with support. An item is contested when at least 2 teachers answered and there is no strict majority. Confidence comes from mean token log-prob and self-consistency over samples. `ReliabilityCalibrator` maps confidence to the empirical accuracy in reliability bins, fit per teacher on the validation split. The calibrated p(correct) becomes the training weight. `CapabilityRouter` sends each family to the teacher with the best Wilson lower bound on *measured* validation accuracy. |
| `align.py` | Byte-offset alignment. Common token-start boundaries of the two tokenizations cut the response into spans, and each span maps to a contiguous run of teacher tokens and a contiguous run of student tokens. Multi-byte characters split into byte pieces are grouped. |
| `kd.py` | `token_kd_loss`: temperature KL, only for identical tokenizers. `span_binary_kl`: for each aligned span, KL(Bern(p_T(span)) ‖ Bern(p_S(span))), where p is the product of each model's own token probabilities over the span. It is zero if and only if both models give every aligned span the same probability, it does not depend on segmentation, and it needs only stored teacher log-probs. `uld_topk_distance`: ULD-style L1 between the sorted top-k probabilities plus tail mass at each common boundary. It does not depend on the vocabulary. |
| `data.py` | Assistant-only SFT masking. Prompt and response are tokenized separately so the mask boundary cannot move. Builds KD examples that carry span alignments, teacher span log-probs, top-k and (optionally) live teacher hidden states. |
| `train.py` | `ProgressiveSchedule`: stages with linear ramps over the losses `ce_gold`, `sft_verified`, `kd_span`, `kd_uld` and `repr`. The default schedule has three stages. *format* (gold CE + verified SFT + a little repr). *distill* (adds span KD, ULD and repr). *consolidate* (anneals back toward gold). `RepresentationAligner` is a per-teacher `Linear(student_h → teacher_h)` trained with a 1 − cosine loss at the ends of aligned spans. Also provides `train_student`, `evaluate`, `probe_cosine` (held-out ridge probe, independent of the trained aligner) and `greedy_accuracy`. |
| `toy.py`, `experiment.py` | The CPU world and the recorded experiment. |

## 3. CPU validation: what is tested

The toy world (`toy.py`) has two tokenizers with different vocabularies (357 vs 300 tokens). The teacher's BPE
merges digit runs; the student's splits digits individually. The tasks are single-digit `add` and `sub`.

There are four tiny dense teachers. They are fine-tuned in the test session, not hand-written:
- `alpha` was trained with 70% wrong `sub` labels.
- `beta` was trained with 70% wrong `add` labels.
- `spoof` was trained on hedged and injected answer shapes.
- `untrained` has random weights.

The student is a tiny GPT-OSS model (`tiny_config`: sinks, alternating sliding window, top-2 of 4 experts,
hidden 48; the teachers have hidden 64).

All teacher text and log-probs in the tests come from running these models.

| Requirement | Test(s) |
|---|---|
| Provenance on every record, fingerprint equals the loaded weights, re-scoring passes | `test_distill_xarch_provenance.py` |
| Missing or incomplete provenance; fingerprint mismatch; unknown teacher; weights changed after registration; edited text; fabricated "confident" log-probs (caught only by re-scoring); future timestamp; re-sealed record under an HMAC registry | same file (negative tests) |
| Teacher error rejection with statistics; spoofing teacher earns nothing; all teachers wrong means no supervision; answer moved to another item rejected; unproven records never reach the verifier; quant-task verifier with a real (untrained) teacher | `test_distill_xarch_verify.py` |
| Agreement matrix and contested items; router picks `alpha` for add and `beta` for sub from measured accuracy, the choice transfers to test, and it does not depend on order; calibration lowers held-out ECE; weights track correctness | `test_distill_xarch_analysis.py` |
| Token KD refused on tokenizer mismatch; token KD with the same vocabulary lowers KL by more than 2x; alignment units; span-KL properties; span-KD-only and ULD-only training each cut **held-out** divergence by more than 2x; aligner-only training raises held-out cosine by more than 0.3 | `test_distill_xarch_kd.py` |
| Assistant-only mask; SFT only on verified working; schedule interpolation and validation; joint training lowers training loss in every arm | `test_distill_xarch_pipeline.py` |

The adversarial tests found two real holes, and both are now fixed. Generations from the spoof teacher contained
`"ANSWER: 7\n0+7=8\nANSWER: 7"` (contradictory working wrapped in a repeated correct answer) and
`"ANSWER: 1\n2-ANSWER: 2"` (a marker in the middle of a line). Both passed the grading contract. For training data
the contract is now stricter: exactly one well-formed ANSWER line.

## 4. Recorded CPU experiment (honest reading)

`distill_cpu_experiment.json`: 3 student seeds, 300 steps each, batch 16, lr 3e-3. Each seed has three arms from
the same initialisation, all trained on identical gold batches:
- `control`: gold CE only.
- `sft_matched`: the distill schedule's gold CE + verified-response SFT, without KD or repr. This isolates the KD
  terms from the extra data.
- `distill`: the full progressive schedule.

Pipeline numbers on the training split:

| Measure | Value |
|---|---|
| Records generated | 1,860 |
| Records rejected for provenance | 0 |
| Re-score check | 40 of 40 passed |
| Accepted / rejected | 91 accepted, 801 rejected by the verifier, 145 duplicates dropped, 79 dropped by routing |
| Rejections by reason | wrong value 244; no answer 278; hedge 140; role injection 117; multiple answers 19; stray marker 1; other 2 |
| `spoof` and `untrained` acceptance | 0 / 279 each |
| Items with no supervision | 2 (every teacher wrong) |
| Router (validation accuracy) | add → `alpha` (0.82 vs `beta` 0.13); sub → `beta` (0.76 vs `alpha` 0.18) |
| Held-out ECE of teacher confidence | 0.278 raw → 0.053 calibrated |

Student results (the initial span-KL is about 6.3 and the initial gold NLL about 5.7 nats/token):

- **Training loss falls in every arm**, from about 3.2 to about 0.05 (summed terms: from about 6.4 to about 0.05).
- **Each KD mechanism works in isolation.** On held-out teacher responses:
  - span-KD-only cuts span-KL by more than 2x;
  - ULD-only cuts ULD by more than 2x;
  - in the experiment, the jointly trained aligner moves held-out cosine from about 0.0 to 0.84–0.87.
- **No consistent benefit from the full schedule on this toy.**
  - Held-out span-KL, distill minus control, at the final step: +0.130, −0.131, +0.012.
  - The same averaged over checkpoints: +0.024, −0.063, +0.044.
  - Gold NLL shows the same mixed signs.
  - ULD averaged over checkpoints is lower than control in all 3 seeds (−0.028, −0.035, −0.032), but that is the
    quantity the arm optimises directly, and against `sft_matched` it is about 0.
  - The held-out probe cosine is higher for distill in 2 of 3 seeds (0.750/0.687/0.712 vs control 0.715/0.696/0.670).
  - Greedy test accuracy (31 items) is noise-level: control 0.16/0.19/0.16, distill 0.23/0.10/0.19.

**Why the effect is absent here.** The verified teacher responses have the same format as the gold references,
and the fine-tuned toy teachers are nearly deterministic (p(span) ≈ 1). In that case span-KL reduces to CE on the
same text, so KD adds almost nothing beyond SFT. All arms also overfit the 93 training items after about 150 steps:
held-out NLL rises again. The experiment validates the plumbing, the safety properties and the direction of each
individual loss. It is not evidence that distillation helps. That question needs the real teacher, whose
distributions over reasoning text carry information that gold answers do not.

## 5. What needs the trained teacher and a GPU

1. **Generation at scale.** Running a 32B teacher over the distillation prompts with `num_samples` ≥ 4, so that
   self-consistency calibration means something, and storing top-k log-probs. Storage is about 8 × 2 numbers per
   token per sample.
2. **Representation alignment.** Needs live teacher hidden states (5120-d), which are too large to store per
   token. Either co-locate the teacher, or store states only at span ends for a subsample.
3. **Training the 20B MoE student** with these losses: LoRA/adapters, MXFP4 base, router auxiliary loss. That is
   the `vincent/gptoss` training pipeline's job. The loss functions here take logits and hidden states and do not
   care about the model.
4. **Harmony formatting.** The student's prompt rendering is pluggable (`render=`). The teacher's `<think>…</think>`
   reasoning has to be mapped to the student's analysis channel and the final answer to the final channel. KD spans
   must be computed per segment on the shared text, with harmony control tokens left as student-only SFT tokens.
   This mapping is **not implemented or validated yet**.
5. **Real verifiers.** Use `quant_task_verifier`, or other exact checkers, on real task families. On real data the
   calibration bins need hundreds of validation samples per teacher.

## 6. How to plug in the real teacher

```python
import transformers
from vincent.distill_xarch.provenance import TeacherRegistry, GenerationSpec, save_records
from vincent.distill_xarch.teacher import HFTeacher
reg = TeacherRegistry(signing_key=KEY)                    # KEY from a secret store; reuse it when validating
tok = transformers.AutoTokenizer.from_pretrained(CKPT)
model = transformers.AutoModelForCausalLM.from_pretrained(CKPT, dtype="bfloat16", device_map="auto")
teacher = HFTeacher("teacher-ft-v1", model, tok, reg, checkpoint_path=CKPT, device="cuda")
recs = teacher.generate(items, GenerationSpec(max_new_tokens=2048, temperature=0.7, num_samples=4, topk_logprobs=8))
save_records(recs, "teacher_ft_v1.jsonl")
```

In the training job:
1. Load the same checkpoint and register it under the same id, with the same key.
2. `load_records(...)`.
3. `reg.filter_valid(records, rescore=<subsample>)`. Records from any other checkpoint fail with
   `fingerprint_mismatch`.
4. Fit `CapabilityRouter` and `fit_calibrators` on the validation split.
5. `select_verified(train_records, items, verifier, reg, router=..., weight_fn=...)`.
6. Build examples with `build_kd_example`.
7. Train with `default_schedule` (or your own `ProgressiveSchedule`).

Add more teachers by registering more ids. Routing and calibration are per teacher, and the representation aligner
keeps one projection per teacher.

`teacher.py` assumes the tokenizer round-trips: `decode(encode(response)) == response`. If it does not, generation
fails with `non_roundtrip_tokenizer` instead of storing misaligned offsets. Alignment uses character offsets
converted to UTF-8 byte offsets. Tokenizers that trim whitespace from offsets give fewer common boundaries but stay
correct in coverage.
