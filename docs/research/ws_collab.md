# ws_collab: collaborative learning vs independently trained baselines

Code: `vincent/research/collab/` (common, online, specialists, gradients, correction, stats). Tests: `tests/test_ws_collab.py` (12, ~4 s).
Experiment: `experiments/ws_collab.py` -> `docs/results/ws_collab.json`. Setup: byte-level TinyLM peers (81k params; "large" 0.29M), 3 seeds, held-out disjoint test pairs (200/op), data-scarce (250 pairs/op) and data-rich (1481 pairs/op). Significance = Welch p<0.05 on seed means AND paired item-level bootstrap 95% CI excluding 0. Baselines get equal compute (same peers x steps; for the generalist an extra "eq_compute" arm with 4x steps = 3 specialists + 1 distillation run).

## Math
- DML: L_i = CE(p_i,y) + T^2 KL(p_j||p_i). Asym-DML tempers T=2 and ramps the peer weight with progress.
- ONE: shared block + m branches; gated ensemble teacher z_e = sum_k g_k z_k; L = sum_k CE(z_k) + CE(z_e) + T^2 KL(z_e||z_k).
- KDCL (min-logit): teacher logits taken from the ensemble member with the lowest CE, per example; students distil to it.
- Specialist->generalist: label-agreement multi-teacher KD (tau 0.3, T 1, +CE), weights from teacher agreement with the gold label (`algos.multi_teacher_kd_loss`).
- FedAvg trunk: every `period` steps trunk parameters of the 3 specialists are replaced by their mean (heads stay local).
- PCGrad: for conflicting task gradients (g_i.g_j<0), g_i <- g_i - (g_i.g_j/|g_j|^2) g_j. AND-mask: keep only coordinates whose gradient sign agrees across all sources (tau=1).
- Cross-verified correction: peers sample candidates, `distill.cross_verify` ranks by (verifier OK, peer log-likelihood agreement); selected set fine-tunes each peer; 3 rounds. Arms: collab/self x verifier/consensus selection vs plain SFT on the labeled set.

## Results (accuracy, mean over 3 seeds)
| Method | Baseline | Scarce | Rich | Verdict |
|---|---|---|---|---|
| DML | independent | .059 vs .085 | .147 vs .185 | not sig. (lower) |
| asym-DML T=2 | independent | .079 vs .085 | .178 vs .185 | null |
| KDCL min-logit (single) | independent | .074 vs .085 | .151 vs .185 | null (lower) |
| KDCL ensemble | indep. ensemble | .068 vs .097 | .165 vs .217 | worse (scarce, sig.) |
| ONE branch | independent | .088 vs .085 | .157 vs .185 | null |
| ONE gated ensemble | indep. ensemble | .100 vs .097 | .165 vs .217 | null |
| bidirectional large<->small | independent | small .055 vs .083; large .077 vs .128 | small .087 vs .133; large .235 vs .227 | null |
| specialist->generalist offline KD | eq-compute direct | .026 vs .042 | .050 vs .082 | null (lower) |
| specialist->generalist online KD | eq-compute direct | .032 vs .042 | .051 vs .082 | worse (rich, sig.) |
| same, vs equal-steps direct | direct 250 steps | .026/.032 vs .028 | .050/.051 vs .039 | null (bootstrap CI>0 but Welch p>.3) |
| FedAvg trunk (period 10) | independent specialists | .050 vs .051 | .054 vs .071 | null |
| PCGrad | mean grad | .023 vs .031 | .037 vs .033 | null |
| AND-mask | mean grad | .031 vs .031 | .042 vs .033 | null (p=.27) |
| Correction collab+verifier, round 3 | plain SFT | .111 vs .076 | not run | +.036, bootstrap CI [.019,.053], Welch p=.072: NOT significant by dual rule |
| Correction self+verifier | plain SFT | .081 vs .076 | not run | null |
| Correction consensus (collab/self) | plain SFT | .058/.072 vs .076 | not run | null/lower |

Per-round correction accuracy (scarce, mean): collab+verifier .071 -> .094 -> .102 -> .111; self+verifier .071 -> .083 -> .079 -> .081; plain SFT flat ~.07.

## Findings
- Nothing beat its equal-compute baseline under the dual significance rule. DML, KDCL, bidirectional KD and specialist KD are null or worse, consistent with the earlier finding that DML gives no benefit on tiny arithmetic LMs. KDCL ensembles (scarce) and online specialist KD at equal total compute (rich) were significantly worse.
- Only suggestive positive: verifier-filtered cross-model correction by collaborating peers, monotone over rounds and above self-correction (+.030, bootstrap CI excludes 0, Welch p=.12). Consistent with the prior note that label-agreement/verified signals help while logit mimicry does not. A hypothesis needing more seeds, not a finding.
- Gradient conflict between +,-,* is real but PCGrad/AND-mask did not change accuracy.

## Limitations
Absolute accuracies are low (<=24%): models are under-trained (250-400 steps), and n=3 seeds gives low power, so nulls mean "no detectable effect". Total CPU use was ~1100 s, above the 15-minute target. Tiny synthetic arithmetic with 81k-0.29M param models is not evidence about large-model intelligence; mechanics evidence only.

## GPU migration (Qwen3-32B)
Use same-tokenizer teachers (Qwen3 family) so logit-level KD (KDCL/ONE/DML) is well defined; across tokenizers only label/text-level methods (verified correction, label-agreement KD) transfer. Replace TinyLM with `HFLogits` (`vincent/training/hf.py`) plus QLoRA adapters per peer (`configs/*qwen3_32b_qlora.yaml`); FedAvg becomes adapter averaging; PCGrad acts on LoRA parameters. A 96 GB RTX PRO 6000 fits one 4-bit 32B student plus one frozen teacher; online ensembles need sequential peer passes or 8B/14B peers. Use `notebooks/03_distill_multi_teacher.py`, >=5 seeds, and real verifiers (`vincent/verifiers.py`).
