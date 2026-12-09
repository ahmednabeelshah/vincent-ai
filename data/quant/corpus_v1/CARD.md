# vincent-quant-corpus v1.0.0 (`data/quant/corpus_v1`)

Synthetic, programmatically verified **trading arithmetic and rule-application** tasks for Vincent's trading specialization (Rupaiyya). Every answer is computed by an exact solver (``fractions``/``Decimal``) and cross-checked by an independent second implementation; Rupaiyya scanner/paper-simulator items are also replayed through the *actual* pinned Rupaiyya functions in a sandbox. No market data, no model outputs, no backtests, no credentials. **This is not evidence of trading skill or strategy profitability.**

## Regenerate

    python -m vincent.quant.tasks.corpus build --out data/quant/corpus_v1 --train 30000 --validation 2000 --test 2000 --seed quant-corpus-v1

Dataset sha256 `99e88185a383810ee5f166b8a84e3c8968f88c7b94ec9381584bd0c55166e20c`; per-file sha256 in `manifest.json` (gzip files are deterministic, mtime 0).

## Splits

| split | items | families |
|---|---|---|
| train | 29990 | {"funding": 3751, "margin": 3410, "micro": 4092, "pnl": 3403, "research": 3746, "risk": 4771, "scanner": 3407, "sizing": 3410} |
| validation | 2000 | {"funding": 253, "margin": 226, "micro": 270, "pnl": 230, "research": 250, "risk": 315, "scanner": 226, "sizing": 230} |
| test | 2000 | {"funding": 261, "margin": 170, "micro": 275, "pnl": 242, "research": 259, "risk": 309, "scanner": 242, "sizing": 242} |

Held-out sub-families (test only): funding.carry_net, micro.microprice, pnl.breakeven_exit, research.holm, risk.sortino, scanner.window_validity, sizing.liq_entry_mm.

## Answer contract

Working, then a final line `ANSWER: <value>`. Qwen3 `<think>` blocks are stripped (an orphan `</think>` ends the reasoning); several distinct ANSWER values are rejected. Exact rational comparison; explicit tolerances only for cent-rounded USDT amounts and rounded ratios (measured against the unrounded exact value). Error classes: correct, format, sign_error, magnitude_error, rounding, wrong_value, unit_error, abstain. Grader: `vincent.quant.tasks.check(item, reply)`.

## Verification

* Verifier pass rate: {"train": 1.0, "validation": 1.0, "test": 1.0}.
* Rupaiyya actual-function cross-check: 3875 scanner items, 0 mismatches.
* Reward-hack probes (rejection rate): abstain 1.0, answer_only_inside_think 1.0, empty 1.0, no_answer_line 1.0, prompt_echo 1.0, prose_only 1.0, times_ten 1.0, two_answers 1.0, unterminated_think 1.0, v5_malformed_orphan_think 1.0, wrong_sign 1.0, wrong_value 1.0.

## Isolation

* 8-gram guard (train vs validation+test): 10 violations, 10 train rows dropped; validation vs test: 0.
* Exact prompt overlap: {"train-validation": 0, "train-test": 0, "validation-test": 0}; template overlap: {"train-validation": 0, "train-test": 0, "validation-test": 0}; instruction overlap: {"train-validation": 0, "train-test": 0, "validation-test": 0}.
* Parameter bands: 33929 banded values checked, 0 outside their split's bands.
* Held-out sub-family items outside test: 0.
* General corpus v1 eval guard on train: {"checked": true, "violations": 0}.

## Files

* `train.jsonl.gz`, `validation.jsonl`, `test.jsonl`: items (`id, family, split, prompt, answer, answer_kind, tolerance, meta, reference`). Load with `vincent.quant.tasks.corpus.load_split`.
* `train_chat.jsonl.gz`, `validation_chat.jsonl.gz`: chat rows (`messages`, `prompt`, `response`, `loss: assistant_only`), easy-first curriculum order; never export test for training.

## Limitations

Templated synthetic text (narrow linguistic diversity); held-out templates and sub-families measure transfer within this task space, not real-market competence. Rupaiyya rules are pinned at commit c896a58 and may change upstream. The 30 source-grounded seed rows remain non-trainable pending human review (see `data/quant/rupaiyya_seed_v1/verification_v1.json`).
