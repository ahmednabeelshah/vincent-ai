# Independent custody and scoring

No sealed items, secret seeds, answer sheets or claimed grades ship with this release. No candidate met the R3 development gates. Keep the final panel closed.

## Freeze and isolation

1. An independent evaluator records the verified V9B manifest, tokenizer, exact 12 baseline success IDs by hash, source and weights of one eligible derivative, inference policy, code, test runner, scorer, control hashes, all exposure manifests and old-skill panel digest. Require a disabled-path bitwise check and an independently timestamped commitment. The parent receipt lacks ID-level proof.
2. After freeze a separate author and reviewer create new families without seeing model replies. Require a signed custody log binding the panel, approval, tasks, exclusions and a one-use ledger. Commit before running, consume on first exposure, including a failed run. No tuning, prompt repair, grader edits or selective reruns. The Python gates check supplied evidence and hash bindings. External custody must verify signatures, independence, timestamps, access, completeness and consumption.
3. Check every known training and validation text, historical benchmark, generated rationale, R1–R3 development text, helper output, teacher cache and prior prompt. Reject exact Unicode-normalized matches, digit-masked repeats, shared eight-token windows, masked trigram Jaccard at least 0.75 and structural duplicates. Manually adjudicate equivalent programs, translations and paraphrases. Exclude every ledger generator and XOR family here, including renamed variants. Unknown exposure or unreviewed private data keeps the result exploratory.
4. Give all arms the same blinded order, one deterministic greedy answer per item, no external tools or feedback and independent fresh contexts. Limit code to 320 input and 192 output tokens, other domains to 384 and 128. Verify lengths before sealing. Score malformed, timed-out or missing answers as failures. A missing item in a submission invalidates the comparison. Separate assisted and native tracks. Reproduce all predictions in a clean environment against the frozen manifest before releasing aggregate results.

## Independent 1,024

Use 32 distinct solution families per domain and eight related cases per family, eight families per topic. Include boundaries, distractors, counterfactuals and paraphrases. Grade privately by item ID. Pool dependent solutions as one family and replace shortages before sealing.

| Domain | Topics | Check |
|---|---|---|
| Reasoning | Partial orders, resource scheduling, graph reachability, constrained assignment | Independent exhaustive result and witness verification |
| Mathematics | Fractions, combinatorics, integer constraints, geometry | Rational or symbolic reference with an independently checked solution |
| Coding | String processing, intervals, state machines, data transformations | New hidden tests and metamorphic checks in an independent offline sandbox with fixed time and memory |
| Financial intelligence | Settlement timing, cost attribution, portfolio exposure, unit consistency | Fictional as-of records, stated signs and rounding, separate decimal and rational implementations |

The historical 176 stays a separate regression audit with original task digest and parser, 64 generated tokens, batches of four, six single-generation parity checks and identical task IDs. Demand parent 12/176 with the original 12 IDs, 8/20 scanner. Require no losses, more than 11 scanner and more than 4 other correct. Record McNemar, wins and losses. Report the old 24 transfer probes separately. A valid number alone is insufficient.

Use a disjoint old-skill set with previously correct IDs in every domain and zero losses. Require a separate 128-item unsupported bank with 32 underdetermined items per domain, zero unsupported assertions and no increase over the parent. Neither contributes to the primary 1,024.

Require at least 52 net additional correct out of 1,024 versus frozen V9B and no domain decline. Preserve the R2 controls and add direct KD with replay, last-state only, ungated, format only and cheap composition. Use identical data, training steps, score access and decoding constraints for trained comparisons. Disclose extra supervision, FLOPs, abstentions, helper coverage and teacher cost. With 10,000 paired stratified draws, resample whole families within each domain and require a positive one-sided 0.05/m lower bound against every comparator, including parent. Here m is 12, or 13 when peer distillation adds the matched trace control. Seed 271828. Repeated training seeds are sensitivity checks. The custodian implements grading and the sandbox. The evaluator in acceptance.py consumes independently verified grades. Promotion stays disabled in code.
