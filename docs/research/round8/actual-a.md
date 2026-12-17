# Actual Vincent A parity on the original V9B parent

**R8_A_PARITY_COMPLETE** on authenticated Free Edition CPU run 956331030552731, task 275454944118499. The provider and task succeeded, the shared journal reconciled terminal, and all application checks passed. [Source](https://github.com/ahmednabeelshah/vincent-ai/commit/15676d9befac88bf0c12d0bcfd05eb16593d262e) · [submission](actual-a-submission.json) · [sanitized terminal receipt](actual-a-terminal.json) · [public validation](50039286399.json) · [protocol](qualification.md)

The experiment used the verified private parent with 395 trainable tensors, four threads, public engineering rows and a fresh three-prompt diagnostic batch. Ten optimizer calls cover three reference steps, the same three with streamed activations and RAM moments, the same three with paged moments and a replay of the last step from a restored checkpoint. The two streaming paths use a shared row-scaling workspace and retain the forward graph instead of recomputing it during backward. Every step matched the reference loss and norm bits, raw and clipped gradients, moments, update counts, parameters, frozen state, training order and RNG. The original parent and source inventory remained unchanged.

| Three matched steps | Forward | Backward | Clip | Adam | Compute | With audits and any storage work |
|---|---:|---:|---:|---:|---:|---:|
| Reentrant native | 6.242 s | 15.877 s | 0.099 s | 1.040 s | 23.258 s | 27.197 s |
| Streaming with RAM | 6.156 s | 8.969 s | 0.079 s | 1.299 s | 16.503 s | 20.414 s |
| Streaming with paged Adam | 5.844 s | 9.388 s | 0.087 s | 6.742 s | 22.061 s | 43.185 s |

Compute is the sum of four measured stages, excluding initialization, hashing and journal work. RAM streaming delivered 1.41× compute throughput, 1.33× including audits, and a 1.77× backward speedup. Forward time changed little. Only the paged arm saved a checkpoint. Avoid using its full elapsed time as a matched optimizer comparison. This was a single fixed-order run. Synthetic peak RAM reductions cannot be assigned to the actual arms. The entire single-process run peaked at 4,560,617,472 bytes.

The native adapter saved 883,233,047 bytes after step two. It restored a fresh copy, verified moments, counters, weight bits, order and RNG, then reproduced step three. Publication to the isolated scratch store took 14.964 s including serialization and verification, and restore took 16.123 s. The second publication wrote zero additional bytes. Scratch cleanup was confirmed. The run did not write to a persistent volume or private GitHub release. No previous checkpoint was touched.

## First-pass evaluation and startup

The cache and native paths used full-prefix greedy generation with the same batch, 64-token limit, stops and parser. Nine forwards per arm matched on complete logit digests, token IDs, text, grades and RNG. No output certificate or past prediction was used. The authenticated report omitted token counts, so nine forwards must not be interpreted as nine generated tokens. The native panel took 16.545 s versus 15.550 s with 2,143,780,864 cached bytes and 952 hits, a 1.06× speedup. Time to the first completed forward increased from 2.263 to 3.211 s. Avoid enabling a large cache for short requests by default.

Bootstrap took 11.094 s, verified inventory 10.904 s and initial load with verification 3.617 s. Five independent student copies took 0.697–1.132 s each, with separate input checks of about 0.52 s each. These costs do not establish a provider cold-start speedup. Application elapsed time was 200.508 s, provider duration 237.927 s.

## Round 7 integration decision

Prioritize an independently matched RAM streaming trial in the next suitable Vincent A learning study. Preserve the coordinator's existing learning rate, objective, clipping, row order, loss reduction, optimizer, generation settings and evaluation difficulty. Use only the pinned streaming context around an already admitted disposable control. Validate a fresh matched prefix on the actual new objective before relying on timing. Abort and discard the candidate on any drift. Profiling a new objective must retain its native fallback and separate source review.

This result is scoped to the original FP32 control at 1e-5 and three specific rows. It does not establish accuracy, a production default, long-horizon parity, compatibility with the later A learning losses or applicability to the fully trainable B model. No repeated private probe is scheduled.
