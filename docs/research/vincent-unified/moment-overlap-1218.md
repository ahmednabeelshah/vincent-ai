# Overlapping Adam moment integrity and storage

Independent supplementary implementation on research/unified-moment-pipeline-20261218, base bab6139dfe0d347875712c50a7cd6af371dcb041. The prior gradient residency screen 50210624567 missed its time gate. This study changes only the handling of updated moments. Codex authors and audits the changes. Standard public GitHub Linux CPU executes bounded synthetic tests with measured admission. No local numerical execution, private data, production changes or exceptions.

## Design and predeclared decision

A single worker can consume a completed immutable FP32 mean and variance pair while the caller prepares the next pair. Files are unbuffered. Positional writes avoid racing with the reader's file cursor. The caller joins the prior pair before submitting its successor, drains before digest comparison or clock publication, and joins on failure. One additional pair can be in flight, at most eight times the chunk element count in bytes, excluding allocator and thread overhead. Tensors fitting one chunk take the synchronous path. Failed engines must be discarded. No format, precision or integrity change. Default stays reference.

Compare reference seek/write, synchronous positional write, offloaded SHA-256 only, offloaded write only, and both. Keep every stream check enabled. New seed 181257, odd tails, exact chunk and one-over boundaries, two admitted CPU cores including worker affinity, 262144 FP32 elements per chunk. Five updates per fresh process in forward and reversed policy order. Compare medians separately by order including first update. CPU and wall include capture and optimizer, excluding independent verification and process startup. Report total process wall with proof reads too. Hold scratch length fixed. There is no durability barrier for the disposable moment file in either path.

Require identical step proof sequences including raw and clipped gradients, loss, all weights, independently read moments and clocks. Require explicit short-write and exception injection, prior-state and gradient corruption, deterministic overlap witness, native-shaped mode switches, cross-policy resume and altered chunk sizes. Provisional speed candidate requires at least 10% lower median optimizer time in both orders versus reference and synchronous positional control, no total step regression versus reference in either order, and peak RSS within 32 MiB of reference. Rank by worst paired optimizer improvement. A failed timing gate does not invalidate parity. Do not infer native acceleration or learning quality from this fixture. Validate any promising effect independently on a fresh distributed native-shaped graph before considering use.

## First screen

[Run 50228981768](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50228981768) and review 50228981662 passed at 9bfe07b4fc5d093147adf45a35fc5d0d65faab2c. [Measurements and admission](moment-public-50228981768.json). Four contracts passed including two cross-policy restarts and worker fault injection. All ten processes produced the same five-step proof sequence over 6,340,809 elements with 76,089,708 bytes of logical scratch. Every threaded process dispatched 130 pairs.

| Arm | Forward optimizer ms | Reverse optimizer ms | Forward step ms | Reverse step ms | Peak RSS bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 167.71 | 171.85 | 285.35 | 294.88 | 500367360 |
| Synchronous positional | 167.53 | 168.18 | 286.56 | 289.87 | 501288960 |
| Hash only | 168.23 | 170.80 | 287.25 | 284.65 | 503644160 |
| Write only | 170.37 | 170.55 | 288.21 | 292.50 | 503578624 |
| Both | 170.19 | 170.84 | 290.74 | 290.73 | 503496704 |

No arm cleared the 10% optimizer gate. Process CPU medians near 1.9 times step wall suggest little spare parallel capacity on two cores. Attribution remains uncertain. This design also joins the last chunk of every tensor before starting its successor.

## Revised hypothesis

Test whether letting the caller proceed into the next disjoint tensor before joining the previous final write helps. Permit a single-chunk tensor with at least 16,384 elements to use the worker. Preserve the one-pair bound and publish the previous tensor's two hashes and clock only after successful join. Discard after failure. Inject short writes at first, middle and final tensor, including the final drain. Repeat affected writer contracts because join and publication changed. Test reference to deferred and reverse restore.

Compare reference, both and deferred on a fresh 10.5%-scale random native-shaped graph with seed 181298. Two admitted CPU cores, chunks of 65536, five full updates per fresh process, batch 1 width 24. Reverse process order. Same proof, total-time and memory requirements as before. Require at least 10% lower optimizer medians versus reference and the original both arm in both orders. This tests the combined change to dispatch eligibility and synchronization, without separating their effects. One runner and two orders are insufficient for general timing claims.

### Failure and restart review

At 52e1d65ec43f265be8d32b2d4d604d0cf5b14007, job 154915255135 passed all six tests including the four shared contracts. Crucially, a failed join must detach any pending publication before propagating the exception. Otherwise cleanup could publish the failed tensor on a second drain. The injected first, middle and last variance failures leave only the successfully written prefix of clocks and hashes visible, reject another update, and leave no writer thread. This is failure containment on disposable state, not transactional rollback. The separate cross-restore test matched the reference during fast, full, adaptive and full updates across two restores. Both code paths still require an externally verified parent and plan for scratch restore. No real checkpoint was accessed.

### Interpretation and continuation

The first screen's reference process took 5.016 s when first and 4.538 s when last, including startup, fixture construction and audits. In contrast its first optimizer step took about 145 ms in both orders, faster than subsequent steps (168–172 ms). The first update starts from zero moments and omits prior-state reads and hashes. Do not confuse process startup effects with optimizer latency. An independent future study could break down prior reads, validation, SHA-256 and tensor arithmetic on the same bytes and thread budget before attempting a layout change. Keep the integrity gate and measure steady-state separately from initialization. Do not repeat these overlap arms as a standalone diagnostic.
