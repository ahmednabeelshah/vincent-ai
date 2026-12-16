# Development protocol, December 16

Local CPU only. Immutable reference 392092c. Do not launch jobs or edit native code.
All fits use new local tensors in VincentNativeLM with the existing 27/56 graph.
No registrations, historical inputs, validation labels or external teachers in training.
Use the previous lock and compare those inputs against the public exclusion set separately.

- Train three new fixtures with within-batch address credit, within-example and shuffled controls. Check teacher-free end-token generation and a query-state exchange. Require at least 90% lookup on training and 85% on disjoint edges for each positive parent before branching.
- Compare direct dense native training to selective teaching, context-dependent weighting and staged cooperation with identical initialization, per-step examples, optimizer budgets and causal answer targets. Record wall costs too. Diagnose routing with swapped or fixed routes, omissions, training-only compatibility estimates and lost old answers. Include all-row imitation as a negative control. Test normalization and conflict projection separately. Measure padding credit with and without right extensions.
- Primary accuracy requires both contrasting examples to generate the right digit and stop. Also report items, domains, gains and losses. Hold out name edges, ordered programs and longer chains. Use full vocabulary, no parser, calculator, lookups, or reference prefixes in decoding.
- To advance a method require zero losses among previously correct old items, no domain decline versus matched reference, and at least 5 percentage points paired advantage in each seed on the primary unseen panel. Check a relevant causal intervention against a sham. Replicate any positive screen on disjoint names and new seeds with different held programs. Record failures including partial gains. Use development evidence only, regardless of performance.
- Explore sparse evaluation with real skipped work. Compare end-to-end timings including cold fixture restoration and exact predictions. Reject mismatches or slowdowns. No native latency claim. No native candidate promotion.
