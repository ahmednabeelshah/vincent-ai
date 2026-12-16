# Fourth cycle

One original seed lost a lookup with recurrent feedback. The fresh native-router
feedback seeds retained all prior correct lookups. Uniform retraining looked
competitive. Test the hypothesis that incidental attention context is leaking
into otherwise local transitions. Reuse the identical 480 updates, seed,
training targets, frozen layers and native gates. Replace only the contextual
part after the query with context from another training row half the time, or
remove it half the time. Keep the actual token embedding and feedback intact.
These are training-only interventions. No position mask may be used for generation.
Evaluate both treatments on all six seeds, even if either fails the first fold.
Both folds are now exploratory for selecting any further changes.

Separately exchange a message only once, at the query or a preceding site. Repeated
swaps across all tokens may undo each other on an even-length chain. Compare to
self, earlier-token and disconnected controls. Verify a fail-closed replay of
the scientific gate, bank diversity, full-panel losses and actual sparse execution.
