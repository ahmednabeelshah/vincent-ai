"""Corpus v2: new verified families (advanced math, algorithms, multi-step science, software engineering, SAT / CSP,
planning, self-correction, composed multi-step problems) with a per-structural-signature cap.

Every generator here returns a *view* ``{template, structure, prompt, reference, verifier, cost, cost_measure, oracle}``.
``oracle`` names a function in :mod:`.oracles` plus its arguments; that module recomputes the gold answer by a
different method (brute force / enumeration / an independent library) and imports NO generator module (enforced by a
test), so a generator bug cannot be mirrored by its checker.
"""
