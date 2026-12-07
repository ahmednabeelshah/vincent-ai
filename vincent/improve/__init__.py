"""Compounding improvement engine (Part A), autonomous experimentation (Part B) and the lab results database.

Modules: ``skills`` (taxonomy, generation, verification, error analysis), ``stats`` (bootstrap / Welch / Holm),
``engine`` (champion-candidate improvement loop with replay + EWC + paired-bootstrap gate), ``autoexp``
(hypotheses, config generators, bounded executor, decisions, reproduction), ``trials`` (tiny-model trial functions),
``resultsdb`` (SQLite store + docs/results importer). Imports are lazy so ``resultsdb`` stays torch-free.
"""
