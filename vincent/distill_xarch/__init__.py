"""Cross-architecture, cross-tokenizer distillation (dense teacher -> mixture-of-experts student).

See ``docs/gptoss/DISTILLATION.md``. Modules: :mod:`.provenance` (registry, fingerprints, records),
:mod:`.teacher` (real-model generation), :mod:`.verify` (verified response selection), :mod:`.analysis`
(disagreement, calibration, routing), :mod:`.align` + :mod:`.kd` (token / span-aligned KD), :mod:`.data`
(assistant-only SFT examples), :mod:`.train` (progressive joint schedule), :mod:`.toy` and :mod:`.experiment`
(CPU validation with tiny models).
"""
