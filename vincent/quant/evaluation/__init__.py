"""Leakage-resistant quant evaluation: holdout eval sets, contamination refusal, executed scoring and promotion gates.

  datasets       family / variant / template / parameter-range / temporal holdouts; frozen (content-hashed, immutable)
                 and fresh (seed-recorded) eval sets
  contamination  exact / 8-gram / numeric-tuple / parameter-tuple / holdout-axis / canary checks vs training JSONL
  runner         executed scoring via ``Family.check``: per-family Wilson CIs, error classes, tokens, loss, calibration
  gates          independent promotion gates (paired McNemar + bootstrap, family/loss/format/funding-risk regression,
                 contamination, test independence via selection log, executed evidence only), signed report, lineage
CLI: ``python -m vincent.quant.evaluation {build-sets,contamination,run,gate,compare}``.
"""
