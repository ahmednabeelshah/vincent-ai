"""Research-integrity engine: independent auditing of Rupaiyya research evidence (never re-running discovery or
backtests).

* :mod:`.artifacts`   signed research-artifact verification, byte-compatible with rupaiyya-mcp (Ed25519 approvals,
                      canonical JSON, notebook digests, artifact digests). Evidence is trusted only if verified.
* :mod:`.stats`       multiple-testing corrections, effective sample size, HAC / block-bootstrap uncertainty,
                      probabilistic / deflated Sharpe and minimum track record length, each dual-implemented.
* :mod:`.walkforward` walk-forward fold auditor (leakage, purging / embargo, hold-out reuse, degradation).
* :mod:`.claims`      ACCEPT / REJECT / INSUFFICIENT verdicts on profitability claims, applied to real evidence
                      (``python -m vincent.quant.research_integrity.claims``).
"""
