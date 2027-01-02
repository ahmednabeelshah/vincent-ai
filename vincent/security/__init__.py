"""Security & adversarial robustness for Vincent (ws_security).

Modules: sandbox (hardened code execution + nonce-attested split-process verifier), reward_hacking (static RLVR
exploit detectors), attacks (sandbox/verifier attack catalogue), api_guard (ASGI abuse-prevention middleware),
secret_scan (secret scanning + log redaction), integrity (signed SHA-256 weight manifests), injection (prompt-injection
detector + spotlighting), memory_guard (provenance/trust-gated memory writes).
Training-data poisoning detection was descoped (budget); see docs/research/ws_security.md.
"""
