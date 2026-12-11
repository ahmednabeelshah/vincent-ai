# GPT-OSS-20B A10G validation — administrator review draft

Status: NON-EXECUTABLE / NOT APPROVED. This document is not a grant, deployment instruction, or permission expansion. Existing denial remains authoritative.

## Verified candidate
- Repository: ahmednabeelshah/vincent-ai
- Source commit: 2d655bd8f8f577d6ce64ed271ed3da45726df239
- CPU CI: https://github.com/ahmednabeelshah/vincent-ai/actions/runs/48751668777 (success)
- Notebook: notebooks/vincent_gptoss_20b_v1.ipynb (Git blob fdb43ca6c72dea09a0c17034fd89f062a6602813)
- Config: configs/gptoss/profiles/a10g_quality.yaml (Git blob 0ceae3d98ebc367d63d201e5a15f073c80e46be5)
- Profile: gptoss_a10g_quality; model revision 6cee5e81ee83917806bbde320786a8fb61efebee
- Sequence 2048; estimated VRAM 17.9/19.8 GiB, not physically measured; host preflight must pass.
- Verify SHA-256 of exact source/config bytes independently before any deployment. Git blob IDs above are not SHA-256.

## Proposed separate approval scope
Secondary workspace only; one A10G; report then validate only; no training, no paid resources, no automatic retries, no fallback. Owner must approve explicit finite runtime/expiry and effective entitlement and ACLs. Training requires a distinct review after physical stress and equivalence receipts. Do not change the current Qwen job or its checkpoints. No new run while any authorized GPU job is active or inventory is incomplete.

## Engineering gate
Current MCP is fixed-plan only; lifecycle advisor is offline and not authorization. Implement and independently review authenticated server-side inventory, exact artifact verification, single durable lease, bounded authorization, run registration, and cancellation/recovery controls before any live changes. Verify positive and adversarial tests, including cross-account denial, missing/expired grants, tampered artifact, duplicate submissions and ambiguous state. Preserve existing scopes and controls. Owner must approve each newly supported operation through the legitimate administrator mechanism; this file itself does not enable anything.

## Owner action
Review proposed scope and approve through the administrator mechanism only once exact implementation, ACL, budget, runtime and artifact evidence are available. Do not edit existing grant or secret values based on this draft.
