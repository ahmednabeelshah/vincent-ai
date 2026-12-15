# Vincent DevAgent — supplementary multi-model development workflow

Owner directive, 2026-12-15: preserve the existing ChatGPT/Codex/Claude/Gemini engineering workflow as primary. Use DevAgent only when requested or primary allowances are depleted. No additional expenditure; no paid fallback, new paid accounts, quota bypass, or default activation.

## Recover from a new chat
Repository: https://github.com/ahmednabeelshah/vincent-ai
Resume phrase: **Continue Vincent DevAgent supplementary workflow.**
Read the latest `AGENTS.md` and `HANDOFF.md` on `dev/neural-fusion` and `dev/vincent-executor-completion`, plus this file on `test/termux-router-setup`. Reconcile the latest active research/consolidation branches before assigning real work. This is an external coding assistant, not a change to Vincent's standalone neural architecture or an admission of API models as training teachers.

## Verified baseline
- Native Android Termux with GitHub CLI authentication; Ubuntu proot contains OpenCode v2.5.1, authenticated.
- API keys for Gemini, Groq and OpenRouter are saved locally outside Git; Kilo uses anonymous free access. Never ask the owner to disclose the keys in chat or commit them.
- [Five-provider pilot receipt](https://github.com/ahmednabeelshah/vincent-ai/blob/b20933749f3cc7679b7f8e15e1cea6b135019c9d/termux_agent_pilot/results.json): four direct providers passed 240 cases each; OpenCode legacy API routes failed HTTP 400. Groq 1.705s, Kilo 4.998s, OpenRouter 6.077s, Gemini 7.436s, on one simple task; not model-quality rankings.
- OpenCode interactive DeepSeek V4.1 Flash Free reported 20/20 tests; independently unverified. Its automated CLI path failed with RuntimeError during the integrated pilot; keep disabled in collaboration prototype until fixed and verified.
- [Integrated pilot receipt](https://github.com/ahmednabeelshah/vincent-ai/blob/523e5516f8b5db1c55f4226009bf5832520cedf7/termux_agent_development/receipt.json): four scheduling primitives, 41,024 deterministic cases, Gemini and Groq, live OpenCode-to-Groq failure recovery, automatic isolated GitHub push. Six controller tests also passed locally per owner output. Quota-specific live failover is not proven; offline fixtures cover 429.
- Existing tools: `tools/termux_router_pilot.py`, `tools/termux_agent_controller.py`. Preserve their original journal and evidence.

## Collaboration prototype
`tools/termux_devagent.py` uses the existing free-only API allowlist. For each bounded task, obtain two independent proposals from distinct providers where available, validate both against deterministic cases, and ask a third provider to review/refine if available. A refinement must independently pass the same tests. Pick the simplest validated expression by a deterministic AST-size rule, not by model prestige or majority vote. A single valid provider is a labeled fallback, not fusion. Persist a separate private journal; skip completed stages on resume; honor 429 cooldowns. No arbitrary model code execution. Tests use mock providers, never real keys. No live execution by default; explicit `--run` only. The prototype does not edit or push real repository files; the existing bounded controller owns its tested publishing path.

## Future general-purpose coding integration (not implemented)
1. Use one task input and one Termux interface. Recover the relevant branch and AGENTS/HANDOFF, create an isolated task branch, build a minimal context pack; exclude secrets, private data and sensitive files. Send repository content to external providers only if explicitly authorized and appropriate under their data terms.
2. Select architecture/planning, independent patch generation, review and repair providers based on measured task performance and available free quotas. Treat all model output as untrusted. Prefer one candidate for routine edits and selective collaboration for high-impact changes. No automatic paid escalation.
3. Define structured patch envelopes, scope and path allowlists, immutable base hashes, conflict detection, bounded iterations and a durable task journal. Never permit generated commands to read credentials or modify workflow/security/deployment controls. PRoot is not security isolation. Use genuinely isolated, least-privilege test runners and explicit trust boundaries before executing generated code. Do not execute model-generated arbitrary code on the phone.
4. Integrate independently tested patches only, verify GitHub Actions actual logs and exact commit identity, push to a fresh nonproduction branch, update handoffs. Stop on unsafe changes, exhausted eligible providers, or unavailable verification. No main merge, production changes, GPU jobs, or paid compute without applicable existing authorization.
5. Fix OpenCode CLI adapter using official supported invocation and verified free model IDs; test on phone. Do not spoof clients or evade provider policy. Preserve manual OpenCode fallback. Measure single-agent vs routed vs collaborative methods on matched unseen coding tasks, including pass rate, latency, requests, tokens, repair count and quota use. No superiority claim without evidence.

Activation is deferred by owner. No need to rerun setup or consume free model quotas now. No live collaboration benchmark has been run.
