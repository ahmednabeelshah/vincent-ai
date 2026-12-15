# Termux multi-model controller (bounded v1)

Run from native Termux, not Ubuntu:
```sh
cd ~/vincent-termux-pilot
git switch test/termux-router-setup
git pull --ff-only
python tests/test_termux_agent_controller.py -v
python tools/termux_agent_controller.py --push
```

Uses existing key file and the authenticated OpenCode v2 CLI inside Ubuntu.
Gemini is preferred for reasoning, OpenCode for coding, Groq for the review-labelled
implementation stage; Kilo and OpenRouter are fallbacks. No model-generated shell
commands are executed. Provider errors and failed validation trigger bounded
failover. All-stage completion is journaled locally; failed pushes are resumable.
Only the trusted controller writes or pushes the generated pure-expression module
and receipt, and only to a fresh test branch. No main or production changes.
Run again to resume a paused journal. Numeric Retry-After is respected with a
conservative minimum one-hour cooldown; unknown 429 uses one hour. No paid routes
or automatic top-ups. Keep free-tier-only provider accounts, because the
controller cannot independently guarantee account billing settings or future
pricing. OpenCode routes are explicitly free-suffixed IDs; no paid fallback.
Free providers may retain submitted content. No private repository content or
credentials are supplied as prompts. OpenCode CLI uses an explicit no-tools
agent/policy; PRoot is not a security sandbox. No automatic approval flag.
The experiment implements four small scheduling primitives against independent
deterministic cases; it does not establish broad autonomous coding ability,
real-model rankings or continuous operation after all quotas are depleted.
Real CLI JSON output and API failover must be validated on the phone.
