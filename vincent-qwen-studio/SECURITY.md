# Security and cost controls

- No provider key is exposed to the client bundle.
- Only exact allowlisted Qwen model IDs are accepted.
- No generic model router or non-Qwen fallback exists.
- Unknown model identity, missing usage cost, or nonzero cost causes a hard rejection.
- Requests are bounded to 40 messages and 4096 output tokens.
- The Worker has no storage, Durable Object, database, billing, or cross-account binding.
- Cloudflare deploy workflow is manual, separately gated, and targets only `vincent-qwen-studio-api`.
- GitHub Actions permissions are read-only for the CI job; deploy token is injected only at deploy step.
- Do not add repository-write credentials or private Vincent checkpoint/data access to this public repository.
- Review and pin GitHub Actions by full commit SHA before production use; current tags are bootstrap-only and not release-grade.
