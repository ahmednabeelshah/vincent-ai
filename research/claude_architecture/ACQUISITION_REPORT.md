# Claude Code v2.1.88 — source acquisition and provenance report

Date: 2026-12-18 (Asia/Kolkata)
Scope: original implementation-level artifacts from the March 31, 2026 disclosure; no replication, code execution, Vincent changes, training, deployment, or merge.
Repository: ahmednabeelshah/vincent-ai
Branch: research/claude-code-architecture
Inspected baseline: de8b8a816447cd735f9bd99506bfa098b64d988a

## Acquisition receipt

| Metric | Verified outcome |
|---|---:|
| Authorized original source files acquired | 0 |
| Original archives or npm tarballs acquired | 0 |
| Extracted original source-map files acquired | 0 |
| Configurations, tests, or matched dependency files acquired | 0 |
| Total original bytes acquired | 0 |
| SHA-256 checksums of acquired original files | None (no files) |
| Coverage against the reported 1,906-file corpus | 0/1,906 = 0% (reported denominator, not independently inventoried) |
| Missing original files | All reported files remain unacquired; exact path-level inventory unavailable |
| Duplicate or modified original files detected | Not assessable without an authorized reference artifact |

This report is original research documentation only. It is not a source archive, a reconstructed implementation, an extracted file, or evidence of acquisition. No upstream source was placed under `research/claude_architecture/acquired/`. Public disclosure of proprietary code is not evidence of a redistribution grant. No appropriate authorization for the target files was established.

## Artifact-level provenance and availability

| Target | Provenance and authenticity evidence | Current verification / admission |
|---|---|---|
| `cli.js.map` | Contemporary reports identify a roughly 59.8 MB map accidentally bundled in the official npm package at v2.1.88 [1, 2, 3]. | Historical existence strongly corroborated; exact bytes/hash not verified; not admitted. |
| Original ZIP (requested as `src.zip`) | Reporting describes an archive hosted on Anthropic's Cloudflare R2 infrastructure and referenced from the published map [2, 4]. | Historical archive reported; exact filename, membership, hash, present availability and redistribution rights not independently established; not admitted. |
| `claude-code-2.1.88.tgz` | The official npm package/version and packaging incident are corroborated by contemporary reporting. An April 5 historical metadata investigation reports that the version entry existed but the tarball returned 404 [1, 5]. | Published version historically supported; current version page could not be accessed via the research interface. No original bytes or publisher checksum verified; not admitted. |
| Original TS/TSX tree | Multiple reports describe source recoverable through the disclosure [1–4]. | No authorized source tree or canonical file manifest was found. Cannot establish per-file completeness, directory structure, or equality to a publisher original. |
| Associated build configuration, tests, dependencies | A shipped CLI bundle/source map need not contain a complete repository, unpublished tests, or build inputs. | No exact, authorized v2.1.88 manifest or matching files established. Separately licensed dependencies cannot be labeled original incident files without version and provenance evidence. |
| UNPKG | npm-backed distribution was investigated in public reporting. | No independently validated current UNPKG distribution or authorization for the withdrawn artifact; no payload retrieval attempted. |
| Researcher disclosure | Chaofan Shou is credited with publicly identifying the exposure [2, 4]. | Historical discovery documented via independent reporting; no leaked download locations or source payloads reproduced. |
| Historical GitHub mirrors | Numerous copies followed the exposure; Anthropic issued copyright notices, later narrowing the intended scope [6, 7]. | Mirror existence is not proof of identical contents or rights. No mirror acquired or treated as authoritative. |

## Independent corroboration of the corpus size

- Mint Security (16 April 2026): 1,906 files, about 512,000 lines, and an approximately 59.8 MB source map [1].
- Zscaler ThreatLabz: 1,906 files and roughly 513,000 lines; explicitly attributes these figures to public reporting [2].
- Trend Micro/TrendAI: around 1,900 files and 512,000 lines, and a 59.8 MB map [3].
- The Register: approximately 1,900 TypeScript files and over 512,000 lines in the reported archive [4].

Verdict: independently published accounts corroborate the claimed scale, but these are not independent byte-level counts and may share original reporting. Exact 1,906-file membership and 512,000-line counting conventions cannot be certified without an authorized, authentic input. The scope was the CLI/agent harness, not Claude model weights or training datasets.

## Classification policy

1. Original publisher artifacts: authentic only when pinned to the vendor version and verified against a publisher-provided checksum or other authoritative provenance. None admitted.
2. Source-map extractions: may contain original implementation text, but are derivatives of the map, not the original archive or repository; verify extraction and paths only if authorized. None admitted.
3. Mirrors, altered copies, partial snapshots: unverified unless compared byte-for-byte against an authentic authorized original; cannot establish completeness from a repository name or README. None admitted.
4. Independently implemented agents and ports: distinct software, not original Claude Code source; excluded from this acquisition.
5. Documentation and academic studies: references only; no upstream text/code imported.

## Publicly documented architecture findings

The research paper by Liu et al. (arXiv:2604.14228) reports a recurring model/tool execution loop surrounded by permission controls, context reduction, extension interfaces (MCP, plugins, skills, hooks), isolated delegation, and durable session records [8]. These are the paper's architectural findings, not observations from locally acquired source. The surrounding CLI infrastructure is distinct from model intelligence. No corresponding Vincent feature or implementation was created.

## Redistribution decision

Anthropic's current official Claude Code legal documentation governs use under its terms and does not establish a grant to redistribute the accidentally disclosed source [9]. The recorded April 1 copyright-notice retraction was partial, not a source license [6, 7]. Explicit permission or an applicable redistribution license from the rights holder is required before any original target file is admitted. This is a provenance-based acquisition decision, not a legal opinion.

For a future authorized acquisition, preserve byte-exact archives and original paths; record the rights grant and provenance; verify version against an authoritative publisher record; compute SHA-256 for each artifact and extracted file; compare against a trusted manifest; distinguish normalized/extracted/modified data; and avoid all executable processing beyond inert archive inspection. No reconstructed code should be mislabeled as original.

## Public references (research and licensing only)

[1] Matan Levi, Mint Security, "Anatomy of an Agent Harness" (16 April 2026): https://www.mint.security/blog/anatomy-of-an-agent-harness-claude-code-leak
[2] Zscaler ThreatLabz, incident analysis: https://www.zscaler.com/mx/blogs/security-research/anthropic-claude-code-leak
[3] Trend Micro, incident analysis: https://www.trendmicro.com/en_us/research/26/d/weaponizing-trust-claude-code-lures-and-github-release-payloads.html
[4] The Register, incident reporting (31 March 2026): https://tollbit.theregister.com/software/2026/03/31/anthropic-accidentally-exposes-claude-code-source-code/5227940
[5] VentureBeat, incident reporting (31 March 2026): https://venturebeat.com/ai/claude-codes-source-code-appears-to-have-leaked-heres-what-we-know ; historical npm availability assessment: https://hari7261.github.io/trend-research/research/claude-code-leak-claims-april-2026/
[6] Copyright-notice partial retraction (1 April 2026): https://github.com/github/dmca/blob/master/2026/04/2026-04-01-anthropic-retraction.md
[7] TechCrunch, takedown and retraction reporting (1 April 2026): https://techcrunch.com/2026/04/01/anthropic-took-down-thousands-of-github-repos-trying-to-yank-its-leaked-source-code-a-move-the-company-says-was-an-accident/
[8] Liu, Zhao, Shang, Shen, "Dive into Claude Code: The Design Space of Today's and Future AI Agent Systems": https://arxiv.org/abs/2604.14228
[9] Anthropic, Claude Code legal and compliance documentation: https://code.claude.com/docs/en/legal-and-compliance

## Execution isolation

Branch Vercel configuration was read and has git.deploymentEnabled=false. Research-only documentation change; skip-CI commit requested. No upstream code run, model/weights changes, testing, training, workflow dispatch, manual deployment, or main merge requested or performed. No private model/checkpoint materials were needed or transferred.
