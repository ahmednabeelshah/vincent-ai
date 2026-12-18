# Independent agent architecture acquisition — 2026-12-18

This import contains byte-preserved, publicly licensed upstream software, not the original Claude Code v2.1.88 proprietary source. No upstream code was executed, tested, installed, trained, or integrated into Vincent. No main merge, workflow dispatch, deployment or private checkpoint access. Two acquisition commits, first 9b6d14e3b86ffc8d373d506e4edf32f2f1dabca3; second branch HEAD records the combined update.

## Verified acquisition receipt
- 30 distinct GitHub repository candidates investigated, 33 repository/revision attempts. 9 complete tracked upstream trees imported.
- 1206 upstream files; 19624353 bytes; 120918 physical code lines (recognized source-code extensions; includes comments/blank lines; excludes notebooks, markup, config and extensionless files).
- 1064 distinct file contents; 87 duplicate-content groups; 142 duplicate copies preserved.
- Zero missing tracked blobs in the imported trees; no upstream submodules.
- SHA-256 computed from decoded source bytes. Every destination blob SHA and byte length matched the source; all reconstructed destination root tree IDs equal upstream root tree IDs. This verifies paths, modes, and the entire pinned tracked tree, but does not establish that all upstream material is free of third-party copyright claims.
- Upstream licenses and notices retained at original paths. These were screened by root license; further per-file reuse and commercial suitability need review.

## Directory structure and provenance

- github.com/SWE-agent/SWE-ReX/ — MIT, 95 files, 1834657 bytes, 4923 source-code lines. Upstream pinned default branch: https://github.com/SWE-agent/SWE-ReX/tree/5c995c365dfb1fd5bc56fda688be5d8538f9931f ; tree c81ed793f80bb9108b71969c78bb19d42deaa1a9.
- github.com/SWE-agent/mini-swe-agent/ — MIT, 223 files, 1542097 bytes, 15803 source-code lines. Upstream pinned default branch: https://github.com/SWE-agent/mini-swe-agent/tree/42ca5f0b0fa4ea3d5efb1842e7a5f74b9f7917da ; tree a4d92a62b79e0d96fcff9315fe87aebbe4540a6f.
- github.com/microsoft/LLMLingua/ — MIT, 74 files, 4432403 bytes, 6788 source-code lines. Upstream pinned default branch: https://github.com/microsoft/LLMLingua/tree/2c6af3f84b9a8f85d6b0903ec13dbed26b7dccf8 ; tree ad069466ba44834fb260414d91d7e188bbe25448.
- github.com/huggingface/smolagents/ — Apache-2.0, 136 files, 2312821 bytes, 32246 source-code lines. Upstream pinned default branch: https://github.com/huggingface/smolagents/tree/cc3bff97d2454bfaa40dd0f3fc1a9c47aac890e7 ; tree b4c8967a212ed21522c0d14ec67bf8594a813725.
- github.com/riponcm/projectmem/ — MIT, 112 files, 4101557 bytes, 26024 source-code lines. Upstream pinned default branch: https://github.com/riponcm/projectmem/tree/d0d6f29d26e580d39640ed6c82a88f61d99eb739 ; tree 59d671ee602fc6dabdca8be185ae99dfce5c980b.
- github.com/modelcontextprotocol/python-sdk/ — MIT, 67 files, 292249 bytes, 4071 source-code lines. Upstream v1.0.0: https://github.com/modelcontextprotocol/python-sdk/tree/91b255f83f9790e924becc5854dc33265cf4bead ; tree 29de1a93566f14fd2464040b0e679e36b82a6bd6.
- github.com/modelcontextprotocol/typescript-sdk/ — MIT, 33 files, 369390 bytes, 4839 source-code lines. Upstream 1.0.0: https://github.com/modelcontextprotocol/typescript-sdk/tree/cab95e53a054dfa5a0743d26ec33f6baa4765e25 ; tree aeffdc131a55b82eb89a113eed4e10f89c005bf1.
- github.com/openai/swarm/ — MIT, 288 files, 984981 bytes, 3725 source-code lines. Upstream main: https://github.com/openai/swarm/tree/6af0b4caf37dca4526dfd98e9fbd8ce36e7eeb22 ; tree 68c59b2a6cb5e754f45b96a8345b5a73bce77003.
- github.com/MohitGoyal09/AgentForge/ — MIT, 178 files, 3754198 bytes, 22499 source-code lines. Upstream main: https://github.com/MohitGoyal09/AgentForge/tree/19ac59ab0fc8b2fb0a25a2849ea72add2e21f76f ; tree 00e090331ec62934bc69d3d0f2351343a740c18d.

MCP Python and TypeScript are intentionally historical early 1.0 SDK releases, with MIT license text confirmed at the actual pinned revisions. They are official open-source protocol SDKs, not Claude Code's proprietary CLI files, and are not current security recommendations. Swarm is a 2024 educational research framework. AgentForge is a post-disclosure MIT project whose author describes building the agent harness from scratch (https://mohitx.in/blog/agentforge-agentic-harness); that claim is attribution, not an independent forensic finding. Other imported projects are established independent software, not recovered disclosure files. No claim of internal behavior parity with Claude Code.

## Historical disclosure

Reporting identifies an npm packaging mistake in @anthropic-ai/claude-code v2.1.88 on March 31, 2026. The source map was reported at about 59.8 MB, exposing around 512,000 lines and reports cite approximately 1,906 files but those exact counts were not independently enumerated here. Original cli.js.map, src.zip, tarball, source-map-derived copies and mirrors were not acquired/redistributed: no reusable license/authorization established. See ../ACQUISITION_REPORT.md for prior artifact-level research. References: https://venturebeat.com/ai/claude-codes-source-code-appears-to-have-leaked-heres-what-we-know ; https://www.infoq.com/news/2026/04/claude-code-source-leak/ .

## Discovery groups, coverage and acquisition failures

- GitHub: 30 distinct repository candidates; 9 complete imports. Candidate metadata and revision dispositions in candidates.json.
- Public package registries: PyPI — https://pypi.org/project/openai-agents/, https://pypi.org/project/mcp/, https://pypi.org/project/agentforge-harness/ ; npm — historical original disclosure and public @modelcontextprotocol/sdk release documentation. Official upstream Git trees acquired rather than package archives.
- Scholarly repository: arXiv — OpenHands (https://arxiv.org/abs/2407.16741), SWE-agent (https://arxiv.org/abs/2405.15793), PROJECTMEM (https://arxiv.org/abs/2606.12329). Project code and supplementary implementation where admitted, not paper payloads.
- Independent developer documentation: AgentForge author writeup above; official documentation and relevant research references listed in ../SOURCES.md and ../ACQUISITION_REPORT.md.
- Disclosure publications: VentureBeat, InfoQ, prior references in adjacent historical report.
- Internet archives, CDN, file hosting, other forge platforms: investigated via public web search/historical provenance but no authorized physical transfers established; no exhaustive saturation claim. Direct network restricted, approved Git transport returned certificate validation failure; no insecure bypass attempted.
- Large monorepos and SDK newer revisions remain available as candidate references but were not transferred within this pass. Metadata failures and unadmitted revisions are explicitly recorded. VILA-Lab/Dive-into-Claude-Code has a noncommercial-sharealike license; not imported pending intended-use review.
- No failures among admitted tracked files, but incomplete breadth: internet-wide maximum cannot be certified. Complete, license-verified small projects selected rather than claiming all candidates acquired. Contents of public sources can change; provenance relies on pinned commit and tree hashes.

## Integrity records
- provenance.json — exact commits, licenses, totals, completeness, attribution.
- files.json — full directory inventory with path, Git blob ID, mode, bytes, SHA-256, and code line count.
- SHA256SUMS — checksums for every imported upstream file.
- duplicates.json — duplicate-content relationships; no deduplication or deletion.
- candidates.json — distinct source candidates and revision-level failures/dispositions.
