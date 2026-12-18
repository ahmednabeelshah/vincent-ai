# Independent agent architecture acquisition — 2026-12-18

This import is a byte-preserved collection of independently licensed upstream projects, NOT the original Claude Code v2.1.88 source. The branch is research-only; no upstream source was executed, tested, installed, trained, or integrated. No main merge, workflow dispatch, deployment, or private checkpoint access.

## Verified receipt
- 5 complete tracked upstream trees; all destination tree IDs equal upstream tree IDs.
- 640 upstream files; 14223535 bytes; 85784 physical code lines (recognized source-code extensions; includes comments and blank lines; excludes notebooks, markup, config and extensionless files).
- 614 distinct file contents; 6 duplicate-content groups; 26 duplicate copies preserved.
- Zero missing tracked blobs in admitted trees; no upstream submodules.
- SHA-256 computed from decoded source bytes; code paths/modes preserved. Destination Git object SHA and byte sizes verified for each file; root tree equality independently verifies entire tracked tree.
- Source licenses and notices retained at original paths. Top-level license checked for each admitted source; per-file third-party rights and suitability for further commercialization remain subject to review.

## Imported full trees
- github.com/SWE-agent/SWE-ReX/ — MIT, 95 files, 1834657 bytes, 4923 source-code lines. Upstream: https://github.com/SWE-agent/SWE-ReX/tree/5c995c365dfb1fd5bc56fda688be5d8538f9931f ; tree c81ed793f80bb9108b71969c78bb19d42deaa1a9.
- github.com/SWE-agent/mini-swe-agent/ — MIT, 223 files, 1542097 bytes, 15803 source-code lines. Upstream: https://github.com/SWE-agent/mini-swe-agent/tree/42ca5f0b0fa4ea3d5efb1842e7a5f74b9f7917da ; tree a4d92a62b79e0d96fcff9315fe87aebbe4540a6f.
- github.com/microsoft/LLMLingua/ — MIT, 74 files, 4432403 bytes, 6788 source-code lines. Upstream: https://github.com/microsoft/LLMLingua/tree/2c6af3f84b9a8f85d6b0903ec13dbed26b7dccf8 ; tree ad069466ba44834fb260414d91d7e188bbe25448.
- github.com/huggingface/smolagents/ — Apache-2.0, 136 files, 2312821 bytes, 32246 source-code lines. Upstream: https://github.com/huggingface/smolagents/tree/cc3bff97d2454bfaa40dd0f3fc1a9c47aac890e7 ; tree b4c8967a212ed21522c0d14ec67bf8594a813725.
- github.com/riponcm/projectmem/ — MIT, 112 files, 4101557 bytes, 26024 source-code lines. Upstream: https://github.com/riponcm/projectmem/tree/d0d6f29d26e580d39640ed6c82a88f61d99eb739 ; tree 59d671ee602fc6dabdca8be185ae99dfce5c980b.

## Provenance of historical disclosure
Contemporary reporting identifies a packaging mistake in npm version 2.1.88 on March 31, 2026. The source map was reported at about 59.8 MB, exposing approximately 512,000 lines; counts around 1,906 files are reported elsewhere but not independently enumerated here. Original map, ZIP, tgz, source-map-derived copies and mirrors were not obtained or redistributed: no reuse grant established. See ../ACQUISITION_REPORT.md for prior artifact-level provenance investigation. References: https://venturebeat.com/ai/claude-codes-source-code-appears-to-have-leaked-heres-what-we-know ; https://www.infoq.com/news/2026/04/claude-code-source-leak/ .

## Discovery and gaps
Web queries used two search modes for independent disclosure, package registries, research, official docs and independent implementations. PyPI records confirmed projects such as https://pypi.org/project/openai-agents/; academic references included https://arxiv.org/abs/2407.16741, https://arxiv.org/abs/2405.15793, https://arxiv.org/abs/2606.12329. Existing architecture inventory remains in ../SOURCES.md. 24 upstream GitHub repository candidates were investigated (see candidates.json). Reusable material physically acquired in this pass is from GitHub only. The runtime restricts direct external network access and direct Git transport returned certificate validation failure on the authorized Git endpoint; no insecure bypass was attempted. Non-GitHub registries, archives, file-hosting and academic supplementary payloads were not physically acquired; a genuinely exhaustive internet-wide saturation claim is not supported. Exact historical publisher files and unauthorized copies are intentionally excluded. Large SDKs and agent monorepos remain unimported; this pass prioritized finishing complete license-verified small trees rather than making incomplete copies. VILA-Lab/Dive-into-Claude-Code has a noncommercial-sharealike license; excluded pending intended-use review. Other candidates not admitted are not represented as imported.

## Integrity records
- provenance.json — per-source commit, license, completeness, counts.
- files.json — path-level full directory inventory, Git blob ID, mode, byte count, SHA-256 and code line count.
- SHA256SUMS — checksums for every imported upstream file.
- duplicates.json — duplicate-content relationships, without deleting duplicated files.
- candidates.json — candidate metadata and disposition.
