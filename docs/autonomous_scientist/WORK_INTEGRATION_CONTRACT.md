# Phase 3 ↔ ChatGPT Work Integration Contract (`vri-work-phase3-contract-v1`)

`WorkIntegrationEnvelope` (`vincent/scientist/contracts.py`) provides a cryptographically fingerprinted (`envelope_sha256`), versioned handoff contract covering all 13 required coordination facets between Phase 3 (`research/vincent-autonomous-scientist`) and ChatGPT Work (`research/vincent-integrated-intelligence` / `research/vincent-unified`):

| # | Contract Field | Producer / Purpose |
|---|---|---|
| 1 | `research_objectives` | Four genuine research programmes (`A`, `B`, `C`, `D`) with trading-first specialization |
| 2 | `scientific_hypotheses` | Dynamic hypotheses, competing explanations, discriminating plans, EIG, theory revisions |
| 3 | `architecture_and_algorithm_specs` | `ExpandableArchSpec` (incl. dynamically discovered primitives) + `ComputeAlgorithmIR` specs |
| 4 | `candidate_compilation_receipts` | Static AST audit, step-0 preservation, and CPU benchmark receipts |
| 5 | `experiment_submissions` | `DurableExperimentQueue` job descriptors, dependencies, leases, and fingerprints |
| 6 | `resource_budget` | `Phase3Budget` (free CPU only, `allow_gpu=false`, `allow_paid_compute=false`, `allow_external_llm_api=false`) |
| 7 | `execution_receipts` | Per-cycle 15-step receipts including head-to-head Adaptive vs Fixed/Random/Conventional controls |
| 8 | `independent_verification` | `ImmutableAcceptancePolicy` digest + count of consumed one-time fresh confirmation panels |
| 9 | `research_memory_snapshot` | `ScientificKnowledgeBase` summary, negative-result counts, contradictions, family stats |
| 10 | `checkpoint_references` | Atomic SHA-256 session checkpoint paths and digests for exact continuation & rollback |
| 11 | `candidate_qualification` | VIF `CandidateRegistry` entries (`status="review_ready"` / `"rejected"`, `auto_promoted=false`) |
| 12 | `scheduler_state` | `ContinuousResearchScheduler` tick count, wall time, active lease, `indefinite_scheduling_active=false` |
| 13 | `human_approval_requirements` | Explicit owner gates for canonical promotion, indefinite scheduling, and private 617M execution |
