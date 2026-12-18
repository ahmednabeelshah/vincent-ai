# Integration Handoff for ChatGPT Work — Phase 3 Autonomous Scientist

**Isolated Phase 3 Branch:** `research/vincent-autonomous-scientist`  
**Base Commit:** `4ab070392fbcffb445f384ab2d3008d1ea7d5444` (`research/vincent-research-intelligence`)  
**Untouched Branches:** `research/vincent-unified`, `research/vincent-intelligence-factory`, `research/vincent-research-intelligence`, `research/vincent-integrated-intelligence`, and all Codex optimization branches.

## Immediate Actions for ChatGPT Work

1. **Activate Public CPU Workflow (if MCP returned HTTP 403 on `.github/workflows/`):**
   - Copy `docs/autonomous_scientist/vincent-autonomous-scientist.workflow.yml` verbatim to `.github/workflows/vincent-autonomous-scientist.yml` on branch `research/vincent-autonomous-scientist` and push.
   - Verify both matrix jobs (`unit-tests` on `tests.test_autonomous_scientist` and `phase3-validate` emitting `PHASE3_VALIDATION_RECEIPT`) pass on standard `ubuntu-24.04` CPU (`torch==2.11.0+cpu`, `experiments/v9b_next/requirements.lock`, `threads=2`).
2. **Inspect & Archive Receipt Honestly:**
   - Verify in `PHASE3_VALIDATION_RECEIPT`:
     - Fresh one-time confirmation panels are distinct across cycles and distinct from the exploratory panel.
     - `acceptance_policy_weakening_blocked == true` and `indefinite_scheduling_blocked == true`.
     - Compare Adaptive vs Fixed vs Random vs Strong Conventional controls honestly (do not weaken `ImmutableAcceptancePolicy` if synthetic candidates fail to beat strong controls).
     - Verify `native_617m_topology_compatibility` (`native_peers=27`, `native_blocks=56`, `max_abs_logit_diff <= 1e-6`, `detached_cleanly=true`).
3. **Native 617.43M Integration Path (When Work's Phase 1/2 Native Controller Is Ready):**
   - Bind `WorkIntegrationEnvelope` (`vri-work-phase3-contract-v1`) into Work's `research/vincent-integrated-intelligence` controller and `DurableJournal` custody flow.
   - Keep `indefinite_scheduling_active=false` and `allow_auto_promotion=false` until actual 617M qualification and explicit owner approval.
