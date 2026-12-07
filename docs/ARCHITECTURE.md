# Vincent architecture (v0.2)

```
 Vercel (unchanged frontend + api/index.py + orchestrator.py + memory_store.py)   <- hosted-model path, fail-closed auth
 ───────────────────────────────────────────────────────────────────────────────
 vincent/ (new, independent of Vercel: api/index.py does NOT import it, so vercel.json includeFiles stay valid)
   verifiers.py ──► evalab/ (suites, runner, CIs, gate, ablation) ──► registry promotion gate
        │                         ▲
        ▼                         │ held-out + decontamination
   datafactory/ (synth → decontam → dedupe → VERIFY → score → shards, resumable)
        │
        ▼
   training/  algos (SFT KD DML DPO GRPO/RLVR RS) · lora (LoRA/QLoRA/fusion) · merge · tinylm(MoE) · trainer (resume/early-stop)
              hf.py (peft/transformers adapters) · jobs.py (license+memory preflight, dry-run) · estimator · hpo · curriculum · distill
        │  weights (adapter → merged bf16)                       licenses.yaml gates every teacher/student
        ▼
   serve/  registry(versions, aliases, promotion) · backends(transformers | vLLM-upstream | tiny | mock) · app (OpenAI API, SSE, effort)
        ▲
   engine/ router(MLP, bandit) · reasoning(adaptive self-consistency, calibration, tools) · memory(RAG) · engine(effort tiers)
 notebooks/ + configs/ + scripts/train.py : Databricks entry points (DRY_RUN=true by default)
```
Data flow for Vincent-1: verified data → SFT (QLoRA) → rejection-sampling → DPO → GRPO/RLVR → lab gate at every stage → merge → vLLM → `vincent.serve`. After promotion no proprietary API is on the request path (`UpstreamBackend` points at local vLLM). Details per concept: `docs/CONCEPTS.md`; evidence: `docs/RESULTS.md`; plan: `docs/PLAN_7DAY_VINCENT1.md`.
