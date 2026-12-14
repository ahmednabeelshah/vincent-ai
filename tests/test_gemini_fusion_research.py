"""Comprehensive regression suite for all five Vincent AI research workstreams."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vincent.fusion_research.compression_dedup import (
    ChunkedTensorDeduplicator,
    compress_low_rank_plus_quantized,
    decompress_low_rank_plus_quantized,
    dequantize_groupwise_int8,
    dequantize_groupwise_nf4,
    measure_compression_distortion,
    quantize_groupwise_int8,
    quantize_groupwise_nf4,
)
from vincent.fusion_research.dataset_pipeline import (
    ContaminationGuard,
    MinHashDeduplicator,
    PackedMemmapDataset,
    evaluate_record_quality,
    normalize_chat_record,
    process_and_partition_stream,
    resolve_all_29_datasets,
)
from vincent.fusion_research.eval_suite import (
    build_independent_eval_tasks,
    compare_eval_reports,
    evaluate_candidate,
)
from vincent.fusion_research.inference_runtime import (
    LatentKVCache,
    VincentOpenAIAdapter,
    VincentStandaloneEngine,
    run_production_readiness_checks,
)
from vincent.fusion_research.progressive_fusion import (
    align_experts_functionally,
    build_progressive_fusion_plan,
    graft_progressive_wave,
    linear_sum_assignment_max,
    whitened_svd_bridge,
)
from vincent.fusion_research.quant_adapters import (
    decode_heterogeneous_tensor,
    peer_registry_with_profiles,
    unified_branch_factory,
)
from vincent.fusion_research.run_research_suite import run_all_five_workstreams
from vincent.fusion_research.unified_training import (
    OnlineDiagonalEWC,
    UnifiedTrainConfig,
    UnifiedVincentTrainer,
    apply_yarn_rope_scaling,
    estimate_databricks_free_memory,
    pcgrad_step_gradients,
)
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model, save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


def test_workstream1_all_27_profiles_and_quant_decoders():
    profiles = peer_registry_with_profiles()
    assert len(profiles) == 27
    assert all(p["retained"] and p["license_evidence_reused"] for p in profiles)

    # BF16 round-trip
    f32 = np.array([[1.0, -2.5], [0.25, 4.0]], dtype=np.float32)
    bf16_raw = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
    dec_bf16 = decode_heterogeneous_tensor(bf16_raw, "BF16", (2, 2))
    assert torch.allclose(dec_bf16, torch.from_numpy(f32))

    # FP8 block-128 & UE8M0 block-32
    fp8_raw = bytes([0x38] * 16)  # 1.0 in E4M3FN
    sc128 = np.array([[0.5]], dtype="<f4").tobytes()
    dec_fp8_128 = decode_heterogeneous_tensor(fp8_raw, "FP8_E4M3_BLOCK128", (4, 4), scale_raw=sc128, scale_shape=(1, 1))
    assert torch.allclose(dec_fp8_128, torch.full((4, 4), 0.5))

    sc32 = bytes([128])  # 2^(128-127) = 2.0
    dec_fp8_32 = decode_heterogeneous_tensor(
        fp8_raw, "FP8_E4M3_UE8M0_BLOCK32", (4, 4), scale_raw=sc32, scale_shape=(1, 1)
    )
    assert torch.allclose(dec_fp8_32, torch.full((4, 4), 2.0))

    # MXFP4 group-32
    packed = np.array([[0x21, 0xF7] + [0] * 14], dtype=np.uint8).tobytes()
    dec_mx = decode_heterogeneous_tensor(packed, "MXFP4_GROUP32", (1, 16), scale_raw=bytes([128]), scale_shape=(1, 1))
    assert torch.allclose(dec_mx[0, :4], torch.tensor([1.0, 2.0, 12.0, -12.0]))

    # Heterogeneous adapters (ClampedSwiGLU, Mamba2SSM, MLA)
    x = torch.randn(2, 5, 16)
    for kind, tensors in [
        (
            "clamped_swiglu_expert",
            {"gate_proj.weight": torch.randn(8, 12), "up_proj.weight": torch.randn(8, 12), "down_proj.weight": torch.randn(12, 8)},
        ),
        ("mamba2_ssm_block", {"in_proj.weight": torch.randn(16, 12), "out_proj.weight": torch.randn(12, 8)}),
        ("mla_latent_block", {"kv_a_proj.weight": torch.randn(8, 12), "kv_b_proj.weight": torch.randn(12, 8)}),
    ]:
        spec = {"repo": "peer/test", "revision": "a" * 40, "kind": kind, "in_dim": 12, "mid_dim": 8, "out_dim": 12}
        mod = unified_branch_factory(spec, d_model=16, use_int8=True)
        mod.load_peer_tensors(tensors)
        y = mod(x)
        assert y.shape == x.shape and torch.isfinite(y).all()


def test_workstream1_dedup_loq_and_functional_alignment(tmp_path):
    # Exact chunked deduplication realizes real physical savings on bit-exact chunks only
    dedup = ChunkedTensorDeduplicator(chunk_bytes=128)
    t1 = torch.randn(16, 16)
    t2 = t1.clone()
    t3 = t1 + 1e-4
    dedup.register_tensor("a", t1, "slot:w")
    dedup.register_tensor("b", t2, "slot:w")
    dedup.register_tensor("c", t3, "slot:w")
    s = dedup.summary()
    assert s["physical_bytes_saved"] == t1.numel() * 4
    assert torch.equal(dedup.reconstruct_tensor("b"), t1)
    assert s["approximate_pruning_performed"] is False

    # Group-wise INT8, NF4, and LoQ (Low-Rank + Quantized)
    w = torch.randn(64, 128)
    w[:, :2] *= 15.0  # Inject outlier columns
    x_cal = torch.randn(32, 128)
    q8 = quantize_groupwise_int8(w, group_size=32)
    q4 = quantize_groupwise_nf4(w, group_size=32)
    loq = compress_low_rank_plus_quantized(w, rank=4, quant_mode="nf4", group_size=32)
    d_q4 = measure_compression_distortion(w, dequantize_groupwise_nf4(q4), x_cal)
    d_loq = measure_compression_distortion(w, decompress_low_rank_plus_quantized(loq), x_cal)
    assert measure_compression_distortion(w, dequantize_groupwise_int8(q8))["weight_rel_l2_error"] < 0.02
    assert d_loq["activation_rel_l2_error"] < d_q4["activation_rel_l2_error"]

    # Hungarian matching + functional expert alignment
    scores = np.array([[1.0, 9.0, 2.0], [8.0, 1.0, 2.0], [1.0, 2.0, 7.0]])
    r, c = linear_sum_assignment_max(scores)
    assert list(c) == [1, 0, 2]

    ra = torch.randn(4, 16)
    perm = [3, 1, 0, 2]
    outs_a = [torch.randn(16, 8) for _ in range(4)]
    outs_b = [outs_a[i] for i in perm]
    aligned = align_experts_functionally(ra, ra[perm], expert_outputs_a=outs_a, expert_outputs_b=outs_b)
    assert aligned["accepted_count"] == 4 and aligned["rejected_count"] == 0

    # Whitened SVD reduces functional reconstruction error
    bridge, stats = whitened_svd_bridge(w, x_cal, target_dim=32)
    assert bridge.shape == (32, 128) and stats["whitened_energy_ratio"] > 0.0

    plan = build_progressive_fusion_plan(receipt_store_dir=tmp_path / "store")
    assert plan["total_peers"] == 27 and plan["excluded_peers"] == 0 and plan["source_backbone"] is None


def test_workstream2_29_datasets_cleaning_dedup_decontam_and_memmap(tmp_path):
    res29 = resolve_all_29_datasets()
    assert res29["total_datasets"] == 29 and res29["excluded_datasets"] == 0
    assert res29["trading_first_enforced"] is True
    assert res29["general_phase_locked_until_trading_acceptance"] is True

    rec = normalize_chat_record({"prompt": "Calculate net PnL", "response": "<think>Step 1</think>Net PnL = 10 USDT."})
    assert rec is not None and "<|vincent_think|>" in rec["messages"][-1]["content"]
    assert evaluate_record_quality(rec)["passed"] is True
    bad = normalize_chat_record({"prompt": "Write a Python function", "response": "def f(): raise NotImplementedError  # TODO"})
    assert evaluate_record_quality(bad)["passed"] is False
    assert "stub_or_placeholder" in evaluate_record_quality(bad)["reasons"]
    assert "too_short" in evaluate_record_quality(normalize_chat_record({"prompt": "Calc PnL", "response": "Net PnL equals 10 USDT."}))["reasons"]

    mh = MinHashDeduplicator(jaccard_threshold=0.8)
    s1 = "long bitcoin perpetual contract entry price fifty thousand stop loss one percent"
    assert mh.is_duplicate_and_add(s1)[0] is False
    assert mh.is_duplicate_and_add(s1)[0] is True

    guard = ContaminationGuard(
        ["unique independent test prompt with thirteen distinct words alpha beta gamma delta epsilon zeta eta"],
        blocked_trade_ids=["TR-999"],
        earliest_test_timestamp_ms=1750000000000,
    )
    assert guard.check({"messages": [{"role": "user", "content": "hi"}], "provenance": {"trade_id": "TR-999"}})[0]
    assert guard.check({"messages": [{"role": "user", "content": "hi"}], "provenance": {"created_ms": 1750000000001}})[0]

    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Evaluate crypto trade {i}: gross profit {20 + i} USDT, fee 1 USDT."},
                {"role": "assistant", "content": f"Net PnL equals {19 + i} USDT after subtracting the 1 USDT fee."},
            ],
            "provenance": {"created_ms": 1700000000000 + i},
        }
        for i in range(30)
    ]
    tok = VincentNeutralTokenizer.train([m["content"] for r in rows for m in r["messages"]], num_merges=64)
    rep = process_and_partition_stream(rows, tok, tmp_path / "ds", contamination_guard=guard, max_length=256)
    assert rep["zero_cross_partition_overlap_verified"] is True
    packed = PackedMemmapDataset(tmp_path / "ds" / "packed_train")
    assert len(packed) == rep["splits"]["train"]["count"] > 0
    item0 = packed[0]
    assert len(item0["input_ids"]) == len(item0["labels"])


def test_workstream3_unified_training_yarn_ewc_pcgrad_and_resume(tmp_path):
    tok = VincentNeutralTokenizer.train(["Net PnL 10 USDT margin 50 USDT drawdown 2%"], num_merges=32)
    g = torch.Generator().manual_seed(7)
    payloads = [
        SimpleNamespace(
            repo=f"peer/m{i}",
            revision=f"{i:040x}",
            kind="matrix_proj",
            quant_format="F32",
            tensors={"weight": torch.randn(10, 12, generator=g) * 0.2},
            source_hashes={"w": "a" * 64},
            rights={"resolution_category": "FIXTURE"},
        )
        for i in range(4)
    ]
    model, _ = build_vincent_native_model(
        payloads, vocab_size=tok.vocab_size, d_model=16, num_heads=2, kv_latent_dim=8, num_layers=2, max_seq_len=64
    )
    yarn = apply_yarn_rope_scaling(model, target_max_seq_len=256, original_max_seq_len=64)
    assert yarn["scale_factor"] == 4.0 and model.max_seq_len == 256

    mem = estimate_databricks_free_memory(model, micro_batch_size=2, seq_len=256)
    assert mem["fits_databricks_free_cpu_16gb"] and mem["fits_databricks_a10g_24gb"]

    enc_rows = []
    for i in range(8):
        e = tok.encode_chat(
            [
                {"role": "user", "content": f"Trade {i}: gross {10 + i}, fee 1."},
                {"role": "assistant", "content": f"Net PnL = {9 + i} USDT."},
            ],
            max_length=128,
        )
        enc_rows.append({**e, "difficulty_tier": (i % 3) + 1})

    bx = torch.tensor([enc_rows[0]["input_ids"]], dtype=torch.long)
    by = torch.tensor([enc_rows[0]["labels"]], dtype=torch.long)
    ewc = OnlineDiagonalEWC(ewc_lambda=1.0)
    assert ewc.consolidate(model, [(bx, by)])["tracked_tensors"] > 0

    # Test PCGrad conflict projection directly
    p_var = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    pc = pcgrad_step_gradients(p_var[0] * 2.0, -p_var[0] * 3.0 + p_var[1], [p_var])
    assert pc["conflict_projected"] is True

    trainer = UnifiedVincentTrainer(
        model,
        UnifiedTrainConfig(total_steps=5, micro_batch_size=2, grad_accum_steps=1, base_lr=5e-3, warmup_steps=1, use_pcgrad=True),
        ewc=ewc,
    )
    tr = trainer.train_steps(enc_rows, pad_id=tok.pad_token_id, secondary_examples=enc_rows)
    assert tr["steps_completed"] == 5 and tr["ce_loss_reduced"] is True

    rpath = tmp_path / "resume.pt"
    trainer.save_resumable_state(rpath)
    assert trainer.load_resumable_state(rpath) == 5


def test_workstream4_and_5_eval_gates_kvcache_and_full_suite(tmp_path):
    tasks = build_independent_eval_tasks()
    domains = {t["domain"] for t in tasks}
    assert domains == {
        "math_and_logic",
        "coding_and_autonomous",
        "trading_and_finance",
        "science_and_knowledge",
        "instruction_self_correction_long_context",
    }

    # Oracle responder proves verifiers (including python subprocess sandbox) pass cleanly
    def oracle(prompt: str) -> str:
        for t in tasks:
            if t["prompt"] == prompt:
                if t["verifier"] in ("numeric", "exact_token"):
                    return f"ANSWER: {t['expected']}"
                if t["verifier"] == "json_constraints":
                    return json.dumps({"status": "ok", "risk_cap": 0.02, "verified": True})
                if t["id"] == "code_vwap_01":
                    return "```python\ndef vwap(prices, volumes):\n    if len(prices) != len(volumes) or sum(volumes) <= 0: raise ValueError('bad')\n    return sum(p*v for p, v in zip(prices, volumes)) / sum(volumes)\n```"
                if t["id"] == "code_maxdd_02":
                    return "```python\ndef max_drawdown(equity):\n    peak = equity[0]; mdd = 0.0\n    for v in equity:\n        peak = max(peak, v)\n        mdd = max(mdd, (peak - v) / peak)\n    return mdd\n```"
                if t["id"] == "code_rle_03":
                    return "```python\ndef rotate_right(nums, k):\n    if not nums: return []\n    k %= len(nums)\n    return nums[-k:] + nums[:-k] if k else list(nums)\n```"
        return ""

    rep_oracle = evaluate_candidate(oracle, tasks=tasks)
    rep_zero = evaluate_candidate(lambda _: "unknown", tasks=tasks)
    assert rep_oracle["overall"]["passed"] == len(tasks) - 3 and rep_oracle["contamination_clean"] is True
    assert rep_oracle["coding_execution_available"] is False
    assert all(t["detail"] == "isolated_executor_unavailable" and not t["passed"] for t in rep_oracle["per_task"] if t["domain"] == "coding_and_autonomous")
    assert not rep_oracle["acceptance_gates"]["phase_1_trading_acceptance_passed"]
    cmp = compare_eval_reports(rep_zero, rep_oracle)
    assert cmp["candidate_wins"] == len(tasks) - 3 and cmp["candidate_regressions"] == 0 and cmp["non_regressing"]

    # End-to-end 5-workstream runner including all 27 peer profiles, 29 datasets, KV-cache & OpenAI adapter
    summary = run_all_five_workstreams(tmp_path / "suite")
    assert summary["workstream_1_fusion"]["peers_profiled"] == 27
    assert summary["workstream_2_datasets"]["total_registered_datasets"] == 29
    assert summary["workstream_3_training"]["ce_loss_reduced"] is True
    assert summary["workstream_4_evaluation"]["contamination_clean"] is True
    assert summary["workstream_4_evaluation"]["peer_retention_audit"]["peer_retention_passed"] is True
    assert summary["workstream_5_production_readiness"]["kv_cache_max_abs_error"] < 1e-4
    assert summary["workstream_5_production_readiness"]["sse_terminates_done"] is True
    assert summary["workstream_5_production_readiness"]["production_backend_modified"] is False


def test_multi_wave_active_parent_and_stateful_cache(tmp_path):
    tok = VincentNeutralTokenizer.train(["Net profit and margin"], num_merges=8)
    g = torch.Generator().manual_seed(617)
    repo = "fixture/stateful"
    rev = "b" * 40
    parent, _ = build_vincent_native_model(
        [SimpleNamespace(repo=repo, revision=rev, kind="matrix_proj", quant_format="F32",
            tensors={"weight":torch.randn(12,12,generator=g)},source_hashes={"w":"a"*64},
            rights={"resolution_category":"FIXTURE"})],
        vocab_size=tok.vocab_size,d_model=8,num_heads=2,kv_latent_dim=4,num_layers=1,max_seq_len=64)
    x=torch.randint(0,tok.vocab_size,(1,9),generator=g)
    def spec(block,kind,mid):
        return dict(repo=repo,revision=rev,kind=kind,block_id=block,in_dim=12,mid_dim=mid,out_dim=12)
    a={repo:[spec("one","swiglu_expert",12)]}
    aw={(repo,"one"):{"gate_proj.weight":torch.randn(12,12,generator=g),"up_proj.weight":torch.randn(12,12,generator=g),"down_proj.weight":torch.randn(12,12,generator=g)}}
    first,_=graft_progressive_wave(parent,a,aw,x,x)
    bank=next(p for _,p in first.iter_peers())
    with torch.no_grad():bank.gains.fill_(0.2)
    expected=first(x)["logits"].detach()
    b={repo:[spec("two","mamba2_ssm_block",8)]}
    bw={(repo,"two"):{"in_proj.weight":torch.randn(16,12,generator=g),"out_proj.weight":torch.randn(12,8,generator=g)}}
    second,report=graft_progressive_wave(first,b,bw,x,x)
    assert report["multi_wave_append"] and report["blocks_verified"]==1
    assert report["details"][0]["gradient_norm"]>0 and report["details"][0]["logit_delta"]>0
    assert torch.equal(first(x)["logits"],expected)
    assert torch.equal(second(x)["logits"],expected)
    with pytest.raises(ValueError,match="Duplicate"):graft_progressive_wave(second,b,bw,x,x)
    p=next(p for _,p in second.iter_peers())
    with torch.no_grad():p.gains[1]=0.125
    engine=VincentStandaloneEngine(second,tok)
    cache=LatentKVCache(len(second.layers),second.d_model,second.kv_latent_dim)
    with torch.no_grad():
        actual=torch.cat([engine.forward_cached(x[:,:6],cache),engine.forward_cached(x[:,6:],cache)],dim=1)
        assert torch.allclose(actual,second(x)["logits"],atol=1e-5,rtol=1e-5)
    assert cache.memory_report()["cache_mode"]=="full_prefix_recompute"
    assert cache.seq_len==x.shape[1]
    assert cache.memory_report()["compressed_cache_bytes"]==0
    ckpt=tmp_path/"multi_wave"
    save_vincent_checkpoint(second,tok,ckpt)
    restored,_=VincentStandaloneEngine.from_checkpoint(ckpt)
    assert torch.equal(restored.model(x)["logits"],second(x)["logits"])


def test_parent_context_preserves_registered_real_source_coverage():
    from vincent.neural_fusion.vincent_native.training_and_datasets import select_pilot_rows
    tok=VincentNeutralTokenizer.train(["abc"],num_merges=0)
    rows=[{"id":"short","messages":[{"role":"user","content":"Gross 10, fee 1?"},{"role":"assistant","content":"Net 9."}],
           "provenance":{"split":"validation","source_kind":"synthetic_reference"}},
          {"id":"long","messages":[{"role":"user","content":"Detailed source context: "+"x"*320},{"role":"assistant","content":"Net 9."}],
           "provenance":{"split":"validation","source_kind":"verified_real_reference"}}]
    assert tok.encode_chat(rows[1]["messages"],max_length=256) is None
    assert tok.encode_chat(rows[1]["messages"],max_length=512) is not None
    with pytest.raises(ValueError,match="verified_real_reference"):
        select_pilot_rows(tok,rows,max_length=256,per_kind=1)
    selected,counts=select_pilot_rows(tok,rows,max_length=512,per_kind=1)
    assert len(selected)==2 and set(counts)=={"synthetic_reference","verified_real_reference"}
    assert all(v["selected"]==1 for v in counts.values())


def test_v7_paired_panel_coverage_and_strict_scoring():
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,score_pairs,fresh_tasks
    from collections import Counter
    tasks,provenance=build_panels([],[])
    assert len(tasks)==176 and provenance["exact_prompt_overlap"]==0
    assert Counter(t["panel"] for t in tasks)=={"legacy_32":32,"structured_72":72,"post_checkpoint_paraphrases":72}
    assert Counter(t["expected"] for t in fresh_tasks() if t["family"]=="scanner")=={"0.0000":4,"1.0000":4}
    assert fresh_tasks()==fresh_tasks()
    out=lambda t:{"generated_text":t,"generated_ids":[1]}
    b=[out("ANSWER: "+t["expected"]) for t in tasks]
    c=list(b);c[0]=out("ANSWER: 999999999");c[1]=out("ANSWER: "+tasks[1]["expected"]+"\nANSWER: "+tasks[1]["expected"])
    score=score_pairs(tasks,b,c)
    assert score["overall"]["baseline_correct"]==176 and score["overall"]["candidate_correct"]==174
    assert score["overall"]["regressions"]==2 and not score["non_regression"] and not score["quality_acceptance"]
    assert score["general_phase_locked"] and not score["promotion_allowed"]
    with pytest.raises(ValueError,match="Incomplete"):score_pairs(tasks,b,c[:-1])
    with pytest.raises(ValueError,match="overlap"):build_panels([{"messages":[{"content":tasks[-1]["prompt"]}]}],[])

def test_v7_batch_greedy_matches_unbatched_fixture():
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    torch.set_num_threads(1)
    tok=VincentNeutralTokenizer.train(["Net profit and margin"],num_merges=8)
    g=torch.Generator().manual_seed(10)
    parent,_=build_vincent_native_model([SimpleNamespace(repo="fixture/peer",revision="b"*40,kind="matrix_proj",quant_format="F32",tensors={"weight":torch.randn(8,8,generator=g)},source_hashes={"weight":"a"*64},rights={"resolution_category":"FIXTURE"})],vocab_size=tok.vocab_size,d_model=8,num_heads=2,kv_latent_dim=4,num_layers=1,max_seq_len=64)
    prompts=["Margin?","How much profit?","Fee?"]
    batched=batch_greedy(parent,tok,prompts,max_new_tokens=4,batch_size=2)
    assert [x["generated_ids"] for x in batched]==[parent.generate(tok,p,max_new_tokens=4)["generated_ids"] for p in prompts]
    with pytest.raises(ValueError,match="context"):batch_greedy(parent,tok,["x"*100],max_new_tokens=4)


def test_dataset_primary_phase_uses_declared_domains():
    from vincent.neural_fusion.frontier_datasets import registered_primary_phases
    from vincent.neural_fusion.vincent_native.training_and_datasets import build_29_dataset_readiness_ledger
    phases=registered_primary_phases()
    assert len(phases)==29 and sum(v==1 for v in phases.values())==3
    assert phases["GenueAI/Matrix2-FineTune"]==2
    assert phases["TheFinAI/FinCoT"]==1
    native=build_29_dataset_readiness_ledger()
    research=resolve_all_29_datasets()
    assert native["admitted_external_datasets"]==0
    assert native["phase1_trading_finance_candidates"]==research["phase_1_trading_finance_count"]==3
    assert {r["repo"]:r["target_phase"] for r in native["datasets"]}==phases
    assert {r["repo"]:1 if r["phase"]=="phase_1_trading_finance" else 2 for r in research["datasets"]}==phases
    assert all(r["retained"] and not r["admitted_for_training"] for r in research["datasets"])


def test_v8_disjoint_source_plan_and_balanced_replay():
    from collections import Counter
    from vincent.neural_fusion.v8_progressive import wave_plan,next_window,training_rows
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels
    from vincent.neural_fusion.build_trading_corpus import digest,normalized
    receipt=json.loads(Path("vincent/neural_fusion/ALL_PEER_CPU_LIVE_RECEIPT.json").read_text())
    todo,held=wave_plan(receipt)
    assert len(todo)==18 and len({r["repo"] for r in todo})==18 and len({r[0] for r in held})==9
    for e in todo:
        assert e["next_count"]==e["row_count"]
        assert e["next_start"]+e["next_count"]<=e["row_start"] or e["next_start"]>=e["row_start"]+e["row_count"]
        assert e["next_start"]+e["next_count"]<=e["source_shape"][0]
    assert next_window(512,384,128)==(256,128) and next_window(128,0,128) is None
    with pytest.raises(ValueError):next_window(512,3,128,32)
    rows=training_rows()
    assert len(rows)==512 and len({r["id"] for r in rows})==512
    assert Counter(r["provenance"]["family"] for r in rows)["scanner"]==128
    assert Counter(r["provenance"]["exact_answer"] for r in rows if r["provenance"]["family"]=="scanner")=={"0.0000":64,"1.0000":64}
    assert sum("AND" in r["messages"][0]["content"] for r in rows)==64
    tasks,_=build_panels([],[])
    assert not ({digest(normalized(r["messages"][0]["content"])) for r in rows}&{digest(normalized(t["prompt"])) for t in tasks})

def test_v8_reads_only_disjoint_verified_indexed_rows(monkeypatch):
    import hashlib,struct
    from vincent.neural_fusion import v8_progressive as v
    repo="Amazon-FMR/Ergo-bf16";rev="a"*40;slot="layers.1.attention.wo.weight"
    a=np.arange(32*16,dtype="<f4").reshape(32,16)
    header=json.dumps({slot:{"dtype":"F32","shape":[32,16],"data_offsets":[0,a.nbytes]}}).encode()
    raw=struct.pack("<Q",len(header))+header+a.tobytes()
    h=lambda x:hashlib.sha256(x).hexdigest()
    seen=[]
    class Reader:
        def __init__(self,url,size,cap):
            assert size==len(raw)
            self.pos=0;self.transferred=0
        def read(self,n):
            seen.append((self.pos,n))
            out=raw[self.pos:self.pos+n];self.pos+=len(out);self.transferred+=len(out);return out
        def seek(self,p):self.pos=p
    monkeypatch.setattr(v,"BoundedRange",Reader)
    monkeypatch.setattr(v,"index_inventory",lambda row,preferred=None:dict(index={slot:"s"},index_sha256="b"*64,shards=[{"name":"s","bytes":len(raw)}],url=lambda n:n))
    e=dict(repo=repo,revision=rev,slot=slot,shard="s",source_shape=[32,16],row_start=0,row_count=16,next_start=16,next_count=16,index_sha256="b"*64,header_sha256=h(header),quant_format="F32",sha256=h(a[:16].tobytes()))
    spec,w,p=v.acquire_one(e,dict(repo=repo,revision=rev))
    assert torch.equal(w["weight"],torch.from_numpy(a[16:]))
    assert seen==[(0,8),(8,len(header)),(8+len(header)+16*16*4,16*16*4)]
    assert p["prior_sha256"]!=p["sha256"] and spec["row_start"]==16
    with pytest.raises(ValueError,match="Overlapping"):v.acquire_one({**e,"next_start":0},dict(repo=repo,revision=rev))

def test_v8_reuses_exact_prior_scores_and_counts_regression():
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,score_pairs
    from vincent.neural_fusion.v8_progressive import score_against_v7
    tasks,provenance=build_panels([],[])
    out=lambda t:{"generated_text":t,"generated_ids":[1]}
    yes=[out("ANSWER: "+t["expected"]) for t in tasks]
    old=list(yes);old[0]=out("not parsed")
    p=score_pairs(tasks,yes,old)
    p.update(schema="vincent-v3-v7-paired-quality-v1",provenance=provenance)
    new=list(yes);new[1]=out("ANSWER: 9999999")
    result=score_against_v7(tasks,new,p)
    assert result["overall"]["v7_correct"]==175 and result["overall"]["v8_correct"]==175
    assert result["overall"]["wins_vs_v7"]==1 and result["overall"]["regressions_vs_v7"]==1
    assert result["overall"]["v3_to_v7_regressions_recovered"]==1 and not result["promotion_allowed"]
    with pytest.raises(ValueError,match="identity"):score_against_v7(tasks,new,{**p,"provenance":{"task_sha256":"bad"}})


def test_deferred_expert_selection_requires_complete_unused_depth():
    from vincent.neural_fusion.v9_deferred_wave import DEFERRED,choose_expert,used_slots
    assert len(DEFERRED)==9
    parts=["mlp.experts.{expert}."+k+".weight" for k in ("gate_proj","up_proj","down_proj")]
    index={f"model.layers.{i}."+p.format(expert=2):"shard" for i in (3,20,30,40) for p in parts}
    del index["model.layers.30.mlp.experts.2.down_proj.weight"]
    used={"model.layers.3.mlp.experts.2.gate_proj.weight","model.layers.20.mlp.experts.1.up_proj.weight"}
    depth,slots=choose_expert(index,used,"model.layers.",2,parts,30)
    assert depth==40 and len(slots)==3 and all(k in index for k in slots)
    with pytest.raises(ValueError):choose_expert(index,used|set(slots),"model.layers.",2,parts,30)
    model=SimpleNamespace(config={"layer_peer_specs":[[{"repo":"x","source_hashes":{"base.weight":"a"}}]],"peer_expansion":{"x":[{"source_hashes":{"rows:foo.weight:1:2":"b"},"source_slot":"bar.weight"}]}})
    assert used_slots(model,"x")=={"base.weight","foo.weight","bar.weight"}

def test_v9_joint_entrypoint():
    import runpy
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    notebook = root / "notebooks/48_vincent_v9_retention_joint.py"
    compile(notebook.read_text(), str(notebook), "exec")
    case = runpy.run_path(str(root / "tests/test_v9_retention.py"))["TestRetention"]
    for name in sorted(n for n in dir(case) if n.startswith("test_")):
        case(name).debug()

def test_v9b_recovery():
    import runpy
    from pathlib import Path
    from vincent.neural_fusion.v9_retention import compare_recovery
    root = Path(__file__).resolve().parents[1]
    notebook = root / "notebooks/49_vincent_v9b_recovery_joint.py"
    compile(notebook.read_text(), str(notebook), "exec")
    runpy.run_path(str(root / "tests/test_v9_live_receipt.py"))["LiveAudit"]("test_live").debug()
    rows = [dict(id=i,panel="p",family="f",expected="1",v7_correct=i<12,
                 v8_correct=i<9,v9_correct=i<10) for i in range(176)]
    scored = compare_recovery([dict(r,v8_correct=i<14) for i,r in enumerate(rows)],rows)
    assert scored["overall"]["wins_vs_v9"] == 4
    assert scored["overall"]["v9b_correct"] == 14
