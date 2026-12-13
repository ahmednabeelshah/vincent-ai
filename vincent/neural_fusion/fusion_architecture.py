"""Fusion-first architecture: complete source inventory, conservative pair screening,
and evidence-gated weight/knowledge consolidation. No external model routing."""
import itertools,json,re
from pathlib import Path
from .source_review import model_inventory
from .frontier_datasets import candidates

ROOT=Path(__file__).parent
REVIEW=ROOT/"resolved_source_review_receipt_2026-12-13.json"
RECOVERY=ROOT/"phase1_preflight_receipt_2026-12-13.json"
DIMENSIONS=("num_hidden_layers","num_experts_per_tok","num_local_experts","n_routed_experts")
SHA=re.compile(r"[a-f0-9]{40}")

def sources():
    audit={x["repo"]:x for x in json.loads(REVIEW.read_text())["student_candidates"]}
    recovery={x["repo"]:x for x in json.loads(RECOVERY.read_text())["recovery"]}
    rows=[]
    for row in model_inventory():
        repo=row["repo"]; a=audit.get(repo,{}); r=recovery.get(repo,{})
        arch=a.get("architecture") or {}
        rows.append({"repo":repo,"tier":row["tier"],"revision":r.get("revision") or a.get("revision"),
                     "architecture":arch,"metadata_status":r.get("status") or a.get("status"),
                     "declared_license":a.get("license_declared"),"integrated":False})
    if len(rows)!=27 or len({x["repo"] for x in rows})!=27:raise ValueError("Source coverage drift")
    return rows

def pair_screen(a,b):
    x,y=a["architecture"],b["architecture"]
    if not x.get("model_type") or not y.get("model_type"):
        route="HOLD_ARCHITECTURE_METADATA"
    elif x["model_type"]!=y["model_type"]:
        route="CROSS_ARCHITECTURE_DISTILLATION"
    elif any(x.get(k) is not None and y.get(k) is not None and x[k]!=y[k] for k in DIMENSIONS):
        route="DIMENSION_MISMATCH_DISTILLATION"
    elif any(x.get(k) is not None and y.get(k) is not None for k in ("num_hidden_layers",)):
        route="COMPATIBILITY_AUDIT_REQUIRED"
    else:
        route="COMPATIBILITY_METADATA_INCOMPLETE"
    return {"sources":[a["repo"],b["repo"]],"route":route,
            "direct_merge_authorized":False,"quantization_identical":x.get("quantization_config")==y.get("quantization_config")}

def blueprint():
    rows=sources()
    pairs=[pair_screen(a,b) for a,b in itertools.combinations(rows,2)]
    return {"architecture":"Vincent Unified Neural Fusion","stage":"FUSION_FIRST",
            "standalone_source_training":False,"standalone_gpt_oss_execution_paused":True,
            "individual_model_execution_plans":"CANCELLED_AS_ACTIVE_ROADMAP",
            "optimization":{"priority":"minimum_wall_clock_and_resources_subject_to_quality",
              "implemented":["semantic_slot_exact_fingerprints","bit_exact_deduplication","unique_input_chunked_fusion","dependency_bound_immutable_receipts","reference_prompt_deduplication","bounded_parallel_DAG_execution","verified_common_ancestor_delta_candidate","exact_expert_permutation_discovery","exact_cross_corpus_groups","bounded_real_checkpoint_header_probe","CPU_acceleration_microbenchmark","training_performance_preflight_contract"],
              "next":["full_pinned_tensor_manifest_and_rights_evidence","actual_expert_alignment_and_graph_validation","real_checkpoint_weight_deduplication","cross_corpus_semantic_review","unified_checkpoint_construction","representative_hardware_training_pilot","fresh_end_to_end_acceptance"],
              "never_auto_prune_approximate_duplicates":True,"never_skip_final_model_validation":True},
            "target":"one independently executable checkpoint with a single tokenizer and native internal computation",
            "target_backbone_selected":False,"source_backbone_permitted":False,"external_model_routing":False,
            "models":rows,"datasets":[{"repo":x["repo"],"phases":[1,2],"retained":True,"admitted":False} for x in candidates()],
            "preserved_prior_teacher":{"repo":"Qwen/Qwen3-32B","checkpoint_step":900,"repeat_training":False},
            "pair_screen":pairs,
            "stages":["source_compatibility_and_rights","verified_same_lineage_weight_merge_where_possible","independently_verified_cross_architecture_response_distillation","unified_trading_training","fresh_trading_acceptance","general_purpose_training"],
            "direct_merge_requirements":["pinned_source_revisions","common_ancestry","tokenizer_identity","tensor_shape_dtype_and_semantics","expert_alignment","compatible_quantization_or_verified_conversion","training_rights","independent_validation"],
            "general_phase_locked":True,"weights_fused":False,"training_performed":False}

def merge_gate(evidence):
    revisions=evidence.get("revisions")
    if not isinstance(revisions,list) or len(revisions)<2 or len(set(revisions))!=len(revisions) or any(not isinstance(r,str) or not SHA.fullmatch(r) for r in revisions):return "HOLD_IDENTITY"
    for key in ("common_ancestry_verified","tokenizer_verified","tensor_schema_verified","tensor_semantics_verified","expert_alignment_verified","numeric_format_verified","training_rights_verified","independent_validation_protocol_ready"):
        if evidence.get(key) is not True:return "HOLD_"+key.upper()
    return "VERIFIED_MERGE_CANDIDATE"

def merge_weights(states,coefficients,evidence):
    """Real neural tensor averaging for verified same-lineage states only."""
    if merge_gate(evidence)!="VERIFIED_MERGE_CANDIDATE":raise ValueError("Merge evidence incomplete")
    states=list(states)
    if len(states)!=len(evidence["revisions"]):raise ValueError("Source/evidence count mismatch")
    from .weights import fuse_state_dicts
    return fuse_state_dicts(states,coefficients,verified_lineage=True)

if __name__=="__main__":
    print(json.dumps(blueprint(),indent=2))
