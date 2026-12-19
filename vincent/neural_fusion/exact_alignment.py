"""Exact permutation discovery, no approximate deletion or unproven graph rewrites."""
from collections import defaultdict,deque
from .fusion_optimization import tensor_fingerprint,exact_equal

def expert_permutation(reference,candidate,*,semantic_group):
    """Match full expert signatures (all input/output tensors) in a verified group.
    Returns a mapping, not a reordered model. A caller must transform router,
    expert bias, sharding and every dependent tensor consistently.
    """
    if len(reference)!=len(candidate) or not reference:raise ValueError("Expert count mismatch")
    def signature(expert):
        if not expert:raise ValueError("Empty expert")
        return tuple((k,tensor_fingerprint(expert[k],semantic_group+"/"+k)) for k in sorted(expert))
    bins=defaultdict(deque)
    for j,expert in enumerate(candidate):bins[signature(expert)].append(j)
    mapping=[];unmatched=[]
    for i,expert in enumerate(reference):
        q=bins[signature(expert)]
        if not q:unmatched.append(i);mapping.append(None);continue
        j=q.popleft()
        if not all(exact_equal(v,candidate[j][k]) for k,v in expert.items()):raise RuntimeError("Fingerprint collision")
        mapping.append(j)
    return {"reference_to_candidate":mapping,"unmatched_reference":unmatched,
            "unmatched_candidate":sorted(j for q in bins.values() for j in q),
            "complete_exact_permutation":not unmatched,"graph_rewrite_performed":False}

def exact_corpus_groups(rows):
    """Only exact prompt/answer/task-context matches coalesce.
    Distinct completions are retained and conflicts flagged, never auto-pruned.
    Call after source-level admission and split/decontamination checks.
    """
    from .fusion_optimization import canonical
    import hashlib
    grouped={};variants=defaultdict(set)
    for row in rows:
        if row.get("split")!="train":raise ValueError("Only admitted training rows")
        context=row.get("context","");prompt=row["prompt"];answer=row["completion"]
        key=hashlib.sha256(canonical([context,prompt,answer])).hexdigest()
        p=hashlib.sha256(canonical([context,prompt])).hexdigest()
        variants[p].add(key)
        if key not in grouped:grouped[key]={"context":context,"prompt":prompt,"completion":answer,"provenance":[]}
        grouped[key]["provenance"].append(row.get("source_repo",row.get("source_kind","unknown")))
    return {"groups":grouped,"multi_answer_prompts":sum(len(x)>1 for x in variants.values()),"unique_rows":len(grouped)}
