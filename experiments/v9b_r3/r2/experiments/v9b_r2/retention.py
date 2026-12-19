"""Evaluator-only historical regression audit. Never import into either research notebook."""
from gates import require, INV, digest, sha64
from evaluation import fixed

def historical(tasks,parent,candidate,tokenizer,freeze,guard):
    """Use only in a separate, closed evaluator after candidate lock and exclusion review.
    parent and candidate must each expose the pinned Vincent forward and generate interfaces.
    """
    from vincent.neural_fusion.paired_checkpoint_eval import canonical_hash, batch_greedy, score_pairs
    require(sha64(freeze["candidate_sha256"]) and freeze["parent_manifest"]==INV["parent"]
            and freeze["custodian_verified"] is True and freeze["tokenizer"]==tokenizer.sha256()
            and freeze["consumed"] is False and freeze["disabled_parity"] is True,"evaluator identity")
    require(canonical_hash(tasks)==INV["blocked_panel"] and len(tasks)==176,"historical panel")
    def evaluate(model):
        prompts=[t["prompt"] for t in tasks]
        outputs=batch_greedy(model,tokenizer,prompts,max_new_tokens=64,batch_size=4,progress_check=guard)
        selected=[]
        for panel in sorted({t["panel"] for t in tasks}):
            ids=[i for i,t in enumerate(tasks) if t["panel"]==panel]
            selected.extend([ids[0],ids[-1]])
        require(len(set(selected))==6,"parity sample")
        for i in selected:
            guard()
            one=model.generate(tokenizer,prompts[i],max_new_tokens=64,temperature=0.)
            require(one["generated_ids"]==outputs[i]["generated_ids"],"single/batch mismatch")
        return outputs
    paired=score_pairs(tasks,evaluate(parent),evaluate(candidate))
    rows=paired["details"]
    decision=fixed([r["baseline_correct"] for r in rows],[r["candidate_correct"] for r in rows],
                   [r["family"]=="scanner" for r in rows],INV["blocked_panel"])
    return dict(freeze=digest(freeze),fixed=decision,paired=paired["overall"],families=paired["families"],
                single_checks_per_model=6,independent_acceptance=False,promotion=False)
