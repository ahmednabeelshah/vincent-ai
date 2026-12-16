"""Actual Vincent graph classes with tiny random matrices, never private checkpoint weights."""
import os, unittest, json, importlib.util
import bootstrap_r3
from gates import INV, digest
from attribution import resolve, intervene, B, P
from curriculum import build
from native_screen import fingerprint, mapping, stage_trace, decode
from ledger_data import lessons
from sidecar import IsolatedReadout, Table

def fixture(torch,seed=127):
    from vincent.neural_fusion.vincent_native.architecture import (
        VincentNativeLM, CHECKPOINT_SCHEMA, HeterogeneousPeerBranch)
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.expanded_fusion import install_blocks
    tok=VincentNeutralTokenizer([])
    torch.manual_seed(seed)
    specs=[]; expansions={}
    for p in INV["sources"]:
        params=dict(repo=p["repo"],revision=p["revision"],in_dim=8,out_dim=8)
        specs.append(dict(params,kind="matrix_proj"))
        expansions[p["repo"]]=[dict(params,kind=b["kind"],block_id=b["block_id"] or "fixture-"+b["id"],
                          source_hashes={"fixture":digest(b["id"])}) for b in INV["blocks"] if b["peer"]==p["id"]]
    m=VincentNativeLM(dict(schema=CHECKPOINT_SCHEMA,source_backbone=None,external_model_routing=False,
             vocab_size=265,d_model=16,num_heads=2,kv_latent_dim=8,max_seq_len=512,
             use_int8_peer_weights=False,layer_peer_specs=[specs[i:i+9] for i in range(0,27,9)]))
    def factory(spec,dim,use_int8):
        return HeterogeneousPeerBranch(dict(spec,kind="matrix_proj"),dim,use_int8=use_int8)
    model=install_blocks(m,expansions,factory).eval().requires_grad_(False)
    for _,p in model.iter_peers():
        p.gains.fill_(.1)
        for b in [p.base,*p.blocks]: b.weight.normal_()
    return model,tok

@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch CPU installed in GitHub CI")
class Native(unittest.TestCase):
    def test_graph(self):
        import torch
        torch.set_num_threads(1)
        from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
        model,tok=fixture(torch)
        mods,ids=resolve(model)
        self.assertEqual(len(ids),56)
        guard=lambda: None
        with torch.inference_mode():
            before=fingerprint(torch,model,guard)
            data=build()
            x=torch.tensor([[1,11,50,12,14,20]])
            original=model(x)["logits"]
            for key in B+P:
                with intervene(mods,[key]):
                    self.assertFalse(torch.equal(original,model(x)["logits"]),key)
            self.assertTrue(torch.equal(original,model(x)["logits"]))
            report=stage_trace(torch,model,tok,data["map_a"],guard)
            outputs=decode(torch,model,tok,data["map_a"][::4],guard,["B01"],mods,limit=10)
            self.assertEqual(len(report),4)
            wrapper=IsolatedReadout(model,numeric_answer,Table(lessons()))
            self.assertEqual(wrapper.generate(tok,"tiny",max_new_tokens=4),model.generate(tok,"tiny",max_new_tokens=4))
            print("RANDOM_GRAPH_ONLY",json.dumps(dict(trace=report,decode=outputs),sort_keys=True),flush=True)
            if os.environ.get("R3_FULL_MAP")=="1":
                m=mapping(torch,model,tok,mods,data,guard)
                self.assertEqual(m["pairs"],1891)
                self.assertTrue(m["restored"])
                self.assertEqual(m["pair_counts"],{"unresolved":1891})
                self.assertEqual(m["full_conditional_hits"],0)
                self.assertAlmostEqual(m["full_logp"],-5.70700356,places=5)
                print("RANDOM_MAP_ONLY",json.dumps({k:m[k] for k in ("pairs","pair_counts","full_logp",
                        "full_conditional_hits","forward_panels","restored")}),flush=True)
            self.assertEqual(fingerprint(torch,model,guard),before)
