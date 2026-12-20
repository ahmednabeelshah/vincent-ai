"""Synthetic native graph only: no private 617M checkpoint or training data."""
import copy
import tempfile
import unittest
from pathlib import Path
import torch

from experiments.v9b_engine.workload import fixture, stress, tensors
from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.growth_architecture import parameter_count
from vincent.neural_fusion.vincent_native.global_width import architecture_descriptor, expand_global_hidden
from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM
from vincent.neural_fusion.expanded_fusion import install_blocks
from vincent.neural_fusion.kimi_situ_expansion import branch_factory


class NativeGlobalWidth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_repeated_global_width_parity_and_standalone_reload(self):
        model=fixture(.03,261220)[0]
        x,_=stress(1,8,seed=261220)
        before_count=sum(p.numel() for p in model.parameters())
        before=model(x)
        arch=architecture_descriptor(model,max_added_parameters=100_000_000)
        self.assertEqual((arch["width"],arch["heads"]),(128,4))
        self.assertEqual(arch["parameter_coefficients"],before_count)
        first={"kind":"global_width","layer":-1,"size":1}
        r1=expand_global_hidden(model,1,seed=11,probe_ids=x)
        self.assertEqual(r1["status"],"PARITY_PASS")
        self.assertEqual(r1["additional_trainable_parameters"],parameter_count(first,arch))
        self.assertEqual((model.d_model,model.num_heads),(160,5))
        self.assertEqual(model._hidden_dim_segments,[128,32])
        self.assertEqual(r1["max_abs_logit_difference"],0.0)
        self.assertEqual(r1["max_abs_old_hidden_difference"],0.0)
        self.assertTrue(torch.equal(before["logits"],model(x)["logits"]))
        self.assertEqual(before["routing_weights"],model(x)["routing_weights"])

        arch2=architecture_descriptor(model,max_added_parameters=100_000_000)
        second={"kind":"global_width","layer":-1,"size":1}
        r2=expand_global_hidden(model,1,seed=12,probe_ids=x)
        self.assertEqual(r2["additional_trainable_parameters"],parameter_count(second,arch2))
        self.assertEqual((model.d_model,model.num_heads),(192,6))
        self.assertEqual(model._hidden_dim_segments,[128,32,32])
        self.assertEqual(len(model.peer_ids),27)
        self.assertEqual(sum(len(p.blocks) for _,p in model.iter_peers()),56)

        cfg=copy.deepcopy(model.config)
        specs=cfg.pop("peer_expansion")
        restored=VincentNativeLM(cfg)
        restored=install_blocks(restored,specs,branch_factory)
        missing,unexpected=restored.load_state_dict(model.state_dict(),strict=True)
        self.assertEqual(missing,[])
        self.assertEqual(unexpected,[])
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x)["logits"],restored(x)["logits"]))
            self.assertEqual(model(x)["routing_weights"],restored(x)["routing_weights"])
        self.assertEqual(tensors(model.state_dict().items()),tensors(restored.state_dict().items()))

    def test_optimizer_state_survives_global_width_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=Unified(fixture(.03,261221)[0],Path(tmp),chunk=4096)
            try:
                x,_=stress(1,8,seed=261221)
                e.update(lambda m:m(x,labels=x)["loss"],gradient_ram_bytes=2<<20)
                old_names=set(e.opt.params)
                selected=next(iter(e.opt.count))
                old_clock=e.opt.count[selected]
                old_m,old_v=e.opt.read(selected)
                arch=e.growth_architecture(max_added_parameters=100_000_000)
                new=e.expand_global_width(1,arch,probe_ids=x,seed=13,
                                          max_snapshot_bytes=100_000_000)
                self.assertEqual(set(e.opt.params)-old_names,set(new))
                self.assertEqual(e.opt.count[selected],old_clock)
                new_m,new_v=e.opt.read(selected)
                self.assertTrue(torch.equal(old_m,new_m))
                self.assertTrue(torch.equal(old_v,new_v))
                self.assertEqual(set(e.active),set(new))
                self.assertEqual(e.semantic_parameter_coefficients,
                    arch["parameter_coefficients"]+sum(e.opt.params[n].numel() for n in new))
                self.assertEqual(e.semantic_persistent_coefficients,arch["persistent_coefficients"])
            finally:
                e.close()

    def test_unknown_overlay_without_extension_adapter_is_fail_closed(self):
        model=fixture(.03,261222)[0]
        model.add_module("unified_growth_fixture",torch.nn.Linear(1,1))
        x,_=stress(1,8,seed=261222)
        original_width = model.d_model
        original_heads = model.num_heads
        original_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        with self.assertRaisesRegex(ValueError,"GLOBAL_WIDTH_OVERLAY_ADAPTER_REQUIRED"):
            expand_global_hidden(model,1,seed=1,probe_ids=x)
        self.assertEqual(model.d_model, original_width)
        self.assertEqual(model.num_heads, original_heads)
        self.assertEqual(model._hidden_dim_segments, [original_width])
        self.assertEqual(set(model.state_dict()), set(original_state))
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, original_state[name]), name)


if __name__=="__main__":
    unittest.main()
