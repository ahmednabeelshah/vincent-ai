import unittest,torch
from experiments.v9b_engine.workload import fixture,stress
from experiments.vincent_unified.engine import Residual
from experiments.vincent_unified.latent_memory import LatentMemory
from vincent.neural_fusion.vincent_native.global_width import expand_global_hidden
class OverlayAdapter(unittest.TestCase):
 def test_v2_residual_overlay_preserves_logits_after_width_growth(self):
  model=fixture(.03,318)[0]; x,_=stress(1,8,seed=318)
  overlay=Residual(model.d_model,8); model.add_module("unified_residual_0",overlay)
  model.lm_head.register_forward_pre_hook(lambda mod,args:(overlay(args[0]),))
  before=model(x)["logits"].detach().clone()
  result=expand_global_hidden(model,1,seed=319,probe_ids=x)
  self.assertEqual(result["status"],"PARITY_PASS"); self.assertEqual(model.d_model,160)
  self.assertEqual(overlay.width,160); self.assertTrue(torch.equal(before,model(x)["logits"]))
 def test_unified_memory_adapter_shapes(self):
  memory=LatentMemory(128); memory.extend_hidden_segment(32,torch.Generator().manual_seed(9))
  self.assertEqual(memory.width,160); self.assertEqual(memory.input.in_features,160); self.assertEqual(memory.output.out_features,160)
 def test_combined_residual_and_latent_memory_growth_preserves_native_logits(self):
  from experiments.vincent_unified.latent_memory import attach
  model=fixture(.03,320)[0]; x,_=stress(1,8,seed=320)
  overlay=Residual(model.d_model,8); model.add_module("unified_residual_0",overlay)
  model.lm_head.register_forward_pre_hook(lambda mod,args:(overlay(args[0]),))
  memory=attach(model,rank=16,slots=4)
  before=model(x)["logits"].detach().clone()
  result=expand_global_hidden(model,1,seed=321,probe_ids=x)
  self.assertEqual(result["status"],"PARITY_PASS")
  self.assertEqual(model.d_model,160)
  self.assertEqual(overlay.width,160)
  self.assertEqual(memory.width,160)
  hidden=torch.randn(2,3,160)
  self.assertTrue(torch.equal(memory(hidden),hidden))
  self.assertTrue(torch.equal(before,model(x)["logits"]))
if __name__=="__main__": unittest.main()
