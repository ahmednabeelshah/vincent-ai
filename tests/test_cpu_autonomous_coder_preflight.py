import importlib.util, unittest
from pathlib import Path

MODULE = Path("notebooks/research/cpu_autonomous_coder_preflight.py")
spec = importlib.util.spec_from_file_location("cpu_preflight", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class CpuPreflightTests(unittest.TestCase):
    def test_inventory_is_weight_free(self):
        result = module.inventory()
        self.assertFalse(result["weight_downloads_performed"])
        self.assertFalse(result["gpu_used"])
        self.assertFalse(result["paid_resources_used"])
        self.assertIn("candidate_capacity", result)

    def test_candidate_sizes_and_fail_closed(self):
        self.assertEqual(module.CANDIDATES["qwen3_coder_30b_q4"], 17_665_334_432)
        self.assertEqual(module.CANDIDATES["qwen3_coder_next_80b_q4_k_m"], 48_400_000_000)
        self.assertEqual(module.CANDIDATES["davidau_fable_cold_fusion_27b_q4_k_m"], 18_000_000_000)
        self.assertEqual(module.RAM_MARGIN, 0.20)
        self.assertEqual(module.assess_candidate(100, None, 1000)["overall"], "HOLD")
        self.assertEqual(module.assess_candidate(100, 1000, None)["overall"], "HOLD")
        self.assertEqual(module.assess_candidate(100, 1000, 20_000_000_000)["overall"], "PASS")

if __name__ == "__main__": unittest.main()
