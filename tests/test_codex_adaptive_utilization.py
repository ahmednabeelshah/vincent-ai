import unittest
import torch
from vincent.research.codex_adaptive.utilization import ExecutionInventory, parameter_inventory

class TestInventory(unittest.TestCase):
    def test_aliases_and_hooks(self):
        model = torch.nn.ModuleDict({"x": torch.nn.Linear(2, 2), "y": torch.nn.Linear(2, 2)})
        model["y"].weight = model["x"].weight
        self.assertEqual(parameter_inventory(model)["parameter_count"], 8)
        observer = ExecutionInventory(model, dict(model.items()))
        with observer.observe():
            model["x"](torch.ones(1, 2)).sum().backward()
        report = observer.report()
        self.assertEqual(report["bank_calls"], {"x": 1, "y": 0})
        self.assertEqual(report["module_observed_parameter_count"], 6)
        self.assertEqual(parameter_inventory(model)["grad_present_count"], 6)
        model["y"](torch.ones(1, 2))
        self.assertEqual(observer.report(), report)

    def test_cleanup_on_exception(self):
        bank = torch.nn.Linear(2, 1)
        observer = ExecutionInventory(bank, {"bank": bank})
        with self.assertRaises(RuntimeError):
            with observer.observe():
                raise RuntimeError("fixture")
        with observer.observe():
            bank(torch.ones(1, 2))
        self.assertEqual(observer.report()["bank_calls"]["bank"], 1)

if __name__ == "__main__":
    unittest.main()
