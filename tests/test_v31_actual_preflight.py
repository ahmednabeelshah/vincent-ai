import sys
import types
import unittest
from unittest.mock import Mock, patch

from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
from experiments.vincent_unified.unified_native_child import semantic_inventory


class FakeCount:
    def __init__(self, count):
        self._count = count

    def numel(self):
        return self._count


class FakeModel:
    def named_parameters(self):
        return [("linear.weight", FakeCount(5)), ("peer.scale", FakeCount(2))]

    def state_dict(self):
        return {
            "linear.weight": FakeCount(5),
            "peer.scale": FakeCount(2),
            "peer.quantized": FakeCount(11),
            "peer_scale": FakeCount(3),
        }

    @property
    def peer_ids(self):
        return tuple(range(27))

    def iter_peers(self):
        return []


class ActualPreflightContracts(unittest.TestCase):
    def test_semantic_inventory_excludes_only_non_parameter_scale_buffers(self):
        counts = semantic_inventory(FakeModel())
        self.assertEqual(counts["parameters"], 7)
        self.assertEqual(counts["persistent"], 11)
        self.assertEqual(counts["semantic"], 18)
        self.assertEqual(counts["peer_banks"], 27)
        self.assertEqual(counts["expansion_blocks"], 0)

    def test_actual_preflight_is_cpu_only_and_uses_pinned_versions(self):
        torch = types.SimpleNamespace(
            __version__="2.11.0+cpu",
            version=types.SimpleNamespace(cuda=None),
            cuda=types.SimpleNamespace(is_available=lambda: False),
            set_num_threads=Mock(),
            set_num_interop_threads=Mock(),
            use_deterministic_algorithms=Mock(),
        )
        numpy = types.SimpleNamespace(__version__="2.2.6")
        numba = types.SimpleNamespace(__version__="0.61.2", set_num_threads=Mock())
        llvmlite = types.SimpleNamespace(__version__="0.44.0")
        safetensors = types.SimpleNamespace(__version__="0.7.0")
        modules = {
            "torch": torch,
            "numpy": numpy,
            "numba": numba,
            "llvmlite": llvmlite,
            "safetensors": safetensors,
        }
        with patch.dict(sys.modules, modules):
            with patch("experiments.v9b_r3.cpu_runtime.available_threads", return_value=4):
                with patch("os.sched_setaffinity"):
                    self.assertEqual(preflight_unified_actual(), 4)
        torch.set_num_threads.assert_called_once_with(4)
        torch.set_num_interop_threads.assert_called_once_with(1)
        torch.use_deterministic_algorithms.assert_called_once_with(True)
        numba.set_num_threads.assert_called_once_with(4)

    def test_actual_preflight_rejects_cuda_build(self):
        torch = types.SimpleNamespace(
            __version__="2.11.0+cu126",
            version=types.SimpleNamespace(cuda="12.6"),
            cuda=types.SimpleNamespace(is_available=lambda: True),
            set_num_threads=Mock(),
            set_num_interop_threads=Mock(),
            use_deterministic_algorithms=Mock(),
        )
        modules = {
            "torch": torch,
            "numpy": types.SimpleNamespace(__version__="2.2.6"),
            "numba": types.SimpleNamespace(__version__="0.61.2", set_num_threads=Mock()),
            "llvmlite": types.SimpleNamespace(__version__="0.44.0"),
            "safetensors": types.SimpleNamespace(__version__="0.7.0"),
        }
        with patch.dict(sys.modules, modules):
            with patch("experiments.v9b_r3.cpu_runtime.available_threads", return_value=4):
                with patch("os.sched_setaffinity"):
                    with self.assertRaisesRegex(ValueError, "CPU-only PyTorch"):
                        preflight_unified_actual()

    def test_actual_preflight_rejects_dependency_drift(self):
        torch = types.SimpleNamespace(
            __version__="2.11.0+cpu",
            version=types.SimpleNamespace(cuda=None),
            cuda=types.SimpleNamespace(is_available=lambda: False),
            set_num_threads=Mock(),
            set_num_interop_threads=Mock(),
            use_deterministic_algorithms=Mock(),
        )
        modules = {
            "torch": torch,
            "numpy": types.SimpleNamespace(__version__="2.2.6"),
            "numba": types.SimpleNamespace(__version__="0.61.2", set_num_threads=Mock()),
            "llvmlite": types.SimpleNamespace(__version__="0.44.0"),
            "safetensors": types.SimpleNamespace(__version__="0.8.0"),
        }
        with patch.dict(sys.modules, modules):
            with patch("experiments.v9b_r3.cpu_runtime.available_threads", return_value=4):
                with patch("os.sched_setaffinity"):
                    with self.assertRaisesRegex(ValueError, "dependency drift"):
                        preflight_unified_actual()


if __name__ == "__main__":
    unittest.main()
