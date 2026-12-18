import unittest
from .custody_capacity import bound

class CapacityTests(unittest.TestCase):
    def test_actual_full_logical_lower_bound(self):
        # Logical FP32 count only; no actual model or allocation.
        sizes={"original_trainable":73586059*4,"formerly_quantized":543840384*4}
        r=bound(sizes,sizes,remaining=100*1024**3)
        self.assertEqual(r.parameter_bytes,2469705772)
        self.assertEqual(r.moment_bytes,4939411544)
        self.assertEqual(r.state_bytes,7409117316)
        self.assertFalse(r.custody_total_limit_ok)
        self.assertFalse(r.capacity_admitted)
    def test_even_unupdated_full_weights_blocked(self):
        r=bound({"logical":617426443*4},(),remaining=100*1024**3)
        self.assertFalse(r.custody_total_limit_ok)
    def test_shard_and_independent_storage_gate(self):
        self.assertFalse(bound({"a":64*1024**2},("a",),remaining=2*1024**3).moment_pair_limit_ok)
        self.assertFalse(bound({"a":4096},("a",),remaining=10000).capacity_admitted)
        self.assertTrue(bound({"a":4096},("a",),remaining=32*1024**2).capacity_admitted)
    def test_no_caller_override_of_custody_cap(self):
        self.assertFalse(bound({"logical":617426443*4},(),remaining=100*1024**3,
                              custody_limit=100*1024**3).capacity_admitted)
