import unittest
from concurrent.futures import ThreadPoolExecutor
from vincent.serve.infra.adaptive_nodes import Admission, Job, Node


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.a = Admission(clock=lambda: self.now)
        self.a.register(Node('cpu', 'cpu', 10, 'r1', 2, True))
        self.a.register(Node('gpu', 'gpu', 20, 'r1', 2, True))
        self.a.register(Node('paid', 'cpu', 100, 'r1'))
        self.a.register(Node('wrong', 'cpu', 100, 'r2', cost_covered=True))

    def test_cpu_first_and_gpu_only(self):
        self.assertEqual(self.a.admit(Job('a', 'r1', 5)), 'cpu')
        self.assertEqual(self.a.admit(Job('b', 'r1', 5, False)), 'gpu')

    def test_memory_and_slots(self):
        self.assertEqual(self.a.admit(Job('a', 'r1', 8)), 'cpu')
        self.assertEqual(self.a.admit(Job('b', 'r1', 3)), 'gpu')
        self.assertEqual(self.a.admit(Job('c', 'r1', 2)), 'cpu')
        self.assertEqual(self.a.admit(Job('d', 'r1', 1)), 'gpu')
        self.assertIsNone(self.a.admit(Job('e', 'r1', 1)))

    def test_cost_and_revision(self):
        self.assertIsNone(self.a.admit(Job('a', 'r1', 21)))
        self.assertIsNone(self.a.admit(Job('b', 'r3', 1)))

    def test_stale_heartbeat_and_recovery(self):
        self.a.admit(Job('a', 'r1', 10))
        self.now = 31
        self.assertIsNone(self.a.admit(Job('b', 'r1', 1)))
        self.a.heartbeat('cpu')
        self.assertIsNone(self.a.admit(Job('b', 'r1', 1)))
        self.a.complete('a', 'cpu')
        self.assertEqual(self.a.admit(Job('b', 'r1', 1)), 'cpu')

    def test_duplicate_and_completion(self):
        job = Job('a', 'r1', 1)
        self.a.admit(job)
        with self.assertRaises(ValueError):
            self.a.admit(job)
        with self.assertRaises(ValueError):
            self.a.complete('a', 'gpu')
        self.assertTrue(self.a.complete('a', 'cpu'))
        self.assertFalse(self.a.complete('a', 'cpu'))
        with self.assertRaises(ValueError):
            self.a.admit(job)

    def test_concurrent_capacity(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            out = list(pool.map(lambda i: self.a.admit(Job(str(i), 'r1', 1)), range(32)))
        self.assertEqual(out.count('cpu'), 2)
        self.assertEqual(out.count('gpu'), 2)

    def test_invalid_and_bounded_ledger(self):
        with self.assertRaises(ValueError):
            Node('bad', 'cpu', -1, 'r1')
        with self.assertRaises(ValueError):
            Job('bad', 'r1', 0)
        a = Admission(max_jobs=1)
        a.register(Node('n', 'cpu', 10, 'r1', cost_covered=True))
        a.admit(Job('a', 'r1', 1))
        a.complete('a', 'n')
        with self.assertRaises(RuntimeError):
            a.admit(Job('b', 'r1', 1))


if __name__ == '__main__':
    unittest.main()
