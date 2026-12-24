from __future__ import annotations

import ctypes
import math
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "experiments/v9b_r3/prototype/vfold_gemm.c"


class PortableGemmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="vfold-gemm-")
        cls.library_path = Path(cls.tmp.name) / "libvfold_gemm.so"
        subprocess.run([
            "cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-fno-fast-math", "-fno-strict-aliasing", "-fPIC", "-shared",
            str(SOURCE), "-o", str(cls.library_path),
        ], check=True, capture_output=True, text=True)
        cls.lib = ctypes.CDLL(str(cls.library_path))
        fptr = ctypes.POINTER(ctypes.c_float)
        for name in ("vf_gemm_f32_scalar", "vf_gemm_f32_avx2", "vf_gemm_f32"):
            fn = getattr(cls.lib, name)
            fn.argtypes = [fptr, fptr, fptr, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
            fn.restype = ctypes.c_int
        cls.lib.vf_gemm_avx2_available.restype = ctypes.c_int
        cls.lib.vf_gemm_backend.restype = ctypes.c_char_p

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, fn, m, n, k, seed):
        rng = random.Random(seed)
        av = [rng.uniform(-1.0, 1.0) for _ in range(m * k)]
        bv = [rng.uniform(-1.0, 1.0) for _ in range(k * n)]
        a = (ctypes.c_float * len(av))(*av)
        b = (ctypes.c_float * len(bv))(*bv)
        c = (ctypes.c_float * (m * n))()
        rc = fn(a, b, c, m, n, k)
        return rc, list(c), av, bv

    def test_scalar_gemm_matches_independent_python_reference(self):
        for m, n, k in ((1, 1, 1), (3, 5, 7), (17, 33, 19), (32, 64, 48)):
            rc, got, av, bv = self._run(self.lib.vf_gemm_f32_scalar, m, n, k, m + n + k)
            self.assertEqual(rc, 0)
            for i in range(m):
                for j in range(n):
                    expected = sum(av[i*k+q] * bv[q*n+j] for q in range(k))
                    self.assertTrue(math.isclose(got[i*n+j], expected, rel_tol=2e-5, abs_tol=2e-5))

    def test_avx2_matches_scalar_for_vector_and_tail_dimensions(self):
        if not self.lib.vf_gemm_avx2_available():
            self.skipTest("CPU does not expose AVX2")
        for m, n, k in ((1, 8, 3), (3, 13, 7), (17, 33, 19), (32, 64, 48)):
            rc_s, scalar, av, bv = self._run(self.lib.vf_gemm_f32_scalar, m, n, k, 101)
            self.assertEqual(rc_s, 0)
            a = (ctypes.c_float * len(av))(*av)
            b = (ctypes.c_float * len(bv))(*bv)
            c = (ctypes.c_float * (m*n))()
            self.assertEqual(self.lib.vf_gemm_f32_avx2(a, b, c, m, n, k), 0)
            for x, y in zip(scalar, c):
                self.assertTrue(math.isclose(x, y, rel_tol=3e-5, abs_tol=3e-5))

    def test_dispatch_selects_supported_backend_and_computes(self):
        m, n, k = 4, 11, 9
        rc, expected, av, bv = self._run(self.lib.vf_gemm_f32_scalar, m, n, k, 9)
        a = (ctypes.c_float * len(av))(*av)
        b = (ctypes.c_float * len(bv))(*bv)
        c = (ctypes.c_float * (m*n))()
        self.assertEqual(self.lib.vf_gemm_f32(a, b, c, m, n, k), 0)
        self.assertEqual(self.lib.vf_gemm_backend().decode(), "avx2" if self.lib.vf_gemm_avx2_available() else "scalar")
        for x, y in zip(expected, c):
            self.assertTrue(math.isclose(x, y, rel_tol=3e-5, abs_tol=3e-5))

    def test_invalid_dimensions_and_aliasing_fail_closed(self):
        x = (ctypes.c_float * 4)(1, 2, 3, 4)
        y = (ctypes.c_float * 4)(1, 2, 3, 4)
        out = (ctypes.c_float * 4)()
        self.assertEqual(self.lib.vf_gemm_f32_scalar(x, y, out, 0, 2, 2), -1)
        self.assertEqual(self.lib.vf_gemm_f32_scalar(x, y, out, 2, 2, 0), -1)
        self.assertEqual(self.lib.vf_gemm_f32_scalar(x, y, x, 2, 2, 2), -3)
        self.assertEqual(self.lib.vf_gemm_f32_avx2(x, y, out, 2, 2, 2),
                         0 if self.lib.vf_gemm_avx2_available() else -2)


if __name__ == "__main__":
    unittest.main()
