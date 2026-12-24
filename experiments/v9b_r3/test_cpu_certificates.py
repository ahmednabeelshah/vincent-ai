from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from experiments.v9b_r3.cpu_certificates import (
    certify_final_residual_precision,
    certify_greedy_argmax,
    certified_linear_weight_error,
    certified_softmax_tail_mass,
    final_layer_peer_omission_bound,
    softmax_tail_context_l2_bound,
)


class CPUEvidenceCertificateTests(unittest.TestCase):
    def test_final_layer_peer_bound_covers_actual_logit_perturbation(self):
        torch.manual_seed(10)
        d, vocab = 32, 127
        peer_gamma = torch.randn(d)
        final_gamma = torch.randn(d)
        lm = torch.randn(vocab, d)
        x = torch.randn(d)
        raw = torch.randn(d)
        gate, scale, eps = 0.013, 0.25, 1e-6
        branch = scale * F.rms_norm(raw, (d,), peer_gamma, eps)
        base = F.linear(F.rms_norm(x, (d,), final_gamma, eps), lm)
        changed = F.linear(F.rms_norm(x + gate * branch, (d,), final_gamma, eps), lm)
        bound = final_layer_peer_omission_bound(
            gate=gate, branch_scale=scale, branch_norm_weight=peer_gamma,
            final_norm_weight=final_gamma, final_norm_eps=eps, lm_head_weight=lm,
        )
        self.assertLessEqual(float((changed - base).abs().max()), bound + 1e-6)
        cert = certify_greedy_argmax(base, bound)
        self.assertIn("certified", cert)

    def test_argmax_certificate_condition(self):
        logits = torch.tensor([10.0, 1.0, -2.0])
        self.assertTrue(certify_greedy_argmax(logits, 2.0)["certified"])
        self.assertFalse(certify_greedy_argmax(logits, 5.0)["certified"])

    def test_softmax_tail_mass_and_context_error_bound(self):
        retained = torch.tensor([1.2, 0.7, -0.2])
        omitted = torch.tensor([-1.0, -2.0])
        upper = omitted + 0.1
        rho_upper = certified_softmax_tail_mass(retained, upper)
        scores = torch.cat((retained, omitted))
        p = torch.softmax(scores, dim=0)
        vectors = torch.randn(5, 17)
        full = (p[:, None] * vectors).sum(0)
        kept_p = torch.softmax(retained, dim=0)
        kept = (kept_p[:, None] * vectors[:3]).sum(0)
        vmax = float(torch.linalg.vector_norm(vectors, dim=-1).max())
        bound = softmax_tail_context_l2_bound(rho_upper, vmax)
        self.assertLessEqual(float(torch.linalg.vector_norm(full - kept)), bound + 1e-6)

    def test_linear_weight_error_bound(self):
        torch.manual_seed(22)
        x = torch.randn(10)
        delta = torch.randn(7, 10) * 1e-3
        actual = torch.linalg.vector_norm(F.linear(x, delta))
        bound = certified_linear_weight_error(
            float(torch.linalg.matrix_norm(delta, ord="fro")),
            float(torch.linalg.vector_norm(x)),
        )
        self.assertLessEqual(float(actual), bound + 1e-7)

    def test_final_residual_precision_certificate(self):
        torch.manual_seed(30)
        d, vocab = 32, 64
        gamma = torch.randn(d)
        lm = torch.randn(vocab, d)
        logits = torch.tensor([12.0] + [0.0] * (vocab - 1))
        cert = certify_final_residual_precision(
            logits, weight_error_frobenius=1e-5, input_l2=1.0,
            final_norm_weight=gamma, final_norm_eps=1e-6, lm_head_weight=lm,
        )
        self.assertTrue(cert["certified"])
        self.assertGreaterEqual(cert["precision_logit_error_bound"], cert["hidden_error_bound"])

    def test_invalid_certificates_fail_closed(self):
        with self.assertRaises(ValueError):
            certified_softmax_tail_mass(torch.tensor([1.0]), torch.tensor([float("nan")]))
        with self.assertRaises(ValueError):
            certified_linear_weight_error(-1.0, 2.0)
        with self.assertRaises(ValueError):
            certify_greedy_argmax(torch.tensor([1.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
