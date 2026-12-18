"""New first-divergence native objective and dual-rate anchor contracts; public fixture only."""
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from vincent.neural_fusion.decision_credit import freeze_pairs, credit_loss
from vincent.neural_fusion.dual_rate_credit import (
    NativeAntitheticExtension,
    build_dual_rate_param_groups,
    dual_rate_anchor_credit_loss,
)


def batch():
    ids = torch.tensor([[1, 9, 5, 11, 2, 0], [1, 8, 7, 5, 12, 2],
                        [1, 6, 5, 13, 2, 0], [1, 4, 3, 5, 14, 2]])
    labels = torch.tensor([[-100, -100, 5, 11, 2, -100], [-100, -100, -100, 5, 12, 2],
                           [-100, -100, 5, 13, 2, -100], [-100, -100, -100, 5, 14, 2]])
    return ids, labels


class Fixture(nn.Module):
    def __init__(self, with_dual_rate_ext: bool = False):
        super().__init__()
        torch.manual_seed(420)
        self.table = nn.Embedding(20, 20)
        self.dual_rate_ext = NativeAntitheticExtension(20, rank=8, seed=261218) if with_dual_rate_ext else None

    def forward(self, ids, labels, memory_enabled=False):
        h = self.table(ids).cumsum(1)
        if self.dual_rate_ext is not None:
            h = self.dual_rate_ext(h)
        logits = h
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, 20), labels[:, 1:].flatten(), ignore_index=-100)
        return {"logits": logits, "ce_loss": ce, "loss": ce}


class Credit(unittest.TestCase):
    def test_exact_alignment_matched_foil_and_no_future_index(self):
        ids, labels = batch()
        p = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        self.assertEqual(p.positions, (2, 3, 2, 3))
        self.assertEqual(p.targets, (11, 12, 13, 14))
        self.assertEqual(p.paired_foils, (12, 11, 14, 13))
        self.assertEqual(sorted(p.paired_foils), sorted(p.shuffled_foils))
        self.assertEqual(p.supervised_tokens, 12)
        self.assertTrue(all(a != b and b != c and a != c for a, b, c in
                            zip(p.targets, p.paired_foils, p.shuffled_foils)))

    def test_same_ce_different_contrast_and_gradients(self):
        ids, labels = batch()
        p = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        m = Fixture()
        metrics = {}
        grad = {}
        base = m(ids, labels)["loss"].detach()
        for arm in ("conventional", "paired", "shuffled"):
            m.zero_grad(set_to_none=True)
            loss, rec = credit_loss(m, ids, labels, p, arm)
            self.assertTrue(torch.equal(rec["ce"], base))
            self.assertEqual(rec["supervised_tokens"], 12)
            if arm == "conventional":
                self.assertTrue(torch.equal(loss.detach(), base))
            loss.backward()
            self.assertTrue(torch.isfinite(m.table.weight.grad).all())
            grad[arm] = m.table.weight.grad.clone()
            metrics[arm] = rec
        self.assertFalse(torch.equal(grad["paired"], grad["shuffled"]))
        self.assertFalse(torch.equal(grad["paired"], grad["conventional"]))
        self.assertFalse(torch.equal(metrics["paired"]["contrast"], metrics["shuffled"]["contrast"]))
        ids = ids.clone()
        ids[0, 0] = 3
        with self.assertRaises(ValueError):
            credit_loss(m, ids, labels, p, "paired")

    def test_no_valid_distinct_shuffle_or_wrong_labels(self):
        ids, labels = batch()
        ids[2, 3] = 11
        ids[3, 4] = 12
        labels[2, 3] = 11
        labels[3, 4] = 12
        with self.assertRaises(ValueError):
            freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        ids, labels = batch()
        labels[0, 3] = 19
        with self.assertRaises(ValueError):
            freeze_pairs(ids, labels, eos_id=2, pad_id=0)


class TestDualRateNativeCredit(unittest.TestCase):
    def test_antithetic_step0_bitwise_parity_and_nonzero_inner_gradients(self):
        ids, labels = batch()
        plan = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        m_base = Fixture(with_dual_rate_ext=False)
        m_ext = Fixture(with_dual_rate_ext=True)

        # Exact bitwise step-0 parity with base model
        with torch.no_grad():
            self.assertTrue(torch.equal(m_base(ids, labels)["logits"], m_ext(ids, labels)["logits"]))

        # Dual-rate param separation & anchor penalty
        groups, anchor = build_dual_rate_param_groups(
            m_ext, extension_prefix="dual_rate_ext.", base_lr=4e-3, backbone_mult=0.55, extension_mult=1.9
        )
        self.assertEqual(len(groups), 2)
        self.assertLess(groups[0]["lr"], groups[1]["lr"])

        m_ext.zero_grad(set_to_none=True)
        loss, rec = dual_rate_anchor_credit_loss(m_ext, ids, labels, plan, "paired", anchor_map=anchor, anchor_weight=0.04)
        self.assertEqual(float(rec["anchor_penalty"].item()), 0.0)
        loss.backward()
        # BOTH inner down AND up projections receive immediate nonzero gradients on step 0!
        self.assertGreater(float(m_ext.dual_rate_ext.down.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m_ext.dual_rate_ext.up.weight.grad.abs().sum().item()), 0.0)
        # Frozen antithetic references receive ZERO gradients
        self.assertIsNone(m_ext.dual_rate_ext.ref_down.weight.grad)
        self.assertIsNone(m_ext.dual_rate_ext.ref_up.weight.grad)


if __name__ == "__main__":
    unittest.main()
