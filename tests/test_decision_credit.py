"""New first-divergence native objective, replay-KL, margin-guard, two-phase & dual-rate contracts; public fixture only."""
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from vincent.neural_fusion.decision_credit import (
    credit_loss,
    freeze_pairs,
    freeze_replay_anchor,
    retention_protected_credit_loss,
)
from vincent.neural_fusion.dual_rate_credit import (
    NativeAntitheticExtension,
    TwoPhaseConsolidationSchedule,
    build_dual_rate_param_groups,
    dual_rate_anchor_credit_loss,
    dual_rate_retention_credit_loss,
    replay_decision_margin_guard_loss,
)


def batch():
    ids = torch.tensor([[1, 9, 5, 11, 2, 0], [1, 8, 7, 5, 12, 2],
                        [1, 6, 5, 13, 2, 0], [1, 4, 3, 5, 14, 2]])
    labels = torch.tensor([[-100, -100, 5, 11, 2, -100], [-100, -100, -100, 5, 12, 2],
                           [-100, -100, 5, 13, 2, -100], [-100, -100, -100, 5, 14, 2]])
    return ids, labels


def replay_batch():
    ids = torch.tensor([[1, 3, 4, 15, 2, 0], [1, 7, 6, 16, 2, 0]])
    labels = torch.tensor([[-100, -100, -100, 15, 2, -100], [-100, -100, -100, 16, 2, -100]])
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

    def test_retention_protected_credit_zero_kl_at_init_and_positive_on_nonuniform_drift(self):
        ids, labels = batch()
        r_ids, r_labels = replay_batch()
        p = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        m = Fixture()
        with torch.no_grad():
            t_logits = m(r_ids, r_labels)["logits"].detach().clone()
        rp = freeze_replay_anchor(r_ids, r_labels, t_logits)
        self.assertEqual(rp.answer_positions, 4)

        grads = {}
        for arm in ("conventional", "paired", "shuffled"):
            m.zero_grad(set_to_none=True)
            loss, rec = retention_protected_credit_loss(
                m, ids, labels, p, arm,
                replay_ids=r_ids, replay_labels=r_labels, teacher_replay_logits=t_logits, replay_plan=rp,
            )
            self.assertAlmostEqual(float(rec["replay_kl_answer"]), 0.0, places=6)
            self.assertAlmostEqual(float(rec["replay_kl_focused"]), 0.0, places=6)
            self.assertEqual(rec["total_supervised_tokens"], 16)
            loss.backward()
            self.assertTrue(torch.isfinite(m.table.weight.grad).all())
            grads[arm] = m.table.weight.grad.clone()

        self.assertFalse(torch.equal(grads["paired"], grads["shuffled"]))
        self.assertFalse(torch.equal(grads["paired"], grads["conventional"]))

        with torch.no_grad():
            m.table.weight[:, 0].add_(1.5)
        _, rec_drifted = retention_protected_credit_loss(
            m, ids, labels, p, "paired",
            replay_ids=r_ids, replay_labels=r_labels, teacher_replay_logits=t_logits, replay_plan=rp,
        )
        self.assertGreater(float(rec_drifted["replay_kl_answer"]), 1e-3)

    def test_retention_protected_credit_rejects_tampered_replay_or_teacher(self):
        ids, labels = batch()
        r_ids, r_labels = replay_batch()
        p = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        m = Fixture()
        with torch.no_grad():
            t_logits = m(r_ids, r_labels)["logits"].detach().clone()
        rp = freeze_replay_anchor(r_ids, r_labels, t_logits)

        bad_r = r_ids.clone()
        bad_r[0, 1] = 9
        with self.assertRaises(ValueError):
            retention_protected_credit_loss(
                m, ids, labels, p, "paired", replay_ids=bad_r, replay_labels=r_labels, teacher_replay_logits=t_logits, replay_plan=rp
            )

        bad_t = t_logits.clone()
        bad_t[0, 0, 0] += 0.5
        with self.assertRaises(ValueError):
            retention_protected_credit_loss(
                m, ids, labels, p, "paired", replay_ids=r_ids, replay_labels=r_labels, teacher_replay_logits=bad_t, replay_plan=rp
            )


class TestDualRateNativeCredit(unittest.TestCase):
    def test_antithetic_step0_bitwise_parity_and_nonzero_inner_gradients(self):
        ids, labels = batch()
        plan = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        m_base = Fixture(with_dual_rate_ext=False)
        m_ext = Fixture(with_dual_rate_ext=True)

        with torch.no_grad():
            self.assertTrue(torch.equal(m_base(ids, labels)["logits"], m_ext(ids, labels)["logits"]))

        groups, anchor = build_dual_rate_param_groups(
            m_ext, extension_prefix="dual_rate_ext.", base_lr=4e-3, backbone_mult=0.55, extension_mult=1.9
        )
        self.assertEqual(len(groups), 2)
        self.assertLess(groups[0]["lr"], groups[1]["lr"])

        m_ext.zero_grad(set_to_none=True)
        loss, rec = dual_rate_anchor_credit_loss(m_ext, ids, labels, plan, "paired", anchor_map=anchor, anchor_weight=0.04)
        self.assertEqual(float(rec["anchor_penalty"].item()), 0.0)
        loss.backward()
        self.assertGreater(float(m_ext.dual_rate_ext.down.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m_ext.dual_rate_ext.up.weight.grad.abs().sum().item()), 0.0)
        self.assertIsNone(m_ext.dual_rate_ext.ref_down.weight.grad)
        self.assertIsNone(m_ext.dual_rate_ext.ref_up.weight.grad)

    def test_unified_dual_rate_retention_credit_fisher_anchor_and_kl(self):
        ids, labels = batch()
        r_ids, r_labels = replay_batch()
        plan = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        m_ext = Fixture(with_dual_rate_ext=True)
        with torch.no_grad():
            t_logits = m_ext(r_ids, r_labels)["logits"].detach().clone()
        rp = freeze_replay_anchor(r_ids, r_labels, t_logits)
        _, anchor = build_dual_rate_param_groups(m_ext, extension_prefix="dual_rate_ext.")
        fisher = {"table.weight": torch.full_like(m_ext.table.weight, 2.5)}

        m_ext.zero_grad(set_to_none=True)
        loss, rec = dual_rate_retention_credit_loss(
            m_ext, ids, labels, plan, "paired",
            replay_ids=r_ids, replay_labels=r_labels, teacher_replay_logits=t_logits, replay_plan=rp,
            anchor_map=anchor, anchor_weight=0.05, fisher_weights=fisher,
        )
        self.assertAlmostEqual(float(rec["replay_kl_answer"]), 0.0, places=6)
        self.assertEqual(float(rec["anchor_penalty"]), 0.0)
        loss.backward()
        self.assertGreater(float(m_ext.dual_rate_ext.down.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(m_ext.dual_rate_ext.up.weight.grad.abs().sum().item()), 0.0)

        with torch.no_grad():
            m_ext.table.weight[:, 0].add_(1.5)
        _, rec_drifted = dual_rate_retention_credit_loss(
            m_ext, ids, labels, plan, "paired",
            replay_ids=r_ids, replay_labels=r_labels, teacher_replay_logits=t_logits, replay_plan=rp,
            anchor_map=anchor, anchor_weight=0.05, fisher_weights=fisher,
        )
        self.assertGreater(float(rec_drifted["replay_kl_answer"]), 1e-3)
        self.assertGreater(float(rec_drifted["anchor_penalty"]), 0.1)

    def test_replay_margin_guard_zero_at_init_and_activates_on_margin_shrink(self):
        ids, labels = batch()
        r_ids, r_labels = replay_batch()
        plan = freeze_pairs(ids, labels, eos_id=2, pad_id=0)
        m_ext = Fixture(with_dual_rate_ext=True)
        with torch.no_grad():
            t_logits = m_ext(r_ids, r_labels)["logits"].detach().clone()
        rp = freeze_replay_anchor(r_ids, r_labels, t_logits)
        _, anchor = build_dual_rate_param_groups(m_ext, extension_prefix="dual_rate_ext.")

        self.assertEqual(float(replay_decision_margin_guard_loss(t_logits.clone(), t_logits, r_labels).item()), 0.0)
        self.assertGreater(float(replay_decision_margin_guard_loss(t_logits * 0.25, t_logits, r_labels).item()), 0.0)

        m_ext.zero_grad(set_to_none=True)
        loss, rec = dual_rate_retention_credit_loss(
            m_ext, ids, labels, plan, "paired",
            replay_ids=r_ids, replay_labels=r_labels, teacher_replay_logits=t_logits, replay_plan=rp,
            anchor_map=anchor, anchor_weight=0.05, margin_guard_weight=1.5,
        )
        self.assertEqual(float(rec["replay_margin_guard"]), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(m_ext.table.weight.grad).all())

        with torch.no_grad():
            m_ext.table.weight.mul_(0.25)
        m_ext.zero_grad(set_to_none=True)
        loss2, rec2 = dual_rate_retention_credit_loss(
            m_ext, ids, labels, plan, "paired",
            replay_ids=r_ids, replay_labels=r_labels, teacher_replay_logits=t_logits, replay_plan=rp,
            anchor_map=anchor, anchor_weight=0.05, margin_guard_weight=1.5,
        )
        self.assertGreater(float(rec2["replay_margin_guard"]), 1e-2)
        loss2.backward()
        self.assertGreater(float(m_ext.dual_rate_ext.down.weight.grad.abs().sum().item()), 0.0)

    def test_two_phase_consolidation_schedule_enforces_consolidation_phase_and_weights(self):
        sched = TwoPhaseConsolidationSchedule(total_steps=24, plasticity_fraction=0.68, min_consolidation_steps=8)
        self.assertEqual(sched.phase1_end, 16)
        p1 = sched.step_policy(0)
        p2 = sched.step_policy(16)
        self.assertEqual(p1["phase"], "plasticity")
        self.assertEqual(p2["phase"], "consolidation")
        self.assertGreater(p1["backbone_lr_mult"], p2["backbone_lr_mult"])
        self.assertGreater(p1["extension_lr_mult"], p2["extension_lr_mult"])
        self.assertGreater(p2["kl_weight"], p1["kl_weight"])
        self.assertGreater(p2["margin_guard_weight"], p1["margin_guard_weight"])
        self.assertGreater(p2["anchor_weight"], p1["anchor_weight"])
        with self.assertRaises(ValueError):
            sched.step_policy(24)


if __name__ == "__main__":
    unittest.main()
