"""Public deterministic tensor fixtures only; no private checkpoints or data."""
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vincent.research.codex_adaptive.learning import (
    apply_gradient_policy,
    parameter_utilization,
    project_retention_gradients,
    temporary_lr_scales,
    verified_transfer_loss,
)


def test_conflict_projection_is_directional_groupwise_and_opt_in():
    p = {"a": torch.tensor([1., 2.]), "b": torch.tensor([3.]),
         "c": torch.tensor([-2.]), "d": None, "e": torch.tensor([2.])}
    r = {"a": torch.tensor([-1., 0.]), "b": torch.tensor([0.]),
         "c": torch.tensor([-1.]), "d": torch.tensor([1.]), "e": None}
    groups = {"a": "bank1", "b": "bank1", "c": "bank2", "d": "bank1", "e": "bank1"}
    disabled, report = project_retention_gradients(p, r, groups, chunk_elements=1)
    assert all(disabled[k] is p[k] for k in p)
    assert report["bank1"]["conflict"] and not report["bank1"]["projected"]
    assert report["bank1"]["shared_elements"] == 3
    assert report["bank1"]["primary_elements"] == 4
    assert report["bank1"]["retention_elements"] == 4
    projected, stats = project_retention_gradients(p, r, groups, enabled=True, chunk_elements=1)
    assert torch.equal(projected["a"], torch.tensor([0., 2.]))
    assert torch.equal(projected["b"], p["b"])
    assert projected["c"] is p["c"]  # aligned group retains exact object
    assert projected["d"] is None   # no new gradient on unused parameter
    assert projected["e"] is p["e"]  # no retention gradient available
    assert stats["bank1"]["dot_after"] == 0.0
    assert not stats["bank2"]["conflict"]
    assert torch.equal(p["a"], torch.tensor([1., 2.]))
    assert torch.equal(r["a"], torch.tensor([-1., 0.]))


def test_projection_requires_exact_shapes_and_finite_values():
    g = {"x": torch.tensor([-1., 1.])}
    r = {"x": torch.tensor([1., 1.])}
    groups = {"x": "g"}
    out, s = project_retention_gradients(g, r, groups, enabled=True)
    assert out["x"] is g["x"] and s["g"]["cosine"] == 0.0
    _, null = project_retention_gradients(g, {"x": torch.zeros(2)}, groups, enabled=True)
    assert null["g"]["cosine"] is None
    with pytest.raises(ValueError, match="identical names"):
        project_retention_gradients(g, {}, groups)
    with pytest.raises(ValueError, match="shape"):
        project_retention_gradients(g, {"x": torch.zeros(3)}, groups)
    with pytest.raises(ValueError, match="nonfinite"):
        project_retention_gradients(g, {"x": torch.tensor([float("nan"), 1.])}, groups)
    with pytest.raises(ValueError):
        project_retention_gradients(g, r, groups, min_cosine=.1)


def test_locked_tied_head_preserves_weight_and_adam_moments():
    head = nn.Parameter(torch.tensor([1., 2.]))
    bank = nn.Parameter(torch.tensor([.5, -.5]))
    opt = torch.optim.AdamW([head, bank], lr=.01, weight_decay=.1)
    head.grad = torch.ones_like(head)
    bank.grad = torch.ones_like(bank)
    opt.step()
    old_head = head.detach().clone()
    old_state = {k: v.clone() for k, v in opt.state[head].items()}
    old_bank = bank.detach().clone()
    named = {"embed.weight": head, "lm_head.weight": head, "bank": bank}
    grads = {"embed.weight": torch.ones_like(head), "bank": torch.ones_like(bank)}
    apply_gradient_policy(named, grads, locked=("lm_head.weight",))
    assert head.grad is not None  # disabled baseline does not modify anything
    apply_gradient_policy(named, grads, enabled=True, locked=("lm_head.weight",))
    assert head.grad is None
    opt.step()
    assert torch.equal(head, old_head)
    assert all(torch.equal(opt.state[head][k], v) for k, v in old_state.items())
    assert not torch.equal(bank, old_bank)


def test_gradient_assignment_validation_is_atomic():
    p, q = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
    p.grad = torch.ones_like(p)
    q.grad = torch.ones_like(q)
    with pytest.raises(ValueError, match="nonfinite"):
        apply_gradient_policy({"p": p, "q": q}, {"p": torch.zeros(2), "q": torch.tensor([float("inf"), 0.])}, enabled=True)
    assert torch.equal(p.grad, torch.ones(2))
    assert torch.equal(q.grad, torch.ones(2))


def test_lr_scales_restore_schedule_even_on_failure():
    p, q = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"name": "p", "params": [p], "lr": .1}, {"name": "q", "params": [q], "lr": .2}])
    with temporary_lr_scales(opt, {"p": .5}):
        assert opt.param_groups[0]["lr"] == .1
    with pytest.raises(RuntimeError):
        with temporary_lr_scales(opt, {"p": .5}, enabled=True):
            assert opt.param_groups[0]["lr"] == .05
            assert opt.param_groups[1]["lr"] == .2
            raise RuntimeError("test")
    assert opt.param_groups[0]["lr"] == .1
    with pytest.raises(ValueError, match="unrecognized"):
        with temporary_lr_scales(opt, {"bad": .5}, enabled=True):
            pass


def test_utilization_counts_tied_parameters_once():
    p = nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([1., 0., 2.])
    q = nn.Parameter(torch.zeros(2), requires_grad=False)
    report = parameter_utilization({"a": p, "alias": p, "b": q}, {"a": "x", "alias": "x", "b": "x"}, chunk_elements=1)
    assert report["x"]["registered_elements"] == 5
    assert report["x"]["trainable_elements"] == 3
    assert report["x"]["grad_observed_elements"] == 3
    assert report["x"]["nonzero_grad_elements"] == 2
    assert report["x"]["grad_norm"] == pytest.approx(5**.5)
    with pytest.raises(ValueError, match="tied"):
        parameter_utilization({"a": p, "alias": p}, {"a": "x", "alias": "y"})


def _transfer_fixture():
    s = torch.tensor([[[3., 1.], [1., 3.], [2., 2.]],
                      [[0., 10.], [0., 10.], [0., 10.]]], requires_grad=True)
    y = torch.tensor([[-100, 1, 0], [0, 0, 0]])
    mask = torch.tensor([[False, True, True], [True, True, True]])
    rows = torch.tensor([True, False])
    return s, y, mask, rows


def test_answer_loss_is_verified_only_independent_of_teacher_unused():
    s, y, mask, rows = _transfer_fixture()
    loss, report = verified_transfer_loss(s, y, mask, rows)
    expected = F.cross_entropy(s[0, 1:], y[0, 1:])
    assert torch.equal(loss, expected)
    loss.backward()
    assert torch.equal(s.grad[1], torch.zeros_like(s.grad[1]))
    assert torch.equal(s.grad[0, 0], torch.zeros_like(s.grad[0, 0]))
    assert report["answer_tokens"] == 2 and report["rejected_answer_tokens"] == 3


def test_distillation_requires_vocab_identity_and_teacher_is_detached():
    s, y, mask, rows = _transfer_fixture()
    teacher = torch.softmax(s.detach(), -1).requires_grad_()
    with pytest.raises(ValueError, match="vocabulary"):
        verified_transfer_loss(s, y, mask, rows, teacher_logits=teacher, logit_weight=1.)
    loss, report = verified_transfer_loss(s, y, mask, rows, teacher_logits=teacher,
                                          logit_weight=1., token_identity_verified=True)
    loss.backward()
    assert teacher.grad is None
    assert report["kd"] >= -1e-6


def test_aligned_and_relational_features_are_detached_and_masked():
    s, y, mask, rows = _transfer_fixture()
    sh = torch.tensor([[[0., 1.], [1., 0.], [0., 1.]], [[1., 0.]] * 3], requires_grad=True)
    th = torch.tensor([[[0., 1., 0.], [0., 1., 0.], [0., 1., 0.]], [[1., 0., 0.]] * 3],
                      requires_grad=True)
    loss, report = verified_transfer_loss(s, y, mask, rows, student_hidden=sh, teacher_hidden=th,
                                          feature_weight=.5, feature_mode="relational")
    loss.backward()
    assert report["feature_units"] == 1
    assert report["feature"] == pytest.approx(1.)
    assert th.grad is None
    assert torch.equal(sh.grad[1], torch.zeros_like(sh.grad[1]))
    with pytest.raises(ValueError, match="widths"):
        verified_transfer_loss(s, y, mask, rows, student_hidden=sh, teacher_hidden=th, feature_weight=.5)


def test_all_unverified_is_exact_zero_with_zero_gradient_and_count():
    s, y, mask, rows = _transfer_fixture()
    loss, report = verified_transfer_loss(s, y, mask, torch.zeros_like(rows))
    assert loss.item() == 0.0
    assert report["answer_tokens"] == 0
    loss.backward()
    assert torch.equal(s.grad, torch.zeros_like(s.grad))
