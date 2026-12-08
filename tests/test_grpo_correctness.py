"""Pins GRPO/RLVR correctness: KL estimator, advantage sign, masking of prompt/padding/unsampled EOS, temperature."""
import copy

import torch

from vincent.training import algos
from vincent.training.algolab.core import fresh
from vincent.training.tinylm import EOS, collate, token_logprobs


def _m(seed=0):
    torch.manual_seed(seed)
    return fresh(seed)


def test_kl_zero_when_policy_equals_ref_and_ref_frozen():
    m = _m()
    ref = copy.deepcopy(m)
    R = torch.tensor([[1.0, 0.0, 0.0]])
    loss, met = algos.grpo_loss(m, ref, ["1+2="], [["3", "4", "x"]], R, beta=1.0)
    assert abs(met["kl"]) < 1e-6
    loss.backward()
    assert all(p.grad is None for p in ref.parameters())


def test_k3_kl_positive_when_policies_differ():
    m, ref = _m(0), _m(1)
    _, met = algos.grpo_loss(m, ref, ["1+2="], [["3", "4"]], torch.tensor([[1.0, 0.0]]), beta=1.0)
    assert met["kl"] > 0


def test_gradient_step_raises_logprob_of_positive_advantage_sample():
    m = _m()
    ref = copy.deepcopy(m)
    comps = [["3", "9"]]
    ids, mask = collate([("1+2=", c) for c in comps[0]])
    before = (token_logprobs(m, ids) * mask[:, 1:]).sum(1).detach()
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    loss, _ = algos.grpo_loss(m, ref, ["1+2="], comps, torch.tensor([[1.0, 0.0]]), beta=0.0)
    loss.backward()
    opt.step()
    after = (token_logprobs(m, ids) * mask[:, 1:]).sum(1).detach()
    assert after[0] > before[0] and after[1] < before[1]


def test_zero_variance_group_has_zero_advantage_and_no_pg_gradient():
    adv = algos.group_advantages(torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    assert torch.all(adv == 0)
    m = _m()
    loss, _ = algos.grpo_loss(m, None, ["1+2="], [["3", "3"]], torch.tensor([[1.0, 1.0]]), beta=0.0)
    loss.backward()
    assert all(p.grad is None or float(p.grad.abs().max()) == 0 for p in m.parameters())


def test_prompt_and_padding_tokens_do_not_affect_loss():
    """Loss is unchanged when a longer completion in the batch forces extra padding on the short one."""
    m = _m()
    R = torch.tensor([[1.0, 0.0]])
    l1, _ = algos.grpo_loss(m, None, ["1+2="], [["3", "4"]], R, beta=0.0)
    # same two completions, rows padded further by an extra zero-advantage group with a long completion
    l2, met = algos.grpo_loss(m, None, ["1+2=", "5+5="], [["3", "4"], ["1000000", "1000000"]],
                              torch.tensor([[1.0, 0.0], [0.0, 0.0]]), beta=0.0)
    # token-level mean: denominator changes, numerator must not -> compare sums
    ids, mask = collate([("1+2=", "3"), ("1+2=", "4")])
    n1 = mask[:, 1:].sum()
    assert torch.allclose(l1 * n1, l2 * met["tokens"], atol=1e-5)


def test_truncated_completion_does_not_train_unsampled_eos():
    """A completion that used the whole budget never sampled EOS: its appended EOS target must be masked out."""
    m = _m()
    ids, mask = collate([("1+2=", "123")])
    assert ids[0, int(mask[0].nonzero()[-1])] == EOS
    R = torch.tensor([[1.0, 0.0]])
    _, met_full = algos.grpo_loss(m, None, ["1+2="], [["123", "45"]], R, beta=0.0)
    _, met_trunc = algos.grpo_loss(m, None, ["1+2="], [["123", "45"]], R, beta=0.0, max_new=3)
    assert met_full["tokens"] - met_trunc["tokens"] == 1          # only "123" was truncated (3 >= max_new)


def test_logprobs_use_sampling_temperature():
    m = _m()
    ids, _ = collate([("1+2=", "3")])
    lp1, lp2 = token_logprobs(m, ids), token_logprobs(m, ids, 2.0)
    logits = m(ids)[:, :-1]
    ref2 = torch.log_softmax(logits / 2.0, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    assert torch.allclose(lp2, ref2, atol=1e-6) and not torch.allclose(lp1, lp2)
