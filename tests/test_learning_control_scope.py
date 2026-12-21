"""Scope option: trainable fp32 parameters restricted to the top layers; forward arithmetic unchanged."""
import torch

from vincent.learning_control import mechanisms as M
from vincent.learning_control import scope as S
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer


def _model(mech=()):
    tok = get_tokenizer()
    base = build_testbed(tok, digit_token_ids(tok), seed=0, max_seq_len=64).base
    return M.ControlLM(base, list(mech))


def test_full_scope_changes_nothing():
    m = _model()
    before = sum(p.numel() for p in m.parameters() if p.requires_grad)
    rep = S.apply_scope(m, "full")
    assert rep["trainable_fp32"] == before


def test_top1_only_last_layer_head_and_mechanisms_train():
    m = _model(["head_bias"])
    S.apply_scope(m, "top1")
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert all(("layers.2" in n) or ("final_norm" in n) or ("lm_head" in n) or n.startswith("head_bias") or "head_bias" in n for n in names)
    assert not any("layers.0" in n or "layers.1" in n or "embed" in n for n in names)
    assert any("layers.2" in n for n in names) and any("lm_head" in n for n in names) and any("head_bias" in n for n in names)


def test_top2_includes_second_layer_and_forward_is_unchanged():
    m = _model()
    x = torch.randint(0, 700, (2, 20))
    with torch.no_grad():
        ref = m.eval()(x)["logits"].clone()
    S.apply_scope(m, "top2")
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert any("layers.1" in n for n in names) and not any("layers.0" in n for n in names)
    with torch.no_grad():
        assert torch.equal(m.eval()(x)["logits"], ref)


def test_frozen_prefix_gets_no_gradient_and_top_layer_does():
    m = _model()
    S.apply_scope(m, "top1")
    x = torch.randint(0, 700, (2, 20))
    m.train()
    m(x, labels=x)["loss"].backward()
    for n, p in m.named_parameters():
        if "layers.0" in n or "layers.1" in n or "embed" in n:
            assert p.grad is None
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in m.named_parameters() if "layers.2" in n)


def test_unknown_scope_rejected():
    import pytest
    with pytest.raises(ValueError):
        S.apply_scope(_model(), "nope")
