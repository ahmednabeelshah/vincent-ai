import copy

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.training import algos, recipes as R, tasks  # noqa: E402
from vincent.training.hf import HFCodec, HFLogits, HFTrainConfig, load_model, preflight  # noqa: E402
from vincent.training.trainer import Trainer, TrainerConfig  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_qwen"))


def _cfg(path, **kw):
    return HFTrainConfig(base_model=path, spec="Qwen3-0.6B", method="lora", lora_r=8, lora_alpha=16, max_len=48, grad_ckpt=False,
                         precision="fp32", attn_impl="eager", lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], **kw)


def test_preflight_blocks_unfittable_plans():
    with pytest.raises(MemoryError):
        preflight(HFTrainConfig(spec="Qwen3-32B", method="full"))
    ok = preflight(HFTrainConfig(spec="Qwen3-32B", method="qlora", max_len=4096), tokens=50e6)
    assert ok["memory"]["fits"] and ok["time"]["hours"] > 0


def test_sft_lora_on_hf_model_changes_only_adapters_and_learns(tiny, tmp_path):
    model, tok = load_model(_cfg(tiny), device_map=None)
    codec = HFCodec(tok, 48, chat=False)
    base0 = {k: v.clone() for k, v in model.state_dict().items() if "lora_" not in k}
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    data = tasks.make("+", 600, 0, hi=9)

    def bf(step):
        import random
        return codec.collate(random.Random(step).sample(data, 16))
    cfg = TrainerConfig(steps=80, lr=3e-3, warmup=5, ckpt_every=40, log_every=20)
    tr = Trainer(model, lambda m, b: algos.sft_loss(m, *b), bf, cfg, tmp_path / "ck")
    first = algos.sft_loss(model, *bf(0))[0].item()
    tr.train()
    last = algos.sft_loss(model, *bf(0))[0].item()
    assert last < first * 0.95      # frozen random base + rank-8 adapters: plumbing check, not a capability claim
    assert all(torch.equal(base0[k], v) for k, v in model.state_dict().items() if k in base0)      # base frozen bit-for-bit
    ck = torch.load(sorted((tmp_path / "ck").glob("step_*.pt"))[-1], weights_only=False)["model"]
    assert ck and all("lora_" in k for k in ck)                                                        # adapter-only checkpoints
    # resume path
    model2, _ = load_model(_cfg(tiny), device_map=None)
    tr2 = Trainer(model2, lambda m, b: algos.sft_loss(m, *b), bf, cfg, tmp_path / "ck")
    assert tr2.resume() and tr2.step == 80


def test_dpo_and_grpo_run_on_hf_model(tiny):
    model, tok = load_model(_cfg(tiny), device_map=None)
    codec = HFCodec(tok, 48, chat=False)
    ref = copy.deepcopy(model)
    pairs = [(p, c, str(int(c) + 1)) for p, c in tasks.make("+", 8, 1, hi=9)]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    l0 = None
    for _ in range(3):
        loss, m = algos.dpo_step_loss(model, ref, pairs, beta=0.1, codec=codec)
        opt.zero_grad()
        loss.backward()
        opt.step()
        l0 = l0 or loss.item()
    assert loss.item() <= l0 + 1e-6
    ps = [p for p, _ in tasks.make("+", 4, 2, hi=9)]
    comps, R_ = algos.rollout(model, ps, 3, tasks.reward, 1.0, 4, codec=codec)
    assert len(comps) == 4 and len(comps[0]) == 3
    loss, mets = algos.grpo_loss(model, ref, ps, comps, R_, codec=codec)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)


def test_codec_masks_only_completion(tiny):
    _, tok = load_model(_cfg(tiny), device_map=None)
    ids, mask = HFCodec(tok, 48, chat=False).collate([("1+2=", "3")])
    assert mask.sum() == len(tok("3", add_special_tokens=False)["input_ids"]) + 1 and mask[0, 0] == 0
