"""CPU control tests only: real A10G numerical/VRAM parity is still mandatory."""
from types import SimpleNamespace

import pytest
import torch

from vincent.quant.training.batched_generation import generate_same_length_batches


class Runtime:
    device = "cpu"
    max_gen_seq = 12
    step_timeout_s = 5
    def _same_model(self, model):
        pass
    def guard(self):
        pass
    def host_check(self, required=None):
        pass


class Tokenizer:
    eos_token_id = 0
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]
    def decode(self, tokens, **kwargs):
        return ",".join(str(t) for t in tokens if t != 0)


class Model:
    generation_config = SimpleNamespace(eos_token_id=0)
    def __init__(self):
        self.batch_sizes = []
    def eval(self):
        return self
    def __call__(self, input_ids, **kwargs):
        self.batch_sizes.append(input_ids.shape[0])
        next_tokens = (input_ids[:, -1] + 1) % 5
        logits = torch.zeros((len(next_tokens), 1, 5))
        logits[torch.arange(len(next_tokens)), 0, next_tokens] = 1
        return SimpleNamespace(logits=logits, past_key_values=object())


def test_same_length_batch_retains_order_eos_and_scalar_outputs():
    prompts = [[{"content": p}] for p in ([1, 3], [1, 2, 4], [1, 1], [1, 2, 1])]
    scalar = generate_same_length_batches(Runtime(), Model(), Tokenizer(), prompts, max_batch_size=1)
    model = Model()
    batch = generate_same_length_batches(Runtime(), model, Tokenizer(), prompts, max_batch_size=2)
    assert batch == scalar == ["4", "", "2,3,4", "2,3,4"]
    assert max(model.batch_sizes) == 2


def test_sequence_limit_preserved():
    result = generate_same_length_batches(Runtime(), Model(), Tokenizer(),
        [[{"content": [1] * 11}]], max_new_tokens=8)
    assert result == ["2"]
    with pytest.raises(RuntimeError):
        generate_same_length_batches(Runtime(), Model(), Tokenizer(), [[{"content": [1]*12}]])


def test_batch_bound():
    with pytest.raises(ValueError):
        generate_same_length_batches(Runtime(), Model(), Tokenizer(), [], max_batch_size=0)
