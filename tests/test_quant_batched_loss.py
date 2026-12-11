from types import SimpleNamespace
import pytest
import torch

from vincent.quant.training.batched_loss import eval_same_length_losses
from vincent.quant.training.v5_offload import supervised_head_loss


class Model:
    def __init__(self):
        self.batches = []
    def eval(self):
        return self
    def get_decoder(self):
        return self
    def __call__(self, input_ids, **kwargs):
        self.batches.append(input_ids.shape[0])
        hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
        return SimpleNamespace(last_hidden_state=hidden)


class Runtime:
    device = "cpu"
    max_gen_seq = 8
    loss_impl = "chunked"
    loss_chunk_tokens = 2
    head = SimpleNamespace(weight=torch.eye(5))
    def _same_model(self, model):
        pass
    def guard(self):
        pass
    def host_check(self, required=None):
        pass


def test_batched_reference_loss_matches_scalar_and_preserves_order():
    rt = Runtime()
    pairs = [([1,2,3],[-100,2,3]),([2,1],[-100,1]),([3,4,1],[-100,-100,1])]
    expected = [float(supervised_head_loss(torch.nn.functional.one_hot(torch.tensor([x]),5).float(),
                   torch.tensor([y]),rt.head.weight,2)) for x,y in pairs]
    model = Model()
    actual = eval_same_length_losses(rt, model, pairs)
    assert actual == pytest.approx(expected, abs=1e-7)
    assert model.batches == [2,1]


@pytest.mark.parametrize("pair", [([],[]),([1,2],[-100,-100]),([1],[1,2]),([1]*9,[1]*9)])
def test_bad_loss_inputs_fail(pair):
    with pytest.raises(RuntimeError):
        eval_same_length_losses(Runtime(),Model(),[pair])
