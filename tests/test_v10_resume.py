import pytest
import torch
from vincent.neural_fusion.v10_resume import Budget, Store, StagePaused, resumable_generation


def test_snapshot_integrity_and_partial(tmp_path):
    s = Store(tmp_path, {"parent":"a","steps":1024})
    s.save_step(64, {"next_step":64,"weights":torch.arange(4)})
    (tmp_path/"step-0128.incomplete").mkdir()
    assert s.latest_step()["next_step"] == 64
    assert torch.equal(s.latest_step()["weights"], torch.arange(4))
    with pytest.raises(FileExistsError):
        s.save_step(64, {"next_step":64})
    with pytest.raises(ValueError):
        Store(tmp_path, {"parent":"b"}).latest_step()
    p = next(tmp_path.glob("step-0064.*/payload"))
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        s.latest_step()


def test_budget_cache_and_batch_resume(tmp_path):
    ticks = [0]
    b = Budget(100, clock=lambda:ticks[0])
    s = Store(tmp_path, {"run":"test"})
    class Tok:
        def render_chat(self, messages, add_generation_prompt=True):
            return messages[0]["content"]
        def encode(self, text):
            return list(text)
    calls = []
    def generate(model, tok, prompts, batch_size):
        calls.append(prompts)
        ticks[0] += 11
        return [{"generated_text":p} for p in prompts]
    prompts = ["cccc","b","aaa","dd"]
    with pytest.raises(StagePaused):
        resumable_generation(s,b,"panel",None,Tok(),prompts,generate,batch_size=2)
    assert len(calls) == 1
    ticks[0] = 0
    b = Budget(100, clock=lambda:ticks[0])
    result = resumable_generation(s,b,"panel",None,Tok(),prompts,generate,batch_size=2)
    assert len(calls) == 2
    assert [r["generated_text"] for r in result] == prompts
    with pytest.raises(FileExistsError):
        s.put_json("panel-0000", [])
