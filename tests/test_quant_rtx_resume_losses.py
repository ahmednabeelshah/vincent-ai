import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from vincent.quant.evaluation import rtx_resume_losses as X
from vincent.quant.training.v5_offload import supervised_head_loss

def atomic(p, value): p.write_text(json.dumps(value))
def evidence(ok): return {a:{"passed":ok} for a in ("base","candidate")}

def test_mode_immutable(tmp_path):
    p=tmp_path/"mode"
    assert X.choose_mode(p,{"x":1},0,evidence(True),atomic)=="resident_fp32_batch4"
    assert X.choose_mode(p,{"x":1},1,evidence(True),atomic)=="resident_fp32_batch4"
    with pytest.raises(RuntimeError): X.choose_mode(p,{"x":1},1,evidence(False),atomic)
    with pytest.raises(RuntimeError): X.choose_mode(p,{"x":2},1,evidence(True),atomic)
def test_mode_fallback_and_unknown_legacy(tmp_path):
    with pytest.raises(RuntimeError): X.choose_mode(tmp_path/"absent",{},1,evidence(True),atomic)
    p=tmp_path/"mode"
    assert X.choose_mode(p,{},0,evidence(False),atomic)=="scalar_cpu"
    assert X.choose_mode(p,{},1,evidence(True),atomic)=="scalar_cpu"
def test_records_and_duplicates(tmp_path):
    p=tmp_path/"rows"
    p.write_text('{"item":"a","text":"ok"}\n')
    assert X.validate_existing_reply(p,{"a","b"},1)==1
    with pytest.raises(RuntimeError): X.validate_existing_reply(p,{"a","b"},2)
    p.write_text('{"item":"a","loss":1.0}\n{"item":"a","loss":2.0}\n')
    with pytest.raises(RuntimeError): X.rows(p,{"a"},"loss")
def test_loss_parity_and_batch_order():
    torch.manual_seed(12)
    weight=torch.randn(13,5)
    emb=torch.randn(13,5)
    class Model:
        def eval(self): pass
        def get_decoder(self): return lambda input_ids,**kw: SimpleNamespace(last_hidden_state=emb[input_ids])
    model=Model()
    rt=SimpleNamespace(_same_model=lambda m:None,guard=lambda:None,host_check=lambda *a:None,
        loss_impl="chunked",device=torch.device("cpu"),max_gen_seq=1024,loss_chunk_tokens=2,step_timeout_s=300)
    encoded=[([1,2,3],[-100,2,3]),([2,4],[-100,4]),([3,4,5],[-100,-100,5]),([1,5,6],[-100,5,6])]
    got=X.resident_losses(rt,model,encoded,weight)
    ref=[float(supervised_head_loss(emb[torch.tensor([a])],torch.tensor([b]),weight,2)) for a,b in encoded]
    assert got==pytest.approx(ref,abs=1e-6)
    assert X.batch_groups(encoded)==[[0,2,3],[1]]
def test_probe_selection_stable():
    e=[([1,2,3],[-100,2,3])]*30
    assert len(X.select_probes(e))==24
def test_no_training_notebook():
    n=json.loads(Path("notebooks/vincent_quant_32b_dual_v8.ipynb").read_text())
    for i in (4,7,9,17,23,27,29): compile("".join(n["cells"][i]["source"]),f"cell_{i}","exec")
    assert "v5_train_step(" not in "".join(n["cells"][23]["source"])
    assert "V8_DUAL_GPU_STRESS_LRGRID" in "".join(n["cells"][4]["source"])
