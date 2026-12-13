import torch
from vincent.neural_fusion.digit_arithmetic import truth_table,calculate_batch,train_cell,evaluate,save_component,load_component
def test_digit_composition_and_reload(tmp_path):
    torch.set_num_threads(1)
    # Oracle is test-only, not used in the trainable component at inference.
    class Oracle(torch.nn.Module):
        def __init__(self):
            super().__init__();self.p=torch.nn.Parameter(torch.zeros(1))
        def step(self,op,a,b,c):
            v=a+b+c if op==0 else a-b-c if op==1 else a*b+c
            return v%10,(v<0).long() if op==1 else v//10
    assert len(truth_table()[0])==1300
    x=Oracle()
    q=evaluate(x)
    assert q["tested"]==600 and q["correct"]==600
    cell,stats=train_cell("cpu",max_steps=25)
    reloaded,r=save_component(cell,tmp_path/"component","parent")
    assert r["exact_reload"]
    assert all(torch.equal(v,load_component(tmp_path/"component","parent").state_dict()[k]) for k,v in cell.state_dict().items())
