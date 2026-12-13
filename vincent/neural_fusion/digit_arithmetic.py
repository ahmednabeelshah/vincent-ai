"""Native learned digit arithmetic experiment; NOT a general language reasoning claim.
Neural cell predicts digit and carry; explicit digit recurrence composes local predictions.
Python arithmetic is used only for training labels and independent evaluation references.
"""
import json
import random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class DigitCell(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(32,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,20))
    def forward(self,x):
        z=torch.cat([F.one_hot(x[:,0],3),F.one_hot(x[:,1],10),F.one_hot(x[:,2],10),F.one_hot(x[:,3],9)],dim=1).float()
        q=self.net(z)
        return q[:,:10],q[:,10:]
    def step(self,op,a,b,c):
        x=torch.stack((torch.full_like(a,op),a,b,c),dim=1)
        d,k=self(x)
        return d.argmax(1),k.argmax(1)

def truth_table():
    rows=[]; targets=[]
    for op in range(3):
        for a in range(10):
            for b in range(10):
                for c in range(9 if op==2 else 2):
                    v=a+b+c if op==0 else a-b-c if op==1 else a*b+c
                    rows.append((op,a,b,c))
                    targets.append((v%10,int(v<0) if op==1 else v//10))
    return torch.tensor(rows),torch.tensor(targets)

def train_cell(device="cpu",max_steps=1800,seed=261217):
    torch.manual_seed(seed)
    cell=DigitCell().to(device)
    x,y=(v.to(device) for v in truth_table())
    opt=torch.optim.AdamW(cell.parameters(),lr=0.005,weight_decay=0.)
    first=None; last=None; correct=0
    for i in range(max_steps):
        cell.train()
        opt.zero_grad(set_to_none=True)
        d,c=cell(x)
        loss=F.cross_entropy(d,y[:,0])+F.cross_entropy(c,y[:,1])
        if not torch.isfinite(loss): raise ValueError("Nonfinite digit loss")
        loss.backward();opt.step()
        if first is None: first=float(loss.item())
        if (i+1)%25==0 or i+1==max_steps:
            with torch.no_grad():
                d,c=cell(x)
                correct=int(((d.argmax(1)==y[:,0])&(c.argmax(1)==y[:,1])).sum().item())
                last=float((F.cross_entropy(d,y[:,0])+F.cross_entropy(c,y[:,1])).item())
            if correct==len(x): break
    return cell.eval(),{"steps":i+1,"states":len(x),"correct_states":correct,"initial_loss":first,"final_loss":last,
                        "parameter_count":sum(p.numel() for p in cell.parameters()),"training_table_exhaustive":True}

def encode(values,width,device):
    if any(type(v) is not int or v<0 or len(str(v))>width for v in values): raise ValueError("Nonnegative bounded integer required")
    return torch.tensor([[int(c) for c in str(v).zfill(width)[::-1]] for v in values],device=device,dtype=torch.long)

def decode(digits):
    return [int("".join(str(d) for d in row[::-1])) for row in digits.cpu().tolist()]

def _recurrence(cell,op,a,b):
    carry=torch.zeros_like(a[:,0]);out=[]
    for j in range(a.shape[1]):
        d,carry=cell.step(op,a[:,j],b[:,j],carry);out.append(d)
        if torch.any(carry>1): raise RuntimeError("Invalid learned carry")
    return torch.stack(out,dim=1),carry

@torch.no_grad()
def calculate_batch(cell,op,pairs,width=8):
    if op not in ("add","subtract","multiply") or not 1<=width<=8 or not 1<=len(pairs)<=1024: raise ValueError("Bounded typed arithmetic only")
    device=next(cell.parameters()).device
    a=encode([p[0] for p in pairs],width,device);b=encode([p[1] for p in pairs],width,device)
    if op=="add":
        d,c=_recurrence(cell,0,a,b);return decode(torch.cat((d,c[:,None]),dim=1))
    if op=="subtract":
        d,c=_recurrence(cell,1,a,b)
        rev,other=_recurrence(cell,1,b,a)
        if torch.any((c==1)&(other==1)): raise RuntimeError("Inconsistent borrow")
        out=decode(torch.where(c[:,None]==1,rev,d))
        return [-v if k else v for v,k in zip(out,c.cpu().tolist())]
    accum=torch.zeros((len(pairs),2*width),device=device,dtype=torch.long)
    for j in range(width):
        carry=torch.zeros_like(a[:,0]);row=torch.zeros_like(accum)
        for i in range(width):
            digit,carry=cell.step(2,a[:,i],b[:,j],carry)
            if torch.any(carry>8): raise RuntimeError("Invalid learned multiplication carry")
            row[:,i+j]=digit
        row[:,j+width]=carry
        accum,overflow=_recurrence(cell,0,accum,row)
        if torch.any(overflow): raise RuntimeError("Unexpected product overflow")
    return decode(accum)

def evaluate(cell,seed=821139):
    rng=random.Random(seed)
    # All operand pairs are outside the single-digit cell training task.
    pairs=[(rng.randrange(10,100),rng.randrange(10,100)) for _ in range(64)]
    pairs += [(rng.randrange(1000,100000000),rng.randrange(1000,100000000)) for _ in range(128)]
    pairs += [(99999999,99999999),(99999999,1),(10000000,1),(0,99999999),(1,0),(12345678,12345678),(10,99),(90,11)]
    stats={}
    for op in ("add","subtract","multiply"):
        got=calculate_batch(cell,op,pairs)
        expected=[a+b if op=="add" else a-b if op=="subtract" else a*b for a,b in pairs]
        stats[op]={"tested":len(pairs),"correct":sum(x==y for x,y in zip(got,expected))}
    return {"seed":seed,"per_operation":stats,"tested":sum(x["tested"] for x in stats.values()),"correct":sum(x["correct"] for x in stats.values()),
        "typed_operands_only":True,"natural_language_acceptance":False,"division_supported":False,"deterministic_digit_control":True}

def save_component(cell,root,parent_hash):
    from safetensors.torch import save_file,load_file
    from .vincent_native.pilot_acceptance import sha
    root=Path(root)
    if root.exists() or root.is_symlink(): raise FileExistsError("Preserve existing component")
    root.mkdir(parents=True)
    path=root/"digit_cell.safetensors"
    save_file({k:v.detach().cpu().contiguous() for k,v in cell.state_dict().items()},str(path))
    digest=sha(path)
    restored=DigitCell()
    restored.load_state_dict(load_file(str(path)),strict=True)
    exact=all(torch.equal(v.cpu(),restored.state_dict()[k]) for k,v in cell.state_dict().items())
    if not exact: raise ValueError("Component reload mismatch")
    report={"schema":"vincent-digit-cell-v1","parent_manifest_sha256":parent_hash,"sha256":digest,"bytes":path.stat().st_size,"exact_reload":exact,"typed_arithmetic_only":True,"public_distribution":False}
    (root/"component.json").write_text(json.dumps(report,sort_keys=True,indent=2))
    return restored.eval(),report

def load_component(root,parent_hash):
    from safetensors.torch import load_file
    from .vincent_native.pilot_acceptance import sha
    root=Path(root);q=json.loads((root/"component.json").read_text());path=root/"digit_cell.safetensors"
    if q["schema"]!="vincent-digit-cell-v1" or q["parent_manifest_sha256"]!=parent_hash or q["sha256"]!=sha(path) or q["bytes"]!=path.stat().st_size: raise ValueError("Component identity mismatch")
    cell=DigitCell();cell.load_state_dict(load_file(str(path)),strict=True)
    return cell.eval()
