"""Neural research-outcome surrogate for public VRI development evidence.

An opt-in learned neural proposer, NOT an actual-617M agent or autonomous
open-ended architecture inventor. It scores combinations inside a frozen safe
grammar using measured development learning curves. No acceptance/heldout
results are features, no external teacher, and no claim from training fit alone.
"""
import math
import random
import torch
from torch import nn
from vincent.factory.contracts import require, model_state_digest

GRAMMAR=(
    {"style":"compact","optimizer":"adamw","lr":.002,"progressive":False},
    {"style":"compact","optimizer":"adamw","lr":.008,"progressive":False},
    {"style":"verbose","optimizer":"adamw","lr":.008,"progressive":False},
    {"style":"compact","optimizer":"sgd","lr":.02,"progressive":False},
    {"style":"compact","optimizer":"sgd","lr":.08,"progressive":False},
    {"style":"compact","optimizer":"sgd","lr":.04,"progressive":True},
    {"style":"verbose","optimizer":"adamw","lr":.004,"progressive":True},
)
FIXED={"style":"compact","optimizer":"adamw","lr":.004,"progressive":False}
TRAIN_SEED=263019
TEST_SEED=263041
PROP_SEED=263111
FIT_STEPS=96

def features(config,step):
    require(config["style"] in ("compact","verbose") and config["optimizer"] in ("adamw","sgd")
            and .001<=config["lr"]<=.08 and 0<=step<=96,"research grammar")
    return [float(config["style"]=="compact"),float(config["optimizer"]=="adamw"),
            math.log10(config["lr"]/.004),float(config["progressive"]),step/96.]

def observations(receipt):
    """Use development only; evaluate across an entire heldout model seed."""
    rows={TRAIN_SEED:[],TEST_SEED:[]}
    for name,records in sorted(receipt["arm_records"].items()):
        for rec in records:
            seed=rec["seed"]
            require(seed in rows,"unknown seed")
            for point in rec["snapshots"]:
                if point["step"]>0:
                    acc=point["development"]["exact"]
                    require(0<=acc<=1,"invalid development observation")
                    rows[seed].append((features(rec["config"],point["step"]),float(acc)))
    require(len(rows[TRAIN_SEED])==len(rows[TEST_SEED])>=8,"insufficient matched outcome observations")
    return rows

class NeuralOutcomeProposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,16),nn.Tanh(),nn.Linear(16,8),nn.Tanh(),nn.Linear(8,1))
    def forward(self,x):
        return self.net(x).squeeze(-1).sigmoid()

def fit(receipt):
    rows=observations(receipt)
    def tensors(seq):
        return torch.tensor([x for x,y in seq],dtype=torch.float32),torch.tensor([y for x,y in seq],dtype=torch.float32)
    x,y=tensors(rows[TRAIN_SEED]);xt,yt=tensors(rows[TEST_SEED])
    torch.manual_seed(PROP_SEED)
    model=NeuralOutcomeProposer()
    initial=model_state_digest(model)
    with torch.no_grad():
        initial_mse=float((model(xt)-yt).square().mean())
    opt=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=.002,foreach=False)
    grad=0.
    for i in range(FIT_STEPS):
        opt.zero_grad(set_to_none=True)
        loss=(model(x)-y).square().mean()
        require(bool(torch.isfinite(loss)),"surrogate numerical stability")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
        grad=max(grad,float(norm))
        opt.step()
    model.eval()
    with torch.no_grad():
        train_mse=float((model(x)-y).square().mean())
        test_mse=float((model(xt)-yt).square().mean())
        constant_mse=float((y.mean()-yt).square().mean())
        scores=model(torch.tensor([features(g,96) for g in GRAMMAR],dtype=torch.float32)).tolist()
    require(model_state_digest(model)!=initial and grad>0,"no neural research learning")
    # Candidate is selected by learned neural scores, not an if/else mastery
    # mapping. All options are fixed, pre-reviewed and resource-equivalent.
    winner=max(range(len(scores)),key=lambda i:(scores[i],-i))
    others=[i for i in range(len(GRAMMAR)) if i!=winner]
    random_index=random.Random(PROP_SEED).choice(others)
    require(GRAMMAR[winner]!=FIXED and GRAMMAR[random_index]!=FIXED,"duplicate intervention")
    return {"schema":"vincent-neural-outcome-proposer-public-v1","training_seed":TRAIN_SEED,
        "heldout_seed":TEST_SEED,"training_observations":len(y),"heldout_observations":len(yt),
        "train_mse":train_mse,"heldout_mse":test_mse,"untrained_heldout_mse":initial_mse,
        "constant_heldout_mse":constant_mse,"fit_updates":FIT_STEPS,"peak_gradient_norm":grad,
        "initial_digest":initial,"state_digest":model_state_digest(model),
        "state":{k:v.detach().tolist() for k,v in model.state_dict().items()},
        "scores":scores,"selected_index":winner,"random_index":random_index,
        "selected":dict(GRAMMAR[winner]),"random":dict(GRAMMAR[random_index]),"fixed":dict(FIXED),
        "weights_trained_from_real_development_outcomes":True,"open_ended_invention":False,
        "actual_617m":False,"external_llm_used":False}

def verify_proposal(record):
    torch.manual_seed(PROP_SEED)
    model=NeuralOutcomeProposer()
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in record["state"].items()},strict=True)
    require(model_state_digest(model)==record["state_digest"],"neural proposer checkpoint corruption")
    with torch.inference_mode():
        scores=model(torch.tensor([features(g,96) for g in GRAMMAR],dtype=torch.float32)).tolist()
    require(scores==record["scores"],"neural proposal replay mismatch")
    require(max(range(len(scores)),key=lambda i:(scores[i],-i))==record["selected_index"],"invalid proposal index")
    require(record["selected"]==GRAMMAR[record["selected_index"]] and record["random"]==GRAMMAR[record["random_index"]]
            and record["random_index"]!=record["selected_index"] and record["fixed"]==FIXED,"intervention mismatch")
    return True
