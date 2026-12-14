"""Contextual-prefix capacity, transfer, calibration and retention screen.
Auxiliary Apache-2.0 pretrained encoder only, not Vincent registered sources.
Fresh authored test panel; previous held panel used as separate diagnostic.
Teacher outputs cached once; no source checkpoints/activations published.
"""
import argparse, copy, hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import intelligence_contextual_alignment as prev

EXTRA_TRAIN=(
("Convert 2.4 kilometers to meters","Find the least common multiple of 6 and 8","Evaluate the expression seven minus twice three","What is 12 percent of 750","Round 3.786 to two decimal places","Solve for x when 3x equals 27"),
("Determine which assumptions are mutually incompatible","If no reptiles are mammals can a lizard be a mammal","Identify the premise that makes this conclusion valid","Use the clues to find the unique ordering","Can the converse be inferred from this implication","Give a counterexample to the statement about all integers"),
("Improve this code without altering its behavior","Write a parser for comma separated values","Explain why a function returns an unexpected type","Use a dictionary to count repeated strings","Prevent an index out of range exception","Add automated tests for edge cases"),
("Calculate the return after commission and spread","Explain how a mortgage payment changes with rates","Compare the expected yield of fixed income instruments","Estimate maintenance margin for a position","What happens to equity after a drawdown","Explain risk adjusted returns"),
("How does a membrane channel transport ions","Compare rates of diffusion at two temperatures","Explain the relationship between DNA and proteins","How can a researcher measure binding affinity","Describe the effect of concentration on chemical equilibrium","Why does a buffer resist pH changes"),
("Explain the purpose of a stability data package for an agency","Which changes require a new product license","What records must accompany a medical device application","Describe requirements for reporting adverse events to an authority","Explain how an audit finding is documented for inspection","What evidence supports a manufacturing authorization"))
FRESH=(
("A packet contains 14 pieces and seven packets are opened how many pieces","What remains after spending 37 out of 92","Split 225 equally among fifteen recipients","Evaluate the cube of six","What proportion of 80 is 12","Find the smallest positive common multiple of 9 and 12","If eight identical objects cost 56 what does one cost","Express 0.375 as a fraction","Determine the value halfway between 16 and 42","A rectangle has sides 9 and 11 find its area"),
("Only one of these three witnesses can be telling the truth determine which","If the conclusion is false which assumption must be rejected","Find a possible arrangement satisfying all five constraints","Does reversing the direction of the implication preserve its validity","Which statement cannot be true when the others are true","Can a single example disprove a universal claim","Given the two premises decide whether the third statement necessarily holds","Explain whether the condition is required or merely sufficient","Find the contradiction in this set of assertions","Can both propositions hold under the same interpretation"),
("The application freezes when two workers acquire locks in opposite order how to fix","Rewrite this repeated procedure so the same steps are not duplicated","Why does accessing element number five fail in a four element container","Find a more efficient way to look up a value in a sorted collection","How do I stop a self calling routine from running forever","A variable changes unexpectedly between calls explain the cause","Create a check for the behavior of an empty collection","Extract nested fields from a serialized object","Explain how to handle an invalid input without crashing the process","Identify why changing one reference also changes another object"),
("Calculate how much money is left after exchange charges and a losing position","Compare the income streams from two securities with different coupon rates","What happens to a borrowed position if the required collateral rises","Explain how a decline in revenue affects a company's net earnings","Estimate the total amount repaid on an installment loan","Why might a trader reduce position size when volatility rises","Explain the difference between a gain on paper and a gain after sale","Which of two holdings provides better compensation for the same risk","How does a rise in borrowing costs affect an indebted business","Explain how spreading investments across unrelated assets changes exposure"),
("Why does a protein lose its shape when exposed to excessive heat","Explain why particles tend to spread from a concentrated region","How can the effect of a new compound be isolated from other variables","Describe how hereditary material is duplicated during cell division","Why is an aqueous solution more acidic after adding certain substances","Explain how reducing the energy barrier speeds up a transformation","Why does a leaf require a supply of carbon dioxide and light","What explains a population of microbes surviving a previously effective treatment","Predict how a gas responds when its container volume decreases","Describe the role of a selectively permeable barrier between cells"),
("What evidence must a company submit before selling a new therapeutic product","Which agency permission is needed before recruiting human participants","How should a manufacturer maintain a record of conformity with mandatory rules","When a licensed product's formulation changes what must the sponsor report","Which information is required when withdrawing a defective lot from distribution","Describe the paperwork needed to extend an expiring manufacturing permit","What must be documented when an inspector identifies a nonconformity","How should a sponsor assemble proof that a product remains safe during storage","What steps are needed before distributing an imported medical device","Which information should be sent to an authority following a serious safety incident"))
OOD_TEST=("Suggest a gift for a wedding anniversary","Write a poem about a mountain sunrise","Recommend a name for a fictional dragon","Compose a friendly invitation to dinner","Describe a famous painting without discussing its creator","Tell a funny story about a cat","Suggest a color palette for a living room","Translate good evening into Spanish","Write a short scene set on a beach","Give ideas for decorating a holiday tree","Create a slogan for a local bakery","Recommend a novel for a long journey","What is the capital of Norway","Write a thank you note to a neighbor","Suggest a costume for a themed party","Describe a beautiful sunset in two sentences","Recommend a family picnic activity","Write a fictional dialogue between two friends")
def rows(data):return prev.rows(data)
def build():
    tr=rows(prev.TRAIN)+rows(EXTRA_TRAIN);cal=rows(prev.CAL)
    test=rows(FRESH);old=rows(prev.TEST)
    oc=[(s,-1) for s in prev.OOD];ot=[(s,-1) for s in OOD_TEST]
    parts=[tr,cal,test,old,oc,ot]
    sets=[{s.casefold() for s,y in p} for p in parts]
    assert all(len(s)==len(p) for s,p in zip(sets,parts))
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    assert all(not any(d in s.lower().split() for d in prev.DOMAINS) for s,y in test)
    texts=[s for p in parts for s,y in p];y=torch.tensor([y for p in parts for s,y in p])
    offsets=[];start=0
    for p in parts:
        offsets.append(torch.arange(start,start+len(p)));start+=len(p)
    return texts,y,offsets,{"counts":[len(p) for p in parts],"sha256":[prev.sha(json.dumps(p).encode()) for p in parts]}

def extract(texts):
    from huggingface_hub import HfApi,snapshot_download
    from transformers import AutoTokenizer,AutoModel,AutoConfig
    old=json.loads((Path(__file__).resolve().parents[1]/"docs/results/intelligence_contextual_alignment.json").read_text())
    expected={s["repo"]:s for r in old["results"] if r["mode"]=="context" for s in r["result"]["sources"]}
    features={};receipts=[];prefix_parameters={}
    for i,(repo,rev) in enumerate(prev.PINS.items()):
        info=HfApi().model_info(repo,revision=rev,files_metadata=True,token=False)
        assert info.sha==rev and not info.private and not info.gated and info.card_data.license=="apache-2.0"
        allowed=set(expected[repo]["file_sha256"]);siblings={s.rfilename:s for s in info.siblings if s.rfilename in allowed}
        assert set(siblings)==allowed and sum(s.size for s in siblings.values())<=180*1024**2
        path=Path(snapshot_download(repo,revision=rev,allow_patterns=sorted(allowed),token=False,max_workers=2))
        hashes={n:prev.file_sha(path/n) for n in allowed}
        assert hashes==expected[repo]["file_sha256"]
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        m=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().requires_grad_(False)
        def batch_outputs(model,depths=None):
            store={}
            with torch.no_grad():
                for j in range(0,len(texts),16):
                    t=tok(texts[j:j+16],padding=True,truncation=True,max_length=64,return_tensors="pt")
                    out=model(**t,output_hidden_states=depths is not None)
                    hs={str(d):out.hidden_states[d] for d in depths} if depths is not None else {"final":out.last_hidden_state}
                    mask=t["attention_mask"].unsqueeze(-1)
                    for name,h in hs.items():
                        store.setdefault(name,[]).append(F.normalize((h*mask).sum(1)/mask.sum(1).clamp_min(1),dim=-1))
            return {n:torch.cat(z) for n,z in store.items()}
        if i==0:
            out=batch_outputs(m,[2,4,6])
            features.update({"prefix2":out["2"],"prefix4":out["4"],"teacher1":out["6"]})
            original=m.encoder.layer
            for d in (2,4):
                m.encoder.layer=nn.ModuleList(list(original)[:d])
                z=batch_outputs(m)["final"]
                assert torch.allclose(z,out[str(d)],atol=1e-6,rtol=1e-6)
                prefix_parameters[str(d)]=sum(p.numel() for p in m.parameters())
            m.encoder.layer=original
            cfg=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False);cfg.num_hidden_layers=2
            torch.manual_seed(910);random_model=AutoModel.from_config(cfg,trust_remote_code=False).eval().requires_grad_(False)
            features["random2"]=batch_outputs(random_model)["final"]
            assert sum(p.numel() for p in random_model.parameters())==prefix_parameters["2"]
            del random_model
        else:
            features["teacher2"]=batch_outputs(m)["final"]
        receipts.append({"repo":repo,"revision":rev,"hashes_match_previous":True,"parameters":sum(p.numel() for p in m.parameters()),"bytes":sum(s.size for s in siblings.values())})
        del m,tok
    assert all(torch.isfinite(v).all() for v in features.values())
    return features,receipts,prefix_parameters

class Head(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.trunk=nn.Sequential(nn.Linear(384,96),nn.GELU(),nn.LayerNorm(96),nn.Linear(96,48),nn.GELU())
        self.classify=nn.Linear(48,6);self.project=nn.Linear(48,32)
    def forward(self,x):
        h=self.trunk(x);return self.classify(h),F.normalize(self.project(h),dim=-1)

def targets(features,train,y):
    t=F.normalize(torch.cat((features["teacher1"],features["teacher2"]),dim=-1),dim=-1)
    c=F.normalize(torch.stack([t[train][y[train]==i].mean(0) for i in range(6)]),dim=-1)
    logits=12*t@c.T
    centered=t-t[train].mean(0)
    _,_,vh=torch.linalg.svd(centered[train],full_matrices=False)
    z=F.normalize(centered@vh[:32].T,dim=-1)
    return logits,z
def train(head,x,y,ids,soft,z,mode,seed,steps=220,replay=None,parent=None):
    opt=torch.optim.AdamW(head.parameters(),lr=.006)
    g=torch.Generator().manual_seed(seed)
    for _ in range(steps):
        ix=ids[torch.randint(len(ids),(24,),generator=g)]
        if replay is not None:
            ix=torch.cat((ix[:16],replay[torch.randint(len(replay),(8,),generator=g)]))
        l,p=head(x[ix]);loss=F.cross_entropy(l,y[ix])
        if mode in ("kd","joint","shuffled"):
            loss=.65*loss+.35*4*F.kl_div(F.log_softmax(l/2,-1),F.softmax(soft[ix]/2,-1),reduction="batchmean")
        if mode in ("joint","shuffled"):
            loss=loss+.4*(1-(p*z[ix]).sum(-1)).mean()+.3*F.mse_loss(p@p.T,z[ix]@z[ix].T)
        if parent is not None:
            with torch.no_grad():q=parent(x[ix])[0]
            loss=loss+.3*4*F.kl_div(F.log_softmax(l[:,:3]/2,-1),F.softmax(q[:,:3]/2,-1),reduction="batchmean")
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward();opt.step()

def evaluate(head,x,y,parts):
    tr,cal,te,old,oc,ot=parts
    with torch.no_grad():l,_=head(x)
    prob,pred=l.softmax(-1).max(-1)
    cent=F.normalize(torch.stack([x[tr][y[tr]==i].mean(0) for i in range(6)]),dim=-1)
    near=(F.normalize(x,dim=-1)@cent.T).max(-1).values
    # Choose from fixed grid on calibration only; constrain wrong and OOD acceptance.
    best=(-1,0,1.01,1.01)
    for p in (.4,.5,.6,.7,.8,.9,.95,.99,1.01):
        for s in (-1.,.2,.3,.4,.5,.6,.7,.8,.9,1.01):
            ok=(prob>=p)&(near>=s)
            bad=int((ok[cal]&(pred[cal]!=y[cal])).sum())
            oo=int(ok[oc].sum())
            good=int((ok[cal]&(pred[cal]==y[cal])).sum())
            if bad<=1 and oo<=1 and (good,-bad-oo)>best[:2]:best=(good,-bad-oo,p,s)
    ok=(prob>=best[2])&(near>=best[3])
    return {"fresh_correct":int((pred[te]==y[te]).sum()),"fresh_total":len(te),
            "previous_correct":int((pred[old]==y[old]).sum()),"previous_total":len(old),
            "accepted":int(ok[te].sum()),"wrong_accepted":int((ok[te]&(pred[te]!=y[te])).sum()),
            "ood_accepted":int(ok[ot].sum()),"ood_total":len(ot),"thresholds":list(best[2:]),
            "fresh_per_class":[int(((pred[te]==y[te])&(y[te]==i)).sum()) for i in range(6)]}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);start=time.monotonic()
    texts,y,parts,meta=build();tr,cal,te,old,oc,ot=parts
    feat,receipts,prefix=extract(texts)
    soft,z=targets(feat,tr,y)
    perm=tr[torch.randperm(len(tr),generator=torch.Generator().manual_seed(11))]
    shuffled_soft=soft.clone();shuffled_z=z.clone();shuffled_soft[tr]=soft[perm];shuffled_z[tr]=z[perm]
    runs=[]
    for seed in (91,92,93):
        arms={}
        for name,x in (("random2",feat["random2"]),("prefix2",feat["prefix2"]),("prefix4",feat["prefix4"])):
            for mode in ("sft","kd","joint","shuffled") if name!="random2" else ("sft","joint"):
                m=Head(seed);t=time.monotonic()
                train(m,x,y,tr,shuffled_soft if mode=="shuffled" else soft,shuffled_z if mode=="shuffled" else z,mode,seed)
                arms[name+"_"+mode]={**evaluate(m,x,y,parts),"seconds":time.monotonic()-t,"trainable":sum(p.numel() for p in m.parameters())}
        # retention on prefix2: no replay, replay, replay+old-logit preservation.
        x=feat["prefix2"];old_ids=tr[y[tr]<3];new_ids=tr[y[tr]>=3]
        parent=Head(seed+100);train(parent,x,y,old_ids,soft,z,"sft",seed,steps=150)
        def ret(m):
            with torch.no_grad():pred=m(x[te])[0].argmax(-1);hy=y[te]
            return [int(((pred==hy)&(hy<3)).sum()),int(((pred==hy)&(hy>=3)).sum())]
        retention={"parent":ret(parent)}
        for name,rp,prior in (("no_replay",None,None),("replay",old_ids,None),("replay_lwf",old_ids,parent)):
            m=copy.deepcopy(parent);train(m,x,y,new_ids,soft,z,"sft",seed+1,steps=150,replay=rp,parent=prior);retention[name]=ret(m)
        runs.append({"seed":seed,"arms":arms,"retention":retention})
    summary={}
    for k in runs[0]["arms"]:
        summary[k]={metric:sum(r["arms"][k][metric] for r in runs)/len(runs) for metric in ("fresh_correct","previous_correct","accepted","wrong_accepted","ood_accepted","seconds")}
    gates={}
    for d in ("prefix2","prefix4"):
        # Fresh gain at least 2 cases against both controls, no increase in wrong/OOD acceptance.
        gates[d]=all(r["arms"][d+"_joint"]["fresh_correct"]>=r["arms"][d+"_"+c]["fresh_correct"]+2 and r["arms"][d+"_joint"]["wrong_accepted"]<=r["arms"][d+"_"+c]["wrong_accepted"] and r["arms"][d+"_joint"]["ood_accepted"]<=r["arms"][d+"_"+c]["ood_accepted"] for r in runs for c in ("sft","shuffled"))
    teacher={}
    for name in ("teacher1","teacher2"):
        x=feat[name];c=F.normalize(torch.stack([x[tr][y[tr]==i].mean(0) for i in range(6)]),dim=-1)
        teacher[name]=int(((x[te]@c.T).argmax(-1)==y[te]).sum())
    result={"schema":"vincent.auxiliary.context_prefix.v1","scope":"frozen compact auxiliary encoder prefix and learned head, no actual Vincent transfer","sources":receipts,"prefix_parameters":prefix,"prefix_parity":True,"partitions":meta,"runs":runs,"summary":summary,"gates":gates,"teacher_fresh_correct":teacher,"fresh_total":len(te),"previous_total":len(old),"ood_total":len(ot),"retention_total_each":30,"production_acceptance":False,"elapsed_seconds":time.monotonic()-start}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("PREFIX_RESULT",json.dumps(result,allow_nan=False))
if __name__=="__main__":main()
