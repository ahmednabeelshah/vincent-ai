"""Contextual activation distillation and semantic routing research.
Two auxiliary public Apache-2.0 encoders, not admitted Vincent sources.
No remote inference, private inputs, source weights/activations published, or
native Vincent acceptance claim. Training/calibration/test wording disjoint.
"""
import argparse, copy, hashlib, json, math, re, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

DOMAINS=("arithmetic","logic","coding","finance","science","regulatory")
# Separate authored prompts, not generated replacements of training templates.
TRAIN=(
("What is the total of 17 and 28","Calculate the product of 12 and 9","Divide 144 by 12","Find the remainder after dividing 29 by 5","Subtract 56 from 101","Convert three quarters to a decimal","Work out the square root of 81","Evaluate 4 times 7 plus 3","Simplify the fraction 24 over 36","Compute 15 percent of 240","What number doubled gives 42","Determine the mean of 6 8 and 10"),
("If every raven is a bird and this is a raven what follows","Can both statements be true at once","Determine whether the conclusion follows from the premises","Find the missing term in this pattern","Identify the inconsistent assumption","Solve the truth table for implication","Which proposition is a necessary condition","Prove or refute the syllogism","Does the evidence imply the claim","Find a counterexample to the universal statement","Arrange the people using these ordering constraints","Is this deduction logically valid"),
("Fix the syntax error in my Python function","Write a loop over a list","Implement binary search in Java","Why does this program throw an exception","Refactor the recursive routine","Create a unit test for this method","Explain the time complexity of sorting","Repair the null pointer bug","Parse a JSON object in JavaScript","Build a function to reverse a string","Find the race condition in two threads","Implement a stack using an array"),
("Calculate net profit after transaction fees","Explain collateral requirements for a leveraged position","What happens when funding rates change","Assess portfolio exposure to a market downturn","Compare the yields on two bonds","Estimate the cost of borrowing","Explain a stop loss for a futures trade","Calculate return on invested capital","What is a company's cash flow","Interpret an income statement","Compare the risk of two asset allocations","Explain the difference between realized and unrealized gains"),
("Explain how a molecule binds to a receptor","Design an experiment with a control group","Describe enzyme catalysis","Why does temperature affect reaction rate","Explain how cells replicate DNA","Interpret results from a laboratory assay","Describe the mechanism of photosynthesis","Predict the effect of changing pressure on a gas","Explain the role of a catalyst","Distinguish an acid from a base","Propose a hypothesis for this observation","Explain why bacteria become resistant"),
("What documents are required for a drug submission","Explain the purpose of marketing authorization","Which compliance records must a manufacturer keep","Describe the approval pathway for a medicine","What belongs in a regulatory dossier","Explain a post approval variation","What does a manufacturing inspection assess","Prepare an application for clinical trial authorization","Describe a recall reporting obligation","Explain the purpose of product labeling requirements","What evidence is needed for a license renewal","Explain how to document adherence to official guidelines"))
CAL=(
("How much is 19 plus 37","Calculate one eighth of 96","Solve 5 squared minus 4"),
("Do these conditions contradict each other","Is the argument sound given its assumptions","Infer which object must come first"),
("Why is my script returning None","Improve the runtime of this search routine","Write a test for an empty input"),
("Explain the impact of interest on debt","Work out the loss after brokerage costs","What does diversification do to risk"),
("Explain the effect of pH on enzyme activity","Describe how a controlled trial isolates variables","What happens during an oxidation reaction"),
("Which records support an inspection","Outline the steps in an application for product approval","Explain why a label change needs notification"))
TEST=(
("How many remain when 18 are removed from 63","Share 72 items equally among nine people","Find the value of 7 cubed","What is one fifth of 135","Reduce 42 over 56 to lowest terms","A dozen boxes each hold eight items how many items are there","Determine the middle value of 3 11 and 7","What fraction of 50 is 15"),
("Three clues constrain who sits next to whom determine the arrangement","A claim and its negation cannot coexist explain why","All members of one set belong to another does the reverse follow","Give a situation where the proposed rule fails","If the first statement holds what must also hold","Check whether the final assertion is supported by the preceding assertions","Which possible world satisfies all of these conditions","Distinguish what is sufficient from what is required"),
("My script crashes when the input is empty how can I repair it","Turn these repeated instructions into a reusable procedure","Identify why two concurrent workers overwrite the same value","Make this lookup faster without changing its output","Read a structured text object and extract its fields","Build an automated check that catches this defect","Prevent infinite recursion when a base case is absent","Explain why this variable is inaccessible outside its block"),
("How much capital is at risk if the exchange liquidates the position","Compare the income from holding two fixed rate securities","How much of the sales revenue remains after expenses","What changes when the lender raises the annual rate","Explain why holding several unrelated assets reduces exposure","What is the difference between a paper gain and a closed position gain","Estimate the repayment cost of a loan","How does an overnight charge affect a leveraged contract"),
("Why does an active site stop working at high heat","Compare two cultures while keeping the nutrient concentration constant","Describe how genetic information is copied before division","Explain the movement of particles across a membrane","What causes a solution to become more acidic","Why does a reaction proceed faster with a lower activation barrier","Explain how light energy is captured by a leaf","What could explain microbes surviving repeated antibiotic exposure"),
("Which papers must be filed before a medicine can be sold","What is needed to obtain permission to begin a human study","How should a factory record its adherence to official requirements","Describe what an inspector checks before granting a manufacturing permit","Which changes after a product is licensed require informing the authority","Outline how a company renews permission to distribute a medicine","What information should a manufacturer send when withdrawing defective batches","Explain how to assemble the evidence package for an agency review"))
OOD=("Write a cheerful birthday greeting","Suggest a name for a pet kitten","Compose a short poem about the rain","Tell me a joke about a bicycle","Recommend a weekend sightseeing route","Draft a wedding invitation","Describe the plot of a fictional romance","Suggest a playlist for a party","Translate hello into French","Write a bedtime story about a rabbit","Design a decorative floral pattern","Recommend a movie for tonight")
PINS={
"sentence-transformers/all-MiniLM-L6-v2":"0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8",
"sentence-transformers/all-MiniLM-L12-v2":"a05860a77cef7b37e0048a7864658139bc18a854"}
def rows(data):return [(s,i) for i,ss in enumerate(data) for s in ss]
def sha(x):return hashlib.sha256(x).hexdigest()
def feature(s):
    v=torch.zeros(768)
    words=re.findall(r"[a-z0-9]+",s.lower())
    for w in words:
        for k in ["w:"+w]+["c:"+w[i:i+3] for i in range(max(0,len(w)-2))]:
            v[int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],"little")%len(v)]+=1
    return F.normalize(v,dim=0)
def prepare():
    partitions=[rows(TRAIN),rows(CAL),rows(TEST),[(s,-1) for s in OOD]]
    sets=[{s.lower() for s,y in r} for r in partitions]
    assert all(len(s)==len(r) for s,r in zip(sets,partitions))
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    assert all(not any(d in s.lower().split() for d in DOMAINS) for s,y in partitions[2])
    texts=[s for p in partitions for s,y in p]
    n=[len(r) for r in partitions]
    x=torch.stack([feature(s) for s in texts]); y=torch.tensor([y for p in partitions for s,y in p])
    return texts,x,y,n,{"counts":n,"sha256":[sha(json.dumps(p).encode()) for p in partitions]}
def file_sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def extract(texts):
    from huggingface_hub import HfApi,snapshot_download
    from transformers import AutoTokenizer,AutoModel
    outputs=[];receipts=[]
    for repo,rev in PINS.items():
        info=HfApi().model_info(repo,revision=rev,files_metadata=True,token=False)
        assert info.sha==rev and not info.private and not info.gated
        assert info.card_data.license=="apache-2.0"
        permitted={"config.json","model.safetensors","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.txt"}
        siblings={s.rfilename:s for s in info.siblings if s.rfilename in permitted}
        assert {"config.json","model.safetensors","tokenizer.json"}<=siblings.keys()
        assert all(isinstance(s.size,int) for s in siblings.values())
        assert sum(s.size for s in siblings.values())<=180*1024**2
        path=Path(snapshot_download(repo,revision=rev,allow_patterns=sorted(siblings),token=False,max_workers=2))
        assert all((path/name).stat().st_size==s.size for name,s in siblings.items())
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        m=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().requires_grad_(False)
        hashes={name:file_sha(path/name) for name in sorted(siblings)}
        with torch.inference_mode():
            chunks=[]
            for i in range(0,len(texts),16):
                t=tok(texts[i:i+16],padding=True,truncation=True,max_length=64,return_tensors="pt")
                h=m(**t).last_hidden_state
                mask=t["attention_mask"].unsqueeze(-1)
                chunks.append(F.normalize((h*mask).sum(1)/mask.sum(1).clamp_min(1),dim=-1).clone())
            emb=torch.cat(chunks)
        assert torch.isfinite(emb).all()
        outputs.append(emb.clone())
        receipts.append({"repo":repo,"revision":rev,"license":"apache-2.0","parameters":sum(p.numel() for p in m.parameters()),"file_sha256":hashes,"bytes":sum(s.size for s in siblings.values()),"contextual_shape":list(emb.shape)})
        del m,tok
    return outputs,receipts

class Student(nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.trunk=nn.Sequential(nn.Linear(768,96),nn.GELU(),nn.Linear(96,48),nn.LayerNorm(48))
        self.head=nn.Linear(48,6);self.align=nn.Linear(48,24)
    def forward(self,x):
        h=self.trunk(x);return self.head(h),self.align(h)

def fit(m,x,y,ids,targets=None,steps=200,seed=1,replay=None):
    opt=torch.optim.AdamW(m.parameters(),lr=.008,weight_decay=.01)
    gen=torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx=ids[torch.randint(len(ids),(24,),generator=gen)]
        if replay is not None:
            idx=torch.cat((idx[:16],replay[torch.randint(len(replay),(8,),generator=gen)]))
        logits,feat=m(x[idx]);loss=F.cross_entropy(logits,y[idx])
        if targets is not None:
            loss=loss+.4*F.mse_loss(feat,targets[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
def stats(logits,y,n):
    nt,nc,nh,no=n
    # Calibrate a threshold exclusively using supported calibration rows:
    # maximize correct acceptance, zero incorrect accepted if possible.
    cal=logits[nt:nt+nc].softmax(-1);cy=y[nt:nt+nc]
    conf,pred=cal.max(-1)
    threshold=1.01
    for t in (0.5,0.6,0.7,0.8,0.9,0.95,0.99):
        if not bool(((pred!=cy)&(conf>=t)).any()):
            threshold=t;break
    h=logits[nt+nc:nt+nc+nh].softmax(-1);hy=y[nt+nc:nt+nc+nh];c,p=h.max(-1)
    o=logits[-no:].softmax(-1).max(-1).values
    return {"held_correct":int((p==hy).sum()),"held_total":nh,"accepted":int((c>=threshold).sum()),"wrong_accepted":int(((p!=hy)&(c>=threshold)).sum()),"ood_accepted":int((o>=threshold).sum()),"ood_total":no,"threshold":threshold,
            "per_class_correct":[int(((p==hy)&(hy==i)).sum()) for i in range(6)]}
def projected(emb,nt):
    mean=emb[:nt].mean(0)
    # PCA learned only from training contexts; use held rows for metrics only.
    _,_,v=torch.linalg.svd(emb[:nt]-mean,full_matrices=False)
    z=(emb-mean)@v[:24].T
    scale=z[:nt].std(0).clamp_min(.001)
    return z/scale
def run(mode):
    texts,x,y,n,meta=prepare();nt,nc,nh,no=n
    ids=torch.arange(nt)
    if mode=="baseline":
        out=[]
        for seed in (81,82,83):
            m=Student(seed);fit(m,x,y,ids,seed=seed)
            with torch.no_grad():out.append(stats(m(x)[0],y,n))
        return {"scope":"lexical standalone student; authored panel not externally blinded","partitions":meta,"runs":out}
    embs,sources=extract(texts)
    # Single source pair extraction reused for routing, alignment, retention.
    merged=torch.cat(embs,dim=-1)
    target=projected(merged,nt)
    single=projected(embs[0],nt)
    # Freeze teacher features. Shuffling changes paired semantic alignment,
    # preserving exactly the distribution of training target vectors.
    perm=torch.randperm(nt,generator=torch.Generator().manual_seed(820))
    shuffled=target.clone();shuffled[:nt]=target[perm]
    out=[]
    for seed in (81,82,83):
        results={}
        for name,t in (("sft",None),("shuffled",shuffled),("single",single),("paired_multi",target)):
            m=Student(seed);fit(m,x,y,ids,t,seed=seed)
            with torch.no_grad():
                l,f=m(x);r=stats(l,y,n)
                r["held_alignment_mse"]=float(F.mse_loss(f[nt+nc:nt+nc+nh],(single if name=="single" else target)[nt+nc:nt+nc+nh]))
                r["parameters"]=sum(p.numel() for p in m.parameters())
                results[name]=r
        # Incremental old/new domain retention, matched step counts and same
        # initial checkpoint; replay mixes 8 old and 16 new rows per batch.
        old=ids[y[ids]<3];new=ids[y[ids]>=3]
        parent=Student(seed+100);fit(parent,x,y,old,target,steps=150,seed=seed)
        held=slice(nt+nc,nt+nc+nh)
        hy=y[held]
        def panel(model):
            with torch.no_grad():
                p=model(x[held])[0].argmax(-1)
                return [int(((p==hy)&(hy<3)).sum()),int(((p==hy)&(hy>=3)).sum())]
        retention={"parent":panel(parent)}
        for name,rp in (("no_replay",None),("replay",old)):
            m=copy.deepcopy(parent);fit(m,x,y,new,target,steps=150,seed=seed+1,replay=rp)
            retention[name]=panel(m)
        out.append({"seed":seed,"arms":results,"retention":retention})
    # Frozen encoders' own simple nearest-centroid routing; no held fitting.
    teacher_scores={}
    for name,z in (("first",embs[0]),("second",embs[1]),("multi",F.normalize(merged,dim=-1))):
        c=F.normalize(torch.stack([z[:nt][y[:nt]==i].mean(0) for i in range(6)]),dim=-1)
        pred=(z@c.T).argmax(-1);teacher_scores[name]=int((pred[nt+nc:nt+nc+nh]==y[nt+nc:nt+nc+nh]).sum())
    means={k:sum(r["arms"][k]["held_correct"] for r in out)/(len(out)*nh) for k in out[0]["arms"]}
    # 2/48 examples minimum gain in every seed and no increased accepted
    # wrong/OOD vs both same-budget control arms. Not a promotion threshold.
    gate=all(r["arms"]["paired_multi"]["held_correct"]>=r["arms"][c]["held_correct"]+2 and r["arms"]["paired_multi"]["wrong_accepted"]<=r["arms"][c]["wrong_accepted"] and r["arms"]["paired_multi"]["ood_accepted"]<=r["arms"][c]["ood_accepted"] for r in out for c in ("sft","shuffled"))
    return {"scope":"auxiliary full pretrained encoder contextual features, standalone student, not registered Vincent peers or frontier benchmark","sources":sources,"partitions":meta,"runs":out,"means":means,"teacher_held_correct":teacher_scores,"paired_multi_gate":gate,"source_models_required_at_student_inference":False,"retention_old_new_totals":[24,24],"all_27_transfer_verified":False}
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["context","baseline"],required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    result={"mode":a.mode,"result":run(a.mode),"production_acceptance":False,"elapsed_seconds":time.monotonic()-start}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("CONTEXTUAL_RESULT",json.dumps(result,allow_nan=False))
if __name__=="__main__":main()
