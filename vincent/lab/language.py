"""Learning instruction semantics from execution feedback, no target operator IDs.

The public environment defines the meanings and answers challenges. The learner
only sees phrases, inputs, and resulting sequences. Disagreement among surviving
programs determines which input to request from the environment next.
"""
import copy
import itertools
import random
import torch
from torch import nn
from torch.nn import functional as F

from vincent.factory.contracts import require, stable_digest

# Fixed safe interpreter. No eval, exec, dynamic imports or generated Python.
NAMES = ("asc","desc","rev","unique","first","last","lrot","rrot","pos","neg","dbl","abs")
PHRASES = (
    ("sort ascending","order low first","sort low first"),
    ("sort descending","order high first","sort high first"),
    ("reverse order","reverse list","reverse list order"),
    ("remove duplicates","keep unique","keep unique values"),
    ("drop first","remove first value","drop first value"),
    ("drop last","remove last value","drop last value"),
    ("rotate left","shift left","rotate list left"),
    ("rotate right","shift right","rotate list right"),
    ("keep positive","filter positive values","keep positive values"),
    ("keep negative","filter negative values","keep negative values"),
    ("double values","double each","double each value"),
    ("absolute values","make absolute","make values absolute"),
)
VOCAB = sorted({w for group in PHRASES for phrase in group[:2] for w in phrase.split()})
MAX_DEPTH = 12


def apply(op, xs):
    require(type(op) is int and 0 <= op < len(NAMES),"unknown operation")
    return (
        lambda: sorted(xs),lambda: sorted(xs,reverse=True),lambda: xs[::-1],
        lambda: list(dict.fromkeys(xs)),lambda: xs[1:],lambda: xs[:-1],
        lambda: xs[1:]+xs[:1],lambda: xs[-1:]+xs[:-1],
        lambda: [v for v in xs if v>0],lambda: [v for v in xs if v<0],
        lambda: [2*v for v in xs],lambda: [abs(v) for v in xs],
    )[op]()


def vectors(phrases):
    x = torch.zeros(len(phrases),len(VOCAB))
    for i,text in enumerate(phrases):
        require(0 < len(text) <= 64 and all(w in VOCAB for w in text.split()),"unsupported vocabulary")
        for w in text.split():
            x[i,VOCAB.index(w)] += 1
    return x


def teach(text, xs):
    """Isolated synthetic feedback surface. No op labels provided to the learner."""
    for i,forms in enumerate(PHRASES):
        if text in forms[:2]:
            return apply(i,xs)
    raise ValueError("not a training instruction")


def challenge(possible):
    probes = itertools.product((-2,0,1),repeat=4)
    return list(max(probes,key=lambda row:len({tuple(apply(o,list(row))) for o in possible})))


def fit(seed):
    torch.manual_seed(seed)
    phrases = [s for forms in PHRASES for s in forms[:2]]
    x = vectors(phrases)
    net = nn.Sequential(nn.Linear(len(VOCAB),32),nn.Tanh(),nn.Linear(32,len(NAMES)))
    opt = torch.optim.AdamW(net.parameters(),lr=.025)
    # Start with a deliberately ambiguous demonstration, then query witnesses.
    evidence = {p:[([1,1],teach(p,[1,1]))] for p in phrases}
    history,updates = [],0
    for turn in range(8):
        viable = {p:[o for o in range(len(NAMES)) if all(apply(o,a)==b for a,b in examples)]
                  for p,examples in evidence.items()}
        require(all(viable.values()),"contradictory observations")
        targets = torch.tensor([[i in viable[p] for i in range(len(NAMES))] for p in phrases])
        before = copy.deepcopy(net.state_dict())
        moments = copy.deepcopy(opt.state_dict())
        prior = net(x).argmax(-1)
        protected = targets[torch.arange(len(x)),prior] & (targets.sum(1)==1)
        for _ in range(40):
            lp = net(x).log_softmax(-1)
            loss = -lp.masked_fill(~targets,-torch.inf).logsumexp(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            updates += 1
        chosen = net(x).argmax(-1)
        valid = targets[torch.arange(len(x)),chosen]
        lost = int((protected & ~valid).sum())
        if lost:
            net.load_state_dict(before)
            opt.load_state_dict(moments)
            opt.param_groups[0]["lr"] *= .5
        history.append(dict(unresolved=sum(len(v)>1 for v in viable.values()),
                       valid=int(valid.sum()),rolled_back=bool(lost),queries=sum(map(len,evidence.values()))))
        if not lost and bool(valid.all()) and all(len(v)==1 for v in viable.values()):
            break
        for phrase,opts in viable.items():
            if len(opts)>1:
                probe = challenge(opts)
                evidence[phrase].append((probe,teach(phrase,probe)))
    weights = {k:v.detach().tolist() for k,v in net.state_dict().items()}
    return dict(weights=weights,vocab=VOCAB,ops=NAMES,updates=updates,history=history,
                evidence_digest=stable_digest(evidence),seed=seed)


def decode(model, phrases):
    require(model["vocab"] == VOCAB and list(model["ops"]) == list(NAMES),"incompatible interpreter")
    w = {k:torch.tensor(v) for k,v in model["weights"].items()}
    x = vectors(phrases)
    h = torch.tanh(F.linear(x,w["0.weight"],w["0.bias"]))
    scores = F.linear(h,w["2.weight"],w["2.bias"])
    require(bool(scores.isfinite().all()),"corrupt reader")
    return scores.argmax(-1).tolist()


def execute(model, text, xs):
    require(isinstance(xs,list) and len(xs)<=128 and
            all(type(i) is int and abs(i)<=10**6 for i in xs),"bounded integer sequence")
    phrases = [p.strip() for p in text.lower().split(" then ")]
    require(1<=len(phrases)<=MAX_DEPTH and
            all(p in set(itertools.chain(*PHRASES)) for p in phrases),"unsupported command")
    plan = decode(model,phrases)
    for op in plan:
        xs = apply(op,xs)
    return dict(plan=[NAMES[i] for i in plan],result=xs)


def score(model):
    """Only the first two renderings are shown during training."""
    rng = random.Random(93078)
    result = {}
    for variant in ("known","rephrased"):
        for depth in (1,3,6,10):
            exact,programs = 0,0
            cases = []
            for _ in range(96):
                reference = [rng.randrange(len(NAMES)) for _ in range(depth)]
                phrases = [PHRASES[i][2 if variant=="rephrased" else rng.randrange(2)] for i in reference]
                xs = [rng.randrange(-25,26) for _ in range(18)]
                y = xs
                for i in reference:
                    y = apply(i,y)
                cases.append((reference,phrases,xs,y))
            plans = decode(model,[p for _,ps,_,_ in cases for p in ps])
            for j,(ref,_,xs,target) in enumerate(cases):
                ops = plans[j*depth:(j+1)*depth]
                for op in ops:
                    xs = apply(op,xs)
                exact += int(xs==target)
                programs += int(ops==ref)
            result[f"{variant}/{depth}"] = dict(programs=programs,answers=exact,n=len(cases))
    return result
