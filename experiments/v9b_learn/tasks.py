"""Compact, executable four-state worlds. No user data or evaluation file inputs."""
from dataclasses import dataclass
from itertools import product
from functools import lru_cache
from experiments.v9b_next.common import check, digest

SEEDS = (211, 223, 227)
RULES = dict(logic="pqbi", math="+-n2", code="^~rs", finance="cdhv")
TRAIN = ("AB", "BC", "CD", "DA", "BA", "CB", "DC", "AD")
NOVEL = ("AC", "CA", "BD", "DB")

def apply(op, x):
    # p/q flip the first/second truth flag, b flips both. Code is unsigned u2.
    return {
        "p": x ^ 2, "q": x ^ 1, "b": x ^ 3, "i": x,
        "+": (x+1)%4, "-": (x-1)%4, "n": (-x)%4, "2": (x+2)%4,
        "^": x ^ 1, "~": 3-x, "r": (x>>1) | ((x&1)<<1), "s": (x+1)&3,
        "c": x+1, "d": x-1, "h": x, "v": 3-x,
    }[op]

@dataclass(frozen=True)
class Row:
    split: str
    domain: str
    keys: str
    side: int
    distractor: int
    ops: str
    value: int

    @property
    def trace(self):
        steps = [self.value]
        for op in self.ops:
            steps.append(apply(op, steps[-1]))
        return steps

    @property
    def prompt(self):
        left, right = (self.value, self.distractor)[::1-2*self.side]
        return f"{self.keys[0]}{left}{self.keys[1]}{right}:{self.keys[self.side]}{self.ops}"

    @property
    def group(self):
        return self.keys, self.side, self.distractor, self.ops

    @property
    def answer(self):
        return self.trace[-1]

@lru_cache(None)
def panel(split, fold=0):
    """Contiguous pairs differ only in the requested initial value."""
    check(split in ('lookup','names','primitive','single','double','compose','joint','deep','seen'), 'split')
    check(fold in (0,1), 'fold')
    if split in ('lookup','names'):
        programs = [('lookup','')]
    elif split in ('primitive','single'):
        programs = [(d,k) for d,ops in RULES.items() for k in ops]
    else:
        programs = []
        for d, ops in RULES.items():
            for i,j in product(range(4), repeat=2):
                held = (j-i)%4 == (1 if fold==0 else 3)
                if split == 'deep':
                    # Every adjacent bigram is available in training.
                    if not held:
                        programs.append((d,ops[i]+ops[j]+ops[j]))
                elif held == (split in ('compose','joint')):
                    programs.append((d,ops[i]+ops[j]))
    result = []
    for domain,ops in programs:
        values = [v for v in range(4)
                  if all(0<=x<=3 for x in Row(split,domain,'AB',0,0,ops,v).trace)]
        if len(values)<2:
            continue
        # For odd lengths rotate the omitted state across distractors.
        keys = NOVEL if split in ('names','single','joint','deep','seen') else TRAIN
        for k,s,z in product(keys, range(2), range(4)):
            vs = values[z%len(values):]+values[:z%len(values)]
            for v in vs[:len(vs)//2*2]:
                result.append(Row(split,domain,k,s,z,ops,v))
    return tuple(result)

def sample(split, fold=0, groups=2):
    """Balanced deterministic subset per program, both query positions."""
    import random
    rows = panel(split, fold)
    programs = {}
    for a,b in zip(rows[::2],rows[1::2]):
        check(a.group==b.group and a.answer!=b.answer, 'bad pair')
        programs.setdefault((a.ops,a.side),[]).append((a,b))
    rng = random.Random(1257+fold)
    return tuple(r for pairs in programs.values() for pair in rng.sample(pairs,groups) for r in pair)

def manifest(fold=0):
    sets = {}
    prompts = set()
    for name in ('lookup','names','primitive','single','double','compose','joint','seen','deep'):
        rows = panel(name,fold)
        texts = [r.prompt for r in rows]
        check(len(set(texts))==len(texts) and not prompts.intersection(texts), 'prompt overlap')
        prompts.update(texts)
        sets[name] = dict(n=len(rows), sha=digest([(r.prompt,r.trace) for r in rows]))
    fit = {r.ops for r in panel('double',fold)}
    check(not fit.intersection(r.ops for r in panel('compose',fold)), 'program leakage')
    check(all(r.ops[:2] in fit and r.ops[1:] in fit for r in panel('deep',fold)), 'unseen bigram')
    return sets
