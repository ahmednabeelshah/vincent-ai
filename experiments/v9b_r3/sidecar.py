"""Research-only readout. Preserve parsed answers, abstain outside the declared grammar."""
from collections import Counter, defaultdict
import re
from ledger import prepare, words, parse
from gates import require

class Table:
    def __init__(self,rows):
        vocab=prepare(rows)
        self.actions={w for w,k in vocab if k=="action"}
        self.modifiers={w for w,k in vocab if k=="modifier"}
        self.hist=defaultdict(Counter)
        for s,a,b,plain in rows:
            keys=self.keys(s)
            require(keys is not None,"training schema")
            w,m=keys
            self.hist[w][a]+=1
            self.hist[(w,m)][a*b]+=1
            if m: self.hist[m][b]+=1
        require(all(len(x)==1 for x in self.hist.values()),"contradictory supervision")
        self.weights={k:next(iter(x)) for k,x in self.hist.items()}
    def keys(self,s):
        t=words(s)
        a=[w for w in t if w in self.actions]
        b=[w for w in t if w in self.modifiers]
        if len(a)!=1 or len(b)>1: return None
        return a[0],b[0] if b else None
    def score(self,prompt,direct=False):
        total,lines,amounts=parse(prompt)
        for line,n in zip(lines,amounts):
            keys=self.keys(line)
            if not keys: return None
            w,m=keys
            if direct:
                if keys not in self.weights: return None
                effect=self.weights[keys]
            else: effect=self.weights[w]*(self.weights[m] if m else 1)
            total+=n*effect
        return total
    def strict(self,q):
        # The opt-in grammar defines inverted/opposite as a standalone negated posting.
        # Unknown language, malformed records and unsupported operations always abstain.
        if not isinstance(q,str) or len(q)>512: return None
        lines=q.split("\n")
        if not 3<=len(lines)<=10 or not re.fullmatch(r"Signed ledger v1 opening [0-9]{1,8}",lines[0]) or lines[-1]!="Closing balance?":
            return None
        for line in lines[1:-1]:
            match=re.fullmatch(r"([a-z]+) ([a-z]+) [0-9]{1,8}",line)
            if not match or match[1] not in self.actions or match[2] not in self.modifiers: return None
        return self.score(q.replace("Signed ledger v1 opening","Opening",1))

def normalize_reply(text):
    value=re.fullmatch(r"(?:Answer:\s*)?([+-]?[0-9]+(?:\.[0-9]+)?)",text.strip())
    return "ANSWER: "+value[1] if value else None

class IsolatedReadout:
    """Wrap a model, do not mutate its parameters or score postprocessed text as native output."""
    def __init__(self,parent,parse_number,table=None):
        self.parent=parent
        self.parse_number=parse_number
        self.table=table
    def apply(self,prompt,reply,enabled=False,assist=False):
        if not enabled or self.parse_number(reply) is not None: return reply,"identity"
        normalized=normalize_reply(reply)
        if normalized is not None: return normalized,"format"
        if assist and self.table is not None:
            value=self.table.strict(prompt)
            if value is not None: return "ANSWER: "+str(value),"assisted"
        return reply,"identity"
    def generate(self,tok,prompt,*,enabled=False,assist=False,**options):
        out=self.parent.generate(tok,prompt,**options)
        answer,origin=self.apply(prompt,out["generated_text"],enabled,assist)
        if origin=="identity": return out
        ids=tok.encode(answer)
        if len(ids)>options.get("max_new_tokens",32) or tok.decode(ids)!=answer: return out
        return dict(out,generated_text=answer,generated_ids=ids,generated_tokens=len(ids),
                    origin=origin,original_generated_ids=out["generated_ids"])
