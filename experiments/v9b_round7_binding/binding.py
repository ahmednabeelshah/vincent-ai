"""Single-forward numeric binding objective. Experimental; never an official scorer."""
from decimal import Decimal
import torch
from torch.nn import functional as F
from experiments.v9b_round7_foundation.design import partition
from experiments.v9b_round5.learning import layers
from experiments.v9b_engine.objective import validate

NUMERIC={"value","mixed"}
MODES=("control","balanced","contrast")

def divergence(tok,row,foil):
    """Foil must be independently verified wrong for this exact training prompt.
    Construct it only from a distinct verified train-only same-family value.
    This helper checks token/format identity, not semantic provenance.
    """
    if row.split!="train" or foil.split!="train" or row.key!=foil.key or row.domain!=foil.domain:
        raise ValueError("foil training identity")
    if row.prompt!=foil.prompt or row.ids[:row.prompt]!=foil.ids[:foil.prompt]:
        raise ValueError("foil prompt mismatch")
    tags=partition(tok,row.ids,row.prompt); other=partition(tok,foil.ids,foil.prompt)
    a=Decimal(tok.decode(row.ids[row.prompt:-2])[8:])
    b=Decimal(tok.decode(foil.ids[foil.prompt:-2])[8:])
    if not a.is_finite() or not b.is_finite() or a==b: raise ValueError("foil must be different")
    for i,(good,bad) in enumerate(zip(row.ids[row.prompt:],foil.ids[foil.prompt:])):
        if good!=bad:
            if tags[i] not in NUMERIC or other[i] not in NUMERIC:
                raise ValueError("first divergence must be numeric on both paths")
            return i,good,bad
    raise ValueError("no eligible first divergence")

def loss_components(z,target,tags,mode,contrast=None):
    if mode not in MODES or z.ndim!=2 or target.ndim!=1 or len(z)!=len(target) or len(tags)!=len(z):
        raise ValueError("objective shape")
    mask=torch.tensor([t in NUMERIC for t in tags],device=z.device)
    if not mask.any() or mask.all(): raise ValueError("value/format coverage")
    ce=F.cross_entropy(z,target,reduction="none")
    value=ce[mask].mean(); fmt=ce[~mask].mean()
    balanced=.75*value+.25*fmt
    margin=None
    if contrast is not None:
        i,good,bad=contrast
        if not 0<=i<len(target) or not mask[i] or int(target[i])!=good or good==bad or not 0<=bad<z.shape[-1]:
            raise ValueError("foil alignment")
        margin=z[i,good]-z[i,bad]
    if mode=="contrast" and margin is None: raise ValueError("contrast required")
    selected=ce.mean() if mode=="control" else balanced
    if mode=="contrast": selected=selected+.1*F.softplus(.5-margin)
    return selected,dict(value=value.detach(),format=fmt.detach(),margin=None if margin is None else margin.detach())

def objective(m,row,tok,mode,foil=None):
    # Preserve native control's reference arithmetic, RNG and reentrant layer order.
    if row.split!="train" or mode not in MODES: raise ValueError("training only")
    x=torch.tensor([row.ids],device=m.embed.weight.device)
    y=x.clone(); y[:,:row.prompt]=-100
    validate(m,x,y)
    tags=partition(tok,row.ids,row.prompt)
    pair=divergence(tok,row,foil) if foil is not None else None
    h,extra=layers(m,x,(0,1,2),True)
    scores=m.lm_head(h)[:,:-1]
    standard=F.cross_entropy(scores.reshape(-1,m.vocab_size),y[:,1:].reshape(-1))
    z=scores[0,row.prompt-1:]; target=x[0,row.prompt:]
    selected,detail=loss_components(z,target,tags,mode,pair)
    # Use exact full-sequence masked CE for control, not re-reduced slice.
    chosen=standard if mode=="control" else selected
    return chosen+.01*extra/len(m.layers),standard.detach(),detail
