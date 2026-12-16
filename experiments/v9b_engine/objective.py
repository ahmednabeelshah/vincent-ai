"""Global token weighting and native router statistics for microbatch accumulation."""
from contextlib import contextmanager,ExitStack
import torch
from torch.nn import functional as F
from .resources import require


def validate(m,x,y):
    require(x.device.type==y.device.type=='cpu' and x.dtype==y.dtype==torch.long
            and x.ndim==2 and x.shape==y.shape and 1<=len(x) and
            2<=x.shape[1]<=m.max_seq_len,'input shape')
    valid=y.ne(-100)
    require(x.min()>=0 and x.max()<m.vocab_size and valid[:,1:].any(1).all()
            and not valid[:,0].any() and torch.equal(x[valid],y[valid]),
            'supervision must be nonempty, unshifted and aligned')


@contextmanager
def capture(m):
    outputs=[]
    with ExitStack() as stack:
        for layer in m.layers:
            handle=layer.router.register_forward_hook(lambda mod,args,z:outputs.append(z))
            stack.callback(handle.remove)
        yield outputs


def hidden(m,x):
    h=m.embed(x)
    aux=h.new_zeros(())
    for layer in m.layers:
        h,a,_=layer(h)
        aux=aux+a
    return m.final_norm(h),aux/len(m.layers)


@torch.no_grad()
def route_counts(m,splits,pad_id):
    # argmax fractions are constants in the native objective's derivative.
    # Use the actual softmax, including ties. Only small counts survive a split.
    counts=[torch.zeros(l.num_peers,dtype=torch.long) for l in m.layers]
    for x,_ in splits:
        with capture(m) as routers:
            hidden(m,x)
        require(len(routers)==len(counts),'missing routing decisions')
        for acc,z in zip(counts,routers):
            p=z.softmax(-1)
            selected=p if pad_id is None else p[x!=pad_id]
            acc.add_(torch.bincount(selected.argmax(-1).flatten(),minlength=z.size(-1)))
    return counts


def fractions(m,splits,pad_id):
    return [c.float()/c.sum() for c in route_counts(m,splits,pad_id)]


class FirstChunk:
    """Pre-count only the tail. Complete one layer's histogram on the live first
    forward. The statistic does not feed the next layer. Reuse its detached
    value during backward replay and for all later chunks.
    """
    def __init__(self,m,chunks,pad_id):
        self.tail=route_counts(m,chunks[1:],pad_id)
        self.proportions=[None]*len(self.tail)

    @torch.no_grad()
    def resolve(self,i,selected):
        counts=self.tail[i]+torch.bincount(selected.argmax(-1).flatten(),minlength=len(self.tail[i]))
        current=counts.float()/counts.sum()
        if self.proportions[i] is None:
            self.proportions[i]=current
        else:
            require(torch.equal(current,self.proportions[i]),'router decision changed during replay')
        return current

    def finished(self):
        require(all(t is not None for t in self.proportions),'incomplete routing decisions')
        return self.proportions


@contextmanager
def global_aux(m,x,positions,counts,pad_id):
    # Wrap *inside* each activation checkpoint so backward replays the same statistic.
    from .remat import replace
    with ExitStack() as stack:
        if counts is not None:
            pending=isinstance(counts,FirstChunk)
            require(pending or len(counts)==len(m.layers),'router count')
            for idx,layer in enumerate(m.layers):
                def adjusted(h,*,omit_peer=None,fn=layer.forward,i=idx,router=layer.router):
                    observed=[]
                    handle=router.register_forward_hook(lambda mod,args,z:observed.append(z))
                    try:
                        out,_,weights=fn(h,omit_peer=omit_peer)
                    finally:
                        handle.remove()
                    z,=observed
                    p=z.softmax(-1)
                    selected=p.reshape(-1,p.shape[-1]) if pad_id is None else p[x!=pad_id]
                    f=counts.resolve(i,selected) if pending else counts[i]
                    return out,z.size(-1)*((selected.sum(0)/positions)*f).sum(),weights
                stack.enter_context(replace(layer,'forward',adjusted))
        yield


def objective(m,x,y,tokens,positions,global_counts,*,pad_id=None,head='all',cuts=()):
    from .remat import cut_layers
    with global_aux(m,x,positions,global_counts,pad_id),cut_layers(m,cuts):
        if global_counts is None and head=='all':
            return m(x,labels=y)['loss']
        h,aux=hidden(m,x)
    mask=y[:,1:]!=-100
    if head=='supervised':
        scores=m.lm_head(h[:,:-1][mask])
        ce=F.cross_entropy(scores,y[:,1:][mask],reduction='sum')/tokens
    else:
        scores=m.lm_head(h)
        ce=F.cross_entropy(scores[:,:-1].reshape(-1,m.vocab_size),y[:,1:].reshape(-1),
                           ignore_index=-100,reduction='sum')/tokens
    return ce+.01*aux
