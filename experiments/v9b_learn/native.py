"""Unaltered Vincent layers, research-only objective and synthetic source buffers."""
from collections import Counter
from functools import lru_cache
import hashlib
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import INV, check
from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, CHECKPOINT_SCHEMA
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.neural_fusion.vincent_native.training_and_datasets import _collate_batch
from vincent.neural_fusion.expanded_fusion import install_blocks
from vincent.neural_fusion.kimi_situ_expansion import branch_factory

TOK = VincentNeutralTokenizer([])
END = TOK.special_to_id['<|vincent_end|>']
ZERO = TOK.encode("0")[0]

@torch.no_grad()
def fixture(seed):
    check(torch.version.cuda is None and torch.version.hip is None, 'CPU wheel required')
    torch.manual_seed(seed)
    peers, blocks = [], {}
    for p in INV['sources']:
        spec = dict(repo=p['repo'],revision=p['revision'],in_dim=12,out_dim=12,mid_dim=16)
        peers.append(dict(spec,kind='matrix_proj'))
        blocks[p['repo']] = [dict(spec,kind=b['kind'],wave=b['wave'],block_id='local-'+b['id'],
            projection_scope='source_linear_rows_not_full_layer',activation='situ',
            beta=4.,linear_beta=25.) for b in INV['blocks'] if b['peer']==p['id']]
    base = VincentNativeLM(dict(schema=CHECKPOINT_SCHEMA,source_backbone=None,
        external_model_routing=False,vocab_size=TOK.vocab_size,d_model=48,num_heads=4,
        kv_latent_dim=24,max_seq_len=64,use_int8_peer_weights=False,
        layer_peer_specs=[peers[i:i+9] for i in range(0,27,9)]))
    m = install_blocks(base,blocks,branch_factory)
    for _,bank in m.iter_peers():
        for gain,meta in zip(bank.gains,blocks[bank.repo]):
            # Probe two exposure levels, without asserting a private gain distribution.
            gain.fill_(.0005 if meta['wave']!='initial' else .1)
        for branch in [bank.base,*bank.blocks]:
            for w in branch.buffers():
                w.normal_(std=w.shape[-1]**-.5)
    check(len(m.peer_ids)==27 and sum(len(b.blocks) for _,b in m.iter_peers())==56,'graph')
    return m

def fingerprint(m):
    h = hashlib.sha256()
    for k,v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()

@lru_cache(maxsize=50000)
def encode(r):
    x = TOK.encode_chat([dict(role='user',content=r.prompt),
                         dict(role='assistant',content=str(r.answer))], max_length=64)
    check(x and x['input_ids'][x['prompt_tokens']:] == [ZERO+r.answer,END,TOK.eos_token_id],
          'answer span')
    return x

def batch(rows):
    return _collate_batch([encode(r) for r in rows],TOK.pad_token_id)

def valid_aux(router_logits, mask):
    """Use exactly the non-padding routing decisions. Top-1 counts are stop-gradient."""
    check(mask.dtype==torch.bool and mask.any().item(), 'empty mask')
    scores=[]
    for z in router_logits:
        p=z[mask].softmax(-1)
        k=p.size(-1)
        counts=F.one_hot(p.argmax(-1), k).float().mean(0)
        scores.append(k*(p.mean(0)*counts).sum())
    return torch.stack(scores).mean()

def forward(m,x,y):
    """Repair positional credit in the auxiliary objective, leave model forward intact."""
    valid=x.ne(TOK.pad_token_id)
    check(not ((~valid[:,:-1]) & valid[:,1:]).any() and valid[:,0].all(), 'right padding only')
    use=y.ne(-100)
    check(use[:,1:].any(1).all() and not use[:,0].any() and not (use & ~valid).any()
          and torch.equal(x[use],y[use]), 'missing or displaced supervision')
    z,states,handles=[],[],[]
    try:
        for layer in m.layers:
            check(layer.num_peers>1 and layer.top_k==layer.num_peers,'dense scope')
            handles.append(layer.router.register_forward_hook(lambda mod,args,v:z.append(v)))
            handles.append(layer.register_forward_hook(lambda mod,args,v:states.append(v[0])))
        out=m(x,labels=y)
    finally:
        for h in handles:
            h.remove()
    out.update(masked_aux=valid_aux(z,valid),states=states)
    out['corrected']=out['ce_loss']+.01*out['masked_aux']
    return out

@torch.inference_mode()
def generate(m, rows, size=96):
    # Unrestricted greedy token and greedy termination. Never supply a reference suffix.
    m.eval()
    raw=[]
    for start in range(0,len(rows),size):
        group=rows[start:start+size]
        ids=[TOK.encode(TOK.render_chat([dict(role='user',content=r.prompt)],
                                       add_generation_prompt=True)) for r in group]
        check(len({len(v) for v in ids})==1 and len(ids[0])+2<=m.max_seq_len, 'length bucket')
        x=torch.tensor(ids)
        for _ in range(2):
            logits=m(x)['logits'][:,-1]
            check(torch.isfinite(logits).all(),'nonfinite')
            x=torch.cat([x,logits.argmax(-1,keepdim=True)],1)
        raw.extend(x[:,-2:].tolist())
    return raw

def score(m,rows):
    raw=generate(m,rows)
    ok=[a==r.answer+ZERO and b==END for (a,b),r in zip(raw,rows)]
    check(len(rows)==len(ok) and len(rows)%2==0 and all(a.group==b.group and a.answer!=b.answer
          for a,b in zip(rows[::2],rows[1::2])),'pair identity')
    return dict(n=len(rows),correct=sum(ok),pairs=sum(a and b for a,b in zip(ok[::2],ok[1::2])),
                first=sum(a==r.answer+ZERO for (a,b),r in zip(raw,rows)),
                terminated=sum(b==END for a,b in raw),mask=''.join(str(int(x)) for x in ok),
                domains=dict(Counter(r.domain for r,v in zip(rows,ok) if v)))
