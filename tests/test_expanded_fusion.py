import unittest
import torch
from torch import nn
from vincent.neural_fusion.expanded_fusion import install_blocks, verify_expansion, kimi_specs

class Block(nn.Module):
    def __init__(self,spec,d_model,use_int8=True):
        super().__init__();self.repo=spec['repo'];self.revision=spec['revision']
        self.in_bridge=nn.Linear(d_model,d_model,bias=False);self.out_bridge=nn.Linear(d_model,d_model,bias=False)
        self.branch_scale=nn.Parameter(torch.tensor(.25))
    def forward(self,x): return self.branch_scale*self.out_bridge(torch.tanh(self.in_bridge(x)))
    def load_peer_tensors(self,t): self.in_bridge.weight.data.copy_(t['w'])
class Layer(nn.Module):
    def __init__(self,peers):super().__init__();self.peers=nn.ModuleList(peers)
    def forward(self,x):return x+sum(p(x) for p in self.peers)/len(self.peers)
class Parent(nn.Module):
    def __init__(self):
        super().__init__();self.config={'source_backbone':None};self.d_model=8;self.use_int8=False
        self.peer_ids=tuple('peer'+str(i) for i in range(27));self.layers=nn.ModuleList([Layer([Block({'repo':r,'revision':'a'*40},8) for r in self.peer_ids])]);self.emb=nn.Embedding(32,8);self.head=nn.Linear(8,32)
    def iter_peers(self):
        for i,l in enumerate(self.layers):
            for p in l.peers:yield i,p
    def forward(self,ids,labels=None):
        x=self.emb(ids)
        for l in self.layers:x=l(x)
        logits=self.head(x);out={'logits':logits}
        if labels is not None:out['loss']=nn.functional.cross_entropy(logits.flatten(0,1),labels.flatten())
        return out
class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9);self.p=Parent();self.ids=torch.randint(0,32,(2,9));self.specs={r:[{'repo':r,'revision':'a'*40,'kind':'swiglu_expert','block_id':str(i)} for i in range(2)] for r in ('peer0','peer1')}
    def test_graph(self):
        m=install_blocks(self.p,self.specs,Block);res=verify_expansion(self.p,m,self.ids,self.ids)
        self.assertEqual(res['blocks_verified'],4);self.assertEqual(res['peers'],27);self.assertTrue(res['parent_parity']);self.assertFalse(res['full_fusion'])
        self.assertNotIn('peer_expansion',self.p.config);self.assertTrue(torch.equal(self.p(self.ids)['logits'],m(self.ids)['logits']))
    def test_reload(self):
        m=install_blocks(self.p,self.specs,Block);n=install_blocks(self.p,self.specs,Block);n.load_state_dict(m.state_dict(),strict=True)
        self.assertTrue(torch.equal(m(self.ids)['logits'],n(self.ids)['logits']))
    def test_revision(self):
        self.specs['peer0'][0]['revision']='b'*40
        with self.assertRaises(ValueError):install_blocks(self.p,self.specs,Block)
    def test_duplicate(self):
        self.specs['peer0'][1]['block_id']='0'
        with self.assertRaises(ValueError):install_blocks(self.p,self.specs,Block)
    def test_tensors(self):
        t={(r,s['block_id']):{'w':torch.eye(8)} for r,ss in self.specs.items() for s in ss};m=install_blocks(self.p,self.specs,Block,tensors=t)
        self.assertTrue(torch.equal(m.layers[0].peers[0].blocks[0].in_bridge.weight,torch.eye(8)))
    def test_scope(self):
        with self.assertRaises(ValueError):kimi_specs({'sources':[]})
if __name__=='__main__':unittest.main()
