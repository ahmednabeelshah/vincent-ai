from types import SimpleNamespace
import torch
from profile_native import head_smoke
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


def test_head_smoke():
    torch.set_num_threads(1); torch.manual_seed(22)
    tok=VincentNeutralTokenizer.train(['Margin is collateral.'],num_merges=8)
    peers=[SimpleNamespace(repo='fixture/0',revision='a'*40,kind='matrix_proj',quant_format='F32',tensors={'weight':torch.randn(8,8)},source_hashes={'weight':'a'*64},rights={'resolution_category':'FIXTURE'})]
    model,_=build_vincent_native_model(peers,vocab_size=tok.vocab_size,d_model=8,num_heads=2,kv_latent_dim=4,num_layers=1,max_seq_len=64)
    before={k:v.clone() for k,v in model.state_dict().items()}
    examples=[(torch.randint(0,tok.vocab_size,(1,12)),torch.randint(0,tok.vocab_size,(1,12))) for _ in range(2)]
    result=head_smoke(model,examples,2,lambda:None)
    assert result['updates']==2 and result['microbatches']==4 and result['head_restored'] and result['loss_parity']
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
