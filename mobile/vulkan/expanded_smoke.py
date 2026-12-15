"""Synthetic expanded graph and streaming loader checks, separate from real V10."""
import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from private_checkpoint import inventory, restore
from fixture_writer import write_fixture
from import_private_checkpoint import import_archive
from model_bridge import VincentVulkanMode
from vk_backend import Vulkan, torch_matmul
from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, CHECKPOINT_SCHEMA, save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint
from vincent.neural_fusion.expanded_fusion import install_blocks, PeerBlockBank
from vincent.fusion_research.quant_adapters import unified_branch_factory

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=Path,default=Path.home()/".cache/vincent-vulkan")
    p.add_argument("--allow-software",action="store_true")
    p.add_argument('--official-writer',action='store_true')
    args=p.parse_args()
    torch.manual_seed(42);torch.set_num_threads(2)
    tok=VincentNeutralTokenizer.train(["Fixture only. Synthetic neural graph."],num_merges=8)
    peers=[dict(repo=f"fixture/{i:02}",revision="a"*40,kind="matrix_proj",in_dim=8,out_dim=8) for i in range(27)]
    config=dict(schema=CHECKPOINT_SCHEMA,source_backbone=None,vocab_size=tok.vocab_size,
                d_model=8,num_heads=2,kv_latent_dim=4,max_seq_len=16,use_int8_peer_weights=True,
                layer_peer_specs=[peers[:9],peers[9:18],peers[18:]])
    kinds=["swiglu_expert","clamped_swiglu_expert","kimi_situ_expert","linear_projection_slice","mamba2_ssm_block","mla_latent_block"]
    specs={}
    for i,peer in enumerate(peers):
        specs[peer["repo"]]=[dict(peer,kind=kinds[(i+j)%6],mid_dim=8,block_id=f"block-{j}")
                              for j in range(3 if i<2 else 2)]
    model=install_blocks(VincentNativeLM(config),specs,unified_branch_factory).eval()
    with torch.no_grad():
        for name,b in model.named_buffers():
            if name.endswith("_q"): b.copy_(torch.randint(-4,5,b.shape,dtype=b.dtype))
            if name.endswith("_scale"): b.fill_(.05)
        for _,peer in model.iter_peers():
            if isinstance(peer,PeerBlockBank):peer.gains.fill_(.125)
    ids=torch.tensor([[1,2,3]])
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        if args.official_writer:
            save_vincent_checkpoint(model,tok,root/"source")
        else:
            write_fixture(model,tok,root/"source")
            # Cross-check against the official reader when it is installed (CI).
            try:
                from safetensors.torch import load_file
            except ModuleNotFoundError as e:
                if e.name!="safetensors":raise
            else:
                state=load_file(str(root/"source/model-00001.safetensors"))
                assert set(state)==set(model.state_dict())
                for k,t in state.items():assert torch.equal(t,model.state_dict()[k]),k
        receipt=preserve_private_checkpoint(root/"source",root/"private")
        with zipfile.ZipFile(root/"private.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
            for member in (root/"private").iterdir():
                z.write(member,"candidate/"+member.name)
        imported=import_archive(root/"private.zip",root/"imported",receipt["manifest_sha256"],receipt["bytes"])
        assert imported["peers"]==27 and imported["blocks"]==56
        try:import_archive(root/"private.zip",root/"imported",receipt["manifest_sha256"],receipt["bytes"])
        except FileExistsError:pass
        else:raise AssertionError("Importer overwrote destination")
        restored,_,info=restore(root/"imported",receipt["manifest_sha256"],receipt["bytes"])
        from stream_v10 import restore_stream
        streamed=restore_stream(lambda name:(root/"private"/name).open("rb"),
                                receipt["manifest_sha256"],receipt["bytes"])
        for k,t in model.state_dict().items():
            assert torch.equal(t,streamed.state_dict()[k]),k
        del streamed
        assert info["peers"]==27 and info["blocks"]==56
        for k,t in model.state_dict().items():assert torch.equal(t,restored.state_dict()[k]),k
        with Vulkan(args.build,allow_software=args.allow_software) as vk:
            # Exercise all three tiling axes and gradients, including tail tiles.
            for m,n,k in [(3,4101,5),(4101,3,5),(3,5,4101)]:
                a=torch.randn(m,k,requires_grad=True);b=torch.randn(k,n,requires_grad=True)
                g=torch.randn(m,n)
                ref=a@b
                target=torch.autograd.grad(ref,(a,b),g)
                y=torch_matmul(vk,a,b)
                grad=torch.autograd.grad(y,(a,b),g)
                torch.testing.assert_close(y,ref,rtol=5e-4,atol=3e-4)
                for x,z in zip(grad,target):torch.testing.assert_close(x,z,rtol=5e-4,atol=3e-4)
            ref=restored(ids,labels=ids)
            expected=torch.autograd.grad(ref["loss"],tuple(restored.parameters()),allow_unused=True)
            with VincentVulkanMode(vk) as mode:
                out=restored(ids,labels=ids)
                actual=torch.autograd.grad(out["loss"],tuple(restored.parameters()),allow_unused=True)
            torch.testing.assert_close(out["logits"],ref["logits"],rtol=5e-4,atol=1e-4)
            torch.testing.assert_close(out["loss"],ref["loss"],rtol=5e-4,atol=1e-4)
            for a,b in zip(actual,expected):
                if b is None:assert a is None
                else:torch.testing.assert_close(a,b,rtol=2e-3,atol=2e-4)
            assert mode.linear_calls>100 and mode.attention_calls>3
            print(json.dumps(dict(status="PASS",hardware=vk.device_type in (1,2),device=vk.device,
                fixture_peers=27,fixture_blocks=56,adapter_kinds=kinds,streaming_restore_exact=True,
                fixture_writer="official" if args.official_writer else "portable",
                expanded_logits_gradients_parity=True,large_gemm_cases=3,dispatches=vk.dispatches,
                max_logit_error=float((out["logits"]-ref["logits"]).detach().abs().max()),
                real_v10_evaluated=False),indent=2))
        config_path=root/"private/config.json"
        with config_path.open("a") as f:f.write(" ")
        try:inventory(root/"private",receipt["manifest_sha256"],receipt["bytes"])
        except ValueError:pass
        else:raise AssertionError("Corrupt checkpoint accepted")

if __name__=="__main__":main()
