import json, struct, unittest, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch
from vincent.model_ingestion.native_ingestion import (
    HTTPRangeSource, MemoryRangeSource, RangeReadError, build_isolated_candidate, build_matched_experiment_spec,
    decode_deepseek_fp4, decode_scale_bytes, evaluate_matched_metrics, extract_axis0,
    align_token_activations, align_token_byte_spans, extract_deepseek_expert_projection, extract_qwen4_expert, fit_paired_bridge, read_safetensors_index, split_qwen4_expert, swiglu_expert_forward,
)

class HTTPRangeSourceTests(unittest.TestCase):
    def _server(self, ignore_range=False):
        payload=bytes(range(32))
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if ignore_range:
                    self.send_response(200); self.send_header("Content-Length",str(len(payload))); self.end_headers()
                    self.wfile.write(payload); return
                start,end=map(int,self.headers.get("Range","").removeprefix("bytes=").split("-"))
                body=payload[start:end+1]
                self.send_response(206); self.send_header("Content-Range",f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
            def log_message(self,*args): pass
        server=HTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        return server,thread,f"http://127.0.0.1:{server.server_port}/weights.safetensors",payload
    def test_exact_http_206_range(self):
        server,thread,url,payload=self._server()
        try:
            source=HTTPRangeSource(url)
            self.assertEqual(source.read(4,5),payload[4:9]); self.assertEqual(source.size,len(payload))
        finally:
            server.shutdown(); thread.join(); server.server_close()
    def test_http_200_full_response_is_rejected(self):
        server,thread,url,_=self._server(ignore_range=True)
        try:
            with self.assertRaises(RangeReadError): HTTPRangeSource(url).read(0,8)
        finally:
            server.shutdown(); thread.join(); server.server_close()


class RangeTests(unittest.TestCase):
    def test_axis0_reads_only_selected_slice(self):
        h={"x":{"dtype":"U8","shape":[3,8],"data_offsets":[0,24]}}
        b=json.dumps(h,separators=(",",":")).encode()
        s=MemoryRangeSource(struct.pack("<Q",len(b))+b+bytes(range(24)))
        ix=read_safetensors_index(s); before=s.bytes_read
        x=extract_axis0(s,ix,"x",1,2)
        self.assertEqual(x.data,bytes(range(8,16)))
        self.assertEqual(s.bytes_read-before,8)
        self.assertEqual(len(x.sha256),64)
    def test_tokenizer_byte_overlap_handles_different_bpe_boundaries(self):
        source=[b"hel",b"lo ",b"world"]
        target=[b"hello",b" ",b"world"]
        a=align_token_byte_spans(source,target)
        self.assertEqual(int(a.overlap_bytes.sum()),11)
        pairs=align_token_activations(source,target,torch.randn(3,4),torch.randn(3,6),example_id="case-1")
        self.assertEqual(tuple(pairs.source.shape),(4,4))
        self.assertEqual(tuple(pairs.target.shape),(4,6))
        self.assertEqual(float(pairs.sample_weights.sum()),11.)
        self.assertEqual(len(set(pairs.row_ids)),4)
    def test_tokenizer_byte_overlap_rejects_text_drift(self):
        with self.assertRaises(ValueError):
            align_token_byte_spans([b"hello"],[b"hullo"])

    def test_dual_ridge_solver_handles_high_dimensional_peer_inputs(self):
        torch.manual_seed(13)
        source=torch.randn(7,20); target=source@torch.randn(20,5)+torch.randn(5)
        weights=torch.tensor([1.,2.,1.,3.,2.,1.,4.])
        fit=fit_paired_bridge(source,target,train_count=5,
            train_ids=[f"train-{i}" for i in range(5)],heldout_ids=["hold-0","hold-1"],
            sample_weights=weights)
        self.assertEqual(fit.solver,"dual")
        self.assertEqual(tuple(fit.weight.shape),(5,20))
        self.assertTrue(torch.isfinite(fit.weight).all())
        unweighted=fit_paired_bridge(source,target,train_count=5,
            train_ids=[f"train-{i}" for i in range(5)],heldout_ids=["hold-0","hold-1"])
        self.assertEqual(unweighted.solver,"dual")

    def test_overlap_rejected(self):
        h={"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}
        b=json.dumps(h).encode(); s=MemoryRangeSource(struct.pack("<Q",len(b))+b+bytes(6))
        with self.assertRaises(RangeReadError): read_safetensors_index(s)
    def test_deepseek_weight_and_scale_can_be_in_separate_shards(self):
        wn="layers.0.ffn.experts.0.w1.weight"
        sn="layers.0.ffn.experts.0.w1.scale"
        wh={wn:{"dtype":"I8","shape":[1,16],"data_offsets":[0,16]}}
        scale=torch.tensor([2.],dtype=torch.float8_e4m3fn).view(torch.uint8).numpy().tobytes()
        sh={sn:{"dtype":"F8_E4M3","shape":[1,1],"data_offsets":[0,1]}}
        wb=json.dumps(wh,separators=(",",":")).encode(); sb=json.dumps(sh,separators=(",",":")).encode()
        ws=MemoryRangeSource(struct.pack("<Q",len(wb))+wb+bytes(range(16)))
        ss=MemoryRangeSource(struct.pack("<Q",len(sb))+sb+scale)
        wi,si=read_safetensors_index(ws),read_safetensors_index(ss)
        packed,scales=extract_deepseek_expert_projection(
            {wn:"weights",sn:"scales"},{"weights":(ws,wi),"scales":(ss,si)},
            layer=0,expert_id=0,projection="w1",out_dim=1,in_dim=32)
        self.assertEqual(len(packed.data),16); self.assertEqual(len(scales.data),1)

    def test_qwen_extracts_only_one_expert(self):
        gn="model.language_model.layers.0.mlp.experts.gate_up_proj"
        dn="model.language_model.layers.0.mlp.experts.down_proj"
        h1={gn:{"dtype":"U8","shape":[2,4,3],"data_offsets":[0,24]}}
        h2={dn:{"dtype":"U8","shape":[2,3,2],"data_offsets":[0,12]}}
        b1=json.dumps(h1,separators=(",",":")).encode(); b2=json.dumps(h2,separators=(",",":")).encode()
        s1=MemoryRangeSource(struct.pack("<Q",len(b1))+b1+bytes(range(24)))
        s2=MemoryRangeSource(struct.pack("<Q",len(b2))+b2+bytes(range(24,36)))
        i1=read_safetensors_index(s1); i2=read_safetensors_index(s2)
        before=s1.bytes_read+s2.bytes_read
        wm={gn:"shard-a",dn:"shard-b"}
        g,d=extract_qwen4_expert(wm,{"shard-a":(s1,i1),"shard-b":(s2,i2)},
            layer=0,expert_id=1,num_experts=2,hidden_size=3,intermediate_size=2)
        self.assertEqual(g.data,bytes(range(12,24))); self.assertEqual(d.data,bytes(range(30,36)))
        self.assertEqual(s1.bytes_read+s2.bytes_read-before,18)

class AdapterTests(unittest.TestCase):
    def test_deepseek_e2m1_low_nibble_first(self):
        c=[1,2,3,4]*8; p=bytes(c[i]|(c[i+1]<<4) for i in range(0,32,2))
        y=decode_deepseek_fp4(p,torch.full((1,1),2.),out_dim=1,in_dim=32)
        self.assertEqual(y[0,:4].tolist(),[1.,2.,3.,4.])
    def test_e8m0_scale_decodes_exact_power_of_two_values(self):
        s=torch.tensor([1.,2.,4.,0.5],dtype=torch.float8_e8m0fnu)
        raw=s.view(torch.uint8).numpy().tobytes()
        got=decode_scale_bytes(raw,"F8_E8M0",(1,4))
        self.assertEqual(got.flatten().tolist(),[1.,2.,4.,0.5])

    def test_fp4_all_codes_match_official_e2m1_table(self):
        codes=list(range(16))*2
        packed=bytes(codes[i] | (codes[i+1]<<4) for i in range(0,32,2))
        got=decode_deepseek_fp4(packed,torch.ones((1,1)),out_dim=1,in_dim=32)
        table=[0.,.5,1.,1.5,2.,3.,4.,6.,0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.]
        self.assertEqual(got[0,:16].tolist(),table)

    def test_deepseek_swiglu_limit_matches_source_formula(self):
        x=torch.tensor([[20.,-20.]])
        gate=torch.eye(2); up=torch.tensor([[2.,0.],[0.,-2.]])
        down=torch.eye(2)
        got=swiglu_expert_forward(x,gate,up,down,swiglu_limit=10.)
        expected=torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(x,gate).clamp(max=10.))
            * torch.nn.functional.linear(x,up).clamp(-10.,10.),down)
        self.assertTrue(torch.equal(got,expected))

    def test_e4m3_scale(self):
        s=torch.tensor([2.],dtype=torch.float8_e4m3fn)
        self.assertEqual(decode_scale_bytes(s.view(torch.uint8).numpy().tobytes(),"F8_E4M3",(1,1)).item(),2.)
    def test_qwen_fused_split(self):
        g=torch.arange(24.).reshape(1,8,3); d=torch.arange(12.).reshape(1,3,4)
        out=split_qwen4_expert(g,d,hidden_size=3,intermediate_size=4)
        self.assertTrue(torch.equal(out["gate_proj.weight"],g[0,:4]))
        self.assertTrue(torch.equal(out["up_proj.weight"],g[0,4:]))
    def test_candidate_accepts_verified_parent_digest_without_manifest_bytes(self):
        digest="bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
        c=build_isolated_candidate(candidate_id="d",source_model="m",source_revision="r",
            parent_manifest_sha256=digest,tensors={"w":torch.ones(2,2)})
        self.assertEqual(c.parent_manifest_sha256,digest)
        self.assertFalse(c.promotable)
        with self.assertRaises(ValueError):
            build_isolated_candidate(candidate_id="d",source_model="m",source_revision="r",
                parent_manifest=b"x",parent_manifest_sha256=digest,tensors={"w":torch.ones(2,2)})

    def test_candidate_isolated_and_nonpromotable(self):
        c=build_isolated_candidate(candidate_id="fixture",source_model="fixture",source_revision="r",
            parent_manifest=b"parent",tensors={"w":torch.ones(2,3)})
        self.assertEqual(c.semantic_coefficients,6); self.assertFalse(c.promotable)
        self.assertEqual(len(c.tensor_hashes["w"]),64)

class PairedBranchTests(unittest.TestCase):
    def test_paired_expert_bridge_calibrates_and_contributes(self):
        torch.manual_seed(9)
        spec={"repo":"deepseek-ai/DeepSeek-V4.1-Flash-1214","revision":"8108c1f477ea07125394e8be834696f6f9b13cfe",
              "kind":"swiglu_expert_paired","in_dim":3,"mid_dim":2,"out_dim":3,"swiglu_limit":10.0}
        branch=HeterogeneousPeerBranch(spec,4,use_int8=False)
        vin=torch.randn(24,4); A=torch.randn(3,4); bi=torch.randn(3)
        sin=vin@A.T+bi
        sout=torch.randn(24,3); B=torch.randn(4,3); bo=torch.randn(4)
        vout=sout@B.T+bo
        pairs={"vincent_input":vin,"source_input":sin,"source_output":sout,"vincent_output":vout,
               "train_count":18,"train_ids":[f"t{i}" for i in range(18)],
               "heldout_ids":[f"h{i}" for i in range(6)]}
        weights={"gate_proj.weight":torch.randn(2,3),"up_proj.weight":torch.randn(2,3),
                 "down_proj.weight":torch.randn(3,2)}
        stats=branch.load_peer_tensors(weights,paired_activations=pairs)
        self.assertLess(stats["paired_alignment"]["input_heldout_mse"],1e-8)
        self.assertLess(stats["paired_alignment"]["output_heldout_mse"],1e-8)
        out=branch(torch.randn(5,4))
        self.assertEqual(tuple(out.shape),(5,4))
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(float(out.detach().abs().sum()),0.)
        branch.to(dtype=torch.bfloat16)
        bf16_out=branch(torch.randn(3,4,dtype=torch.bfloat16))
        self.assertEqual(bf16_out.dtype,torch.bfloat16)
        self.assertTrue(torch.isfinite(bf16_out).all())

    def test_paired_branch_requires_calibration(self):
        spec={"repo":"qwen/Qwen4-35B-A3B","revision":"c93e56b88723044caa5fb44d752795e41f7a0cc8",
              "kind":"swiglu_expert_paired","in_dim":3,"mid_dim":2,"out_dim":3}
        branch=HeterogeneousPeerBranch(spec,4,use_int8=False)
        weights={"gate_proj.weight":torch.ones(2,3),"up_proj.weight":torch.ones(2,3),
                 "down_proj.weight":torch.ones(3,2)}
        with self.assertRaises(ValueError): branch.load_peer_tensors(weights)

    def test_legacy_expert_state_schema_has_no_new_offsets(self):
        spec={"repo":"fixture","revision":"r","kind":"swiglu_expert","in_dim":3,"mid_dim":2,"out_dim":3}
        branch=HeterogeneousPeerBranch(spec,4,use_int8=False)
        self.assertFalse(any("bridge_offset" in k for k in branch.state_dict()))

class CalibrationTests(unittest.TestCase):
    def test_paired_bridge_heldout(self):
        torch.manual_seed(3); x=torch.randn(24,3); m=torch.tensor([[2.,0.],[0.,-1.],[.5,.25]])
        y=x@m+torch.tensor([.2,-.1])
        f=fit_paired_bridge(x,y,train_count=18,train_ids=[f"t{i}" for i in range(18)],
                            heldout_ids=[f"h{i}" for i in range(6)])
        self.assertLess(f.heldout_mse,1e-8)
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):
            fit_paired_bridge(torch.ones(3,2),torch.ones(3,2),train_count=2,
                              train_ids=["a","b"],heldout_ids=["b"])
    def test_matched_experiment_gates(self):
        spec=build_matched_experiment_spec(parent_manifest=b"p",dataset_manifest=b"d",
            evaluation_panel=b"e",prompt_manifest=b"q",seeds=[1,2],token_budget=100,max_cpu_hours=.5)
        self.assertFalse(spec["promotion_enabled"]); self.assertIn("routing_agreement",spec["required_metrics"])
        self.assertEqual(evaluate_matched_metrics({}, {})["verdict"],"INCOMPLETE")
        b=dict(native_intelligence_score=.8,task_accuracy=.8,retention_score=.9,routing_agreement=.95,
               routing_load_skew=.2,interference_score=.1,cpu_hours=2.,wall_seconds=100.,peak_rss_bytes=1000)
        c=dict(native_intelligence_score=.8,task_accuracy=.8,retention_score=.9,routing_agreement=.95,
               routing_load_skew=.2,interference_score=.1,cpu_hours=1.,wall_seconds=90.,peak_rss_bytes=900)
        self.assertEqual(evaluate_matched_metrics(b,c)["verdict"],"PASS")
        bad=dict(c); bad["native_intelligence_score"]=.79
        self.assertEqual(evaluate_matched_metrics(b,bad)["verdict"],"REJECT")
        bad=dict(c); bad["routing_load_skew"]=.21
        self.assertEqual(evaluate_matched_metrics(b,bad)["verdict"],"REJECT")
        missing=dict(c); missing.pop("routing_agreement")
        self.assertEqual(evaluate_matched_metrics(b,missing)["verdict"],"INCOMPLETE")

if __name__=="__main__": unittest.main()
