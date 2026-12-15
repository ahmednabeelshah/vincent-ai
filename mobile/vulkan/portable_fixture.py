"""Small real-architecture Vincent fixture, runnable in native Termux without Torch.

Uses exact base graph equations for latent attention, RoPE, RMSNorm, dense peer
routing, all three base peer kinds and LM head. Synthetic weights only.
"""
import math
import random

CONFIG={"schema":"vincent-native-heterogeneous-lm-v1","source_backbone":None,
        "vocab_size":32,"d_model":8,"num_heads":2,"kv_latent_dim":4,"max_seq_len":16,
        "use_int8_peer_weights":False,"layer_peer_specs":[[
            {"repo":"fixture/matrix","revision":"a"*40,"kind":"matrix_proj","in_dim":6,"out_dim":5},
            {"repo":"fixture/expert","revision":"b"*40,"kind":"swiglu_expert","in_dim":5,"mid_dim":7,"out_dim":6},
            {"repo":"fixture/norm","revision":"c"*40,"kind":"norm_spectral","in_dim":4,"out_dim":4}]]}
IDS=[1,3,7,9,2]

def weights():
    rng=random.Random(20261215)
    w={}
    def add(name,shape,scale=.2,center=0):
        size=math.prod(shape)
        w[name]=(shape,[center+rng.uniform(-scale,scale) for _ in range(size)])
    add("embed.weight",(32,8))
    root="layers.0."
    for name,d in [("attn_norm",8),("moe_norm",8),("attn.kv_norm",4),
                   ("attn.q_norm",4),("attn.k_norm",4)]:
        add(root+name+".weight",(d,),.1,1)
    for name,o,i in [("q_proj",8,8),("kv_down",4,8),("k_up",8,4),("v_up",8,4),("o_proj",8,8)]:
        add(root+"attn."+name+".weight",(o,i))
    add(root+"router.weight",(3,8))
    for idx,spec in enumerate(CONFIG["layer_peer_specs"][0]):
        p=root+f"peers.{idx}."
        i,o=spec["in_dim"],spec["out_dim"]
        add(p+"in_bridge.weight",(i,8)); add(p+"out_bridge.weight",(8,o))
        add(p+"branch_norm.weight",(8,),.1,1); add(p+"branch_scale",(),.05,.25)
        if spec["kind"]=="matrix_proj": add(p+"weight",(o,i))
        elif spec["kind"]=="swiglu_expert":
            h=spec["mid_dim"]
            add(p+"gate",(h,i)); add(p+"up",(h,i)); add(p+"down",(o,h))
        else: add(p+"norm_weight",(i,),.1,1)
    add("final_norm.weight",(8,),.1,1);add("lm_head.weight",(32,8))
    return w

def reference_gemm(a,b,m,n,k,ta=False,tb=False):
    return [sum(a[t*m+i if ta else i*k+t]*b[j*k+t if tb else t*n+j]
                for t in range(k)) for i in range(m) for j in range(n)]

def forward(gemm, state=None, ids=None):
    state=weights() if state is None else state
    ids=IDS if ids is None else ids
    def val(name):return state[name][1]
    def linear(rows,name):
        shape,b=state[name];n,k=shape
        flat=gemm([v for row in rows for v in row],b,len(rows),n,k,tb=True)
        return [flat[i*n:(i+1)*n] for i in range(len(rows))]
    def norm(rows,name):
        w=val(name)
        return [[v*f*g for v,g in zip(r,w)] for r in rows
                for f in [1/math.sqrt(sum(v*v for v in r)/len(r)+1e-6)]]
    def add(a,b):return [[x+y for x,y in zip(i,j)] for i,j in zip(a,b)]
    def silu(rows):return [[v/(1+math.exp(-v)) for v in row] for row in rows]
    def softmax(row):
        m=max(row);v=[math.exp(x-m) for x in row];s=sum(v);return [x/s for x in v]
    def rope(rows):
        return [[r[j]*math.cos(t*10000**(-2*j/4))-r[j+2]*math.sin(t*10000**(-2*j/4)) for j in range(2)]
               +[r[j+2]*math.cos(t*10000**(-2*j/4))+r[j]*math.sin(t*10000**(-2*j/4)) for j in range(2)]
               for t,r in enumerate(rows)]
    root="layers.0."
    x=[val("embed.weight")[i*8:(i+1)*8] for i in ids]
    h=norm(x,root+"attn_norm.weight")
    q=linear(h,root+"attn.q_proj.weight")
    lat=norm(linear(h,root+"attn.kv_down.weight"),root+"attn.kv_norm.weight")
    k=linear(lat,root+"attn.k_up.weight");v=linear(lat,root+"attn.v_up.weight")
    heads=[];seq=len(ids)
    for head in range(2):
        def split(rows):return [r[head*4:(head+1)*4] for r in rows]
        qq=rope(norm(split(q),root+"attn.q_norm.weight"))
        kk=rope(norm(split(k),root+"attn.k_norm.weight"))
        vv=split(v)
        scores=gemm(sum(qq,[]),sum(kk,[]),seq,seq,4,tb=True)
        probs=[softmax([scores[i*seq+j]/2 if j<=i else float("-inf") for j in range(seq)]) for i in range(seq)]
        out=gemm(sum(probs,[]),sum(vv,[]),seq,4,seq)
        heads.append([out[i*4:(i+1)*4] for i in range(seq)])
    x=add(x,linear([heads[0][i]+heads[1][i] for i in range(seq)],root+"attn.o_proj.weight"))
    h=norm(x,root+"moe_norm.weight")
    gates=[softmax(r) for r in linear(h,root+"router.weight")]
    mixed=[[0.]*8 for _ in ids]
    for idx,spec in enumerate(CONFIG["layer_peer_specs"][0]):
        p=root+f"peers.{idx}."
        u=linear(h,p+"in_bridge.weight")
        if spec["kind"]=="matrix_proj":u=silu(linear(u,p+"weight"))
        elif spec["kind"]=="swiglu_expert":
            g=silu(linear(u,p+"gate"));up=linear(u,p+"up")
            u=linear([[a*b for a,b in zip(x,y)] for x,y in zip(g,up)],p+"down")
        else:u=silu([[a*b for a,b in zip(r,val(p+"norm_weight"))] for r in u])
        u=norm(linear(u,p+"out_bridge.weight"),p+"branch_norm.weight")
        mixed=add(mixed,[[z*val(p+"branch_scale")[0]*gates[t][idx] for z in row] for t,row in enumerate(u)])
    return linear(norm(add(x,mixed),"final_norm.weight"),"lm_head.weight")
