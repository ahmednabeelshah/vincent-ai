# Vincent AI: Extreme CPU Inference Research Proposal

**Scope.** Post-training inference only. CPU-first. No GPU requirement, no external LLM dependency, no repository modification, no compute jobs. The public repository was inspected; its `AGENTS.md` and `HANDOFF.md` state that the actual 617M native checkpoint is blocked on private checkpoint custody and public-runner security policy, and the public tree does not expose the native 617M implementation. Therefore all Vincent-specific integration below is written against the user-supplied architecture facts (617,426,443 coefficients, 73,586,059 trainable, 27 banks, 56 blocks, core width 128, bridge folding parity passed) and a documented adapter contract. No repository contents are invented.

Labels: **[E]** established/published; **[T]** theoretical projection; **[S]** speculative for Vincent.

---

## 1. Fundamental computational limits

### 1.1 Weight-streaming lower bound

For a decoder that must read active weight bytes \(B_w\) and KV-cache bytes \(B_{kv}\) per generated token, the decode-time lower bound is

\[
T_{\text{tok}} \ge \frac{B_w + B_{kv}}{BW_{\text{eff}}},
\qquad
\mathrm{tok/s} \le \frac{BW_{\text{eff}}}{B_w+B_{kv}}.
\]

This is the dominant CPU decode limit. A portable roofline study of llama.cpp fits exactly this equation and reports \(R^2\approx0.996\) across models, with decode at 65–97% of measured memory ceiling [1]. The practical implication is that **halving bytes per token approximately doubles decode throughput**; adding CPU threads beyond the bandwidth knee can reduce throughput.

For Vincent, if all 617.4M coefficients are active in INT8, \(B_w\approx617\) MB. At a sustained 20 GB/s, the ceiling is ~32 tok/s before KV and overhead; at 10 GB/s, ~16 tok/s. If only 73.6M trainable coefficients are active in INT8, \(B_w\approx73.6\) MB, giving ~272 tok/s at 20 GB/s. Thus **the single most important quantity is active bytes per token**, not total parameter count.

### 1.2 KV-cache lower bound

For \(L\) layers, \(H\) heads, head dimension \(d_h\), context length \(T\), and \(b_{kv}\) bytes per KV scalar,

\[
B_{kv} \approx 2 L T H d_h b_{kv}.
\]

At long context, KV can exceed weight traffic. KV quantization reduces \(b_{kv}\) by 4–8× with reported quality retention in some settings [3]. Prefix caching eliminates repeated prefill for shared prefixes.

### 1.3 Compute bound

Decode FLOPs are approximately \(2N_{\text{active}}\) per token plus attention. On CPU, dense 617M at INT8 is often memory-bound, not FLOP-bound. Prefill is compute-bound and scales with threads. Therefore **TTFT and decode tok/s must be reported separately**.

### 1.4 Information-theoretic limits

Information theory gives a lower bound on the number of bits needed to specify the next-token distribution, but does not give a useful compute lower bound for a trained neural network. The Landauer energy floor for irreversible bit erasure is negligible at LLM scale. The operative limits are **bandwidth, cache capacity, and sequential dependency**, not entropy.

### 1.5 Fundamental necessities vs. removable work

Necessary:
- reading active weights and KV,
- computing the selected route,
- at least one forward pass per emitted token unless speculative verification amortizes it,
- normalization and nonlinearities.

Potentially removable:
- inactive banks/blocks,
- attention keys with certified negligible mass,
- recomputation across identical prefixes or batch states,
- per-bank operator assembly when active sets repeat,
- duplicate work across rejected speculative drafts.

---

## 2. Five mathematically distinct inference mechanisms

### Mechanism 1: Active-Set Operator Decision Diagram (ASODD)

**Status: [S] for Vincent; exact under stated linearity.**

**Idea.** In a bank-additive linear layer, the token operator depends on the active-bank mask \(m\in\{0,1\}^{27}\):

\[
W(m)=W_0+\sum_{i=1}^{27}m_iW_i.
\]

If gates are binary and bank contributions are linear, many masks induce distinct matrices. Build a reduced ordered binary decision diagram (ROBDD) over bank tests; each leaf stores the precomputed \(W(m)\) for that active set. Evaluate a token by traversing the BDD, then applying one precomputed matrix.

**Exactness.** Exact if banks are linear in the residual stream and gates are binary. If gates are continuous, quantize gate values to bins and bound error:

\[
\|\Delta W\|\le\sum_i |\Delta g_i|\,\|W_i\|.
\]

If the bound exceeds \(\epsilon\), fall back to per-bank execution.

**Pseudocode.**

```python
class ASODD:
    def __init__(self, banks, d, fp16=False):
        self.banks = banks
        self.leaves = {}   # mask_tuple -> operator
        self.fp16 = fp16
    def lookup(self, mask):
        key = tuple(mask)
        if key not in self.leaves:
            W = self.banks[0].W.clone()
            for i, bit in enumerate(mask):
                if bit: W += self.banks[i+1].W
            self.leaves[key] = W.half() if self.fp16 else W
        return self.leaves[key]
    def forward(self, h, mask):
        return h @ self.lookup(mask).T
```

**Complexity.** Preprocessing \(O(Ld^2)\) incremental matrix addition; inference \(O(d^2)\) plus BDD traversal \(O(27)\). Memory \(O(Ld^2)\). For top-2 of 27, \(L\le378\). At \(d=128\), FP16 cache is \(378\cdot128^2\cdot2\approx12.4\) MB; at \(d=512\), \(\approx198\) MB. Top-4 masks (\(\binom{27}{4}\approx17{,}550\)) are too many for naive caching.

**Failure.** Nonlinear bank functions cannot be folded. Highly dynamic continuous gates destroy exactness. Cache memory can exceed RAM if active sets are numerous and \(d\) is large.

**Comparison.** Conventional routing executes \(k\) bank matmuls. ASODD replaces them with one cached matmul after lookup; it is exact for linear mixtures and can be 2–8× cheaper when \(k\) is large and active sets repeat.

---

### Mechanism 2: Certified Softmax Tail Pruning (CSTP)

**Status: [T], approximate with certified error bound.**

**Idea.** For each attention head, compute exact scores for a small top-\(m\) set. Bound the remaining tail using Cauchy–Schwarz and precomputed block maximum key norms. If the certified tail mass is below \(\epsilon\), skip the tail.

For query \(q\), keys \(k_j\), values \(v_j\), and tail set \(T\),

\[
s_j=\frac{q^\top k_j}{\sqrt{d}},\qquad
u_T=\frac{\|q\|\max_{j\in T}\|k_j\|}{\sqrt d}.
\]

The tail softmax mass is bounded by

\[
\frac{\sum_{j\in T}e^{s_j}}{Z}
\le
\frac{|T|e^{u_T}}{\sum_{j\in H}e^{s_j}},
\]

where \(H\) is the exact top-\(m\) set. The output error is bounded by \(\max_{j\in T}\|v_j\|\) times this tail mass.

**Pseudocode.**

```python
def certified_attention(q, K, V, block_max_norms, m=16, eps=1e-4):
    scores = q @ K.T / sqrt(d)
    top_scores, top_idx = scores.topk(m)
    Z_lower = top_scores.exp().sum()
    keep = top_idx
    for block in range(len(block_max_norms)):
        u = q.norm() * block_max_norms[block] / sqrt(d)
        if block_size * exp(u) / Z_lower < eps:
            continue
        keep = cat([keep, block_indices(block)])
    # compute exact attention over keep only
    return softmax(scores[keep]) @ V[keep]
```

**Complexity.** \(O(md + \#blocks)\) per head to certify, then attention over retained keys. Savings grow with context length when attention is concentrated.

**Failure.** If scores are flat, \(u_T\) is loose and no block is pruned. Certification overhead may exceed savings at short context. The bound is valid for the **unnormalized tail**; value norms must be included for output error.

---

### Mechanism 3: Bank-Granular Speculative Execution with Rejected-Work Reuse (BGSE)

**Status: [E] for speculative decoding; [S] for bank-granular adaptation.**

**Idea.** A cheap draft uses a subset of banks or fewer blocks; a full verifier checks \(k\) drafted tokens in one pass. If a draft is rejected at position \(j\), verifier states for positions \(<j\) are accepted and reused. This is exact greedy decoding if the verifier is the full model.

Expected accepted tokens per round:

\[
E[\mathrm{accepted}]=\sum_{i=0}^{k}\alpha^i=\frac{1-\alpha^{k+1}}{1-\alpha},
\]

where \(\alpha\) is acceptance probability. Expected time per round is \(kc_d+c_v\), with draft cost \(c_d\) relative to verifier \(c_v\). Speedup over verifier-only:

\[
S=\frac{E[\mathrm{accepted}]}{kc_d+c_v}\cdot c_v.
\]

**Pseudocode.**

```python
def bgse_step(draft_banks, full_banks, prefix_state, k):
    draft_tokens, draft_states = draft_banks.speculate(prefix_state, k)
    verify_logits, verify_states = full_banks.verify(prefix_state, draft_tokens)
    accepted = match_greedy(draft_tokens, verify_logits)
    # reuse verify_states[:accepted+1] as next prefix
    return accepted, verify_states[:accepted+1]
```

**Complexity.** Draft cost \(k c_d\), verify cost \(c_v\), plus matching. Savings only when \(c_d\ll c_v\) and \(\alpha\) is high. If the draft is the same model with the same cost, there is no speedup.

**Failure.** Low acceptance or expensive draft makes it slower. If the draft and verifier do not share tokenizer/LM head, verification is invalid. Exactness requires identical greedy decisions.

---

### Mechanism 4: Low-Rank KV with Sparse Residual (LR-KV-SR)

**Status: [S], exact if residual is retained; approximate if truncated.**

**Idea.** Approximate each cached key/value vector \(x_j\) by a rank-\(r\) projection \(\hat x_j=UV^\top x_j\), and store the residual \(r_j=x_j-\hat x_j\) sparsely only when its norm exceeds a threshold. Attention is computed from the low-rank component plus sparse residual correction.

For a matrix \(X\in\mathbb{R}^{T\times d}\),

\[
X\approx UV^\top X + R,
\qquad
\|R\|_F\le \epsilon.
\]

**Pseudocode.**

```python
def compress_kv(X, r, eps):
    U, S, Vt = svd(X, full=False)
    U_r = U[:, :r]
    X_hat = (X @ Vt[:r].T) @ U_r.T
    R = X - X_hat
    sparse_R = sparsify(R, eps)
    return U_r, Vt[:r], sparse_R

def attention_lowrank(q, U, Vt, R, V):
    q_hat = q @ Vt.T @ U.T
    scores = q_hat @ (X_hat.T) + q @ R.T
    return softmax(scores / sqrt(d)) @ V
```

**Complexity.** Compression \(O(Td^2)\) one-time; decode \(O(Tr + \text{nnz}(R))\) instead of \(O(Td)\). Memory \(O(Tr+\text{nnz}(R))\).

**Failure.** If residual is dense, no memory saving. If truncated, attention error is not bounded unless residual norm is tracked. Online SVD per request is expensive; use blockwise compression or precomputed basis.

---

### Mechanism 5: Verifier-Gated Adaptive Depth (VGAD)

**Status: [E] for early exit in principle; [S] for Vincent; correctness-only guarantee.**

**Idea.** At selected intermediate depth \(l\), produce a candidate answer \(y_l\). Accept only if an independent verifier \(V\) confirms correctness. Otherwise continue full depth.

\[
\text{stop if } V(y_l)=\mathrm{True}.
\]

For code, run unit tests or symbolic checks. For arithmetic, use a symbolic verifier. For general text, this is not distribution-preserving and must not be used without a verifier.

**Pseudocode.**

```python
def adaptive_depth(x, model, verifier, exit_layers):
    for l in exit_layers:
        y = model.decode_until(x, l)
        if verifier(y):
            return y, l
    return model.decode_full(x), model.n_layers
```

**Complexity.** Each early exit requires a candidate decode and verification. Savings occur only when verification passes early and verifier cost is below full-depth cost.

**Failure.** Verifier false positives produce wrong answers. No verifier for open-ended tasks. Token-level early exit can reduce correctness even when confidence is high; verifier-gating is essential.

---

## 3. Cloud CPU scenarios

Assumptions, all estimates not measured on Vincent: sustained DRAM bandwidth 5 GB/s for 2 vCPU, 10 for 4, 20 for 8, 30 for 16; INT8 weights; context 2k; KV FP16; overhead excluded. Larger models are bandwidth-bound. Free-tier resources are not assumed persistent.

### 617M parameters, INT8

| vCPU | RAM | Optimistic tok/s | Realistic | Worst | Peak RAM |
|---:|---:|---:|---:|---:|---:|
| 2 | 4 GB | 12 | 7 | 3 | ~1.2 GB |
| 4 | 8 GB | 25 | 14 | 6 | ~1.3 GB |
| 8 | 16 GB | 45 | 25 | 12 | ~1.5 GB |
| 16 | 32 GB | 60 | 35 | 18 | ~2 GB |

TTFT is compute-bound: at 100–500 GFLOPS effective, a 2k-token prompt may take seconds. Decode numbers above are roofline ceilings.

### 1B parameters, INT8

| vCPU | RAM | Optimistic | Realistic | Worst |
|---:|---:|---:|---:|---:|
| 4 | 8 GB | 15 | 8 | 4 |
| 8 | 16 GB | 25 | 14 | 7 |
| 16 | 32 GB | 35 | 20 | 10 |

### 7B, 10B, 70B, 100B, 1T

- **7B INT8, 16 vCPU/32 GB:** ceiling ~3 tok/s; realistic 1–2. Requires quantization and careful KV.
- **10B INT8, 16 vCPU/32 GB:** ceiling ~2–3 tok/s; realistic 1.
- **70B INT8, 32 GB:** does not fit; SSD/mmap required. Realistic <0.2 tok/s; SSD-LLaMA demonstrates trillion-MoE at ~1 tok/s only with a consumer GPU, 32 GB RAM, and 27.8 GB/token SSD traffic; CPU-only is slower.
- **100B/1T:** theoretical stress test only. Interactive CPU-only service is not credible without sparse active parameters and hierarchical storage. Total parameters must not be confused with active parameters.

### Cost

For instance price \(p\) USD/hour and throughput \(r\) tok/s,

\[
C_{1M}=\frac{p}{3600\,r}\cdot10^6.
\]

At \$0.20/hour and 25 tok/s, \$2.22/M; at \$0.40/hour and 35 tok/s, \$3.17/M. These are projections, not quotes. Free tiers are suitable for batch evaluation, not reliable multi-user serving.

---

## 4. Infrastructure optimization

- **Persistent process, not serverless:** mmap weights, warm thread pool, no cold start.
- **Shared immutable weight pages:** multiple workers read the same checkpoint; no duplication.
- **Continuous batching:** aggregate throughput improves under multi-user load, but a lone request must not be penalized. Admission control and token budget are required.
- **Prefix cache:** exact reuse for identical token prefixes; hash-chained block cache.
- **KV paging:** block pool; evict LRU; cap per-user context.
- **NUMA:** bind weights and threads to local nodes; cross-node bandwidth is much lower; ArcLight reports up to 46% higher throughput by NUMA-aware scheduling [4].
- **Thread count:** use physical cores near the bandwidth knee, not all logical CPUs.
- **SSD:** only for cold experts or weights that do not fit RAM; page-cache behavior must be measured. SSD latency dominates unless active bytes are small.

For 1 user: one process, physical cores, no batching. For 10 users: continuous batching with admission. For 100 users: replicas plus queue. For 1000 users: data-parallel replicas across nodes; network tensor parallelism is not worthwhile on ordinary LAN.

---

## 5. Intelligence preservation framework

Reference fallback: exact FP32/FP16 unoptimized engine. For every optimization, record:

- exact greedy agreement (bit-identical tokens),
- max absolute logit difference and KL divergence,
- reasoning accuracy, coding pass@1, math exact match,
- long-context retention,
- output consistency across batch sizes.

Classification:

| Mechanism | Class | Reference |
|---|---|---|
| ASODD linear, binary gates | A: exact | FP32 native |
| ASODD quantized gates | B/C | gate-error bound |
| CSTP | B: certified error \(\epsilon\) | exact attention |
| BGSE | A for greedy | full verifier |
| LR-KV-SR truncated | C | residual norm |
| VGAD | A for correctness only | independent verifier |

Reject any optimization that changes greedy outputs without an explicit user-approved quality contract.

---

## 6. Extreme optimization challenge

**10×.** Plausible for a dense FP16 baseline if INT8/4-bit reduces bytes 2–4× and active-bank sparsity reduces bytes another 2–4×. Conditions: active bytes \(B_w+B_{kv}\) reduced by ~10×, bandwidth ceiling respected, no hidden per-token overhead.

**100×.** Requires ~100× reduction in bytes per token or equivalent amortization. For 617M INT8, that means ~6 MB active per token, implying extreme sparsity, aggressive quantization, or very small active submodels. Not credible for a dense 617M model. Possible only for a heavily conditional architecture with a small active set and verified quality.

**1,000×.** Not credible for dense CPU inference. Requires active bytes ~0.6 MB per token and near-zero KV, which is incompatible with 617M dense weights. Only a tiny distilled model or an extreme retrieval/verifier system could approach this, and that changes the intelligence claim.

Amdahl: speedups from quantization, sparsity, KV compression, and speculation overlap. If the baseline is bandwidth-bound, reducing FLOPs alone gives no gain. Report the **bottleneck after each optimization**, not products of independent speedups.

---

## 7. Adversarial scientific review

**Mathematician critique.** ASODD exactness fails for nonlinear banks. Correction: restrict exactness claim to linear mixtures; use gate-error bounds and fallback. CSTP bounds can be loose; certify only when tail bound is below \(\epsilon\).

**Inference researcher critique.** Bank-granular speculation is not automatically faster: if the draft is nearly as expensive as the verifier, \(S<1\). Correction: require \(c_d/c_v<0.5\) and measured acceptance before enabling. VGAD can collapse correctness if the verifier is weak.

**Hardware engineer critique.** Cloud vCPU bandwidth is shared and variable; AVX-512 can downclock; AMX is not universal. Correction: measure sustained bandwidth and use CPU-specific dispatch; never assume peak spec.

**Cloud architect critique.** Free tiers have quotas, cold starts, and no persistent inbound serving. Correction: use free tiers for batch experiments only; production serving needs a persistent instance or self-hosted CPU.

**Independent reviewer critique.** Claims of 100×/1000× are not supported by dense-model physics. Correction: report conditions and reject if active bytes do not meet the roofline target. Originality is limited to ASODD, CSTP, and LR-KV-SR as combinations; the rest are adaptations of known techniques.

---

## 8. Vincent-specific implementation

**Repository limitation.** The public repository does not expose the 617M native implementation or checkpoint; `AGENTS.md` says the actual model is blocked on private checkpoint custody. Therefore the adapter below is a contract, not a claim about existing code.

### Architecture specification

```text
tokenizer -> embedding
          -> for each block l:
               router -> mask m
               ASODD lookup W(m) or per-bank execution
               residual + norm + activation
               KV append
          -> LM head -> sample
```

### Adapter pseudocode

```python
class VincentCPUEngine:
    def __init__(self, checkpoint, banks, router, blocks, lm_head):
        self.weights = mmap_readonly(checkpoint)   # never mutate
        self.banks = banks
        self.router = router
        self.blocks = blocks
        self.lm_head = lm_head
        self.asodd = ASODD(banks, d=128, fp16=True)
        self.kv = KVCache(compressed=True)

    @torch.inference_mode()
    def decode(self, input_ids, max_new_tokens):
        h = self.embed(input_ids)
        for l in range(len(self.blocks)):
            mask = self.router(h)
            h = self.asodd.forward(h, mask)
            h = self.blocks[l].residual(h)
            self.kv.append(l, h)
            h = self.kv.attend(l, h)
        logits = self.lm_head(h)
        return logits
```

### Kernel and memory plan

- Weight-only INT8/INT4 with fused dequantization into GEMM; AVX2/AVX-512/NEON dispatch.
- One thread pool; parallelize over output features, not over banks.
- mmap read-only weights; static activation arena; KV block pool; ASODD leaf cache bounded by memory budget.
- No mutation of checkpoint; SHA verification on load.

### Benchmark methodology

Compare against exact FP32 native reference, llama.cpp/GGML where applicable, and PyTorch eager. Measure TTFT, decode tok/s, RSS, bytes/token, CPU utilization, energy via RAPL, greedy agreement, task accuracy. Warm up, use identical prompts, report medians and worst-case.

---

## 9. Smallest decisive experiments

1. **Roofline calibration.** Measure sustained bandwidth and bytes/token on Vincent. If tok/s is not predicted by \(BW/B\), stop optimization and fix measurement.
2. **ASODD parity.** Compare exact linear output and latency for active masks. Reject on any divergence or if cache miss cost exceeds savings.
3. **CSTP certification.** Compare exact attention vs pruned attention at \(\epsilon\). Reject if no blocks are pruned or error exceeds bound.
4. **BGSE.** Measure acceptance and wall-clock. Reject if \(S<1\).
5. **LR-KV-SR.** Measure memory, attention error, retention. Reject if residual is dense or quality drop exceeds threshold.
6. **VGAD.** Run verifier-gated code/math. Reject on any false-positive accepted answer.
7. **Prefix cache.** Confirm identical outputs and TTFT reduction. Reject on cache-key mismatch.

---

## 10. Ranked roadmap

1. Roofline instrumentation and exact reference engine.
2. ASODD for linear bank mixtures with parity tests.
3. Certified softmax tail pruning for long context.
4. KV compression with residual tracking.
5. Bank-granular speculative execution with exact verification.
6. Verifier-gated depth for code/math.
7. NUMA-aware persistent serving and continuous batching.
8. SSD/mmap tier for models beyond RAM; only after active-byte control is proven.

**Conclusion.** Vincent’s CPU inference is governed by active bytes per token, not parameter count. The strongest scientifically defensible target is **10–50 tok/s** for a 617M INT8 model on 8–16 vCPU, with higher values possible only through aggressive active-set sparsity, KV compression, and verified speculation. A 100× gain is conditionally possible for sparse active architectures; 1,000× is not credible for dense 617M inference. The original mechanisms most worth testing are ASODD, certified softmax pruning, and low-rank KV with residual correction.

---

### References

[1] llama-roofline, PyPI, 2026. https://pypi.org/project/llama-roofline/  
[2] Microsoft BitNet, bitnet.cpp. https://github.com/microsoft/BitNet  
[3] AdapTQ KV-cache quantization. https://github.com/pushpasofiya/adaptq  
[4] ArcLight: A Lightweight LLM Inference Architecture for Many-Core CPUs, ACL 2026.  
[5] SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC, 2026.  
[6] SparseSpec: Accelerating Large-Scale Reasoning Model Inference with Sparse Self-Speculative Decoding, 2025.  
[7] Vincent AI repository, `AGENTS.md` and `HANDOFF.md`, native 617M activation blocker. https://github.com/ahmednabeelshah/vincent-ai