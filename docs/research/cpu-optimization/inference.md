<PARSED TEXT FOR PAGE: 1 / 22>
Vincent CPU inference research proposal
Dec 23, 2026 · @Haroon Siddiqui


Verdict and headline findings
Vincent’s 617M-coefficient model can be run as a 28-million-operation model with no change to its
function, small enough for a 512 MB server. On a full-size copy with random weights this gave the same
top token on all 576 tested positions. It still has to be confirmed on your real checkpoint.

 Finding                        Result                                  Evidence

 Operations per token           590M to 28.2M, 20.6x fewer              Counted
                                including the core

 Time per token, one            391 ms in the existing engine, 12.8     Measured, random weights
 stream, 2 vCPUs                ms after joining two pieces already
                                in the repository, 1.25 ms in my
                                native bf16 prototype

 Fair speedup over a well-      About 12x to 27x                        Estimated
 built unfolded engine

 Weight memory                  808 MB to 58 MB (bf16)                  Measured

 Cost per million tokens on     About ₹11 to ₹57                        Estimated
 serverless CPU

 Another 10x beyond this        Not found. The best candidate failed    Measured
 without losing quality         at full size

Three things to know first

    1. The model itself is the bottleneck, not its speed. The latest receipt for the real checkpoint
       shows 5 of 84 answers correct. Cheaper inference will not make it smarter.
    2. The main speedup is not a new discovery. It is known algebra that suits Vincent’s unusual
       shape. It would not speed up an ordinary 7B or 70B model.
    3. 100x and 1000x claims depend on the baseline. I measured over 300x against the current
       engine, but most of that is waste being removed.

Do next: join bridge folding to the existing engine and compare it with the original on 50 real prompts.
That one test decides whether the rest is worth building.




                                                                                                       1 / 22
<PARSED TEXT FOR PAGE: 2 / 22>
What the repository actually contains
Vincent’s native model is a very narrow 3-layer transformer (width 128) wrapped around very large
frozen expert blocks, and almost all of its arithmetic cost comes from projecting that narrow state into
those wide blocks and back.

 Item                          Value

 Core                          width 128, 4 heads, compressed KV latent of 64, 3
                               layers, context 512

 Mixture                       9 peers per layer, softmax gates, all peers evaluated
                               on every token

 Coefficients                  617,426,443 total: 73,586,059 trainable and
                               543,840,384 frozen int8

 Each peer                     in-bridge (128 to wide), frozen int8 weights, out-
                               bridge (wide to 128), RMSNorm, scale 0.25

 Existing inference code       cpu_inference_acceleration.py: KV cache, exact
                               greedy with margin guard and reference fallback. It
                               dequantizes every int8 weight to fp32 on every step

 Existing bridge folding       bridge_fold.py, written for training. The two pieces
                               had not been joined for inference in the code I read

The premise of a strong trained model is not supported by the repository today. The latest receipt on
the real checkpoint shows 5 of 84 exact matches (5.95%) on a small internal arithmetic and trading
panel, with quality claims marked as not allowed. This proposal follows your assumption for the
engineering, but nothing here shows that Vincent reasons or codes well.

I read the public code only. I changed nothing, submitted no jobs and did not open the private
checkpoint repository. All timings below come from a random-weight copy with the same block shapes
(518.6M int8 and 72.5M fp32 values, close to but not identical to the real inventory) on a 2 vCPU Xeon
with AVX-512.


Fundamental computational limits
The cheapest exact form I found needs about 28 million multiply-adds per token. That is close to optimal
for each linear step, but I cannot prove it is the minimum for the whole nonlinear model.

One new token with a cache of length t costs:
                                    3     9
                           C ( t )= ∑ ∑ C ℓp +C
                                              ⏟ proj + 3 t ( d k d h +d v d h )+ dV
                                   ⏟
                                   ℓ =1 p=1
                                                                core
                                        experts




                                                                                                      2 / 22
<PARSED TEXT FOR PAGE: 3 / 22>
Arithmetic on a linear map (proven, classical). Let W be a real m by n matrix with no exploitable
structure. Applying it to arbitrary vectors needs a number of operations proportional to mn, a result
credited to Winograd in the Mailman paper. A simple version: feeding basis vectors recovers every
entry, so all mn entries must be used, and one operation takes in at most two. The bound does not
cover matrices drawn from a small alphabet, such as int8 or ternary, where the same paper saves a
logarithmic factor.

Why folding is near-optimal here. A peer’s first stage is G(Bx), with B of size in by 128 (Vincent’s own
floats) and G of size mid by in (frozen int8). The product G B has at most 128 input directions. For
generic B, any exact evaluation of the linear map must still use about min(mid, in) x 128 real numbers,
and the folded matrix holds mid x 128. Using the int8 alphabet of G instead means touching mid x in
entries, over 20 times more, and the logarithmic saving available at this size is about 1.5 to 3. So folding
beats the finite-alphabet methods I know of for these shapes.

No bound for the nonlinear whole. I know of no unconditional lower bound for evaluating the gated,
nonlinear expert as one function. A cheaper exact evaluation is not ruled out. I did not find one.

Attention. Without an index or a score bound, exact softmax attention must read all t cached keys, since
any skipped key could be the dominant one. Vincent’s keys are RMS-normalised, so certified skipping is
possible in principle, but the whole core is only about 1.7% of the folded cost at t = 512.

Memory bandwidth. With compute rate P (multiply-adds per second), bandwidth β, W weights of b
bytes each, and a batch of B sequences sharing one pass over the weights:

                                 T batch ≥ max   ( BWP , Wbβ ) ,      B ⋆=
                                                                             bP
                                                                              β
On the test machine (P = 175 GMAC/s, β = 31 GB/s) batch 1 is memory-bound for fp32, and B* is about
23 for fp32, 11 for bf16 and 6 for int8, if weights come from DRAM. Past B*, more batching cannot
reduce cost per token.

Sequential decoding. Token t+1 depends on token t, so batching raises throughput but cannot shorten
one sequence. Layers are serial; the 27 peers parallelise only within their layer.

What must happen and what need not.

 Computation                                                 Status

 Dequantising int8 weights on every step (about 4.7          Removable exactly
 GB of memory traffic per token)

 Separate multiplications through the bridges and            Removable exactly, 590M to 28.2M MACs
 frozen matrices

 Recomputing earlier positions                               Removable exactly (KV cache)

 Reading the folded matrices, the nonlinearities,            Needed for the exact function, as far as known
 attention over context, the output head




                                                                                                         3 / 22
<PARSED TEXT FOR PAGE: 4 / 22>
 Computation                                              Status

 Some peers on some tokens                                Skippable with a certificate, small gain

 The exact peer mixture                                   Replaceable approximately, quality at risk


Seven mechanisms, tested
One mechanism delivers the speedup. Two more are safe and useful but modest, one is a correct
certificate with a small payoff, and three failed their tests. None is a clear new invention.

 #       Mechanism                                   Class         Result                             New?

 M1      Rank-collapsed expert operator              A (B in       20.9x fewer MACs                   No
                                                     floating
                                                     point)

 M2      Last-layer skip certificate                 A for         About 3 to 4% saving               Possibly,
                                                     greedy                                           unproven
                                                     output

 M3      Shared weight stream across a batch         B             Up to 3.7x throughput              No

 M4      Quadratic compilation of a layer’s          C             Fails at full shape                No
         mixture

 M5      Certified neuron skipping                   B             Almost nothing to skip             Negative
                                                                                                      result

 M6      Bilinear collapse of gated units            C             48 to 79% error                    Negative
                                                                                                      result

 M7      Margin-guarded precision ladder             B             About 1.7 to 1.9x over             No
                                                                   fp32

Class A is exact in real arithmetic, B is equal within a numerical tolerance, C changes the function and
carries quality risk.

M1. Rank-collapsed expert operator
Every expert sees only 128 numbers, so the frozen matrix and Vincent’s bridge can be multiplied
together once. For an expert with in-bridge B, out-bridge E, frozen G, U, D, scale s and norm weight w:

                                                                                       w⊙z
                p( h )= s N w ⏟
                              ED [ ϕ( GB
                                      ⏟ h )⊙( UB
                                              ⏟ h) ] ,                N w ( z )=
                              (   D′        G′       U′
                                                              )                    √ ‖ z ‖2 / d + ϵ
The situ expert uses its own two-input gate in place of the product. Projection experts collapse the same
way. The norm_spectral expert does not, because an activation sits between its two wide matrices.


                                                                                                             4 / 22
<PARSED TEXT FOR PAGE: 5 / 22>
 once:    for each expert: G' = G@B, U' = U@B, D' = E@D (compute in float64, then cast)
 per token: g = softmax(router @ h)
       for each expert p: a = G'@h ; b = U'@h
                  out += g[p] * s * rmsnorm(D' @ act(a, b), w)


 Property                       Detail

 Cost                           590.4M to 28.2M MACs per token. Time and space
                                O(mid x d) per expert instead of O(mid x in)

 Memory                         Folded weights: 114.5 MB fp32, 58.1 MB bf16, 30.8
                                MB int8, against 808 MB resident for the original
                                inventory

 Parity, 576 tokens             fp32: max logit error 1.6e-6, same top token
                                576/576. bf16 storage: 1.2e-3, 576/576. int8:
                                5.3e-3, 574/576

 Stability                      Fold in float64. Runtime error stays at rounding
                                level for fp32

 Preserved when                 Bridges and frozen weights are fixed and the margin
                                between the top two logits exceeds the rounding
                                error

 Counterexample                 Two tokens tied to within 1e-6 can swap. int8
                                storage already swapped 2 of 576

 Overhead                       One-time fold, a derived artifact to version and
                                hash. The checkpoint is untouched

 Fails when                     A nonlinearity separates bridge from frozen weight,
                                or the bridges keep training

 Prior work                     Same idea as structural re-parameterisation and the
                                repository’s own bridge_fold.py


M2. Skip certificate at the last layer
The last layer’s mixture affects only the current position’s logits, because no later layer reads it. So a
proven bound on the logit change certifies the exact greedy token, and the whole generated sequence
stays exact.

Let y be the normed input of the output head, S the skipped experts, and y_S the sum without them.
Each expert output is bounded by its own norm layer:

                                                                                           2 √ d ‖ w f ‖∞ ∑ g i M i
                                                                                                         i∈S
             ‖ pi ( h )‖ ≤ M i = | si | √ d ‖ w i ‖∞ ,   ‖ N f ( y )− N f ( y S )‖ ≤ ε =
                                                                                                    ‖ yS ‖

                                                                                                                      5 / 22
<PARSED TEXT FOR PAGE: 6 / 22>
The factor 2 follows from |u/|u| - v/|v|| being at most 2|u - v|/|v|. The top token c of the reduced
sum is certified if, for every other token j:

                              (W c − W j )⋅ N f ( y S )> ‖W c − W j ‖ ε + τ round

 g = softmax(router @ h)
 S = the k experts with the smallest g
 logits = head(norm(x + sum over experts not in S))
 if every margin beats ||W_c - W_j|| * eps + tau: emit c
 else: run the experts in S, add them, recompute logits


 Property                                            Detail

 Measured (trained stand-in, 3 seeds, 3 experts)     Skip 1: certified on 68 to 82% of tokens. Skip 2: 37 to
                                                     47%. Certified and wrong: 0. The bound is about 3x
                                                     looser than the true change

 Cost                                                Router and a margin test (O(Vd), V norms
                                                     precomputed). A failed test adds one extra output-
                                                     head pass

 Expected saving on Vincent’s shape                  About 3 to 4% of MACs for one or two of nine
                                                     experts. Estimate, not measured at this shape

 Stability                                           Needs the tolerance term; calibrate it from fp32
                                                     parity runs

 Counterexample                                      Near-uniform logits never certify. No error, but no
                                                     saving

 Sampling                                            If all logits move by at most delta, total variation is
                                                     at most (e^(2 delta) - 1)/2. With this loose bound
                                                     that is too weak to use

 Fails when                                          Applied to earlier layers: the skipped output then
                                                     feeds attention and later layers

 Prior work                                          Expert skipping and early exit are well studied,
                                                     mostly with thresholds. I did not find this bound, but
                                                     my search was short


M3. Shared weight stream across a batch
                   Y = W ′ X , X ∈ ℝd × B :         weight bytes per token = | W ′ | / B

 for each row block of W':     # stays in L1/L2
   for each sequence b in batch: Y[block, b] = W'[block] @ X[:, b]



                                                                                                           6 / 22
<PARSED TEXT FOR PAGE: 7 / 22>
 Property                                    Detail

 Measured, mixture only, 2 threads           fp32: 438 tok/s at batch 1, 1,630 at batch 32 (3.7x).
                                             int8: 1,053 to 1,548 (1.5x)

 Cost                                        Same MACs. Space grows with B for activations and
                                             one KV cache per sequence (about 1.6 MB at 512
                                             tokens)

 Preserved when                              Each sequence does the same arithmetic in the
                                             same order

 Counterexample                              One lone user gets nothing, and waiting to fill a
                                             batch adds latency

 Stability, overhead                         Same as M1; adds a scheduler

 Prior work                                  Ordinary blocked matrix multiplication and
                                             continuous batching


M4. Quadratic compilation of a layer’s mixture
The whole 9-expert mixture is one function from 128 numbers to 128 numbers, and its input lies on a
sphere. Fit it once with a degree-2 polynomial:
                                                   ⊤                       2
                           F ℓ ( h )≈ A 2 vech( h h )+ A 1 h + a0 ,     ‖h‖ =d

 collect (h, F(h)) pairs on calibration prompts
 solve ridge least squares for A2, A1, a0 (float64)
 at run time: features = [h_i*h_j for i<=j] + h + [1] ; out = A @ features


 Test                                                     Degree 1                               Degree 2

 Stand-in: same top token as exact                        85 to 87%                              95 to 96%

 Stand-in: task accuracy lost (points)                    2.0 to 3.5                             0.0 to 0.3

 Stand-in control: mixture removed entirely               57 to 62% same top token, 5 to
                                                          8 points lost

 Full-shape random copy: relative output error            63 to 71%                              34 to 41%



 Property              Detail

 Cost                  1.07M MACs and 4.3 MB per layer, against 8.0M to
                       10.8M folded. If all three worked: about 7.8x fewer
                       MACs overall


                                                                                                          7 / 22
<PARSED TEXT FOR PAGE: 8 / 22>
 Property                Detail

 Degree 3                About 45.8M MACs, more than the folded model.
                         Never useful

 Stability               Ill-conditioned normal equations; needs float64 and
                         ridge

 Counterexample          Inputs unlike the calibration set, or gates that switch
                         sharply

 Fails when              The expert function has high-degree structure. The
                         full-shape test says it does, at least for random
                         weights

 Caveat                  Fitting coefficients on data sits close to distillation,
                         which your brief may exclude

 Prior work              Closed-form quadratic approximations of MLPs

The stand-in is a small trained model with 3 experts per layer and hidden widths of 128 to 256, run on
three seeds. The third seed ran out of memory at first, so its calibration set was drawn from every fourth
token.

M5. Certified neuron skipping
                                                                                      ′
                                     ‖ c m ‖ ≤ | silu( g m ⋅ h )| ‖ u m ‖ ‖ h ‖ ‖ D : , m ‖

 a = G'@h ; bound[m] = |silu(a[m])| * unorm[m] * |h| * dnorm[m]
 skip the smallest bounds while their running sum <= eps * typical |out|

Exact to within eps, costs one pass over G’ plus a sort, and keeps O(mid) extra memory. At eps = 0.001
only 0.5 to 0.8% of neurons could be skipped, and 2 to 3% at eps = 0.01. Activations here are dense, so
there is nothing to certify away. Tested on one swiglu expert per layer of the stand-in.

M6. Bilinear collapse
                         1                                                                1
                  zk ≈     ∑ D ′km ( g m ⋅ h )( um ⋅ h )= h⊤ Q k h ,              Qk =      ∑ D ′km g m u⊤
                                                                                                         m
                         2 m                                                              2 m

 once: build the symmetric Q_k ; per token: z_k = h^T Q_k h

The cost, about 1.06M MACs per expert, no longer depends on the hidden width, which would pay off
above a width of about 2,750. But silu is far from linear at the observed activation size (RMS about 1.9),
and the relative error was 48 to 79%. Rejected. It is a class C change with no useful operating point
found.



                                                                                                             8 / 22
<PARSED TEXT FOR PAGE: 9 / 22>
M7. Margin-guarded precision ladder
Run a cheap low-precision step, and accept its token only when the lead over the runner-up is larger
than the worst error seen in calibration:

                       accept c ⟺ ~z c − max ~z j > 4 e^ ,     e^ = max ‖ ~z − z ‖∞
                                           j≠c                    calibration

If every logit error stays below e, a margin above 2e guarantees the same top token. The extra factor of
2 is a safety allowance.

 z = step(tok, weights=bf16)         # writes the KV cache
 if top1(z) - top2(z) > 4 * e_cal: emit top1
 else: z = step(tok, weights=fp32, same cache slot) ; emit top1(z)


 Property                                           Detail

 Measured, 960 held-out tokens, random              bf16: 97.3% accepted. int8: 89.3% accepted.
 weights                                            Accepted but wrong: 0 for both

 Expected time per token (calculated)               bf16 path 1.31 ms, int8 path 1.19 ms, against 2.24
                                                    ms for fp32

 Memory                                             Both weight sets loaded: 173 MB with bf16, 145 MB
                                                    with int8

 Stability                                          The error is calibrated, not proven. A prompt far
                                                    from the calibration set could exceed it

 Counterexample                                     A prompt that drives larger activations than
                                                    calibration did, so the true error passes 2e

 Hidden cost                                        The fallback reuses a cache written at low precision.
                                                    Strict fp32 equality needs an fp32 replay of the
                                                    whole prefix, and then every token is computed at
                                                    both precisions and no arithmetic is saved

 Fails when                                         Margins are small everywhere, or sampling is used
                                                    instead of greedy choice

 Prior work                                         The repository’s engine already has a margin guard;
                                                    speculative and mixed-precision decoding are well
                                                    known

Plain bf16 storage matched fp32 on every token tested, so I recommend bf16 as the default and int8
only where memory is very tight.




                                                                                                        9 / 22
<PARSED TEXT FOR PAGE: 10 / 22>
Deployment scenarios, resource and cost projections
Folded Vincent fits a 512 MB server and should cost roughly ₹11 to ₹57 per million tokens on list-price
serverless CPU. Conventional 70B and larger models do not fit in 32 GB at all.

Everything in this section is an estimate, not a benchmark. Only the Vincent shape has measured
numbers behind it (previous section). Rates come from the bandwidth and compute bound derived
above.

 Assumption                           Optimistic                  Realistic               Worst

 Useful compute per vCPU              40 GMAC/s                   12 GMAC/s               3 GMAC/s

 Memory bandwidth per vCPU            15 GB/s                     6 GB/s                  3 GB/s

 Bandwidth ceiling per server         100 GB/s                    40 GB/s                 12 GB/s

 Rough hardware match                 Recent AVX-512 or           AVX2 or NEON,           Old or throttled
                                      AMX, quiet host             shared host             shared vCPU

Other assumptions: every model except Vincent is dense, stored at 4 bits, and reads all its weights once
per token; memory needed is weights plus 15% plus 0.15 GB; one stream, no batching; 30% average use
of paid time; $1 = ₹93. My test machine measured about 15 GMAC/s per vCPU on int8, close to the
realistic column.

Tokens per second for one stream, realistic case
 Model                Bytes read      Smallest listed RAM    1 vCPU           2     4        8        16
                      per token

 Vincent 617M,        29 MB           512 MB                 205              411   822      1,370    1,370
 folded int8

 617M dense           309 MB          1 GB                   19               39    78       130      130

 1B dense             500 MB          1 GB                   12               24    48       80       80

 7B dense             3.5 GB          8 GB                   1.7              3.4   6.9      11       11

 10B dense            5 GB            8 GB                   1.2              2.4   4.8      8        8

 70B dense            35 GB           None (needs 40
                                      GB)

 100B dense           50 GB           None (needs 58
                                      GB)

 1T dense             500 GB          None (needs 575
                                      GB)



                                                                                                          10 / 22
<PARSED TEXT FOR PAGE: 11 / 22>
Going from 8 to 16 vCPUs adds nothing for one stream, because the memory ceiling is reached first. A
mixture-of-experts model reads only its active experts, so it would do better than a dense model of the
same total size.

Range, latency and cost on 2 vCPUs
Each cell reads optimistic / realistic / worst.

 Model         Tokens per         First token after a   CPU doing         Streams      ₹ per million
               second             256-token prompt      arithmetic        at 10        tokens
                                                                          tok/s

 Vincent     1,030 / 411 /        0.25 / 0.62 / 1.2 s   37 / 49 / 98%     102 / 41 /   11 / 29 / 57
 folded int8 205                                                          20

 617M          97 / 39 / 9.7      2.6 / 6.6 / 26 s      75 / 100 / 100%   9/3/0        121 / 303 / 1,210
 dense

 1B dense      60 / 24 / 6        4.3 / 11 / 43 s       75 / 100 / 100%   6/2/0        196 / 491 / 1,960

 7B dense      8.6 / 3.4 / 0.9    30 / 75 / 299 s       75 / 100 / 100%   0            1,880 / 4,700 /
                                                                                       18,800

 10B dense     6 / 2.4 / 0.6      43 / 107 / 427 s      75 / 100 / 100%   0            2,690 / 6,720 /
                                                                                       26,900

Streams are a floor, since batching shares the weight reads. First-token times assume the prompt is
processed one token at a time, so they are an upper estimate. On one server, a dense 7B at 3.8 to 4.5
tok/s has been reported on a 4-core Xeon, a little below my realistic 6.9 for 4 vCPUs.

Stress test beyond memory. With 32 GB of RAM and weights streamed from disk at 3 / 1 / 0.3 GB/s, a
dense 70B gives about 0.08 / 0.03 / 0.008 tok/s and a dense 1T about 0.005 / 0.002 / 0.0005, which is 3
minutes to half an hour per token. Caching does not rescue this: reading weights in a fixed cycle larger
than RAM evicts each page just before it is needed again.

Price basis. Costs use Cloud Run instance-based list prices of $0.000018 per vCPU-second and $0.000002
per GiB-second. I did not confirm the Mumbai rate separately. The rupee traded near 92.15 on 17
December; taxes and network traffic are extra.

A dense 1B model costing ₹491 against Vincent’s ₹29 is a statement about arithmetic only. It says
nothing about which model gives better answers, and on current evidence Vincent’s answers are weak.


Cloud serving architecture and free tiers
Because the folded model is small, the cheapest design is one process with one shared weight file,
scaled by copying whole servers. Splitting the model across machines never pays.




                                                                                                         11 / 22
<PARSED TEXT FOR PAGE: 12 / 22>
What to run for each load
Here a user means someone receiving tokens at that moment, at 10 tokens per second. Capacity uses
the realistic case with batching (about 420 tok/s per vCPU) and 60% target load. These are estimates.

 Active users     Tokens      vCPUs needed        KV memory        Suggested setup
                  per
                  second

 1                10          0.04                1.6 MB           Serverless that scales to zero

 10               100         0.4                 16 MB            One small VM, or 1 serverless vCPU

 100              1,000       4                   157 MB           Two or three 2 vCPU VMs, or one 4
                                                                   vCPU server

 1,000            10,000      40                  1.6 GB           Five 8 vCPU servers behind a load
                                                                   balancer

Kept on all month at Cloud Run list prices, that is about ₹4,600 for 1 vCPU, ₹18,600 for 4 vCPUs and
₹1.86 lakh for 40. A small VM is far cheaper for steady load: Hetzner’s 2 vCPU Arm server is listed at
€5.99 plus €0.50 for IPv4, about ₹714 a month before tax. The low-cost plans were reported as
unavailable in September and October 2026, so check stock first.



                                                                                                         12 / 22
<PARSED TEXT FOR PAGE: 13 / 22>
Design decisions
    •   Persistent or serverless. Serverless wins while the server would sit idle most of the day. Loading
        the weights took 24 to 92 ms here, so the provider’s container start will dominate a cold start. I
        did not measure that part.
    •   CPU allocation. Scale on queue length and tokens per second. CPU use misleads when memory
        is the bottleneck.
    •   Shared weights. Map the folded file read-only, so all worker processes on a server share one
        copy.
    •   Continuous batching. Admit new requests between tokens. A step takes 1 to 3 ms, so waiting
        for a batch costs almost nothing.
    •   Prefix reuse. Store KV blocks by a hash of the token prefix, weight version and precision. Reuse
        is exact only when all three match. Keep it within one customer unless the prefix is public,
        because timing can reveal shared prompts.
    •   Context compression. Not worth it at a 512-token limit. Summarising old context changes
        answers (class C).
    •   NUMA. Give each socket its own copy of the weights and pin threads. At 31 to 115 MB a second
        copy is nearly free.
    •   Distributed inference. Avoid it. Network round trips take about as long as a whole token. For a
        dense 70B or larger, splitting is the only way to get enough RAM, but it does not speed up a
        single stream.

Free tiers, checked separately
 Provider                       Current allowance                 Does Vincent fit?

 Google Cloud Run               Request billing: 180,000          Yes. Roughly 37 million tokens a
                                vCPU-seconds, 360,000 GiB-        month in the realistic case, if the CPU
                                seconds and 2 million             is always busy while billed
                                requests a month, based on
                                us-central1 pricing

 Oracle Always Free             Arm: 1,500 OCPU-hours and         Yes, after an Arm port of the kernel. A
                                9,000 GB-hours, which is 2        lightly used server can be reclaimed
                                OCPUs and 12 GB. Halved in        as idle, since the rule looks for CPU,
                                2026                              network and memory use under 20%
                                                                  over 7 days

 AWS Lambda                     1 million requests and            Yes for short replies. CPU share grows
                                400,000 GB-seconds a month        with the memory you pay for

 Cloudflare Workers Free        10 ms CPU per request, 128        No. 10 ms covers only a few tokens
                                MB memory                         even at native speed

Treat free tiers as a demo budget. Allowances changed this year, capacity is not guaranteed, and this
plan does not use several accounts or artificial load to stretch them.



                                                                                                     13 / 22
<PARSED TEXT FOR PAGE: 14 / 22>
Intelligence preservation and verification framework
An optimization ships only if it passes the gate for its class, measured on the real checkpoint against the
unmodified reference. Only numerical parity has been tested so far, and only on random weights.

 Check            How to measure it                          Gate for class A and B      Gate for class C

 Logit            Largest and relative error on at least     A in fp32: relative error   Report KL
 divergence       10,000 positions, including full 512-      at most 1e-5. B: at most    divergence per
                  token contexts                             1e-3                        token

 Exact greedy     Same top token with the reference’s        A: 100% where the           Report; no pass
 agreement        own prefix, then full free-running         reference margin            by itself
                  outputs                                    exceeds the rounding
                                                             error. B: at least 99.9%

 Sampling         Total variation distance per position,     Mean at most 1e-3           Mean at most
 distribution     with the temperatures you will serve                                   1e-2

 Reasoning        Frozen, private question sets, answers     Same answers apart          Paired test: the
 and maths        scored exactly                             from logged ties            95% interval
                                                                                         must exclude a
                                                                                         loss above 1
                                                                                         point

 Coding           Unit tests run in a sandbox                Same as above               Same as above

 Long context     Recall and copying at 128, 256, 384        Same as above               Same as above
                  and 512 tokens

 Output           Same prompt at batch 1, 8 and 32, on       Same tokens apart from      Same
 consistency      two CPU types                              logged ties

The thresholds are my proposals. Fix them before running the tests.

Detecting a 1-point loss needs large sets. If 5% of answers change between two systems, the paired
standard error with n questions is about 0.22/√n. Ruling out a 1-point loss then takes roughly 1,900
questions. The current 84-item panel cannot do it.

A floor problem. At 5.95% exact match, accuracy tests on today’s checkpoint would hardly notice
damage. Until the model is stronger, logit and greedy agreement are the meaningful tests.

Exact fallback. Keep the original checkpoint and the dense fp32 path deployable. In production, replay
about 0.1% of requests through it and alert when the top token differs with a margin above the
tolerance.




                                                                                                       14 / 22
<PARSED TEXT FOR PAGE: 15 / 22>
10x, 100x, 1000x: necessary conditions and barriers
The answer depends almost entirely on the baseline. Against Vincent’s current cached engine, over 100x
was measured here at batch 1. Against a well-built engine that simply skips folding, I estimate 12x to
27x. Past the folded model, I found no quality-preserving route to another 10x.

 Baseline                                            Time per token       Folded       Folded    Folded
                                                                          fp32,        bf16,     int8,
                                                                          2.24 ms      1.25 ms   0.95 ms

 Full recompute with no cache, 96 tokens             About 1,030 ms       460x         820x      1,080x
 (measured)

 Existing cached engine, one stream (measured)       391 ms               175x         313x      412x

 Ideal unfolded engine that never dequantizes        26 ms                12x          21x       27x
 to memory (calculated)

 Arithmetic only, dense to folded (counted)                               20.6x        20.6x     20.6x

Only the last two rows describe a genuine advance over good engineering. The first two mostly measure
how much waste the baseline carries. At batch 32 the gain over the existing engine is about 27 to 30x,
and that compares only the expert layers of the new kernel with the full existing engine, so it is slightly
flattering.

Why speedups must not be multiplied
Measured gains overlap. The 20.6x fewer operations and the removal of 4.7 GB of memory traffic both
shrink the same wait. Caching gives up to 512x fewer operations at full context, but it is already in the
existing engine.

After folding, experts take a share f of the work and the rest (attention, projections, output head) takes
1 - f:

                            1                      0.493                            1
                 S=                  ,    1− f =         = 1.72 % ,      S max =        ≈ 58
                      (1− f )+ f / s               28.71                           1− f

 Further      What would have to be true                              Verdict
 gain over
 the
 folded
 model

 2x           bf16 or int8 storage where memory is the limit          Reached, class B

 10x          Expert arithmetic must fall 11.9x, to about 2.4M        Not reached. Quadratic compilation
              operations per token                                    would give 7.7x and failed at full
                                                                      shape


                                                                                                        15 / 22
<PARSED TEXT FOR PAGE: 16 / 22>
 Further       What would have to be true                            Verdict
 gain over
 the
 folded
 model

 58x           Experts cost nothing                                  Ceiling unless the core also changes

 100x          Impossible by speeding up experts alone               Needs a different, smaller model

 1000x         Under 29,000 operations per token, less than a        Not credible for this model
               third of the output head alone

Measured from the original dense arithmetic, making the experts free would cap the gain at about
1,200x.

What this means for ordinary models
Folding works on Vincent because a 128-wide state feeds matrices thousands wide. A normal 7B or 70B
model has no such bottleneck, so M1 gives it nothing. For those models memory traffic sets the limit,
and the practical tools remain low-bit weights, active-expert sparsity, batching and speculative
decoding.

Strongest defensible claim: the exact folded function needs 20.6x fewer operations than the stored one,
with the same top token on all 576 tested positions in fp32. The claim covers random weights of the
same shape; the real checkpoint still has to confirm it.


Adversarial review and corrections
These corrections came from self-review during the work, grouped here into three rounds across the
five viewpoints you asked for. They changed several numbers and overturned the idea I had hoped for
most. This is self-criticism, not independent peer review.

 Round       Viewpoint          Objection                             What changed

 1           Computational      A linear lower bound for real         Bound restricted to its true scope;
             mathematician      matrices says nothing about int8      no lower bound claimed for the
                                matrices or the nonlinear network     whole model

 1           CPU hardware       Early KV estimate of 22 MB            Corrected to 3 layers, 1.6 MB per
             engineer           counted 56 expert blocks as layers    sequence

 1           CPU hardware       First kernel summed each row          Rewritten with interleaved rows;
             engineer           separately, wasting cycles            int8 on 2 threads went from 1.11
                                                                      to 0.95 ms, parity unchanged




                                                                                                     16 / 22
<PARSED TEXT FOR PAGE: 17 / 22>
 Round     Viewpoint           Objection                              What changed

 1         Independent         Folding is already in the repository   Originality claim dropped
           reviewer            and in RepVGG

 2         Inference           Good stand-in accuracy could mean      Added controls: removing the
           researcher          the task ignores the experts           experts costs 5 to 8 points, so
                                                                      they matter

 2         Inference           A small stand-in may flatter           Tested at full shape: 34 to 41%
           researcher          quadratic compilation                  error. Idea demoted from lead
                                                                      candidate to rejected

 2         Computational       The precision ladder is not exact,     Reclassified from A to B; replay
           mathematician       because its fallback reuses a low-     cost stated
                               precision cache

 2         Independent         Quadratic replacement of MLPs is       Credited
           reviewer            published

 3         Cloud architect     The cost model priced 8 vCPUs with     Cloud Run needs 4 GiB for 8
                               0.5 GB of RAM                          vCPUs and stops at 8; costs
                                                                      recalculated

 3         Cloud architect     Arm server price had used another      Corrected to about ₹714 a month
                               plan’s dollar figure

 3         CPU hardware        The test host has a 260 MB shared      Projections use a slower memory
           engineer            L3, so weights may not come from       assumption, and a small-VM test
                               RAM                                    is now a priority

 3         Independent         412x hides a wasteful baseline         Added the ideal unfolded
           reviewer                                                   baseline: 12x to 27x

Objections that still stand. No result uses the real checkpoint. Timing comes from one shared virtual
machine. The skip certificate’s saving at Vincent’s shape is calculated, not measured. My prior-work
search was short, so an earlier version of the certificate may exist.

One warning from the repository. A folded training run on the real parent was 2.88x faster but failed its
pre-registered quality rule, possibly from float32 drift over many updates. Inference makes no updates,
so that drift cannot build up in the weights. It still means parity must be proven on the real model.


Vincent engine design and roadmap
The engine is a small native library that reads a folded copy of the model, keeps the original checkpoint
untouched, and falls back to it for checking. A working prototype of the core exists and produced the
timings in this document. The margin check and fallback were tested offline and are not yet part of it.



                                                                                                        17 / 22
<PARSED TEXT FOR PAGE: 18 / 22>
Execution




 load: map folded file read-only ; verify checkpoint hash, shapes, kernel version
 step(tok, cache):
   x = embed[tok]
   for layer in 1..3:
     q, k, v = project(norm(x))       # compressed KV path, per-head norm, RoPE at position t
     cache[layer].append(k, v)
     x += out(softmax(q @ K / sqrt(32)) @ V)
     h = norm(x) ; g = softmax(router @ h)
     parallel for each expert branch p (largest first):
        a = G'[p] @ h ; b = U'[p] @ h # 16 rows at a time
        z = act(a, b) @ D'[p]
        y[thread] += g[p] * s[p] * rmsnorm(z, w[p])
     x += sum of y over threads
   return head @ norm(x)




                                                                                                18 / 22
<PARSED TEXT FOR PAGE: 19 / 22>
Kernel and memory
Part                            Design

Gate and up matrices            Stored in blocks of 16 rows, so each input value is
                                broadcast once and no slow horizontal sums are
                                needed

Down matrix                     Stored by hidden unit and accumulated into the 128
                                outputs

Precision                       bf16 or int8 in memory, widened to fp32 for
                                arithmetic. fp32 file kept for fallback

Threads                         One team per server, one output buffer per thread,
                                branches scheduled dynamically

CPU support                     AVX-512 today. AVX2 and Arm NEON versions are
                                still needed, and chosen at start-up. AMX or VNNI
                                integer arithmetic would add error, so test it
                                separately

Memory                          Weights 58 MB (bf16), KV cache 1.6 MB per
                                sequence allocated up front, scratch under 1 MB
                                per thread. Measured process peak: 95 MB

Largest remaining cost          norm_spectral experts: 37% of folded operations, all
                                in Vincent’s own bridges. They hold very few frozen
                                coefficients


Roadmap
Step      Work                                                    Gate to pass

1         Join the repository’s bridge folding to its existing    Exact greedy agreement on the real
          inference engine. No new kernel. Already tried here     checkpoint
          on random weights: 391 to 12.8 ms per token, 30x

2         Export a folded file with the checkpoint’s hash         Reload gives identical logits
          inside

3         Native kernel in fp32, then bf16                        Class A gate, then class B gate

4         AVX2 and Arm NEON kernels                               Same gates on each CPU type

5         Continuous batching, prefix cache, health checks        Same tokens at batch 1, 8 and 32
          and 0.1% replay




                                                                                                     19 / 22
<PARSED TEXT FOR PAGE: 20 / 22>
 Step     Work                                                     Gate to pass

 6        Margin guard and int8 option                             Zero accepted-but-wrong on at least
                                                                   100,000 tokens

 7        Last-layer skip certificate                              Net saving above 2% in measured
                                                                   time, or drop it

Step 1 gives most of the practical benefit for the least risk.


Decisive experiments and ranked priorities
The first experiment matters more than all the others: run folded and original side by side on the real
checkpoint. If greedy tokens differ beyond rounding, stop there.

 Rank       Experiment          Smallest decisive version                   Drop the idea if

 1          M1 parity on        50 prompts, up to 512 tokens, fp32,         Relative logit error above
            the real            original against folded                     1e-5, or a differing token with
            checkpoint                                                      a clear margin

 2          M1 speed on a       Same prompts on a 2 vCPU VM with a          Under 5x faster than the
            cheap server        small cache, 5 repeats, median and          existing engine
                                spread

 3          bf16 storage        10,000 positions plus free-running          Agreement below 99.9%
                                outputs

 4          M3 batching         Batch 1, 8, 32 with attention and output    Throughput gain under 1.5x
            end to end          head included                               in fp32

 5          M7 precision        100,000 tokens, calibration and test sets   Any accepted-but-wrong
            ladder              kept apart                                  token, or no gain over plain
                                                                            bf16

 6          M2 certificate      Certified share and time saved with the     Net time saved under 2%
                                real 9-expert layer

 7          M4 on real          Fit on 48,000 real hidden states, test on   Relative error above 10% on
            weights             other prompts                               any layer

 Closed     M5 and M6           Done here                                   Already dropped

Compare against four systems: the unmodified exact model, Vincent’s existing cached engine, the same
engine with folding switched on, and the best unfolded engine you can build, such as int8 kernels in the
style of llama.cpp or T-MAC. T-MAC reports up to 4x more throughput than llama.cpp on low-bit models.
Those systems would need a custom Vincent graph, so I have no head-to-head numbers.



                                                                                                       20 / 22
<PARSED TEXT FOR PAGE: 21 / 22>
Measure end to end: tokens per CPU-second, first-token time, p50 and p95 step time, peak memory,
bytes read from RAM using hardware counters, and energy where the host exposes it. Record the CPU
model, thread pinning, compiler flags, weight hash and seed. Run systems in alternating order so a noisy
neighbour does not favour one.


Weaknesses, open problems and sources
The engineering case is strong; the originality case is weak, and nothing here is proven on the real
checkpoint.

    •   Real weights untested. Parity and speed come from random weights with a nearly identical
        inventory. Trained weights could have larger activations or smaller margins.
    •   One test machine. A virtual 2 vCPU Xeon with a very large shared cache. A small VM may be
        several times slower.
    •   Limited originality. The main speedup is an application of known algebra. The skip certificate is
        the only candidate for novelty, and its payoff is small.
    •   Energy not measured. CPU time is the only proxy used. The virtual machine does not give a
        trustworthy power reading.
    •   Large models are modelled, not run. The 1B to 1T rows are arithmetic on assumptions.
    •   Prices move. Several providers changed prices or allowances in 2026.

Open problems. Is there an exact, cheaper form of a gated 4096-wide block with 128 inputs? Can the
certificate be made about 3x tighter, which would let it skip more experts? Can score bounds on
normalised keys skip old context exactly in models with long contexts?

Which statements are which
 Kind                                  Examples

 Proven                                Folding identity in real arithmetic, skip certificate,
                                       margin rule given a true error bound, speedup
                                       ceiling formula

 Measured here                         Parity, timings, memory, stand-in accuracy, full-
                                       shape quadratic error

 Published or in the repository        5.95% exact match, folded training results, provider
                                       prices and limits, T-MAC speedup

 Estimated                             Scenario tables, users per server, rupee costs, ideal
                                       unfolded baseline, certificate saving

 Speculative                           AMX and VNNI gains, results on future stronger
                                       checkpoints




                                                                                                       21 / 22
<PARSED TEXT FOR PAGE: 22 / 22>
Sources
    •   Repository: vincent-ai, mainly commit 2582903 on the CPU bridge-folding branch
    •   Prior methods: RepVGG, Converting MLPs into polynomials, Mailman algorithm, T-MAC,
        DeepSeek-V2 and its compressed KV cache, early exit with risk control, expert skipping in fine-
        grained MoE
    •   Providers: Cloud Run pricing, Cloud Run CPU limits, Oracle Always Free, AWS Lambda pricing,
        Cloudflare Workers limits, Hetzner price adjustment

I read the papers’ abstracts and search extracts, not every paper in full.




                                                                                                    22 / 22