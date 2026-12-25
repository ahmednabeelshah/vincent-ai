<PARSED TEXT FOR PAGE: 1 / 9>
Vincent: CPU-native training research
Dec 23, 2026 · @Haroon Siddiqui


Verdict: GPU-free works for a narrow version of Vincent
Running Vincent and training its small trainable part on CPU is realistic. Pretraining a large dense model,
or training a trillion parameters, is not realistic at ₹0.

The strongest finding is plain algebra. Vincent currently pushes every token through bridges and then
frozen bank weights. Multiplying those matrices together once per update gives the same output and
the same gradients with far less arithmetic.

 What folding saves                         Fewer multiply-adds           Status

 Forward pass                               about 20x                     Proven identity, not
                                                                          benchmarked

 Training step, 768 tokens (the repo’s      about 5x                      Proven identity, not
 benchmark batch)                                                         benchmarked

 Training step, 3,072 tokens per update     about 10x                     Proven identity, not
                                                                          benchmarked

These are arithmetic counts on the repo’s V9B-shaped test model. Real clock-time gains will be smaller
and need measuring.

Three things limit the ambition:

     •   Speed may not be the main problem. On a small stand-in model with random banks, the repo
         could not show that the banks help.
     •   On that stand-in, exact-answer accuracy stayed below 0.01 at the native training budget.
     •   Free compute has conditions. GitHub restricts hosted runners to work related to the repository’s
         software. Databricks Free Edition bars commercial use.

 #        Proposal                                       My call

 1        CPU acceleration                               Do first: folding, then BF16

 2        Alternatives to backpropagation                Reject for now

 3        Ternary and integer training                   Later

 4        Sparse gradients                               One small test

 5        Routing and selective experts                  After folding



                                                                                                        1/9
<PARSED TEXT FOR PAGE: 2 / 9>
 #       Proposal                                          My call

 6       SSD and compressed optimizer state                Not needed yet

 7       Distributed CPU learning                          Useful, mind the terms

 8       Progressive expansion                             Yes, widen the 128-number bottleneck

 9       New hypotheses                                    Test with stop rules

 10      Unified design                                    Staged plan below


Vincent today: a small core with large frozen banks
Almost all of Vincent’s size is frozen, and all of it feeds through a 128-number channel. I read the public
repository without changing it.

 Item                               Value

 Total coefficients                 617,426,443

 Frozen (stored as buffers)         543,840,384

 Parameters                         73,586,059, of which about 71.8M are bridges

 Core                               width 128, 3 layers, 4 heads, vocabulary 777

 Banks and blocks                   27 banks, 56 expansion blocks

The bridge count comes from my recount of the benchmark model’s shapes. Each bank is wrapped as
128 → bridge in → frozen weights → bridge out → 128. However large a bank is, it can only read and
write 128 numbers per token.

Two habits make this expensive. Every bank runs for every token, and every int8 weight is converted
back to FP32 on every forward pass.

The repository’s own timings used random weights, so they measure speed only:

 Measured by the repo                             Result

 Forward, 1,053 tokens, 2 / 4 threads             5.33 s / 3.03 s

 Training step, 768 tokens, FP32                  5.3 to 5.7 s, 5.5 GiB memory

 Same step, BF16                                  1.9 to 2.5 s, quality not validated

 Projected FP32 step on Databricks                about 22 s




                                                                                                         2/9
<PARSED TEXT FOR PAGE: 3 / 9>
The banks have not yet earned their cost
The repo’s ablation used a stand-in with 9 random frozen banks. Training without them cost only 0.027
accuracy, under the repo’s 0.03 bar. A different set of random banks changed it by just 0.003.

Removing banks only at test time does hurt, from 0.893 to 0.756. That shows the model depends on
them, not that they are irreplaceable. Real banks hold trained weights and may behave differently. The
repo’s test on the real banks had not run.


The arithmetic: training 73.6M is fine, a trillion is not
One dense token costs about 590M multiply-adds: 518.6M in frozen weights and 71.8M in bridges. A
training step costs about 1.25B per token.

                       C step ≈ T ( 2× 518.6 M + 3 × 71.8 M )≈ 960 billion for T = 768
At 5.5 s that is about 175 billion per second, which is a sensible rate for a 4-core runner. So the count
matches the measurement.

At that rate one runner trains about 140 tokens per second. One billion tokens would take about 83
days. These are estimates from one machine’s timing.

 1 trillion parameters              Storage for weights alone

 FP32                               4 TB

 BF16                               2 TB

 INT8                               1 TB

 Ternary (1.58 bits)                about 198 GB

 FP32 training with Adam            about 16 TB

A standard public runner has 4 vCPUs, 16 GB of memory and 14 GB of disk. A trillion is about 1,600 times
today’s Vincent.

You could claim a trillion by generating weights from random seeds. That adds no more information
than the seeds hold. It is nominal size, not intelligence, and the repo’s own policy already rejects
coefficient count as a goal.


Proposals 1 to 4: folding is the one to do first

1. CPU acceleration: fold the bridges
Status: proven algebra, not yet benchmarked on Vincent. A bank computes bridge out, frozen weights,
bridge in. Matrix multiplication can be regrouped, so the small products can be formed once.
                                               ′      ′          ′             ′
                   W out D ϕ ( G W in h )= D ϕ ( G h ),         G = G W in , D =W out D

                                                                                                            3/9
<PARSED TEXT FOR PAGE: 4 / 9>
Training keeps the original parameters. The chain rule turns the gradients for the folded matrices back
into bridge gradients.

                           ∂L         ∂L        ∂L                ∂L     ∂L ⊤
                                 =G ⊤    ′
                                           +U ⊤     ,                  =      D
                          ∂ W in      ∂G        ∂U′             ∂ W out ∂ D ′

U is the second input matrix in the gated experts. Folding covers the gated experts and the projection
slices. The 10 norm-only banks do not shrink.

    •   Savings: 590M to 28.9M multiply-adds per token. Each update also pays about 66B to fold and
        66B to unfold.
    •   Step totals: about 199B instead of 962B at 768 tokens, and 399B instead of 3,848B at 3,072. The
        ceiling is about 14x.
    •   Memory: folded matrices add about 116 MB. Plain autograd would also hold about 2 GB of
        decoded bank weights until the backward pass ends.
    •   Trade-off: none in exact arithmetic. Rounding differs, so a rare near-tie token may flip. Larger
        updates mean fewer updates per token seen.
    •   Evidence: associativity and the chain rule. I saw no sign that the repo does this yet.
    •   Test: synthetic weights against an FP64 reference. Compare logits and every gradient, then time
        the 176-task panel.
    •   Vincent fit: a second execution path. Reference weights and checkpoints stay as they are.

Cheaper number formats. The repo measured BF16 at 2.7x on the forward pass and 2 to 3x on a training
step. Top-1 agreement was 97.7% on random weights, which says nothing about quality. Its exact
inference speed-up reached 14.5x on generation and is not yet integrated. These gains overlap with
folding, so do not multiply them.

2. Alternatives to backpropagation
Status: demonstrated at small scale, weak for this job. The forward-gradient estimate is unbiased, but
its noise grows with the number of parameters.

                           g^ =( ∇ L ⋅ v ) v ,   v ∼ 𝒩 ( 0 , I ),   𝔼 [ g^ ]= ∇ L
    •   Savings: activation memory only. Compute to reach the same quality usually rises.
    •   Memory: close to a forward pass.
    •   Trade-off: one comparison study found checkpointed backpropagation up to 31.1% more
        accurate than these methods.
    •   Evidence: Mono-Forward reports matching backpropagation on simple MLPs. Forward-Forward
        still trails.
    •   Test: gradient agreement with backpropagation at equal compute, on the stand-in.
    •   Vincent fit: poor as a replacement. Evolution strategies could tune the 56 block gains, where the
        dimension is tiny.

3. Ternary and integer training
Status: demonstrated for inference, partial for training. Weights become -1, 0 or +1 times a scale, while
a finer copy usually takes the updates.

                                                                                                         4/9
<PARSED TEXT FOR PAGE: 5 / 9>
    •   Savings: BitNet b1.58 matches FP16 at equal size and tokens. Its 2B model still trained on BF16
        master weights.
    •   Memory: inference shrinks a lot. Training shrinks only if the fine copy goes, as in direct
        quantized training.
    •   Trade-off: an integer-only vision model trailed FP32 by about 3 points on CIFAR-10.
    •   Test: ternary core against FP32 core, equal steps, three seeds.
    •   Vincent fit: banks are already INT8, and ternarising them changes the model. I expect little CPU
        training gain without custom kernels.

4. Sparse gradients
Status: demonstrated, gain on CPU uncertain. meProp keeps only the largest k parts of the backward
signal.

    •   Savings: scattered sparse updates rarely beat dense CPU maths unless very sparse. Skipping the
        backward pass for easy sequences is more promising.
    •   Estimate: backward is about two thirds of a step, so skipping could give 1.3 to 2x.
    •   Memory: unchanged.
    •   Trade-off: training leans toward hard or wrong examples.
    •   Evidence: a sparse estimator for expert models reports up to 2x faster convergence.
    •   Test: held-out accuracy at equal clock time.
    •   Vincent fit: easy, since only the training loop changes.


Proposals 5 to 8: widening the core matters more than
adding banks

5. Routing and selective experts
Status: established, not yet real in Vincent. Only the best k banks run for each token.

                                  y = ∑ w i ( h ) f i ( h ),   | S ( h )| = k
                                      i∈ S(h)


    •   Savings: 3 of 27 banks could cut bank work up to 9x. After folding, the absolute gain is small.
    •   Current code: a bank is skipped only if no token in the batch uses it.
    •   Memory: unchanged.
    •   Trade-off: a few banks can take over. A dense router update helps with this.
    •   Test: per-token dispatch at k = 3, 9 and 27.
    •   Vincent fit: needs a dispatch rewrite, so do it after folding.

A related idea is lookup memory. DeepSeek’s Engram fetches learned vectors by hashing recent tokens.
At 27B parameters it beat a mixture-of-experts baseline with equal size and compute.




                                                                                                          5/9
<PARSED TEXT FOR PAGE: 6 / 9>
6. SSD training and compressed optimizer state
Status: demonstrated, not Vincent’s limit today. Ordinary Adam training needs about 16 bytes per
parameter.

    •   Savings: memory, not compute. FlashOptim needs 7 bytes; 4-bit optimizers also shrink it.
    •   Memory: Vincent’s 72M parameters need only about 1.2 GB.
    •   Trade-off: SSD is far slower than RAM, and compression adds noise.
    •   Evidence: ZeRO-Infinity passes a trillion parameters, using a large GPU server with NVMe.
    •   Test: only once a lookup table makes state large.
    •   Vincent fit: update only the touched table rows. Runner disks are small and wiped after each
        job.

7. Distributed asynchronous CPU learning
Status: demonstrated on GPUs, untested on free CPUs. Each worker takes many local steps, then
shares only the change.
                                                               K
                                                      1
                                                   (
                               θ t + 1=OuterOpt θ t ,   ∑
                                                      K k =1
                                                             ​( θ t − θ(t k ) )   )
    •   Savings: clock time, not total compute. Expect less than K times from K workers.
    •   Evidence: DiLoCo communicates 500 times less. INTELLECT-1 trained 10B parameters across
        continents.
    •   Memory: each worker holds the model plus optimizer state. An INT8 update is about 72 MB per
        round.
    •   Trade-off: quality can drop with more workers or rarer syncing.
    •   Test: 1 against 4 workers on equal tokens, then on equal clock time.
    •   Vincent fit: good technically. A standing training farm on free runners risks breaching their
        terms. Databricks Free allows 5 concurrent job tasks.

8. Progressive expansion without full retraining
Status: demonstrated elsewhere, partly built in Vincent. New parts join with a zero gain, so the old
output is preserved at the start.

                                 f new ( x )= f old ( x )+ γ g( x ),   γ0 = 0
    •   Evidence: layer stacking speeds pretraining. Progressive width growth reports up to 35% lower
        cost at double width.
    •   Proposal: widen the core from 128 to 256, copying old weights and zero-linking the new half.
        Normalisation layers need a scale correction.
    •   Savings: reuses what is already trained.
    •   Cost: folded work roughly doubles, still about 10x below today’s dense token. Bridge memory
        doubles.
    •   Trade-off: inherited weights may hold the wider model back.
    •   Test: widened against fresh 256-wide training on equal tokens.


                                                                                                       6/9
<PARSED TEXT FOR PAGE: 7 / 9>
    •   Vincent fit: strong, because every bank connects through bridges.


Proposal 9: four hypotheses worth testing, all speculative
None of these has been tested on Vincent. Each has a rule for dropping it.

H1. Train the folded matrices directly
Use the banks only to set the starting values of G', U' and D'. Then train those matrices and discard the
fold step.

    •   Saving: up to about 14x fewer multiply-adds at any batch size.
    •   Memory: about 29M folded values replace 72M bridge parameters.
    •   Risk: same starting output, but a different learning path. The bank identity is lost in the trained
        copy.
    •   Drop it if: held-out accuracy trails exact folding at equal steps, over three seeds.
    •   Fit: a separate branch of the model, with the reference kept.

H2. Sample the hidden units
A folded expert still has up to 3,072 hidden units reading only 128 numbers. Sample r of its m units and
reweight them.
                                  m
                                                 1
                                                      r
                                                       d j zj (h)
                              y =∑ d j z j( h) ≈ ∑          s   s
                                                                  ,     js ∼ p
                                 j=1             r s=1     pj       s



    •   Saving: 512 of 3,072 units means 6x less work in that expert.
    •   Memory: falls by the same ratio if the sample stays fixed.
    •   Risk: a fixed sample is biased; fresh samples add noise.
    •   Drop it if: accuracy falls by more than seed-to-seed noise.
    •   Fit: large gated experts only.

H3. Replace each layer’s banks with one small network
All banks in a layer together map 128 numbers to 128 numbers. A small network could be fitted to copy
that mapping, using as many inputs as needed.

    •   Saving: a 128 to 1,024 to 128 network costs 0.26M per layer, against about 10M folded.
    •   Memory: under 1M parameters for all three layers.
    •   Risk: copying may fail away from the inputs used for fitting.
    •   Drop it if: held-out accuracy falls on real prompts.
    •   Fit: justified if real banks turn out no better than random ones.

H4. Add lookup memory for facts and patterns
Hash recent tokens to a row in a large table, in the style of Engram. Only the touched rows are read and
updated.


                                                                                                         7/9
<PARSED TEXT FOR PAGE: 8 / 9>
    •   Saving: cost per token stays nearly flat as the table grows.
    •   Memory: table size, limited by disk and RAM.
    •   Risk: it stores patterns and does not add reasoning by itself.
    •   Drop it if: it does no better than the same number of extra bridge parameters.
    •   Fit: the stand-in model needed tens of thousands of examples to learn a letter lookup.


Proposal 10: one CPU-native design, built in gated steps
Keep the current model as the reference, and add each speed or size change only after it passes a test.




I would not promise a combined speed-up, because the gains overlap. My guess for folding is 2 to 4x real
time on today’s training step. That guess is unmeasured.



                                                                                                      8/9
<PARSED TEXT FOR PAGE: 9 / 9>
 Step    Test                                        Pass rule

 1       Fold on synthetic weights                   Outputs and gradients match; step at least 2x faster

 2       Run the existing real-bank diagnostic       Real banks beat random ones by more than noise

 3       BF16 training, three seeds                  Held-out accuracy no worse

 4       Widen the core to 256                       Better score at equal clock time

 5       One against four workers                    Same score sooner, within provider terms

 6       H1 to H4, one at a time                     Each survives its drop rule

Every step fits the ₹0 budget in principle. Nothing has been built or run, and each step needs your go-
ahead. The repo’s current policy also allows free GPU research; steps 1 to 6 do not require it.

Approve step 1 first. It is small, exact, and tells you whether the largest claim here holds.




                                                                                                          9/9