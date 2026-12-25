<PARSED TEXT FOR PAGE: 1 / 12>
Vincent AI: CPU-native intelligence research
proposal
Dec 23, 2026 · @Haroon Siddiqui


1. Verdict
    •   A trillion learned neural parameters is out of reach on commodity CPUs at ₹0. Even sparse
        training at an assumed 33M active weights per token takes centuries (section 5).
    •   The 544M frozen coefficients add no functions. A bank wrapped in trainable bridges can never
        compute more than a free network of the same width (section 3).
    •   Many trainable weights are inert. On the repository’s V9B-shaped test model, at least 45.6M of
        71.8M bridge weights can never change the output.
    •   The bottleneck is not yet known. The real candidates are training data, optimisation and the
        narrow 128-number state. One cheap experiment can separate the first from the rest.
    •   My strongest proposal: compile Vincent into its effective weights, train it on verified
        intermediate steps, keep knowledge in an on-disk verified memory, and grow only when a test
        shows capacity has run out.

Nothing here is a demonstrated intelligence gain. I ran no job on Vincent and changed nothing in the
repository. The identities were checked on small random matrices in my own sandbox.


2. What Vincent is today
Structure. 617,426,443 coefficients: 73,586,059 trainable and 543,840,384 frozen, in 27 peer banks and
56 expansion blocks. A small transformer core (128-number state, 3 layers) passes each token through
an input bridge, the frozen weights and an output bridge.

Measured on the real model (cumulative CPU chain, control arm, seed 0, 64 unseen programs, teacher-
forced):

 Measure                           Step 0        Step 250     Step 500

 Examples seen                     0             1,000        2,000

 Content token accuracy            0.005         0.370        0.439

 Derived number accuracy           not listed    0.116        0.267

 Copied number accuracy            not listed    0.275        0.286

 Fully correct answers             not listed    0.000        0.004

 Letter choice (chance 0.25)       0.258         0.250        0.250


                                                                                                       1 / 12
<PARSED TEXT FOR PAGE: 2 / 12>
An earlier pilot found 0.761 teacher-forced token accuracy, against 0.7606 from a format-only baseline.

Speed. Bridge folding, built and timed in the repository today, ran 3.03 times faster at batch 4 and 7.31
times at batch 16 in the parity run on the real parent. A 250-step folded segment ran 2.88 times faster
but missed its pre-registered match tolerance; the noise-floor run that would explain this had no result
when I looked. My earlier report said folding was not benchmarked. That is now out of date.

Already tried on a tiny stand-in model (2 seeds). Accepted: verified scratchpad, replay for retention,
more training steps. Rejected: looped depth (lost to a compute-matched control), failure mining, staged
curriculum, place-value embedding. Random stand-in banks were not shown to be useful; the real-bank
version of that test has not run.

Why capacity has not become reasoning. Three things are established or measured: the frozen weights
add no functions, the model has seen only a few thousand examples, and it cannot yet copy or choose a
letter reliably. Which of data, optimisation or architecture dominates is open.


3. Three results that shape the design

Result A: frozen banks never add functions
A gated block with input bridge X computes:

                      y = D ′ ϕ(G ′ x , U ′ x ),   G ′ = GX , U ′ = UX , D ′ =W out D
Stack H = [G; U], of size 2m by n, where n is the frozen input width. The bank can only reach matrices
[G’; U’] of the form HX. A free network can use any matrices. So the wrapped bank is always a subset of
the free network. They are equal when H has rank 2m and D has rank m, which needs 2m ≤ n.

 Bank type (test-model shapes)          2m vs n           Effect of the frozen weights

 Base gated, MiniMax, GLM               2m ≤ n            No restriction and no addition

 Matrix projection, norm-only           m≤n               No restriction and no addition

 Kimi gated                             6144 > 3584       Restricts the network

 Linear slices                          no activation     Collapses to one 128 by 128 matrix each

The 40 slices hold 32.0M frozen and 32.7M bridge numbers to express at most 0.66M.

Corollary: the only donor channel. Under plain gradient descent on X, with H’ = HX:

                                       H ′ ← H ′ − η ( H H T ) ∇H L
                                                                  ′




The donor affects training only through HHᵀ, the same term for D, and the starting features HX₀.
Replacing H with HQ, for any rotation Q, changes nothing. Adam does not obey this exactly.




                                                                                                      2 / 12
<PARSED TEXT FOR PAGE: 3 / 12>
Result B: most bridge freedom is inert
The gradient on X is Hᵀ times the gradient on H’, so it lies in the row space of H. Any part of X outside
that space never affects the output. On the test-model shapes the bridges have at most 26.2M effective
degrees of freedom out of 71.8M numbers.

Result C: data and compute bound the learned size
Language models stored about 2 bits of knowledge per parameter in controlled tests, so filling P
parameters needs on the order of 2P bits of new information. The compute-optimal ratio for dense
models is about 20 tokens per parameter. At 3 multiply-adds per active weight per token, training costs:

                                  dense ≈ 60 P 2 ,      sparse ≈ 60 PA
Sparsity cuts the work per token. It does not cut the number of tokens needed.

The shapes above come from the repository’s synthetic test model. It matches 518.6M of the 543.8M
frozen coefficients, so the real shapes should be read once before relying on the exact counts.


4. Six hypotheses, each challenged

H1. Compiled bank algebra
    •   Mechanism: train G’, U’, D’ directly and drop the inert directions. For Kimi blocks, factor H = QR
        and train Y = RX, with G’ and U’ as the matching rows of QY.
    •   Why it might help: more training steps per CPU hour.
    •   Prior work: this is structural re-parameterisation, as in RepVGG. The repository already folds,
        but still stores and updates the bridges.
    •   Cost: tens of millions of multiply-adds per token instead of about 590M. Adam state falls from
        about 1.2 GB to under 0.5 GB.
    •   Fit: originals stay archived. The compiled model is a new candidate, never a replacement.
    •   Limit and failure mode: no gain per example. Adam on compiled weights follows a different
        path and may learn worse.
    •   Test: same data and steps, 2 seeds. Accept if content accuracy is not more than 0.01 below
        baseline, beyond the noise floor, and steps are 1.5 times faster.
    •   Reviewer verdict: survives as engineering. It is not new intelligence.

H2. Spectrum-matched donor test
    •   Mechanism: by Result A, donor knowledge can only act through HHᵀ. Compare the real H
        against the same singular values with random neuron directions, and against a free compiled
        block with matched starting variance.
    •   Why it matters: it decides whether the 544M frozen numbers deserve any compute.
    •   Difference from prior work: a standard causal control. I claim no method novelty. It has not
        been run here on real banks.




                                                                                                       3 / 12
<PARSED TEXT FOR PAGE: 4 / 12>
  •   Cost: 3 arms, 2 seeds, 500 steps each, about 6 hours at the measured 7.4 seconds per folded
      step.
  •   Limit: a null result only rules out this wiring. Donor neurons expect the donor’s input space,
      which Vincent’s 128 numbers do not supply. Neuron order and basis are arbitrary across
      models, the problem Git Re-Basin addresses for matched networks.
  •   Accept donor value if: real beats both controls by 0.03 content accuracy on both seeds. I predict
      it will not.
  •   Reviewer verdict: run early. It can remove most of the bank complexity.

H3. Step cell with supervised state and verified halting
                                                                                               T
                 s t + 1=f θ ( s t , x ),   stop when h( s t )= 1 ,   P( correct )≈ ( 1− ε )
  •   Mechanism: learn one small step, train it on every intermediate state, and let code or a learned
      head decide when to stop. The formula assumes independent errors ε over T steps.
  •   Why it might help: a step over a small state needs far fewer examples than input to answer.
      Compute grows with task length.
  •   Prior work: recursion for neural programs, Universal Transformers with adaptive steps, and Tiny
      Recursive Models, which reported 45% on ARC-AGI-1 with 7M parameters. The repository’s digit
      cell is already a small example.
  •   Versus the rejected loop: looped depth lost. This differs only if intermediate states are
      supervised. Without that it is the same idea and should stay rejected.
  •   Cost: a digit cell of about 80 thousand weights needs about 80 thousand multiply-adds per step.
  •   Counterexamples: open language and fact recall have no small verified state.
  •   Test: train on lengths 1 to 4, test on 5 to 16. Accept if exact accuracy is at least 0.9 at twice the
      training length and beats a scratchpad model at equal compute by 0.05.
  •   Reviewer verdict: survives for formal domains only. It is not general reasoning.

H4. Verified memory on disk
                                                                              c
                                 p =(1 − λ c ) p net + λ c p mem ,    λc =
                                                                             c+κ
  •   Mechanism: hash context features to a stored value and count c. Only results a verifier accepted
      are written.
  •   Why it might help: one write per fact, no gradient, no forgetting of earlier entries.
  •   Prior work: Infini-gram serves n-gram counts over trillions of tokens on disk. Engram puts
      lookup memory inside a transformer. Only the verifier gate is specific here.
  •   Cost: about one disk read per lookup; storage grows linearly. It sits outside Vincent’s weights.
  •   Limits: hash collisions, and no composition. A product it has not stored stays unknown.
  •   Test: recall at least 0.99 on stored items, with no more than 0.01 loss on unrelated tasks.
  •   Reviewer verdict: survives as a knowledge store. Rejected as a source of reasoning. Entries are
      not neural parameters.




                                                                                                      4 / 12
<PARSED TEXT FOR PAGE: 5 / 12>
H5. Sample, verify, learn
                                                                            k
                             P( at least one accepted in k )= 1− ( 1− p )
  •    Mechanism: sample k answers, keep those the verifier accepts, train on them.
  •    Why it might help: it makes training signal where answers can be checked but worked solutions
       do not exist.
  •    Prior work: STaR, whose authors note the starting model must already beat chance. The
       repository saw 0.23 rise to 0.875 with a similar loop on a 0.29M model.
  •    Cost: k forward passes per problem.
  •    Failure mode: Vincent’s exact accuracy is near zero, so almost nothing is accepted today. With p
       = 0.02 and k = 64 the chance of one success is 0.73.
  •    Test: after p reaches 0.02 on an easy family, compare with the same token budget of generated
       data. Accept at plus 0.03 exact accuracy on 2 seeds.
  •    Reviewer verdict: deferred. Where a generator already gives correct traces, it adds little.

H6. Closed-form readout
                                          −1
                            W = ( C + λI ) B ,    C = ∑ φ φT , B = ∑ φ y T
  •    Mechanism: solve the last linear layer exactly from running sums. Sums do not depend on
       order, so this layer cannot forget.
  •    Prior work: ACIL shows the same equivalence with joint training.
  •    Cost: with 128 features and 777 tokens the statistics are tiny.
  •    Limit: it cannot learn new features, and least squares is not the usual training loss.
  •    Test: refit the head at existing checkpoints and compare held-out accuracy. If a refit helps a lot,
       the head was the weak part; if not, look at the features.
  •    Reviewer verdict: keep as a cheap diagnostic, not as a learning system.

Rejected outright
Idea                                                 Why it fails

Generate a trillion weights from a seed              Information is only what the seed and training
                                                     hold

Add more frozen banks to gain capacity               Result A

Forward gradients for tens of millions of weights    Variance grows with parameter count

Loop hidden layers with no new supervision           Lost in the repository’s compute-matched test

Dense trillion weights in 32 GB                      1T weights need 250 GB even at 2 bits

Average or add donor weights together                No shared neuron basis, so sums have no defined
                                                     meaning




                                                                                                       5 / 12
<PARSED TEXT FOR PAGE: 6 / 12>
5. Scaling from 617M to 1T
Every number in these tables is an estimate or a floor computed from stated assumptions. None is
measured.

Assumptions: memory 40 GB/s, SSD 3 GB/s, 100 billion int8 multiply-adds per second, 65 W, 75% of
RAM usable, 16 bytes per parameter for Adam training state, 20 tokens per parameter.

Storage and memory
 Parameters     int8 weights      2-bit weights    Dense training state        int8 inference fits in

 617M           0.62 GB           0.15 GB          9.9 GB                      8, 16, 32 GB

 1B             1 GB              0.25 GB          16 GB                       8, 16, 32 GB

 10B            10 GB             2.5 GB           160 GB                      16, 32 GB

 100B           100 GB            25 GB            1.6 TB                      SSD only

 1T             1 TB              250 GB           16 TB                       SSD only

Dense training in RAM stops at about 375M parameters on 8 GB, 750M on 16 GB and 1.5B on 32 GB.

Work, time and energy
Dense rows read every weight once per token. Sparse training assumes 33M active weights, about
Vincent’s folded size.

 Parameters     Dense             Dense           Dense        Dense training time     Sparse training
                multiply-adds     latency per     energy per                           time
                and bytes per     token           token
                token

 617M           617M              15 ms           1J           7 years                 0.4 years

 1B             1B                25 ms           1.6 J        19 years                0.6 years

 10B            10B               0.25 s          16 J         1,900 years             6 years

 100B           100B              33 s            2 kJ         190,000 years           63 years

 1T             1T                333 s           22 kJ        19 million years        630 years

A sparse step with 33M active weights has a floor near 1 ms and 0.05 J when those weights are already
in RAM.




                                                                                                        6 / 12
<PARSED TEXT FOR PAGE: 7 / 12>
What this rules out
At 1T, even one token per parameter instead of twenty still takes about 31 years of sparse training. No
routing or quantisation choice closes that gap on one commodity CPU. Training many free machines in
parallel would need reliable, sustained capacity that free tiers do not promise.

Closest achievable: a learned core sized to the data you can actually generate or collect (millions to
about 100M weights), plus a disk memory that can hold around 10 billion verified entries in 100 GB at 8
bytes each. Report the two numbers separately.


6. The unified design: a verified-step learner
The idea is to learn little and learn it exactly. Neural weights hold skills, disk holds facts, and a verifier
decides what counts as training signal.




                                                                                                             7 / 12
<PARSED TEXT FOR PAGE: 8 / 12>
Part                 Job                                                  Source

Archived originals   Checkpoints and banks, read-only and hashed          Constraint

Compiled core        Same function as Vincent at a fraction of the cost   H1, Results A and B




                                                                                                8 / 12
<PARSED TEXT FOR PAGE: 9 / 12>
Part                     Job                                                 Source

Step loop and halt       Spend compute in proportion to task length          H3

Verified memory          Keep facts without retraining                       H4

Sample and verify        Self-correction once success is above the floor     H5

Readout refit            Diagnose the head                                   H6

Donor gate               Use bank Gram matrices only if they beat controls   H2

Growth gate              Add a block only on evidence                        Zero-gain blocks


Algorithm

 originals = load_read_only(checkpoints); record_hashes(originals)
 core = compile(originals)          # new candidate, H1

 for task in verified_generator:
   s = encode(task); loss = 0
   for t in 1..T_max:
      recall = memory.lookup(key(s))         # H4
      s = core.step(s, recall)        # H3
      if task.trace: loss += cross_entropy(s, task.trace[t])
      if halt(s): break
   y = readout(s); loss += answer_loss(y, task)
   if verify(task, y): memory.write(key(task), y)
   elif no task.trace and p_hat >= 0.02:
      loss += train_on(accepted(sample(k))) # H5
   update(core, loss)

 every N tasks:
   compare(refit_readout(), current_readout) # H6
   if heldout_gain(2 * data) < 0.01 and train_acc < target:
      add_block(gain = 0)            # exact at insertion


Why it could work
   •   More signal per example. A task with T checked steps gives T supervised states, where answer-
       only training gives one.
   •   Compute follows difficulty. Cost is T times the step cost, and the halt decides T.
   •   No forgetting where it is easy to guarantee. Memory entries and the closed-form head are
       order-independent. The neural core still needs replay, which the repository found helps.
   •   Safe growth. A block with zero gain changes nothing until training moves it.
   •   Knowledge integration. Verified facts go to memory. Donor weights enter only if H2 passes.



                                                                                                 9 / 12
<PARSED TEXT FOR PAGE: 10 / 12>
No theorem says this combination raises reasoning ability. It is an integration hypothesis, and each part
must pass its own test before being joined.


7. Experimental roadmap
These are proposals for you to run or reject. I submitted nothing. Each run should use a frozen copy of
the parent so the current research chain is not disturbed. Time estimates use the measured 7.4 seconds
per folded step at batch 4.

 Order    Experiment                     What it decides          Pass rule                  Rough
                                                                                             compute

 1        Copy-only task on Vincent      Can it learn the most    At least 0.9 exact on      About 1
                                         basic operation?         held-out strings           hour

 2        Small dense control (1 to      Is Vincent’s wiring a    Control ahead by 0.03      About 2
          3M weights), same data         handicap?                on 2 seeds means yes       hours
          and CPU time

 3        Data doubling: 2,000,          Is it short of data?     Gain of 0.03 per           About 4
          4,000, 8,000 examples                                   doubling means yes         hours per
                                                                                             seed

 4        Closed-form head refit         Head or features?        Refit beats current head   Minutes
          (H6)

 5        Donor test (H2)                Do banks matter?         Real beats both controls   About 6
                                                                  by 0.03                    hours

 6        Compiled training (H1)         Can the cost be cut      Within 0.01 and 1.5        About 4
                                         safely?                  times faster               hours

 7        Step cell, length              Does supervised          0.9 exact at twice the     Hours
          generalisation (H3)            recurrence reason        training length
                                         further?

 8        Verified memory (H4),          Knowledge and self-      Rules in section 4         Only after
          then sample and verify         correction                                          exact
          (H5)                                                                               accuracy
                                                                                             reaches 0.02

Stop rules. If experiment 2 shows the wiring is a handicap, stop optimising the 617M path and keep it as
an archive. If experiments 1 to 3 all fail, the problem is in the training objective or tokenisation, and no
architecture work should follow until it is found.




                                                                                                       10 / 12
<PARSED TEXT FOR PAGE: 11 / 12>
8. Self-review

Weakest assumptions
    1. Step supervision helps only where a generator can write the steps. It may not transfer to
       language at all.
    2. A compiled core may learn worse than the bridged one, because Result A’s equivalence does not
       cover the Adam path.
    3. Data may not be the limit.
    4. The hardware figures in section 5 are assumed, not measured on your runners.

Trying to break the central idea
The idea is that verified step signal and a compact learner will beat stored coefficients. The strongest
evidence against the easy version of it:

    •     Copy accuracy barely moved between steps 250 and 500 (0.275 to 0.286; the other arm went
          0.262 to 0.260) while derived-number accuracy rose. Copying should be easy, so something
          besides data may be blocking it.
    •     Letter choice stayed at chance.
    •     On the stand-in, a larger batch with a higher learning rate gained 0.076 at equal projected CPU
          time, so optimisation matters too.
    •     A naive recurrence already failed.

So I do not claim that data is the bottleneck. Experiments 1 to 3 come first because they can disprove it.

Against competing designs
 Design                            Strength                           Gap here

 Plain small transformer           Simplest, strongest baseline,      No memory or checking
                                   may win

 Mixture of experts                Low active compute                 Needs as much data; frozen experts
                                                                      add nothing here

 Tiny recursive models             Strong on puzzles with tiny size   Not shown for general language

 Lookup memory (Engram,            Cheap knowledge                    Does not compose
 Infini-gram)


What I removed or weakened
    •     A claim that a whole layer’s features can always be compressed. It is not true in general.
    •     Growth as a separate hypothesis. It is already on the repository’s roadmap.
    •     Any multiplication of separate speed gains into one large factor.




                                                                                                       11 / 12
<PARSED TEXT FOR PAGE: 12 / 12>
What was checked, and what was not
Checked on random matrices of 8 to 40 dimensions: folded equals wrapped; wide inputs reach any
target; a narrow input left a 0.54 relative residual; the gradient has no null-space part; the gradient-
descent identity and rotation invariance hold; the closed-form fit ignores data order. Section 5 was
computed by script.

Not checked: real bank shapes, any run on the real model, the private checkpoint repository, and the
full text of the cited papers, which I checked through search excerpts.

Originality: Results A and B are elementary linear algebra. The contribution is using them to decide what
to stop computing and what to test. I claim no breakthrough and no measured intelligence gain.




                                                                                                           12 / 12