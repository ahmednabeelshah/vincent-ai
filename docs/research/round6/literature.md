# Round 6 research evidence

These are mechanisms worth testing. None of the cited studies evaluated Vincent. The [protocol](protocol.md) separates observations on V9B from tests on reduced fixtures.

## Why a bank can contain trained weights and still be unhelpful

[Git Re-Basin](https://arxiv.org/abs/2209.04836) aligns hidden-unit permutations before merging compatible networks. Its experiments include independently trained ResNets. A shared dimension alone does not establish that a state-space block, a feed-forward expert and a latent attention block use corresponding features. Averaging their weights has no comparable justification here.

[Revisiting Model Stitching](https://arxiv.org/abs/2106.07682) studies whether a small learned connector between frozen networks preserves behavior. [How not to Stitch Representations](https://arxiv.org/abs/2412.11299) shows that task-trained connectors can create out-of-distribution activations and misleading similarity. For Vincent, compare effective norms, rank, fixed-foil margins and free generation. A readout can succeed by solving the task itself. Before adding a learned connector, compare it with a fixed identity and a permuted source of the same size on unseen compositions.

[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) transfers distributions from trained teachers. [Causal Distillation for Language Models](https://aclanthology.org/2022.naacl-main.318/) instead also trains students to match the effects of interventions. Vincent has no demonstrated strong external teacher on these tasks. Round 6 uses a detached within-model alternative only when omission improves both target likelihood and margin. This is an auxiliary self-distillation experiment. It cannot establish that a particular imported model donated a reasoning algorithm. A stronger test would swap contexts across matched and shuffled examples while holding the gold labels and training budget fixed.

## Interference and continual learning

[Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782) projects conflicting gradients and reports benefits on several multitask problems. [A-GEM](https://arxiv.org/abs/1812.00420) trades individual constraints for a replay-based reference and measures acquisition speed. Neither an aggregate replay constraint nor an instantaneous cosine guarantees preservation of a particular answer. The [2026 Adam interference preprint](https://arxiv.org/abs/2604.22407) reports that upstream modifications can underperform on an overlapping continual language-model stream. Its adaptive moment method differs from this experiment. Here the guard measures the actual AdamW displacement, including weight decay, against the replay gradient for each parameter group. It keeps the optimizer moments unchanged. Curvature, momentum and a small replay sample can still cause forgetting. Check the old cases again and reject any observed loss.

[LoRA](https://arxiv.org/abs/2106.09685) reduces trainable storage by fitting low-rank updates around frozen weights. Prior Vincent low-rank refinement failed on development loss. The head ablation isolates the gradient destination of a single extra loss without adding adapters. Base CE continues to train the native student. Revisit parameter-efficient updates only after measuring a location where a restricted update changes held-out decisions.

## Routing and adaptive computation

[Switch Transformers](https://arxiv.org/abs/2101.03961) reduces expert traffic with sparse routing, and [Soft MoE](https://arxiv.org/abs/2308.00951) mixes tokens into expert slots, with strong vision results. Vincent uses three dense layers. Sparse routing would change the control, and token mixing needs an explicit causal mask. Keep the original forward, measure omissions without renormalization, and rotate which bank receives supervised credit regardless of its probability. Interpret a low gate and a helpful causal effect together as a reason for another controlled test.

[Mixture-of-Depths](https://arxiv.org/abs/2404.02258) allocates limited computation to selected token positions. Skipping layers could alter Vincent's outputs or future-token dependencies. The current budget applies to diagnostic probes, batch sizing and experimental stages. Conditional skipping of the inference graph remains outside the tested paths.

## Falsification

A loss decrease with unchanged greedy decisions rejects the learning claim. A gain on repeated templates that disappears on new operands rejects the transfer claim. A gain from a larger training or teacher budget is not attributable to the intervention. A router weight change alone does not demonstrate contribution. An exact token match with different logits establishes only the measured discrete agreement. The screened variants and all negative results stay in the research history.
