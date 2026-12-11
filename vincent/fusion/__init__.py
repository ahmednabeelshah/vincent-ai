"""Vincent Fusion: neural integration of heterogeneous decoder LMs into one network.

Not output routing and not ensembling: the fused model is a single ``nn.Module`` with a
single state dict, in which one model's residual stream reads the other's hidden states
(bridges), its MoE layers gain the other's MLP blocks as experts (transplantation), or its
stack runs the other's decoder blocks (interleaving), all behind learned projections and
zero-initialised gates, trained jointly.

Modules:
    adapters     ModelAdapter interface + registry (qwen3, gpt_oss, llama, mistral built in)
    tokenization tokenizers with character offsets; causal cross-tokenizer alignment
    compat       compatibility analyzer; refuses weight-space merging across architectures;
                 permutation alignment for compatible pairs
    alignment    paired hidden states, CKA, linear/MLP projections, monotone layer matching
    modules      FusionSpec + FusedModel (bridge / expert transplant / layer interleave)
    joint        joint training with gradient-conflict, PCGrad, interference monitoring
    checkpoint   unified save/load with a self-hashing manifest
    tasks        synthetic capabilities and tiny source models for CPU prototypes
    experiments  controlled CPU experiments -> docs/gptoss/results/fusion_cpu_experiments.json

All measurements produced here are small-scale CPU results, not full-scale or GPU results.
"""
from vincent.fusion.adapters import (AdapterError, FusionMember, HFDecoderAdapter, ModelAdapter, get_adapter,
                                     register_adapter, registered_families, unregister_adapter)
from vincent.fusion.compat import (CompatReport, IncompatibleMergeError, analyze_compatibility, average_state_dicts,
                                   merge_members, task_arithmetic)
from vincent.fusion.modules import (BridgeSpec, FusedModel, FusionSpec, FusionSpecError, InterleaveSpec,
                                    ProjectionDimError, TransplantSpec)

__all__ = [
    "AdapterError", "FusionMember", "HFDecoderAdapter", "ModelAdapter", "get_adapter", "register_adapter",
    "registered_families", "unregister_adapter", "CompatReport", "IncompatibleMergeError", "analyze_compatibility",
    "average_state_dicts", "merge_members", "task_arithmetic", "BridgeSpec", "FusedModel", "FusionSpec",
    "FusionSpecError", "InterleaveSpec", "ProjectionDimError", "TransplantSpec",
]
