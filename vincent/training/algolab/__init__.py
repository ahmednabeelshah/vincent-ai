"""Algorithm lab: preference optimisation (DPO/IPO/ORPO/KTO/SimPO), RL (PPO with a learned value head, GRPO, RLOO,
REINFORCE, all with verifiable rewards = RLVR), rejection-sampling fine-tuning, online vs offline distillation,
curriculum, self-play, continual learning (EWC / replay / LoRA-per-task), active learning and a contrastive (InfoNCE)
auxiliary objective.

Every objective is a pure function in `losses` with its equation in the docstring; the other modules wire those losses
into small, deterministic CPU training loops on the verifiable arithmetic tasks of `vincent.training.tasks`.
Built on (and never modifies) `vincent.training.algos` / `tinylm` / `lora` / `curriculum`.
Results and verdicts: docs/research/ws_algolab.md.
"""
from . import losses, stats  # noqa: F401
