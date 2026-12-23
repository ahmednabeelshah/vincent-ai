"""The low memory exact training step with bridge folding: one fold per optimizer step, the same micro batch accumulation, objective, trainable
scope and optimizer as LowMemTrainer, then one unfold that turns the folded gradients into bridge gradients before clipping and AdamW."""
from __future__ import annotations

from typing import Optional

import torch

from vincent.neural_fusion.bridge_fold import BridgeFolder

from . import lowmem as LM


class FoldedTrainer(LM.LowMemTrainer):
    def __init__(self, model, enc, *, compute_dtype: Optional[torch.dtype] = None, activation_checkpoint: bool = False, **kw):
        super().__init__(model, enc, branch_mode="off", **kw)
        self.folder = BridgeFolder(model, compute_dtype=compute_dtype, activation_checkpoint=activation_checkpoint)

    def _backward(self, tasks, rots) -> float:
        total = super()._backward(tasks, rots)
        self.folder.unfold()
        return total

    def close(self) -> None:
        """Restore the dense forwards, for evaluation on the reference path or checkpoint export."""
        self.folder.close()
