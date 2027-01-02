"""Collaborative learning among peer models (ws_collab): online ensemble distillation (DML variants, KDCL, ONE),
bidirectional large<->small KD, specialist->generalist distillation, FedAvg-style trunk sharing, gradient surgery /
consensus, and iterative cross-verified error correction. See docs/research/ws_collab.md for the maths and results."""
from . import common, correction, gradients, online, specialists, stats

__all__ = ["common", "correction", "gradients", "online", "specialists", "stats"]
