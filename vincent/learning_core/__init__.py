"""Vincent learning core: verified tasks, digit-atomic encoding, native architecture variants,
curriculum, self-correction, retention and an autonomous accept/reject research cycle.

Everything here is CPU only, deterministic given a seed, and needs no external model or verifier.
Original checkpoints are never modified: candidates are separate files and promotion needs a
measured, repeated improvement against the unchanged reference.
"""
