"""Matched CPU learning control for the native architecture (tokenization, head, objective, interference, gradients, fusion).

Everything here runs on CPU, never touches a checkpoint on disk, and every architectural mechanism is an exact no-op at
initialization so a candidate starts bitwise equal to its unmodified parent and only departs through training.
"""
