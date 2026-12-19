"""Lossless streaming inference research harness for Qwen3-Coder-480B-A35B-Instruct.

Reads original BF16 tensors by HTTP byte range from a pinned Hugging Face revision and
executes the native Qwen3-MoE forward pass layer by layer under bounded RAM.
"""

MODEL_REPO = "Qwen/Qwen3-Coder-480B-A35B-Instruct"
# Official revision observed on 2026-12-19 (HF API sha and x-repo-commit header agree).
PINNED_REVISION = "9d90cf8fca1bf7b7acca42d3fc9ae694a2194069"
EXPECTED_TOTAL_SIZE = 960309750784
EXPECTED_TENSORS = 30321
EXPECTED_SHARDS = 241
