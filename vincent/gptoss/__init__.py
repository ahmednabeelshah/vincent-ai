"""GPT-OSS-20B engineering package.

CPU-side architecture support, fine-tuning adapters, routing diagnostics, memory
profiles, readiness receipts and training pipeline for the pinned GPT-OSS-20B
checkpoint (see ``configs/gptoss/gpt_oss_20b/PROVENANCE.json``).

Nothing in this package runs on a GPU or downloads weights by itself. Numbers it
reports about the full model are analytic (from the pinned config) or measured on
small models built from the same architecture; neither is a GPU result.
"""

PINNED_REPO = "openai/gpt-oss-20b"
PINNED_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
