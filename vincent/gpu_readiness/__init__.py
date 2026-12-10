"""Hardware-aware execution for the locked Qwen3-32B rank-64 QLoRA recipe on NVIDIA A10G and RTX PRO 6000 Blackwell.

  hardware   detect and classify the GPU from runtime facts (nothing about the SKU, VRAM or driver is assumed)
  profiles   hardware profiles (A10G V7, RTX conservative, RTX optimized), recipe invariants, profile selection
  resident   GPU-resident placement runtime for the RTX optimized profile (same numerics as the A10G path)
  gates      the 15-gate staged GPU validation workflow, stop-at-first-failure, GPU gates need authorization
  receipts   tamper-evident stress receipts that gate optimized placement and full training

Nothing in this package starts GPU work by itself. CPU tests cover every decision path with injected facts.
"""
