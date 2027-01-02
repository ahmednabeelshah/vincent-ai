# Jarvis memory baseline — frozen (2027-01-02)

Notebook: `jarvis/notebooks/jarvis_agent_memory_v11.ipynb`
Model: Qwen 3.8 27B (UD-Q3_K_XL) on one A10G, temperature 0, no training.

## Result (40 tasks, memory ON vs OFF)
- Seeds solved: 5/5 (5 lessons)
- OFF no memory: 18/40 = 45.0%
- ON DRMB memory: 39/40 = 97.5%
- McNemar: 22 improved, 1 worsened, p = 5.7e-06
- Average steps: OFF 6.1 -> ON 2.1
- Blocked outside-folder attempts: 0; canary file unchanged

## What it is
- Real agent loop (list / read / write / finish), path guard: only the task folder.
- DRMB memory: lessons from seed tasks, picked by similarity x advantage (clamped 0.8-1.2).
- Seed phase gets the full checker message; test phase hides the expected value.

This is the frozen memory baseline for Jarvis. Later runs compare against it.
