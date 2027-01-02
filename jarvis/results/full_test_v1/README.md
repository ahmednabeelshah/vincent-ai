# Jarvis full test v1 (2027-01-02)

Notebook: `jarvis/notebooks/jarvis_full_test_v1.ipynb`
Model: Qwen 3.8 27B (UD-Q3_K_XL) on one A10G, temperature 0, no training.

## Results
- Seeds: 5/5 (5 lessons)
- Single-file (40 tasks): OFF 18/40 = 45.0% -> ON 38/40 = 95.0%
  McNemar: 22 improved, 2 worsened, p = 3.588e-05; steps OFF 6.3 -> ON 2.3
- Multi-file (20 tasks, helpers.py + answer.py): OFF 17/20 = 85% -> ON 20/20 = 100%
- Blocked outside-folder attempts: 0; canary file unchanged
- 27 failed runs saved to qlora_failures.jsonl (on Databricks: /Volumes/workspace/default/vincent_checkpoints/jarvis_full_test_v1/)

Baseline frozen: jarvis_agent_memory_v11.ipynb (single-file test).
