"""GPU planning: memory/throughput estimates, plan recommender, CPU calibration. Estimates only; nothing here was measured on a GPU."""
from .hw import GPU, GPUS, flash_attention_support
from .model import Plan, ALL_SPECS, train_memory, train_time, infer_estimate
from .recommend import recommend, enumerate_plans
