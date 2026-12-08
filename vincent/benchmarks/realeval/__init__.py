"""Real-model evaluation harness (``python -m vincent.benchmarks.realeval``). See harness.py / suites.py."""
from .harness import Budget, BudgetExceeded, ConfigError, ModelSpec, build_plan, load_models, record, run  # noqa: F401
