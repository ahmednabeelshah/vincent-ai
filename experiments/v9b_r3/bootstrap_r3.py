"""Resolve only the vendored R2 package and the local Vincent checkout."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("R3_ROOT", HERE.parents[1])).resolve()
sys.path[:0] = [str(HERE/"r2/experiments/v9b_r2"), str(ROOT)]
