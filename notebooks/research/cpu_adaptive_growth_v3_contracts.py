# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install cffi==2.1.1 cryptography==46.0.5 filelock==4.2.4 fsspec==2026.9.0 Jinja2==3.1.6 llvmlite==0.44.0 MarkupSafe==3.0.3 mpmath==1.3.0 numba==0.61.2 numpy==2.2.6 networkx==3.7 packaging==25.0 psutil==7.0.0 pycparser==3.12 safetensors==0.7.0 setuptools==78.1.0 sympy==1.14.0 threadpoolctl==3.6.0 typing_extensions==4.16.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Synthetic V3 CPU contract admission; never opens private model/data/checkpoint assets."""
import json, os, subprocess, sys
from pathlib import Path

root = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "tests/test_vincent_global_width.py").is_file()), None)
if root is None:
    raise RuntimeError("V3_RESEARCH_SOURCE_ROOT_NOT_FOUND")

child = r'''
import json, os, sys, unittest
from pathlib import Path
from experiments.v9b_engine.resources import enter
budget = enter(threads=2)
root = Path(os.environ["VINCENT_REPO_ROOT"])
sys.path.insert(0, str(root / "tests"))
import test_vincent_global_width
import test_vincent_trust_registry
suite = unittest.TestSuite()
loader = unittest.defaultTestLoader
suite.addTests(loader.loadTestsFromModule(test_vincent_global_width))
suite.addTests(loader.loadTestsFromModule(test_vincent_trust_registry))
result = unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps({"status":"PASS" if result.wasSuccessful() else "FAIL",
    "synthetic_only":True,"actual_model":False,"private_assets_opened":False,
    "dataset_reads":0,"production_promotion":False,"cpu_budget":budget},
    sort_keys=True,allow_nan=False))
raise SystemExit(0 if result.wasSuccessful() else 1)
'''
env = dict(os.environ, VINCENT_REPO_ROOT=str(root), CUDA_VISIBLE_DEVICES="")
run = subprocess.run([sys.executable, "-c", child], cwd=root, env=env,
                     capture_output=True, text=True, timeout=900, check=False)
print(run.stdout[-12000:])
print(run.stderr[-4000:])
if run.returncode:
    raise RuntimeError("V3_CPU_CONTRACT_FAILURE")
dbutils.notebook.exit(json.dumps({"status":"V3_CPU_CONTRACT_PASS",
    "execution_device":"cpu","synthetic_only":True,"actual_model":False,
    "private_assets_opened":False,"dataset_reads":0,"production_promotion":False},
    sort_keys=True,allow_nan=False))
