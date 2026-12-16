# Databricks notebook source
"""Actual V9B CPU diagnostic; report bounded stage codes even on failure."""
import json, os, sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
stage = 'SOURCE_ROOT'

def progress(name):
    global stage
    stage = name
    print('V9B_CPU_STAGE', name, flush=True)

try:
    root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'experiments/v9b_r3/frozen_parent_diagnostic.py').is_file() and (p / 'vincent/neural_fusion/expanded_fusion.py').is_file()), None)
    if root is None:
        raise FileNotFoundError('Pinned repository root missing')
    sys.path.insert(0, str(root))
    progress('TORCH_IMPORT')
    import torch
    progress('CPU_DEVICE')
    if torch.cuda.is_available():
        raise RuntimeError('CPU-only execution required')
    progress('DIAGNOSTIC_IMPORT')
    from experiments.v9b_r3.frozen_parent_diagnostic import run, answer_span
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    progress('TOKENIZER_CONTRACT')
    tok = VincentNeutralTokenizer([])
    ids, prefix = answer_span(tok, 'Boundary check', 'ANSWER: -1.25', 512)
    assert tok.decode(ids[prefix:-1]) == 'ANSWER: -1.25'
    result = run(device='cpu', threads=2, max_seconds=14400, progress=progress)
    progress('RESULT_VALIDATION')
    if result.get('execution_device') != 'cpu' or result.get('optimizer_steps') != 0 or result.get('checkpoint_readback') is not True:
        raise RuntimeError('Invalid CPU diagnostic evidence')
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
except Exception as exc:
    allowed = {'ModuleNotFoundError', 'ImportError', 'FileNotFoundError', 'PermissionError', 'MemoryError', 'OSError', 'RuntimeError', 'ValueError', 'TypeError', 'AttributeError', 'NameError', 'AssertionError', 'KeyError', 'IndexError', 'StopIteration'}
    kind = type(exc).__name__
    kind = kind if kind in allowed else 'OtherError'
    payload = json.dumps({'status': 'V9B_CPU_FAILED_' + stage + '_' + kind, 'execution_device': 'cpu', 'promotion_allowed': False, 'quality_claim_allowed': False}, sort_keys=True)
dbutils.notebook.exit(payload)
