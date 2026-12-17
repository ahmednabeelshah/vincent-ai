"""One fixed experiment per separately reviewed research-cpu-v1 source."""
import json
import os
import resource
import time
from pathlib import Path

VOLUME = Path("/Volumes/workspace/default/vincent_checkpoints")


def run(root, experiment):
    from experiments.v9b_round5.scope import require_fixture_scope
    require_fixture_scope(False)
    if "GITHUB_ACTIONS" in os.environ or "DATABRICKS_RUNTIME_VERSION" not in os.environ and not VOLUME.is_dir():
        raise PermissionError("private executor required")
    started = time.monotonic()
    def guard():
        if time.monotonic() - started > 2400:
            raise TimeoutError("private CPU bound")
    stage = "bootstrap"
    metrics = dict(promotion_allowed=False, optimized_default=False)
    try:
        from experiments.v9b_r3.cpu_runtime import preflight, available_threads
        threads = available_threads(4)
        os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                          NUMBA_THREADING_LAYER="workqueue", OPENBLAS_NUM_THREADS="1",
                          CUDA_VISIBLE_DEVICES="", OMP_MAX_ACTIVE_LEVELS="1")
        preflight()
        import torch, numba, numpy, llvmlite, safetensors, packaging
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        numba.set_num_threads(threads)
        if (torch.__version__.split("+")[0], numpy.__version__, numba.__version__,
                llvmlite.__version__, safetensors.__version__, packaging.__version__) != (
                "2.11.0","2.2.6","0.61.2","0.44.0","0.7.0","25.0") or torch.version.hip is not None:
            raise ValueError("CPU dependency drift")
        from bridge.private_v9b_bundle import inventory, PARENT
        from experiments.v9b_engine.resources import available_memory, require
        from experiments.v9b_engine.workload import tensors
        from experiments.v9b_round5.run import check_inventory
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
        from vincent.neural_fusion.vincent_native.training_and_datasets import build_29_dataset_readiness_ledger
        from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
        stage = "inventory"
        metrics["threads"] = threads
        before = inventory(VOLUME)
        ledger = build_29_dataset_readiness_ledger()
        require(len(before) == 16 and ledger["total_datasets"] == 29 and
                ledger["admitted_external_datasets"] == 0, "inventory drift")
        require(available_memory() > 3200*1024**2, "insufficient memory")
        guard()
        stage = "restore"
        tic = time.monotonic()
        model, tok, _ = restore_expanded_checkpoint(VOLUME/PARENT)
        metrics["restore_s"] = time.monotonic()-tic
        check_inventory(model, tok)
        answer_span(tok,"R6 boundary","ANSWER: -1.25",512)
        model.eval()
        state = tensors(model.state_dict().items())
        guard()
        stage = experiment.__name__
        result = experiment(VOLUME, root, model, tok, guard)
        stage = "immutability"
        require(state == tensors(model.state_dict().items()) and inventory(VOLUME) == before,
                "original mutation")
        metrics.update(parent_unchanged=True, result=result)
        status = result["status"]
    except Exception as exc:
        status = "R6_FAILED_" + stage + "_" + type(exc).__name__
    metrics.update(elapsed_s=time.monotonic()-started,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    return json.dumps(dict(status=status, execution_device="cpu", quality_claim_allowed=False,
                           promotion_allowed=False, quality_gate=dict(status=status,result=metrics)),
                      sort_keys=True,allow_nan=False)
