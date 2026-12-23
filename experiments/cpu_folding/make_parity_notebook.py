"""Writes notebooks/research/cpu_bridge_folding_parity_v1.py from the existing read only bank diagnostic notebook (same admission, pins,
inventory check and receipt shape) plus blob pins of the folding modules. Run from the repository root."""
import hashlib
import json
import re
from pathlib import Path

SRC = "notebooks/research/cpu_native_bank_contribution_v1.py"
OUT = "notebooks/research/cpu_bridge_folding_parity_v1.py"
NEW = ["vincent/neural_fusion/bridge_fold.py", "vincent/learning_control/folded.py", "vincent/learning_control/fold_parity.py"]


def blob(path: str) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def main() -> None:
    src = Path(SRC).read_text()
    pins = json.loads(re.search(r"^PINS=(\{.*?\})$", src, re.M).group(1))
    bad = [p for p, h in pins.items() if blob(p) != h]
    if bad:
        raise SystemExit(f"existing pins differ: {bad}")
    pins.update({p: blob(p) for p in NEW})
    head = src[:src.index('"""Read only bank contribution diagnostic')]
    head = head.replace("# Read only actual-parent bank contribution diagnostic: omit each peer bank in turn and measure the change on verified program tasks. "
                        "No training, no optimizer, no persistent writes.",
                        "# Read only actual-parent bridge folding parity: production low memory trainer versus folded trainer from identical parameters; loss, "
                        "gradients, one AdamW step in memory, step time. No persistent writes.")
    head += '''"""Read only bridge folding parity on the actual parent. Pre-registered: exact iff at every batch size gradient relative L2 <= 1e-4, one step
parameter update relative L2 <= 1e-2 and loss difference <= 1e-4. Step time ratio is reported, not gated. No persistent writes."""
import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
PINS=%s
''' % json.dumps(pins, sort_keys=True, separators=(",", ":"))
    child = src[src.index("CHILD=r'''"):src.index("    from vincent.learning_control import bank_job as BJ")]
    child = child.replace('"protocol":"native-bank-contribution-readonly-v1"', '"protocol":"native-bridge-folding-parity-v1"')
    child += '''    from vincent.learning_control import fold_parity as FP
    tail=[]
    def log(message):
        tail.append(message)
        del tail[:-20]
        status["progress_tail"]=list(tail)
        save()
    status["stage"]="PARITY"
    save()
    report=FP.run_parity(model,tok,cfg,log=log,guard=lambda:guard(int(cfg["step_free_gib"])*GIB))
    for bs,row in report.pop("batches").items():
        for k in ("tokens","loss_abs_diff","grad_rel_l2","update_rel_l2","speedup"):
            status["b"+bs+"_"+k]=row[k]
        for mode in ("recompute","fold"):
            status["b"+bs+"_"+mode+"_step_s"]=row[mode]["step_s"]
        status["batches_reported"]=status.get("batches_reported",0)+1
    status.update(report)
    status["memory_only_optimizer_steps"]=len(cfg["batches"])*2*(1+cfg["timed_steps"])
    status["report_complete"]=int(status["batches_reported"]==len(cfg["batches"]))
    ok=report["exact"] and report["state_keys_unchanged"] and report["frozen_unchanged"] and report["parameters_restored"]
    status["status"]="COMPLETE" if ok else "HOLD"
except BaseException as exc:
    status["error_type"]=type(exc).__name__
    tb=exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb=tb.tb_next
    if tb is not None:
        status["error_where"]=Path(tb.tb_frame.f_code.co_filename).name+":"+str(tb.tb_lineno)
    if isinstance(exc,Gate):
        status["error_message"]=str(exc)[:80]
'''
    tail = src[src.index("finally:\n    if before is not None:"):]
    tail = tail.replace("BUDGET_SECONDS=7200", "BUDGET_SECONDS=3600")
    tail = re.sub(r"^CFG=.*$", 'CFG={"batches": [4, 16], "lr": 2e-3, "max_len": 192, "micro_bs": 4, "seed": 0, "start_free_gib": 5, '
                  '"step_free_gib": 1, "timed_steps": 3}', tail, flags=re.M)
    tail = tail.replace("NATIVE_BANK_CONTRIBUTION_READONLY_V1", "NATIVE_BRIDGE_FOLDING_PARITY_V1").replace("vincent-bank-contribution-v1-",
                                                                                                   "vincent-bridge-folding-v1-")
    Path(OUT).write_text(head + child + tail)


if __name__ == "__main__":
    main()
