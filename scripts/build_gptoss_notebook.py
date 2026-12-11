#!/usr/bin/env python3
"""Generate notebooks/vincent_gptoss_20b_v1.ipynb: GPT-OSS-20B adapter training for Databricks.

The notebook is thin: every decision lives in tested modules (vincent/gptoss/notebook_runtime.py,
pipeline.py, receipts.py, evaluation.py). It runs from a checkout of this repository (Databricks Git
folder or git clone of the pinned commit); the SHA-256 of every source it executes is embedded at
build time and re-checked before anything else happens.

Safety defaults: MODE=report, DRY_RUN=1. Training needs MODE=train, DRY_RUN=0, the confirmation
phrase, the host receipt key from a Databricks secret scope, and fresh signed receipts (from a
MODE=validate run on the same hardware, code and exact training config). Missing prerequisites end
the notebook with a BLOCKED report; nothing is downloaded or trained in that case.

    python scripts/build_gptoss_notebook.py            # write the notebook
    python scripts/build_gptoss_notebook.py --check    # fail if the committed notebook is stale
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "vincent_gptoss_20b_v1.ipynb"
PINNED = tuple(sorted(
    [f"vincent/gptoss/{p.name}" for p in (ROOT / "vincent/gptoss").glob("*.py")]
    + [f"configs/gptoss/profiles/{p.name}" for p in (ROOT / "configs/gptoss/profiles").glob("*.yaml")]
    + [f"configs/gptoss/gpt_oss_20b/{n}" for n in ("PROVENANCE.json", "config.json", "chat_template.jinja",
                                                     "tokenizer_config.json", "model.safetensors.index.json")]
    + ["vincent/quantlab/verifier.py", "vincent/quant/evaluation/gates.py", "vincent/quant/evaluation/notebook_api.py",
       "vincent/quant/evaluation/contamination.py", "data/gptoss/quant_v1/manifest.json"]))


def pinned_hashes():
    return {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in PINNED}


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(keepends=True)}


HEADER = """
# Vincent GPT-OSS-20B: verified quant adapter training (v1)

Pinned model: `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee` (Apache-2.0).

| MODE | what happens |
|---|---|
| `report` (default) | preflight only: pins, commit, profile, hardware, model files, dataset, license |
| `validate` | stress + equivalence receipts for the selected profile, bound to its exact training config |
| `train` | needs DRY_RUN=0, the confirmation phrase, the receipt key and fresh signed receipts; trains, evaluates, exports |

Profiles: `gptoss_rtx6000_conservative` (attention LoRA), `gptoss_rtx6000_optimized` (attention + per-expert LoRA,
requires the conservative stress receipt too), `gptoss_a10g_feasibility` (packed MXFP4 experts; feasibility only),
`gptoss_a10g_quality` (the RTX conservative training configuration at 2048 tokens on one A10G: packed MXFP4 experts,
chunked exact attention and loss; see docs/gptoss/A10G.md). For `gptoss_a10g_quality`, MODE=validate offloads the
reference path's activations to host memory: use a host with at least ~23 GiB of RAM (g5.2xlarge or larger; preflight
checks). Its export is the FP32 adapters only (no merged BF16 model is built from packed experts).
Memory figures are estimates until a stress receipt measures them. Quant task accuracy is not trading profitability.

Dependency stack: transformers 5.8.1 (the Databricks pin) or 5.26.0, plus torch, safetensors and jinja2. Preflight
blocks on any other transformers release. Install the stack on the cluster before attaching the notebook.
"""

CONFIG = """
import json, os, sys
def widget(name, default):
    try:
        dbutils.widgets.text(name, default)          # noqa: F821
        return dbutils.widgets.get(name).strip()     # noqa: F821
    except NameError:
        return os.environ.get(name, default)

REPO_ROOT    = widget("REPO_ROOT", "/Workspace/Repos/vincent-ai")
REPO_COMMIT  = widget("REPO_COMMIT", "")
PROFILE      = widget("PROFILE", "gptoss_rtx6000_conservative")
MODEL_DIR    = widget("MODEL_DIR", "/Volumes/vincent/models/gpt-oss-20b-6cee5e81")
DATASET_DIR  = widget("DATASET_DIR", "data/gptoss/quant_v1")
OUT_DIR      = widget("OUT_DIR", "/Volumes/vincent/runs/gptoss_v1")
RECEIPTS_DIR = widget("RECEIPTS_DIR", "/Volumes/vincent/receipts/gptoss")
MODE         = widget("MODE", "report")
DRY_RUN      = widget("DRY_RUN", "1") != "0"
CONFIRM      = widget("CONFIRM", "")
MAX_STEPS    = widget("MAX_STEPS", "")
EVAL_LIMIT   = widget("EVAL_LIMIT", "")
GEN_BATCH    = widget("GEN_BATCH", "auto")         # "auto": the profile's evaluation.generation_batch (else 16)
SECRET_SCOPE = widget("SECRET_SCOPE", "vincent")
SECRET_KEY   = widget("SECRET_KEY", "gptoss-receipt-hmac")
SEED         = int(widget("SEED", "0"))
CPU_WORKERS  = widget("CPU_WORKERS", "auto")
"""

PINS = """
import hashlib, pathlib
PINNED_HASHES = __PINNED__
root = pathlib.Path(REPO_ROOT)
if not (root / "vincent" / "gptoss" / "notebook_runtime.py").exists():
    raise SystemExit(f"REPO_ROOT {root} is not a vincent-ai checkout: attach the Git folder or clone the pinned commit")
sys.path.insert(0, str(root))
os.chdir(root)
"""

PREFLIGHT = """
from vincent.gptoss import notebook_runtime as NR
from vincent.gpu_readiness import hardware as HW
try:
    import torch
    facts = HW.detect(torch)
except Exception as e:                     # no torch/CUDA: preflight reports it
    facts = None
key = None
if MODE in ("validate", "train"):
    try:
        key = dbutils.secrets.get(SECRET_SCOPE, SECRET_KEY).encode()   # noqa: F821  (never printed)
    except Exception:
        key = None
S = NR.Settings(repo_root=REPO_ROOT, profile=PROFILE, model_dir=MODEL_DIR, dataset_dir=DATASET_DIR, out_dir=OUT_DIR,
                receipts_dir=RECEIPTS_DIR, mode=MODE, dry_run=DRY_RUN, confirm=CONFIRM, repo_commit=REPO_COMMIT,
                max_steps=int(MAX_STEPS) if MAX_STEPS else None, seed=SEED, device="cuda", receipt_key=key)
PF = NR.preflight(S, facts, PINNED_HASHES)
print(json.dumps({"status": PF["status"], "blockers": PF["blockers"]}, indent=1))

def finish(status, **kw):
    out = json.dumps({"status": status, **kw}, default=str)
    print(out)
    try:
        dbutils.notebook.exit(out)                     # noqa: F821
    except NameError:
        raise SystemExit(0 if status in ("READY", "DONE", "VALIDATED") else 1)

if PF["status"] != "READY":
    finish("BLOCKED", blockers=PF["blockers"])
if MODE == "report":
    finish("READY", profile=PF["info"].get("profile", {}).get("fit"), hardware=PF["info"].get("hardware"))
"""

DATA = """
import torch
from transformers import AutoTokenizer
from vincent.gptoss import harmony as HM, pipeline as PL, profiles as PR, adapters as AD
PROF = PR.load(PROFILE)
GEN_BATCH = int((PROF.get("evaluation") or {}).get("generation_batch", 16)) if GEN_BATCH in ("", "auto") else int(GEN_BATCH)
TOK = AutoTokenizer.from_pretrained(MODEL_DIR)
SPECIALS = HM.load_special_tokens()
bad_ids = {t: (TOK.convert_tokens_to_ids(t), i) for t, i in SPECIALS.items() if TOK.convert_tokens_to_ids(t) != i}
if bad_ids:
    finish("BLOCKED", blockers=[f"tokenizer special ids differ from the pinned config: {bad_ids}"])
train_rows = PL.read_jsonl(f"{DATASET_DIR}/train.jsonl")
val_rows = PL.read_jsonl(f"{DATASET_DIR}/validation.jsonl")
seg = [HM.check_segmentwise_encoding(TOK, r["messages"][:-1] + [HM.split_answer(r["messages"][-1]["content"])])
       for r in train_rows[:32]]
if not all(x["equal"] for x in seg):
    finish("BLOCKED", blockers=["segment-wise harmony encoding differs from whole-string encoding on the real tokenizer"])
SEQ = PROF["train"]["seq_len"]
ENC = PL.encode_rows(train_rows, TOK, SEQ, SPECIALS, workers=CPU_WORKERS)
VENC = PL.encode_rows(val_rows, TOK, SEQ, SPECIALS, workers=CPU_WORKERS)
PAD = SPECIALS["<|endoftext|>"]
ROWS = NR.packed_rows(ENC["examples"], SEQ, PAD)
VROWS = NR.packed_rows(VENC["examples"], SEQ, PAD)
DATASET = PL.dataset_binding(f"{DATASET_DIR}/manifest.json")
TCFG = PR.training_config(PROF, DATASET)
print(json.dumps({"train": ENC["stats"], "excluded_too_long": len(ENC["excluded_too_long"]), "validation": VENC["stats"],
                  "packed_rows": int(ROWS.input_ids.shape[0])}, indent=1))
"""

MODEL = """
DTYPE = torch.bfloat16
torch.backends.cuda.matmul.allow_tf32 = False
from vincent.gptoss import memsave as MS
MODEL = PL.load_model(MODEL_DIR, PROF["precision"]["expert_storage"], device="cuda", dtype=DTYPE)
AD_INFO = AD.apply_adapters(MODEL, PR.adapter_config(PROF))
MEMCFG = MS.apply_profile(MODEL, PROF)          # attention kernel + loss chunking exactly as the profile states
assert all(p.dtype == torch.float32 for p in MODEL.parameters() if p.requires_grad), "adapter masters must be FP32"
HWFP = HW.fingerprint(facts)
GiB = 1024 ** 3
TOTAL = torch.cuda.get_device_properties(0).total_memory
print(json.dumps({"trainable": AD_INFO["trainable"], "allocated_gib": torch.cuda.memory_allocated() / GiB,
                  "execution": MEMCFG, "generation_batch": GEN_BATCH}, indent=1))
REAL = NR.micro_batch(ROWS, [0], MODEL.config.sliding_window, DTYPE, "cuda")
"""

VALIDATE = """
if MODE == "validate":
    torch.cuda.reset_peak_memory_stats()
    V = NR.validate(S, MODEL, PROF, TCFG, REAL, HWFP, vocab=MODEL.config.vocab_size,
                    peak_fn=lambda: torch.cuda.max_memory_reserved() / GiB, card_gib=TOTAL / GiB, dtype=DTYPE,
                    reset_peak_fn=torch.cuda.reset_peak_memory_stats)     # stress peak = the training path's own
    finish("VALIDATED" if V["equivalence"]["passed"] and V["stress"]["passed"] else "VALIDATION_FAILED",
           equivalence={k: {x: e[x] for x in ("passed", "rel_l2", "bound", "loss_abs_diff", "problems")}
                        for k, e in V["equivalence"]["evidence"].items()},
           stress={k: {x: e[x] for x in ("passed", "peak_reserved_gib", "peak_reserved_fraction", "nonfinite_steps",
                                         "validation_peak_reserved_gib")}
                   for k, e in V["stress"]["evidence"].items()},
           receipts=V.get("paths"))
"""

TRAIN = """
inputs_for = lambda name, cfg: NR.evidence_inputs(PR.load(name), cfg, REAL, MODEL.config.vocab_size, S.seed,
                                                  MODEL.config.sliding_window)[1]
GATE = NR.required_receipts(S, PROF, DATASET, HWFP, inputs_for)
if not GATE["ok"]:
    finish("BLOCKED", blockers=["missing or invalid receipts"], missing=GATE["missing"])
RES = NR.run_training(S, MODEL, PROF, TCFG, ROWS, VROWS, dtype=DTYPE,
                      memory_fraction=lambda: torch.cuda.memory_reserved() / TOTAL,
                      routing_batch={"input_ids": REAL["input_ids"]})
print(json.dumps({k: RES[k] for k in ("steps", "best_val", "best_step", "stopped_early", "stop_reason", "resumed_from")},
                 default=str, indent=1))
"""

EVALUATE = """
from pathlib import Path
from vincent.gptoss import evaluation as EV
from vincent.quant.evaluation import notebook_api as NAPI
OUT = Path(OUT_DIR); OUT.mkdir(parents=True, exist_ok=True)
from vincent.quant.evaluation import datasets as QD
gen = EV.harmony_generate(MODEL, TOK, max_new_tokens=1024, special_ids=SPECIALS, batch_size=GEN_BATCH)
base_gen = EV.harmony_generate(MODEL, TOK, max_new_tokens=1024, special_ids=SPECIALS, batch_size=GEN_BATCH,
                               context=lambda: AD.adapters_disabled(MODEL))
ood = PL.read_jsonl(f"{DATASET_DIR}/test_ood.jsonl")
if EVAL_LIMIT:
    ood = ood[: int(EVAL_LIMIT)]
FROZEN = Path("data/quant/eval/frozen_test_v1")
FROZEN_SET = QD.load_eval_set(FROZEN)
PROMPTS = ([[m for m in r["messages"] if m["role"] != "assistant"] for r in ood]
           + [NAPI.messages_for(it) for it in FROZEN_SET.items()])
PREFETCH = {"base": base_gen.prefetch(PROMPTS), "adapted": gen.prefetch(PROMPTS)}   # batched; same path for both
print(json.dumps(PREFETCH))
SC = {"base": EV.score_quantlab(base_gen, ood, model="base"), "adapted": EV.score_quantlab(gen, ood, model="adapted")}
CMP = EV.compare_models(SC, "base")
NAPI.record_replies(base_gen, FROZEN_SET, OUT / "frozen_base.jsonl")
NAPI.record_replies(gen, FROZEN_SET, OUT / "frozen_adapted.jsonl")
SEL = EV.selection_log_from_jsonl(f"{DATASET_DIR}/validation.jsonl",
                                  [{"decision": "early_stopping", "best_step": RES["best_step"]}], run_id=str(OUT))
(OUT / "selection_log.json").write_text(json.dumps(SEL))
GATE_FROZEN = NAPI.evaluate_candidate(eval_set_dir=FROZEN, train_paths=[Path(f"{DATASET_DIR}/train.jsonl")],
                                      selection_log_path=OUT / "selection_log.json", base_replies=OUT / "frozen_base.jsonl",
                                      candidate_replies=OUT / "frozen_adapted.jsonl", out_dir=OUT / "frozen_eval",
                                      model="gpt-oss-20b+vincent", revision="6cee5e81ee83917806bbde320786a8fb61efebee")
DECISION = EV.promotion_decision(SC["base"], SC["adapted"], frozen_gate=GATE_FROZEN,
                                 readiness={"receipts": GATE["found"]})
print(json.dumps({"ood": CMP["paired_vs_reference"]["adapted"], "promote": DECISION["promote"],
                  "checks": {k: v["ok"] for k, v in DECISION["checks"].items()}}, default=str, indent=1))
"""

EXPORT = """
MAN = PL.export_adapters(MODEL, OUT / "adapters", AD.AdapterConfig(**PROF["adapters"]),
                         {"training": {k: RES[k] for k in ("best_step", "best_val", "steps")}, "receipts": GATE["found"]})
MERGE = None      # packed MXFP4 profiles: the FP32 adapters are the artifact (merged BF16 stays on hold)
if PROF["precision"]["expert_storage"] == "bf16":
    probe = [{"input_ids": REAL["input_ids"][:, :256]}]
    # merged BF16 weights round the FP32 deltas; logits are compared at a BF16-level tolerance with the adapted
    # model's expert routing replayed (see PL.verify_merge), and untouched tensors must be bitwise unchanged.
    # merge.delta_lost reports how much of each delta BF16 rounding removed; the FP32 adapters keep it all.
    # The reload check is skipped here (a second 20B copy would exceed the memory budget); run it separately.
    MERGE = PL.verify_merge(MODEL, probe, atol=5e-2, out_dir=OUT / "merged", reload=False)
DIAG = {"settings": S.public(), "profile": PROFILE, "execution": MEMCFG, "training": RES, "evaluation": CMP,
        "promotion": DECISION,
        "adapter_manifest": MAN, "merge": MERGE, "pinned": PINNED_HASHES,
        "trading_performance": EV.NOT_MEASURED}
(OUT / "diagnostics.json").write_text(json.dumps(DIAG, default=str, indent=1))
finish("DONE" if MERGE is None or MERGE["passed"] else "MERGE_FAILED", promote=DECISION["promote"],
       best_val=RES["best_val"], merge=MERGE, diagnostics=str(OUT / "diagnostics.json"))
"""


def build():
    pins = PINS.replace("__PINNED__", json.dumps(pinned_hashes(), indent=1, sort_keys=True))
    cells = [md(HEADER), code(CONFIG), code(pins), code(PREFLIGHT), code(DATA), code(MODEL), code(VALIDATE),
             code(TRAIN), code(EVALUATE), code(EXPORT)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}, "vincent": {"build": "GPTOSS_20B_V1"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = json.dumps(build(), indent=1, sort_keys=True) + "\n"
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print("notebook is stale: run scripts/build_gptoss_notebook.py", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(PINNED)} pinned sources)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
