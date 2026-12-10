#!/usr/bin/env python3
"""Generate notebooks/vincent_quant_32b_dual_v8.ipynb: the validated V7 quality-training notebook made hardware-aware.

The V8 notebook is DERIVED from the V7 builder (scripts/build_quant_v7_notebook.py), not forked: every V7 cell is
reused verbatim except the ones listed in PATCHES, and each patch asserts that the V7 text it replaces is present
exactly once, so a change to V7 breaks this build instead of silently diverging. What changes:

  hardware cell   detect the card (nvidia-smi + torch), classify it (A10G / RTX PRO 6000 Blackwell), and let
                  `vincent.gpu_readiness.profiles.select(purpose="train")` choose the profile. Full training needs a
                  fresh, passing, non-simulated stress receipt for that profile on THIS hardware fingerprint and
                  the pinned runtime code, otherwise the notebook stops before any download.
  runtime cell    `runtime_for_profile`: the A10G / RTX-conservative profiles run the validated V7 offload runtime
                  unchanged; the RTX-optimized profile runs the GPU-resident runtime.
  equivalence     activation-offload equivalence (offload profiles) or placement equivalence (resident profile),
                  before any training step; the resident placement is only entered here.
  guards          REQUEST / MODE / ALLOW_A10G_FALLBACK, authorization expiry, notebook-hash pin, DRY_RUN.
  pins            the gpu_readiness modules and the RTX profiles are SHA-256 pinned like the V7 sources.

Unchanged from V7: Qwen3-32B (32,762,123,264 parameters), NF4 + BF16, LoRA rank 64 / alpha 128 / 448 targets /
536,870,912 trainable FP32 parameters, assistant-only loss, packed-document isolation, 1,024-token sequences,
validation-only LR selection, early stopping, checkpoint recovery, adapter export, one frozen-test evaluation after
selection (data/quant/eval/frozen_test_v1), and the V7 data pipeline and corpus.

    python scripts/build_quant_dual_v8_notebook.py            # write the notebook
    python scripts/build_quant_dual_v8_notebook.py --check    # fails if the committed .ipynb is stale
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "vincent_quant_32b_dual_v8.ipynb"
NOTEBOOK_NAME = "vincent_quant_32b_dual_v8"
GPU_CONFIRM_PHRASE = "I-AUTHORIZE-GPU-TRAINING"
NOTEBOOK_BUILD = "V8_DUAL_GPU_STRESS_LRGRID"
EXTRA_PINNED = ("vincent/gpu_readiness/hardware.py", "vincent/gpu_readiness/profiles.py",
                "vincent/gpu_readiness/receipts.py", "vincent/gpu_readiness/resident.py",
                "configs/rtx6000/a10g_v7.yaml", "configs/rtx6000/rtx6000_conservative.yaml",
                "configs/rtx6000/rtx6000_optimized.yaml", "configs/quant_a10g_32b_v7_quality.yaml")

_spec = importlib.util.spec_from_file_location("_build_quant_v7", ROOT / "scripts" / "build_quant_v7_notebook.py")
V7B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V7B)                       # builds V7B.CELLS; writes nothing (guarded by __main__)
CELLS = copy.deepcopy(V7B.CELLS)
PINNED_SOURCES = tuple(V7B.PINNED_SOURCES) + EXTRA_PINNED


def pinned_hashes() -> dict:
    return {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in PINNED_SOURCES}


def _src(cell) -> str:
    return "".join(cell["source"])


def _set(cell, text: str) -> None:
    cell["source"] = text.strip("\n").splitlines(keepends=True)


def _find(needle: str, kind: str = None) -> dict:
    hits = [c for c in CELLS if needle in _src(c) and (kind is None or c["cell_type"] == kind)]
    assert len(hits) == 1, f"expected exactly one cell containing {needle!r}, found {len(hits)}"
    return hits[0]


def _sub(cell, old: str, new: str) -> None:
    text = _src(cell)
    assert text.count(old) == 1, f"V7 text changed (patch target not unique/found): {old[:70]!r}"
    _set(cell, text.replace(old, new))


def _insert_after(cell, new_cell) -> None:
    CELLS.insert(next(i for i, c in enumerate(CELLS) if c is cell) + 1, new_cell)


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


# ---------------------------------------------------------------------------------------------------------------- header
_set(CELLS[0], f"""
# Vincent Quant V8 — dual-GPU (A10G / RTX PRO 6000 Blackwell) quality training, Qwen3-32B rank-64 QLoRA

**Owner-run only. `RUN=no` by default: nothing downloads, nothing touches the GPU. `DRY_RUN=yes` forces that.**

This is the validated V7 notebook with a hardware-aware front end. The model, quantization, LoRA, loss, packing,
data, selection and evaluation are V7's, unchanged (Qwen3-32B, 32,762,123,264 parameters, NF4 + BF16, rank 64 /
alpha 128, 448 targets, 536,870,912 trainable FP32 parameters, assistant-only loss, packed-document isolation, 1,024
tokens, frozen datasets). Nothing here ever shrinks the model or the rank.

**What V8 adds**
1. The card is detected, never assumed: A10G or RTX PRO 6000 Blackwell (compute capability 12.0, ~96 GiB). Any other
   card stops the notebook before a download.
2. `vincent.gpu_readiness.profiles.select(purpose="train")` picks the profile: `a10g_v7` (the proven placement),
   `rtx6000_conservative` (the same placement on the RTX), or `rtx6000_optimized` (GPU-resident endpoints and
   optimizer, no activation offload) — the optimized one only if its stress and equivalence receipts exist.
3. **No receipt, no training.** Full training needs a fresh, passing, non-simulated stress receipt for the chosen
   profile on this hardware class and this exact runtime code (written by `notebooks/12_gpu_readiness.py`).
   `REQUEST=rtx6000` on an A10G proceeds only with `ALLOW_A10G_FALLBACK=yes`.
4. The in-notebook checks still run on the real card before any training step: gradient equivalence (activation
   offload, or resident placement) and the 1,024-token stress test.
5. `AUTH_EXPIRES_UNIX` (scheduled authorizations lapse), `EXPECT_NOTEBOOK_SHA256` (this exact file) and the pinned
   SHA-256 of every runtime source, including the readiness modules and the RTX profiles.

Authorization: `RUN=yes` and `CONFIRM_GPU={GPU_CONFIRM_PHRASE}` typed by the owner (a different phrase from the
readiness validation's `I-AUTHORIZE-GPU-VALIDATION`). Results are not a quality claim until the V7 quality gate and
the single frozen-test evaluation say so; this notebook promotes nothing.
""")

# ---------------------------------------------------------------------------------------------------------------- params
c = _find('NOTEBOOK_BUILD = "V7_MEMORY_STRESS_LRGRID"', "code")
_sub(c, 'NOTEBOOK_BUILD = "V7_MEMORY_STRESS_LRGRID"', f'NOTEBOOK_BUILD = "{NOTEBOOK_BUILD}"')
for old, new in (('widget("TRAIN_ROWS", "1200")', 'widget("TRAIN_ROWS", "5600")'),
                 ('widget("VAL_ROWS", "96")', 'widget("VAL_ROWS", "240")'),
                 ('widget("EVAL_EVERY", "25")', 'widget("EVAL_EVERY", "50")'),
                 ('widget("CKPT_DEST", "/Volumes/<catalog>/<schema>/<volume>/vincent/quant_v7")',
                  'widget("CKPT_DEST", "/Volumes/<catalog>/<schema>/<volume>/vincent/quant_v8")')):
    _sub(c, old, new)                              # the configs/quant_a10g_32b_v7_quality.yaml widget values
_sub(c, "RT = None\nSTATE = {", '''REQUEST = widget("REQUEST", "auto").lower()          # auto | a10g | rtx6000
MODE = widget("MODE", "conservative").lower()        # conservative | optimized (RTX only; needs receipts)
ALLOW_A10G_FALLBACK = flag("ALLOW_A10G_FALLBACK")    # RTX requested, A10G found: train on the A10G anyway
RECEIPT_DIR = widget("RECEIPT_DIR", "")              # <readiness CKPT_DEST>/receipts (written by notebook 12)
AUTH_EXPIRES_UNIX = widget("AUTH_EXPIRES_UNIX", "")  # set by the controller: scheduled time + window
EXPECT_NOTEBOOK_SHA256 = widget("EXPECT_NOTEBOOK_SHA256", "")   # sha256 of this notebook file in REPO_ROOT
DRY_RUN = flag("DRY_RUN")                            # force RUN=no whatever else is set
RUN = RUN and not DRY_RUN
PROFILE = DECISION = FACTS = None
RT = None
STATE = {''')
guard = _code('''
# V8 guards (CPU only; also in dry run): platform request, authorization window, notebook pin
if REQUEST not in ("auto", "a10g", "rtx6000") or MODE not in ("conservative", "optimized"):
    stop("REQUEST must be auto|a10g|rtx6000 and MODE conservative|optimized")
STATE["params"].update(REQUEST=REQUEST, MODE=MODE, ALLOW_A10G_FALLBACK=ALLOW_A10G_FALLBACK, RECEIPT_DIR=RECEIPT_DIR,
                       DRY_RUN=DRY_RUN, AUTH_EXPIRES_UNIX=AUTH_EXPIRES_UNIX or None,
                       notebook_pinned=bool(EXPECT_NOTEBOOK_SHA256))
if RUN and not STATE["stop"]:
    if not RECEIPT_DIR:
        stop("RECEIPT_DIR is required for training: the stress receipts written by the readiness notebook")
    elif AUTH_EXPIRES_UNIX and time.time() > float(AUTH_EXPIRES_UNIX):
        stop("the GPU authorization window has expired: authorize again (nothing executed)")
    elif EXPECT_NOTEBOOK_SHA256:
        _rel = "notebooks/%s.ipynb"
        _nb = os.path.join(REPO_ROOT, _rel)
        if os.path.isfile(_nb):
            _got = hashlib.sha256(open(_nb, "rb").read()).hexdigest()
        else:                        # a Databricks Git folder imports .ipynb as a notebook object: hash the committed blob
            import subprocess as _sp
            _blob = _sp.run(["git", "-C", REPO_ROOT, "show", f"HEAD:{_rel}"], capture_output=True, timeout=60)
            _got = hashlib.sha256(_blob.stdout).hexdigest() if _blob.returncode == 0 and _blob.stdout else "missing"
        if _got != EXPECT_NOTEBOOK_SHA256:
            stop(f"notebook sha256 {_got} != pinned {EXPECT_NOTEBOOK_SHA256}: refusing")
''' % NOTEBOOK_NAME)
_insert_after(c, guard)

# ---------------------------------------------------------------------------------------------------------------- spec
c = _find("from vincent.quant.training import v7_memory as V7, v7_data as VD", "code")
_sub(c, "from vincent.quant.training import v7_memory as V7, v7_data as VD",
     "from vincent.quant.training import v7_memory as V7, v7_data as VD\n"
     "    from vincent.gpu_readiness import hardware as GH, profiles as GP, receipts as GRC, resident as GR")

# ---------------------------------------------------------------------------------------------------------------- hardware
c = _find("# V7-CELL: hardware", "code")
_set(c, '''
# V7-CELL: hardware
# V8: the card is detected, never assumed; the validated profile follows from it, and full training needs receipts.
if go("hardware"):
    try:
        import platform, subprocess, torch
        FACTS = GH.detect()
        hw = {"python": platform.python_version(), **FACTS.to_dict()}
        DECISION = GP.select(FACTS, request=REQUEST, mode=MODE, purpose="train",
                             store=GRC.ReceiptStore(RECEIPT_DIR), allow_a10g_fallback=ALLOW_A10G_FALLBACK)
        hw["selection"] = {k: DECISION.get(k) for k in ("allowed", "profile", "platform", "fallback", "reasons",
                                                        "request", "mode", "purpose", "stress_receipt", "estimate")}
        STATE["stages"]["hardware"] = hw
        if not DECISION["allowed"]:
            stop("no validated profile may train on this host: " + "; ".join(DECISION["reasons"]))
        elif DECISION["hardware"].get("gpu_count", 1) != 1:
            stop(f"{DECISION['hardware'].get('gpu_count')} GPUs visible: the recipe is validated on one GPU")
        else:
            PROFILE = GP.load_profile(DECISION["profile"])
            ACT_OFFLOAD = bool(PROFILE["placement"]["activation_offload"])        # the profile decides, not a widget
            VRAM_STOP_FRACTION = min(VRAM_STOP_FRACTION, PROFILE["limits"]["vram_stop_fraction"])
            STATE["params"].update(ACT_OFFLOAD=ACT_OFFLOAD, VRAM_STOP_FRACTION=VRAM_STOP_FRACTION,
                                   profile=PROFILE["profile"], platform=DECISION["platform"])
            STATE["activation_memory_estimate"] = V7.activation_memory_estimate(SEQ_LEN, lora_dropout=LORA_DROPOUT,
                                                                                activation_offload=ACT_OFFLOAD)
            from huggingface_hub.constants import HF_HUB_CACHE
            cache = os.path.abspath(HF_HUB_CACHE)
            while not os.path.exists(cache):
                cache = os.path.dirname(cache)
            free, total = torch.cuda.mem_get_info(0)
            need = max(20.0, DECISION["estimate"]["estimated_peak_allocated_gib"] + 2.0)
            hw.update(free_vram_gib=round(free / 2**30, 2), required_free_vram_gib=round(need, 2),
                      cache_disk_free_gib=round(shutil.disk_usage(cache).free / 2**30, 2))
            if free < need * 2**30:
                stop("insufficient free GPU memory; stop before model download")
            elif hw["cache_disk_free_gib"] < 85:
                stop("insufficient model-cache disk space; stop before model download")
        print(json.dumps(hw, indent=1, default=str))
    except Exception as e:
        stop(f"hardware detection / profile selection failed: {type(e).__name__}: {e}")
''')

# ---------------------------------------------------------------------------------------------------------------- runtime
c = _find("# V7-CELL: runtime", "code")
_sub(c, "RT = V7.V7MemoryRuntime(SPEC.LOCKED, vram_stop_fraction=VRAM_STOP_FRACTION, minutes_left=minutes_left,",
     "RT = GR.runtime_for_profile(PROFILE, SPEC.LOCKED, vram_stop_fraction=VRAM_STOP_FRACTION, minutes_left=minutes_left,")
_sub(c, "activation_offload=ACT_OFFLOAD, profile_layers=PROFILE_LAYERS,",
     "activation_offload=ACT_OFFLOAD, profile_layers=PROFILE_LAYERS,\n"
     "                                **({\"defer_move\": True} if PROFILE[\"runtime\"] == \"resident\" else {}),")
_sub(c, "if go(\"runtime\"):\n    try:", "if go(\"runtime\") and PROFILE is None:\n    stop(\"no hardware profile was selected\")\nif go(\"runtime\"):\n    try:")

# ---------------------------------------------------------------------------------------------------------------- equivalence
eq = _find('if ACT_OFFLOAD and go("offload_equivalence", need_minutes=5)', "code")
_set(eq, '''
_RESIDENT = PROFILE is not None and PROFILE["runtime"] == "resident"
if (ACT_OFFLOAD or _RESIDENT) and go("offload_equivalence", need_minutes=5) and not all(f"{lr:g}" in GRID["completed"] for lr in LR_GRID):
    try:
        _ids, _labels = ENC_VAL[0]
        if _RESIDENT:                    # the endpoints move to the GPU here, and only if the placement is equivalent
            _crit = PROFILE.get("equivalence") or {}
            EQ = RT.placement_equivalence(MODEL, _ids, _labels, None, seed=SEED, lr=min(LR_GRID),
                                          weight_decay=WEIGHT_DECAY, noise_floor=True,
                                          **{k: _crit[k] for k in ("max_relative_l2", "control_multiplier",
                                                                   "max_loss_abs_diff") if k in _crit})
        else:
            EQ = RT.activation_offload_equivalence(MODEL, _ids, _labels, None, seed=SEED)
        print(json.dumps(EQ, indent=1, default=str))
        if not EQ["passed"]:
            stop("the selected placement is NOT gradient-equivalent on this GPU: nothing was trained "
                 "(rerun with MODE=conservative)" if _RESIDENT else
                 "activation offload is NOT gradient-equivalent on this GPU: rerun with a profile without offload")
    except Exception as e:
        capture("offload_equivalence", e)
        stop(f"placement / offload equivalence check failed: {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc()
if _RESIDENT and go("endpoints_resident") and not RT.endpoints_resident:
    RT.move_endpoints()                  # a resumed run skips the check above; the placement must still match the profile
''')

# ---------------------------------------------------------------------------------------------------------------- report
c = _find('"rtx_equivalence_verified": False, "promotion_allowed": False,', "code")
_sub(c, '"rtx_equivalence_verified": False, "promotion_allowed": False,',
     '"platform": (DECISION or {}).get("platform"), "profile": (PROFILE or {}).get("profile"),\n'
     '          "selection": STATE["stages"].get("hardware", {}).get("selection"),\n'
     '          "placement_equivalence_passed": bool(isinstance(STATE["stages"].get("placement_equivalence"), dict)\n'
     '                                              and STATE["stages"]["placement_equivalence"].get("passed")),\n'
     '          "promotion_allowed": False,')

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "application/vnd.databricks.v1+notebook": {"notebookName": NOTEBOOK_NAME, "language": "python",
                                                    "widgets": {}, "dashboards": [], "notebookMetadata": {}},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def render() -> str:
    for i, cell in enumerate(NOTEBOOK["cells"]):
        cell["id"] = f"cell-{i:02d}"
    text = json.dumps(NOTEBOOK, indent=1, ensure_ascii=False) + "\n"
    pins = "{" + ", ".join(f'"{k}": "{v}"' for k, v in pinned_hashes().items()) + "}"
    return (text.replace("@@PINNED_SOURCES@@", json.dumps(pins)[1:-1])
            .replace("@@GPU_CONFIRM_PHRASE@@", GPU_CONFIRM_PHRASE))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = render()
    if a.check:
        if OUT.exists() and OUT.read_text(encoding="utf-8") == text:
            sys.exit(0)
        print("notebook is stale: rerun scripts/build_quant_dual_v8_notebook.py", file=sys.stderr)
        sys.exit(1)
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
