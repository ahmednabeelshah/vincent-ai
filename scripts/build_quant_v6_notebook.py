"""Build notebooks/vincent_quant_32b_a10_v6_quality.ipynb: the owner-run V6 quality notebook for the validated A10G
full Qwen3-32B rank-64 disk-offload architecture.

V6 adds, on top of the owner's validated V5 offload code path: locked-spec validation, warmup + cosine LR schedule,
validation-based early stopping with best-adapter restore, a selection log proving the test split was not consulted,
small-data guard, assistant-only loss on chat JSONL, persistent sharded adapter checkpoints with manifest, and a guarded
quality-gate call (vincent.quant.evaluation, built separately).

The V5 offload implementation (disk FP32 endpoints, CPU endpoint routes, per-parameter gradient offload, CPU AdamW) is
NOT in this repository and is NOT re-implemented here: the owner pastes the validated V5 cells into the marked cell, or
points V5_OFFLOAD_PATH at an exported .py pinned by SHA-256, and exposes the small interface the V6 cells call. Without
it the notebook stops before touching the GPU. RUN defaults to "no".

    python scripts/build_quant_v6_notebook.py            # writes the .ipynb
    python scripts/build_quant_v6_notebook.py --check    # fails if the committed .ipynb is stale
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "vincent_quant_32b_a10_v6_quality.ipynb"
CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Vincent Quant V6 — quality-controlled training on the validated A10G 32B disk-offload path

**Owner-run only. `RUN=no` by default: nothing downloads, nothing touches the GPU.**

V5 (2026-12-09, owner-run) proved the full pinned Qwen3-32B NF4/BF16, all-linear rank-64 (448 targets, 536,870,912
trainable parameters) disk-offload architecture trains on one A10G (19.225 GiB peak), but quality did NOT improve
(holdout 6/8 -> 6/8, loss 0.097 -> 0.254). V6 keeps that architecture unchanged (validated against
`configs/quant_a10g_32b_rank64.yaml`; any rank / target / precision / offload change is refused) and adds:

* warmup + cosine LR schedule (grid 1e-5 / 2e-5 / 5e-5 instead of constant 1e-4);
* validation-based early stopping (patience, min-delta) on a VALIDATION split distinct from the test split, restoring the
  best adapter; `selection_log.json` records `split_used_for_selection="validation"` and `test_accessed=false`
  (set by the split guard, not by hand);
* assistant-only loss on chat JSONL `{messages}`, family-balanced easy->hard curriculum with replay, LoRA dropout and
  weight decay, small-data guard (refuses training on too few tokens);
* persistent, atomic, sharded safetensors adapter checkpoints with per-shard SHA-256 manifest (best + last N kept) at
  `CKPT_DEST` (a Unity Catalog Volume path), optional resumable CPU AdamW state (~4.29 GB);
* a guarded quality-gate call into `vincent.quant.evaluation` (built separately; if absent the run cannot claim quality).

**V5 offload code path.** The V3-V5 offload notebooks were owner-local attachments and are not in the repository.
This notebook does NOT re-implement them. Paste the validated V5 offload cells into the marked cell (section 3)
unchanged, or export them to a `.py` file and set `V5_OFFLOAD_PATH` + `V5_OFFLOAD_SHA256`. Then expose the interface
listed in section 3 (thin wrappers around the V5 code). The wiring between V5 and V6 has not been executed on a GPU.

Synthetic or unapproved data must not be used for a quality claim. No promotion follows from this notebook.
Set a Databricks job timeout and auto-termination; Python time/VRAM guards are cooperative.
""")
code("""
# Same validated stack as V5 (skip if already installed on this cluster).
%pip install -q "bitsandbytes==0.50.2" "transformers==5.8.1" "peft==0.22.0" "accelerate==1.13.0" "safetensors==0.8.0"
""")
code("""
dbutils.library.restartPython()  # noqa: F821 - Databricks builtin; skip this cell outside Databricks
""")
md("## 1. Parameters and stopping conditions")
code("""
import hashlib, json, os, sys, time, math, traceback
T0 = time.time()

def widget(name, default):
    try:
        dbutils.widgets.text(name, default)          # noqa: F821
        return dbutils.widgets.get(name).strip()     # noqa: F821
    except NameError:
        return os.environ.get(name, default).strip()

RUN = widget("RUN", "no").lower() in ("yes", "true", "1")                 # must be set explicitly
LICENSE_ACK = widget("LICENSE_ACK", "")                                   # "<name> <YYYY-MM-DD>"
REPO_ROOT = widget("REPO_ROOT", "/Workspace/Repos/<user>/vincent-ai")     # checkout of this repository
V5_OFFLOAD_PATH = widget("V5_OFFLOAD_PATH", "")                           # optional exported validated V5 cells (.py)
V5_OFFLOAD_SHA256 = widget("V5_OFFLOAD_SHA256", "")                       # required with V5_OFFLOAD_PATH
TRAIN_JSONL = widget("TRAIN_JSONL", "")                                   # approved chat JSONL {messages}
VALIDATION_JSONL = widget("VALIDATION_JSONL", "")                         # selection split (distinct from test)
TEST_JSONL = widget("TEST_JSONL", "")                                     # optional; default: rows of EVAL_SET_DIR
EVAL_SET_DIR = widget("EVAL_SET_DIR", "")                                 # frozen test eval set (vincent.quant.evaluation)
BASE_REPLIES = widget("BASE_REPLIES", "")                                 # optional recorded base replies on EVAL_SET_DIR
CKPT_DEST = widget("CKPT_DEST", "/Volumes/<catalog>/<schema>/<volume>/vincent/quant_v6")
LR = float(widget("LR", "2e-5"))                                          # grid: 1e-5, 2e-5, 5e-5 (one run per value)
MAX_STEPS = int(widget("MAX_STEPS", "200"))
WARMUP_FRACTION = float(widget("WARMUP_FRACTION", "0.1"))
MIN_LR_FRACTION = float(widget("MIN_LR_FRACTION", "0.1"))
EVAL_EVERY = int(widget("EVAL_EVERY", "8"))
PATIENCE = int(widget("PATIENCE", "3"))
MIN_DELTA = float(widget("MIN_DELTA", "0.002"))
WEIGHT_DECAY = float(widget("WEIGHT_DECAY", "0.01"))
LORA_DROPOUT = float(widget("LORA_DROPOUT", "0.05"))
SEQ_LEN = int(widget("SEQ_LEN", "1024"))
KEEP_LAST = int(widget("KEEP_LAST", "2"))
SAVE_OPTIMIZER = widget("SAVE_OPTIMIZER", "no").lower() in ("yes", "true", "1")   # +~4.29 GB per checkpoint
RESUME = widget("RESUME", "no").lower() in ("yes", "true", "1")
ALLOW_SMALL_DATA_FEASIBILITY = widget("ALLOW_SMALL_DATA_FEASIBILITY", "no").lower() in ("yes", "true", "1")
SEED = int(widget("SEED", "8401"))
MAX_MINUTES = float(widget("MAX_MINUTES", "120"))
STEP_TIMEOUT_S = float(widget("STEP_TIMEOUT_S", "180"))
STATE = {"stop": None, "stages": {}, "params": dict(RUN=RUN, license_ack_present=bool(LICENSE_ACK), REPO_ROOT=REPO_ROOT,
         V5_OFFLOAD_PATH=V5_OFFLOAD_PATH, CKPT_DEST=CKPT_DEST, LR=LR, MAX_STEPS=MAX_STEPS, WARMUP_FRACTION=WARMUP_FRACTION,
         MIN_LR_FRACTION=MIN_LR_FRACTION, EVAL_EVERY=EVAL_EVERY, PATIENCE=PATIENCE, MIN_DELTA=MIN_DELTA,
         WEIGHT_DECAY=WEIGHT_DECAY, LORA_DROPOUT=LORA_DROPOUT, SEQ_LEN=SEQ_LEN, KEEP_LAST=KEEP_LAST,
         SAVE_OPTIMIZER=SAVE_OPTIMIZER, RESUME=RESUME, ALLOW_SMALL_DATA_FEASIBILITY=ALLOW_SMALL_DATA_FEASIBILITY,
         SEED=SEED, MAX_MINUTES=MAX_MINUTES, STEP_TIMEOUT_S=STEP_TIMEOUT_S)}

def stop(reason):
    if STATE["stop"] is None:
        STATE["stop"] = reason
    print("STOP:", reason)

def minutes_left():
    return MAX_MINUTES - (time.time() - T0) / 60

def go(stage, need_minutes=0.0):
    if STATE["stop"]:
        print(f"skip {stage}: stopped ({STATE['stop']})"); return False
    if minutes_left() < need_minutes:
        stop(f"time budget: {minutes_left():.1f} min left < {need_minutes} needed for {stage}"); return False
    return True

if not RUN:
    stop("RUN is not 'yes' (dry run: nothing executed on the GPU)")
elif len(LICENSE_ACK) < 8:
    stop("LICENSE_ACK empty: accept the pinned Qwen3-32B license and enter '<your name> <YYYY-MM-DD>'")
elif not (TRAIN_JSONL and VALIDATION_JSONL and (TEST_JSONL or EVAL_SET_DIR)):
    stop("TRAIN_JSONL, VALIDATION_JSONL and TEST_JSONL or EVAL_SET_DIR are required (validation must be distinct from test)")
elif not (0 < MAX_MINUTES <= 360 and 0 < STEP_TIMEOUT_S <= 900 and MAX_STEPS >= 1 and EVAL_EVERY >= 1):
    stop("invalid budget / step parameters")
print(json.dumps(STATE["params"], indent=1))
""")
md("""
## 2. Repository import and locked-spec validation (CPU only; also runs in dry run)
The run config is the locked V5 architecture plus the quality knobs above. A deviation is refused, never adjusted.
""")
code("""
SPEC_OK = False
try:
    if os.path.isdir(REPO_ROOT) and REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    from vincent.quant.training import a10g_offload_spec as SPEC, quality as Q, data as D
    from vincent.quant.training import adapter_store as AS, manifest as MF
    RUN_CFG = SPEC.default_run_config(lr=LR, max_steps=MAX_STEPS, warmup_fraction=WARMUP_FRACTION,
        min_lr_fraction=MIN_LR_FRACTION, eval_every=EVAL_EVERY, patience=PATIENCE, min_delta=MIN_DELTA,
        weight_decay=WEIGHT_DECAY, lora_dropout=LORA_DROPOUT, seq_len=SEQ_LEN, keep_last=KEEP_LAST, seed=SEED,
        small_data={"refuse_ratio": 1e-4, "warn_ratio": 1e-3, "allow_feasibility_only": ALLOW_SMALL_DATA_FEASIBILITY})
    STATE["spec_check"] = SPEC.validate_run_config(RUN_CFG)
    CFG_HASH = MF.config_hash(RUN_CFG)
    STATE["config_hash"] = CFG_HASH
    STATE["v5_diagnosis"] = Q.diagnose_v5(os.path.join(str(SPEC.ROOT), "runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json"))["findings"]
    SPEC_OK = True
    print(json.dumps(STATE["spec_check"], indent=1))
except Exception as e:
    STATE["spec_check"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:600]}"}
    stop(f"repository import / locked-spec validation failed: {type(e).__name__}: {str(e)[:300]}")
""")
md("""
## 3. Validated V5 offload code path — OWNER ACTION REQUIRED

**PASTE VALIDATED V5 OFFLOAD CELLS HERE (unchanged)**, in the empty code cell below, or set `V5_OFFLOAD_PATH` to an
exported `.py` of those cells and `V5_OFFLOAD_SHA256` to its SHA-256. Then define these thin wrappers around the V5 code
(the V6 cells only call them; they must keep every V5 setting: pinned revision, NF4/BF16, rank 64 / alpha 128 all-linear,
FP32 disk endpoints with 2 MiB writes + private mmap, CPU endpoint routes, per-parameter CPU gradient offload,
CPU AdamW, micro-batch 1, 0.90 VRAM guard):

| function | contract |
|---|---|
| `v5_load_model(locked_spec, lora_dropout)` | returns `(peft_model, tokenizer)` exactly as V5 prepares them (`lora_dropout` is the only change from V5's 0.0) |
| `v5_make_optimizer(model, lr, weight_decay)` | the V5 CPU AdamW (`torch.optim` API; V6 overwrites `param_groups[*]["lr"]` every step) |
| `v5_train_step(model, optimizer, input_ids, labels)` | one V5 micro-batch: forward/backward through the offload path, grad clip, CPU AdamW step; returns float loss; raises on non-finite values or guard breach |
| `v5_eval_loss(model, input_ids, labels)` | no-grad mean token loss through the same path |
| `v5_generate(model, tokenizer, messages, max_new_tokens)` | greedy reply text (used by the quality gate) |
| `v5_load_tokenizer(locked_spec)` *(optional)* | the pinned tokenizer (default: `AutoTokenizer` at the pinned revision); loaded before the model so the small-data guard can refuse early |
| `v5_optimizer_param_keys(model, optimizer)` *(optional)* | PEFT key per optimizer parameter, if V5's optimizer holds CPU copies instead of the model's parameters |

`input_ids` / `labels` are Python lists from `vincent.quant.training.data.encode_chat` (labels -100 outside assistant
turns). Without these functions the notebook stops here before any model load.
""")
code("""
# >>> PASTE VALIDATED V5 OFFLOAD CELLS HERE (unchanged), then define the v5_* wrappers listed above. <<<
""")
code("""
V5_REQUIRED = ("v5_load_model", "v5_make_optimizer", "v5_train_step", "v5_eval_loss", "v5_generate")
if go("v5_offload"):
    try:
        if V5_OFFLOAD_PATH:
            with open(V5_OFFLOAD_PATH, "rb") as fh:
                _src = fh.read()
            _sha = hashlib.sha256(_src).hexdigest()
            if not V5_OFFLOAD_SHA256 or _sha != V5_OFFLOAD_SHA256.lower():
                stop(f"V5_OFFLOAD_PATH sha256 {_sha} does not match the pinned V5_OFFLOAD_SHA256")
            else:
                exec(compile(_src, V5_OFFLOAD_PATH, "exec"), globals())
                STATE["stages"]["v5_offload"] = {"source": V5_OFFLOAD_PATH, "sha256": _sha}
        if not STATE["stop"]:
            _missing = [n for n in V5_REQUIRED if not callable(globals().get(n))]
            if _missing:
                stop(f"V5 offload interface missing {_missing}: paste the validated V5 offload cells (or set "
                     "V5_OFFLOAD_PATH) and define the wrappers; V6 does not re-implement the offload")
            else:
                STATE["stages"].setdefault("v5_offload", {"source": "pasted cells"})
    except Exception as e:
        stop(f"V5 offload code failed to load: {type(e).__name__}: {str(e)[:300]}")
""")
md("## 4. Data: disjoint splits, split guard, small-data guard, curriculum, assistant-only encoding")
code("""
if go("data", need_minutes=5):
    try:
        from transformers import AutoTokenizer
        _train = D.load_chat_jsonl(TRAIN_JSONL)
        _val = D.load_chat_jsonl(VALIDATION_JSONL)
        _test = D.load_chat_jsonl(TEST_JSONL) if TEST_JSONL else D.rows_from_eval_set(EVAL_SET_DIR)
        GUARD = D.SplitGuard(_train, _val, _test)      # refuses overlapping prompts; records any early test access
        del _test
        if callable(globals().get("v5_load_tokenizer")):
            TOK = v5_load_tokenizer(SPEC.LOCKED)                                # noqa: F821 - optional V5 wrapper
        else:
            TOK = AutoTokenizer.from_pretrained(SPEC.LOCKED["base_model"], revision=SPEC.LOCKED["revision"],
                                                trust_remote_code=False)
        TKW = {"enable_thinking": False}
        ORDER = D.curriculum_order(GUARD.train, n_buckets=3, replay_fraction=0.25, seed=SEED)
        ENC_TRAIN = [D.encode_chat(TOK, r["messages"], SEQ_LEN, TKW) for r in ORDER]
        ENC_VAL = [D.encode_chat(TOK, r["messages"], SEQ_LEN, TKW) for r in GUARD.validation]
        _uniq = D.token_stats(D.encode_chat(TOK, r["messages"], SEQ_LEN, TKW) for r in GUARD.train)
        _passes = MAX_STEPS * sum(len(i) for i, _ in ENC_TRAIN) / max(1, len(ENC_TRAIN)) / max(1, _uniq["input_tokens"])
        SMALL = Q.small_data_guard(_uniq["assistant_tokens"], SPEC.LOCKED["lora"]["trainable_parameters"],
                                   planned_token_passes=_passes, allow_feasibility_only=ALLOW_SMALL_DATA_FEASIBILITY)
        RUN_MANIFEST = MF.run_manifest(RUN_CFG, splits={"train": GUARD.train, "validation": GUARD.validation},
                                       train_order=ORDER)
        RUN_MANIFEST["test_sha256_commitment"] = GUARD.test_sha256
        STATE["stages"]["data"] = {"sizes": GUARD.sizes(), "train_tokens": _uniq, "small_data": SMALL,
                                   "validation_tokens": D.token_stats(ENC_VAL), "run_manifest": RUN_MANIFEST}
        print(json.dumps(STATE["stages"]["data"], indent=1, default=str))
    except Q.SmallDataRefused as e:
        stop(f"small-data guard refused training: {e}")
    except Exception as e:
        stop(f"data preparation failed: {type(e).__name__}: {str(e)[:300]}")
""")
md("""
## 5. Training: LR schedule, validation early stopping, persistent checkpoints, best-adapter restore
Step 0 (adapter B = 0, i.e. the base model) is evaluated and checkpointed too: if no step beats it on validation,
the selected adapter is the untrained one and the report says training did not help.
""")
code("""
if go("train", need_minutes=15):
    try:
        import torch
        MODEL, _tok_model = v5_load_model(SPEC.LOCKED, LORA_DROPOUT)          # noqa: F821 - from the V5 cells
        STATE["stages"]["lora_targets"] = SPEC.validate_peft_model(MODEL)    # 448 targets, 536,870,912 params
        OPT = v5_make_optimizer(MODEL, LR, WEIGHT_DECAY)                     # noqa: F821
        PARAM_KEYS = v5_optimizer_param_keys(MODEL, OPT) if callable(globals().get("v5_optimizer_param_keys")) else None  # noqa: F821
        SCHED = Q.LRSchedule.from_fraction(LR, MAX_STEPS, WARMUP_FRACTION, MIN_LR_FRACTION)
        STORE = AS.AdapterCheckpointStore(CKPT_DEST, keep_last=KEEP_LAST)
        STOPPER = Q.EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA)
        SEL = Q.SelectionLog(GUARD, run={"config_hash": CFG_HASH, "lr": LR, "spec_sha256": SPEC.LOCKED_SHA256})
        PEFT_CFG = MODEL.peft_config["default"].to_dict() if hasattr(MODEL, "peft_config") else None
        if PEFT_CFG is not None:
            PEFT_CFG = json.loads(json.dumps(PEFT_CFG, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
        LINEAGE = {"base_model": SPEC.LOCKED["base_model"], "revision": SPEC.LOCKED["revision"],
                   "git_commit": RUN_MANIFEST["git"]["commit"], "parent_manifest_sha256": ""}

        def val_loss():
            vals = [v5_eval_loss(MODEL, i, l) for i, l in ENC_VAL]           # noqa: F821
            return sum(vals) / len(vals)

        def checkpoint(step, vl, with_opt):
            e = STORE.save(MODEL, step=step, metrics={"validation_loss": vl}, config_hash=CFG_HASH,
                           dataset_sha256=GUARD.train_sha256, spec_sha256=SPEC.LOCKED_SHA256, lineage=LINEAGE,
                           optimizer=OPT if with_opt else None, param_keys=PARAM_KEYS, adapter_config=PEFT_CFG,
                           trainer_state={"stopper": STOPPER.state(), "considered": SEL.considered,
                                          "config_hash": CFG_HASH})
            SEL.consider(step, vl, {"id": e["id"], "manifest_sha256": e["manifest_sha256"]})
            return e

        start = 0
        resumed = STORE.resume(MODEL, OPT if SAVE_OPTIMIZER else None, PARAM_KEYS, expect_config_hash=CFG_HASH) if RESUME else None
        if resumed:   # trainer_state was written before this checkpoint's own selection update: replay it
            start = int(resumed["step"])
            _ck, _vl = resumed["checkpoint"], resumed["checkpoint"]["metrics"]["validation_loss"]
            STOPPER = Q.EarlyStopper.from_state(resumed["stopper"])
            SEL.considered = list(resumed["considered"]) + [{"step": start, "validation_loss": _vl,
                                  "checkpoint": {"id": _ck["id"], "manifest_sha256": _ck["manifest_sha256"]}}]
            STOPPER.update(start, _vl, _ck["id"])
            STORE.protected = {STOPPER.best_ref}
            STATE["stages"]["resumed_from"] = {**_ck, "optimizer_state_restored": SAVE_OPTIMIZER}
        else:
            vl0 = val_loss()
            e0 = checkpoint(0, vl0, False)
            STOPPER.update(0, vl0, e0["id"])
            STORE.protected = {STOPPER.best_ref}
        losses, lrs = [], []
        for step in range(start, MAX_STEPS):
            if minutes_left() < 3:
                stop("cooperative time budget reached during training"); break
            lr = SCHED.apply(OPT, step)
            ids, labels = ENC_TRAIN[step % len(ENC_TRAIN)]
            t = time.perf_counter()
            loss = float(v5_train_step(MODEL, OPT, ids, labels))               # noqa: F821
            if not math.isfinite(loss):
                stop(f"non-finite training loss at step {step}"); break
            if time.perf_counter() - t > STEP_TIMEOUT_S:
                stop(f"step {step} exceeded STEP_TIMEOUT_S"); break
            losses.append(loss); lrs.append(lr)
            if (step + 1) % EVAL_EVERY == 0 or step + 1 == MAX_STEPS:
                vl = val_loss()
                e = checkpoint(step + 1, vl, SAVE_OPTIMIZER)
                halt = STOPPER.update(step + 1, vl, e["id"])
                STORE.protected = {STOPPER.best_ref}
                print(f"step {step + 1}: lr {lr:.2e} train {loss:.4f} validation {vl:.4f} best@{STOPPER.best_step}")
                if halt:
                    break
        RESTORED = STORE.restore_selected(STOPPER.best_ref, MODEL)
        SEL_PATH = os.path.join(str(AS.resolve_destination(CKPT_DEST)), "selection_log.json")
        STATE["selection"] = SEL.write(SEL_PATH, STOPPER)        # finalizes the split guard
        STATE["stages"]["training"] = {"steps_run": len(losses), "losses": losses, "lrs": lrs,
            "stopped_early": STOPPER.stopped, "best_step": STOPPER.best_step, "best_validation_loss": STOPPER.best,
            "restored": {"id": RESTORED["id"], "manifest_sha256": RESTORED["_manifest_sha256"],
                         "fallback": RESTORED["fallback"]}, "checkpoint_skipped": STORE.skipped,
            "training_helped_on_validation": STOPPER.best_step not in (0, None),
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else None}
        print(json.dumps(STATE["stages"]["training"], indent=1, default=str))
    except Exception as e:
        stop(f"training failed: {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc()
""")
md("""
## 6. Quality-gate evaluation (after selection; guarded import)
Uses `vincent.quant.evaluation.notebook_api`: candidate and base (adapter disabled, or a `BASE_REPLIES` recording)
replies on the frozen test set `EVAL_SET_DIR` are recorded, replay-scored by executed checkers, and gated (paired gain,
family/funding/risk non-regression, loss, format errors, contamination, selection log). Read only after
`selection_log.json` was written; without `EVAL_SET_DIR` the run records `unavailable` and cannot claim quality.
""")
code("""
if go("quality_gate"):
    try:
        if not EVAL_SET_DIR:
            STATE["quality_gate"] = {"status": "unavailable", "reason": "EVAL_SET_DIR (frozen test eval set) not set"}
        else:
            from vincent.quant.evaluation import notebook_api as NBA
            from vincent.quant.evaluation import datasets as QD
            _es = QD.load_eval_set(EVAL_SET_DIR)                       # integrity-checked, read only after selection
            _gen = lambda messages: v5_generate(MODEL, TOK, messages, 256)   # noqa: F821
            _out = os.path.join(str(AS.resolve_destination(CKPT_DEST)), "quality_gate")
            os.makedirs(_out, exist_ok=True)
            _cand = os.path.join(_out, "candidate_replies.jsonl")
            NBA.record_replies(_gen, _es, _cand)
            _base = BASE_REPLIES or os.path.join(_out, "base_replies.jsonl")
            if not BASE_REPLIES:
                if not hasattr(MODEL, "disable_adapter"):
                    raise RuntimeError("base replies need MODEL.disable_adapter() or a BASE_REPLIES recording")
                with MODEL.disable_adapter():
                    NBA.record_replies(_gen, _es, _base)
            _rep = NBA.evaluate_candidate(eval_set_dir=EVAL_SET_DIR, train_paths=[TRAIN_JSONL],
                                          selection_log_path=SEL_PATH, base_replies=_base, candidate_replies=_cand,
                                          out_dir=_out, model=SPEC.LOCKED["base_model"],
                                          revision=CFG_HASH)
            STATE["quality_gate"] = {"status": "ran", "entry_point": "notebook_api.evaluate_candidate", "result": _rep}
    except Exception as e:
        STATE["quality_gate"] = {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:300]}"}
    print(json.dumps({k: v for k, v in (STATE.get("quality_gate") or {}).items() if k != "result"}, indent=1, default=str))
    _r = (STATE.get("quality_gate") or {}).get("result") or {}
    print("promotable:", _r.get("promotable"), "failed checks:", _r.get("failed"))
""")
md("## 7. Consolidated report (always runs)")
code("""
_tr = STATE["stages"].get("training", {})
_sel = STATE.get("selection") or {}
_qg = STATE.get("quality_gate") or {"status": "not_run"}
REPORT = {"verdict": "DRY_RUN" if not RUN else ("TRAINING_COMPLETED" if _tr and not STATE["stop"] else "FAIL"),
          "notebook_build": "V6_QUALITY", "stopped_reason": STATE["stop"], "spec_check": STATE.get("spec_check"),
          "config_hash": STATE.get("config_hash"), "params": STATE["params"], "stages": STATE["stages"],
          "selection": {k: _sel.get(k) for k in ("split_used_for_selection", "test_accessed", "chosen", "stopped_early")},
          "quality_gate": _qg,
          "quality_claim_allowed": bool(_qg.get("status") == "ran" and isinstance(_qg.get("result"), dict)
                                        and _qg["result"].get("promotable") is True and not _sel.get("test_accessed", True)
                                        and (STATE["stages"].get("data", {}).get("small_data", {}).get("quality_claim_allowed"))),
          "v5_offload_reimplemented_here": False, "rtx_equivalence_verified": False, "promotion_allowed": False,
          "elapsed_minutes": round((time.time() - T0) / 60, 2)}
print(json.dumps(REPORT, indent=1, default=str))
""")

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "application/vnd.databricks.v1+notebook": {"notebookName": "vincent_quant_32b_a10_v6_quality", "language": "python",
                                                    "widgets": {}, "dashboards": [], "notebookMetadata": {}},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def render() -> str:
    for i, c in enumerate(NOTEBOOK["cells"]):
        c["id"] = f"cell-{i:02d}"
    return json.dumps(NOTEBOOK, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = render()
    if a.check:
        sys.exit(0 if OUT.exists() and OUT.read_text(encoding="utf-8") == text else 1)
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
