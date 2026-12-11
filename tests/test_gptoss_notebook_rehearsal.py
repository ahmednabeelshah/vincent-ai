"""G15 dress rehearsal: execute every cell of the generated Databricks notebook on CPU against a tiny GPT-OSS.

This exercises the notebook's own cell code (names, signatures, data flow between cells), which the runtime tests
reach only through `notebook_runtime`. Substitutions, all test-only and listed here:
- the device string "cuda" becomes "cpu", and torch.cuda memory queries return fixed numbers;
- hardware facts are synthetic (`fake_facts`), so receipts are written with `allow_simulation=True` and carry
  `simulation: true`. Every non-test verifier rejects them;
- the model directory holds a tiny official-layout checkpoint, so the pinned-file hash check is bypassed;
- the tokenizer is a byte-level BPE with the 21 harmony special tokens at small ids (the real tokenizer.json is
  not available in this container);
- generation is capped at a few tokens, and the profile is shrunk the same way as in the runtime tests.
Nothing here is GPU evidence.
"""
from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.test_gptoss_notebook_runtime import _REAL_LOAD, _tiny_profile, FAKE_HW
from vincent.gptoss import adapters as A
from vincent.gptoss import evaluation as EV
from vincent.gptoss import harmony as HM
from vincent.gptoss import notebook_runtime as NR
from vincent.gptoss import pipeline as PL
from vincent.gptoss import profiles as PR
from vincent.gptoss.spec import tiny_config
from vincent.gpu_readiness import hardware as HW

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "vincent_gptoss_20b_v1.ipynb"
GiB = 1024 ** 3


class NotebookExit(Exception):
    def __init__(self, payload):
        super().__init__(payload)
        self.payload = json.loads(payload)


def _fake_dbutils(widgets):
    return SimpleNamespace(
        widgets=SimpleNamespace(text=lambda name, default: widgets.setdefault(name, default),
                                get=lambda name: widgets[name]),
        secrets=SimpleNamespace(get=lambda scope, key: "rehearsal-hmac-key-0123456789abcdef"),
        notebook=SimpleNamespace(exit=lambda out: (_ for _ in ()).throw(NotebookExit(out))),
    )


def _cells():
    nb = json.loads(NB.read_text())
    out = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]).replace('"cuda"', '"cpu"')
        src = src.replace("receipt_key=key)", "receipt_key=key, allow_simulation=True)")
        out.append(src)
    return out


def _byte_tokenizer(specials, out_dir):
    from tokenizers import AddedToken, Tokenizer, decoders, models
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast
    vocab = {ch: i for i, ch in enumerate(sorted(ByteLevel.alphabet()))}
    vocab.update(specials)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    tk.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in sorted(specials, key=specials.get)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|return|>", pad_token="<|endoftext|>")
    fast.save_pretrained(out_dir)
    return fast


@pytest.fixture()
def rehearsal(tmp_path, monkeypatch):
    real_specials = HM.load_special_tokens()
    small = {t: 256 + i for i, t in enumerate(sorted(real_specials, key=real_specials.get))}
    torch.manual_seed(0)
    from transformers import GptOssForCausalLM
    model_dir = PL.save_official_layout(GptOssForCausalLM(tiny_config(vocab=300)).eval(), tmp_path / "model")
    tok = _byte_tokenizer(small, model_dir)
    assert all(tok.convert_tokens_to_ids(t) == i for t, i in small.items())
    (Path(model_dir) / "LICENSE").write_text((ROOT / "configs/gptoss/gpt_oss_20b/LICENSE").read_text())

    monkeypatch.setattr(HM, "load_special_tokens", lambda *a, **k: dict(small))
    monkeypatch.setattr(PL, "check_model_dir", lambda *a, **k: [])
    monkeypatch.setattr(HW, "detect", lambda *a, **k: FAKE_HW)
    monkeypatch.setattr(PR, "load", lambda n, *a, **k: _tiny_profile(n) if n in PR.PROFILES else _REAL_LOAD(n, *a, **k))
    real_gen = EV.harmony_generate
    monkeypatch.setattr(EV, "harmony_generate", lambda m, t, max_new_tokens=1024, **k: real_gen(m, t, max_new_tokens=4, **k))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 20 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 20 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 18 * GiB)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: SimpleNamespace(total_memory=95 * GiB))
    monkeypatch.chdir(tmp_path)

    def run(mode, **extra):
        widgets = {"REPO_ROOT": str(ROOT), "MODEL_DIR": str(model_dir), "OUT_DIR": str(tmp_path / "out"),
                   "RECEIPTS_DIR": str(tmp_path / "receipts"), "MODE": mode, "MAX_STEPS": "4", "EVAL_LIMIT": "3",
                   **extra}
        ns = {"dbutils": _fake_dbutils(widgets), "__name__": "__notebook__"}
        executed = 0
        try:
            for src in _cells():
                exec(compile(src, f"<cell {executed}>", "exec"), ns)
                executed += 1
        except NotebookExit as e:
            return e.payload, executed, ns
        finally:
            monkeypatch.chdir(tmp_path)
        raise AssertionError(f"notebook ran {executed} cells without calling finish()")

    def rerun(ns, *markers):
        """Re-execute only the cells containing ``markers`` (in notebook order) in an existing namespace."""
        cells = [c for c in _cells() if any(m in c for m in markers)]
        assert len(cells) == len(markers), markers
        try:
            for src in cells:
                exec(compile(src, "<rerun>", "exec"), ns)
        except NotebookExit as e:
            return e.payload
        finally:
            monkeypatch.chdir(tmp_path)
        raise AssertionError("re-executed cells did not call finish()")

    return SimpleNamespace(run=run, rerun=rerun, tmp=tmp_path)


def test_notebook_report_validate_train_evaluate_export_end_to_end(rehearsal, monkeypatch):
    # report: preflight only
    out, n, _ = rehearsal.run("report")
    assert out["status"] == "READY" and n == 2, out   # finish() inside the preflight cell
    assert out["profile"]["fits"] is True

    # train before validation: the receipt gate blocks and nothing is trained
    out, n, ns = rehearsal.run("train", DRY_RUN="0", CONFIRM=NR.CONFIRM_PHRASE)
    assert out["status"] == "BLOCKED" and out["blockers"] == ["missing or invalid receipts"], out
    assert "RES" not in ns and not (rehearsal.tmp / "out" / "checkpoints").exists()

    # validate: writes the stress and equivalence receipts (simulation-flagged)
    out, n, _ = rehearsal.run("validate")
    assert out["status"] == "VALIDATED", out
    for e in out["equivalence"].values():
        assert e["passed"] and e["rel_l2"] <= e["bound"], e
    for e in out["stress"].values():
        assert e["passed"] and e["nonfinite_steps"] == 0, e
    receipts = sorted(p.name for p in (rehearsal.tmp / "receipts").rglob("*.json"))
    assert receipts, "validate wrote no receipts"
    for p in (rehearsal.tmp / "receipts").rglob("*.json"):
        assert json.loads(p.read_text())["simulation"] is True

    # train: gate passes, trains, evaluates on OOD and the frozen test, exports and merges
    out, n, ns = rehearsal.run("train", DRY_RUN="0", CONFIRM=NR.CONFIRM_PHRASE)
    assert out["status"] == "DONE", out
    assert n == len(_cells()) - 1                         # every cell ran; the last one called finish()
    res, dec = ns["RES"], ns["DECISION"]
    assert res["steps"] == 4 and res["best_step"] is not None
    assert dec["promote"] is False                        # a 4-step tiny model must not be promoted
    merge = out["merge"]
    assert merge["atol"] == 0.05                          # the notebook's merge tolerance is pinned here
    assert merge["passed"] and merge["max_abs_diff_merge"] <= merge["atol"], merge
    assert merge["routing"] == "replayed from the adapted model" and merge["untouched_changed"] == []
    assert merge["untouched_tensors"] > 0 and "delta_lost" in merge["merge"]
    diag = json.loads((rehearsal.tmp / "out" / "diagnostics.json").read_text())
    assert diag["trading_performance"] == EV.NOT_MEASURED
    assert (rehearsal.tmp / "out" / "adapters" / "adapters.pt").exists()
    assert (rehearsal.tmp / "out" / "selection_log.json").exists()

    # a genuinely wrong merge (every attention delta applied twice) must end MERGE_FAILED, never DONE. Only the
    # model, train (resumes from the final checkpoint: no new steps) and export cells are re-executed, in the same
    # notebook state, so the evaluation is not repeated.
    real = A.LoRALinear.delta_weight
    monkeypatch.setattr(A.LoRALinear, "delta_weight", lambda self: 2 * real(self))
    out = rehearsal.rerun(ns, "MODEL = PL.load_model(", "RES = NR.run_training(", "MERGE = PL.verify_merge(")
    assert ns["RES"]["resumed_from"] is not None
    assert out["status"] == "MERGE_FAILED", out
    assert out["merge"]["passed"] is False and out["merge"]["max_abs_diff_merge"] > out["merge"]["atol"]



A10G_HW = HW.fake_facts("NVIDIA A10G", 22.5, (8, 6))


def test_notebook_a10g_quality_validate_train_export(rehearsal, monkeypatch):
    """The A10G quality profile through the same cells, on simulated A10G facts. Additional test-only
    substitutions: the attention block is shrunk so the tiny model really runs several query blocks per layer,
    and the host memory reading is fixed (validate offloads the reference path's activations)."""
    def tiny_a10g(n, *a, **k):
        p = _tiny_profile(n)
        if n == "gptoss_a10g_quality":
            p["placement"].update(attention_score_elems=4 * 1025 * 128, loss_chunk_tokens=200)
        return p
    monkeypatch.setattr(PR, "load", lambda n, *a, **k: tiny_a10g(n) if n in PR.PROFILES else _REAL_LOAD(n, *a, **k))
    monkeypatch.setattr(HW, "detect", lambda *a, **k: A10G_HW)
    monkeypatch.setattr(NR, "host_memory_gib", lambda: 64.0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 17 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 17 * GiB)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: SimpleNamespace(total_memory=22 * GiB))
    prof = {"PROFILE": "gptoss_a10g_quality"}

    out, n, _ = rehearsal.run("report", **prof)
    assert out["status"] == "READY", out

    out, n, ns = rehearsal.run("validate", **prof)
    assert out["status"] == "VALIDATED", out
    assert ns["MEMCFG"]["attention_kernel"] == "chunked_eager" and ns["GEN_BATCH"] == 8
    assert set(out["equivalence"]) == {"synthetic_stress", "real_samples", "component_attention_sliding_attention",
                                       "component_attention_full_attention", "component_loss", "component_experts"}
    for k, e in out["equivalence"].items():
        assert e["passed"] and e["rel_l2"] <= e["bound"], (k, e)
    blocks = [a._vincent_last_blocks for a in ns["MS"].attention_modules(ns["MODEL"])]
    assert all(b > 1 for b in blocks), blocks

    out, n, ns = rehearsal.run("train", DRY_RUN="0", CONFIRM=NR.CONFIRM_PHRASE, **prof)
    assert out["status"] == "DONE", out
    assert out["merge"] is None                              # no merged BF16 model from packed experts
    assert ns["RES"]["steps"] == 4 and ns["RES"]["best_step"] is not None
    diag = json.loads((rehearsal.tmp / "out" / "diagnostics.json").read_text())
    assert diag["execution"]["loss_chunk_tokens"] == 200 and diag["profile"] == "gptoss_a10g_quality"
    sd = torch.load(rehearsal.tmp / "out" / "adapters" / "adapters.pt")
    assert sd and all(t.dtype == torch.float32 for t in sd.values())
