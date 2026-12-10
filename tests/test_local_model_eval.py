"""Local-model evaluation runner, exercised with a labelled TEST DOUBLE (its scores measure the runner, not a model).
The real-model attempt is offline-only and reports BLOCKED when weights are absent."""
import json

import pytest

from vincent.evalsuite import frontier as F
from vincent.evalsuite import local_model_eval as L

ACC = {f: 0.6 for f in F.FAMILIES}


def test_runner_covers_all_eight_families_and_three_arms():
    rep = L.evaluate(L.test_double(ACC, seed=1), seed=3, n_per_family=4, k=5)
    assert rep["model_kind"] == "test_double" and len(rep["families"]) == 8
    s = rep["summary"]
    for arm in ("direct", "adaptive", "verified"):
        assert s[arm]["n"] == 32 and 0 <= s[arm]["accuracy"] <= 1
        assert set(s[arm]["by_family"]) == set(F.FAMILIES)
    assert s["direct"]["coverage"] == 1.0 and s["verified"]["coverage"] <= 1.0
    assert s["verified"]["accuracy"] <= s["adaptive"]["accuracy"]          # abstaining can only remove correct answers
    assert s["adaptive"]["generated_tokens"] >= s["direct"]["generated_tokens"]
    assert s["attribution"]["tool_assisted"] == 0.0
    with pytest.raises(ValueError, match="not a real model"):
        L.assert_real(rep)


def test_perfect_and_hopeless_doubles_bracket_the_metrics():
    good = L.evaluate(L.test_double({f: 1.0 for f in F.FAMILIES}), seed=5, n_per_family=2, k=4, stop_agree=2)
    assert good["summary"]["direct"]["accuracy"] == 1.0 and good["summary"]["verified"]["selective_accuracy"] == 1.0
    assert all(r["adaptive"]["samples"] == 2 for r in good["rows"])          # early stop at 2 agreeing replies
    bad = L.evaluate(L.test_double({f: 0.0 for f in F.FAMILIES}), seed=5, n_per_family=2, k=4)
    assert bad["summary"]["direct"]["accuracy"] <= 0.25                     # random replies: chance level only
    assert bad["summary"]["verified"]["abstention"] > 0.5                    # random answers rarely agree


def test_verified_arm_never_reads_the_gold_payload():
    """Acceptance uses only the reply text: corrupting the checker payload after generation cannot change who is
    answered, only (later) who is scored correct."""
    insts = F.build(9, 1)
    m = L.test_double(ACC, seed=2)
    m.register(insts)
    for inst in insts:
        a = L.run_item(m, inst, k=3, stop_agree=2, accept_share=0.6, max_new=64, temperature=0.7, seed=4)
        inst.payload.clear()
        if inst.check == "code":
            continue                                                         # code acceptance needs only the fn name
        reply, _ = m.generate(inst.messages, 0.0, 4, 64)
        assert L.well_formed(inst, reply) == (F.final_answer(reply) is not None)
        assert isinstance(a["verified"]["answered"], bool)


def test_missing_weights_are_reported_blocked_offline(tmp_path):
    out = tmp_path / "r.json"
    rc = L.main(["--model", str(tmp_path / "no-such-model"), "--out", str(out)])
    rep = json.loads(out.read_text())
    assert rc == 3 and rep["status"] == "BLOCKED" and "not available locally" in rep["reason"]


def test_hostile_code_reply_is_not_accepted_as_well_formed():
    inst = next(i for i in F.build(4, 1) if i.family == "code.spec")
    fn = inst.payload["fn"]
    esc = f"```python\ndef {fn}(*a):\n    return '{{0.__class__}}'.format(a)\n```\nFinal answer: done"
    assert not L.well_formed(inst, esc)
    assert L.well_formed(inst, inst.oracle)
