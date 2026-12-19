"""Offline, stdlib-only tests for the unified loop. No model, network, torch or private data."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from vincent.agents.adaptive_repair import Config, Verdict, digest
from vincent.learning_core import tasks as T
from vincent.learning_core.cycle import CheckpointGuard
from vincent.unified import curate as C
from vincent.unified.correction import AnswerCorrector, correct_code
from vincent.unified.loop import run_iteration
from vincent.unified.promotion import CheckpointRegistry, EvalReceipt, ProductionPointer, PromotionGate
from vincent.unified.provenance import Experience, ExperienceStore
from vincent.unified.queue_bridge import Hypothesis, Receipt, SharedResearchState, propose_next
from vincent.unified.selfmod import SelfModGuard, is_protected
from vincent.unified.verification import (answer_experience, first_divergence, gold_experience, task_from_spec,
                                          task_spec, verify_answer)
from experiments.agentic_repair_fixture import PATH, source, verifier

MODE = "scratch2"


def tasks(n, fam=("add", "sub"), split="train", seed=1):
    return T.generate(n, split=split, families=list(fam), levels=[2, 3], seed=seed, strict=False)


class Dir(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.dir = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()


class StoreTests(Dir):
    def test_routing_and_trainable(self):
        s = ExperienceStore(self.dir / "s")
        t = tasks(2)[0]
        good = answer_experience(t, T.render_response(t, MODE), MODE, origin="model_greedy", proposer="m", lineage="x")
        bad = answer_experience(t, "ANSWER: 99999999", MODE, origin="model_sample", proposer="m", lineage="x")
        s.add(good); s.add(bad)
        self.assertEqual(good.verdict, "verified"); self.assertEqual(bad.verdict, "rejected")
        self.assertEqual([e.id for e in s.trainable()], [good.id])
        self.assertEqual(len(s.quarantined()), 1)

    def test_unfaithful_process_is_uncertain_and_never_trainable(self):
        s = ExperienceStore(self.dir / "s")
        t = [x for x in tasks(20) if x.family == "add"][0]
        canon = T.render_response(t, MODE)
        # right final number, corrupted scratchpad
        text = "9+9+9=9\n" + canon.split("\n")[-1] if "\n" in canon else canon + " "
        e = answer_experience(t, text, MODE, origin="model_greedy", proposer="m", lineage="x")
        self.assertTrue(T.verify(t, text, MODE))
        self.assertEqual(e.verdict, "uncertain")
        s.add(e)
        self.assertEqual(s.trainable(), [])

    def test_mislabeled_verified_rejected(self):
        with self.assertRaises(ValueError):
            Experience("answer", {}, "x", "model_greedy", "verified", ("a",), False, "none").validate()
        with self.assertRaises(ValueError):
            Experience("answer", {}, "x", "model_greedy", "verified", ("a", "b"), False, "none").validate()

    def test_tamper_detected_and_idempotent(self):
        s = ExperienceStore(self.dir / "s")
        t = tasks(2)[0]
        e = gold_experience(t, MODE, lineage="x")
        s.add(e); s.add(e)
        self.assertEqual(len(s.verified()), 1)
        p = self.dir / "s" / "verified.jsonl"
        p.write_text(p.read_text().replace("ANSWER", "ANSWEX"))
        with self.assertRaises(RuntimeError):
            s.verified()

    def test_self_verification_forbidden(self):
        t = tasks(2)[0]
        with self.assertRaises(ValueError):
            verify_answer(t, "x", MODE, proposer="learning_core.audit")


class VerificationTests(unittest.TestCase):
    def test_spec_roundtrip_and_forgery(self):
        for t in tasks(30, ("add", "sub", "mul", "pnl", "mod")):
            self.assertEqual(task_from_spec(task_spec(t)), t)
        spec = task_spec(tasks(2)[0]); spec["answer"] += 1
        with self.assertRaises(ValueError):
            task_from_spec(spec)

    def test_divergence_prefix_does_not_leak(self):
        t = [x for x in tasks(40, ("add",)) if len(x.steps2) >= 2][0]
        canon = T.render_response(t, MODE)
        broken = canon[:canon.index(";") + 2] + "zzz" if ";" in canon else canon[:3] + "zzz"
        cut = first_divergence(t, broken, MODE)
        self.assertTrue(canon.startswith(broken[:cut]))
        self.assertLess(cut, len(canon))
        self.assertNotIn("ANSWER", broken[:cut])


class CorrectionTests(Dir):
    def test_backtrack_recovers_from_verified_prefix(self):
        store = ExperienceStore(self.dir / "s")
        t = [x for x in tasks(40, ("add",)) if len(x.steps2) >= 2][0]
        canon = T.render_response(t, MODE)
        calls = []

        def gen(task, prefix, k):
            calls.append((prefix, k))
            if k == 0:
                return canon[:canon.index(";") + 2] + "0+0+0=7\nANSWER: 1" if ";" in canon else "ANSWER: 1"
            return canon[len(prefix):] if prefix else canon     # completes from the verified prefix
        out = AnswerCorrector(store, gen, mode=MODE, allow_gold=False).run(t)
        self.assertIn(out.solved_by, ("backtrack", "greedy"))
        self.assertEqual(len([c for c in calls if c[1] == 0]), 1)
        self.assertTrue(store.trainable())
        self.assertTrue(any(e.origin == "model_greedy" for e in store.quarantined()) or out.solved_by == "greedy")

    def test_unrecoverable_uses_gold_only_when_allowed(self):
        t = tasks(3)[0]
        wrong = lambda task, p, k: "ANSWER: -1"
        s1 = ExperienceStore(self.dir / "a")
        o1 = AnswerCorrector(s1, wrong, mode=MODE, allow_gold=False).run(t)
        self.assertEqual(o1.solved_by, "none"); self.assertEqual(s1.trainable(), [])
        s2 = ExperienceStore(self.dir / "b")
        o2 = AnswerCorrector(s2, wrong, mode=MODE, allow_gold=True).run(t)
        self.assertEqual(o2.solved_by, "gold")
        self.assertEqual([e.origin for e in s2.trainable()], ["programmatic_gold"])
        self.assertGreaterEqual(len(s2.quarantined()), 1)


class _Backend:
    def __init__(self, answers):
        self.a = iter(answers)

    def generate(self, messages, max_tokens, temperature):
        return {"text": next(self.a), "prompt_tokens": 3, "completion_tokens": 5}


def reply(op):
    return json.dumps({"path": PATH, "expected_sha256": digest(source("-")), "replacement": source(op)})


class CodeTests(Dir):
    def run_code(self, answers, second):
        store = ExperienceStore(self.dir / "c")
        guard = SelfModGuard()
        snap = {PATH: source("-")}
        out = correct_code(store, _Backend(answers), snap, PATH, "fix", verifier("+", "public"), guard,
                           independent_verify=second, config=Config(attempts=3))
        return store, guard, snap, out

    def test_verified_patch_needs_two_verifiers(self):
        store, guard, snap, out = self.run_code([reply("*"), reply("+")], verifier("+", ""))
        self.assertEqual(out.status, "verified_patch")
        self.assertTrue(out.patch.diff)
        self.assertEqual([e.verdict for e in store.verified()], ["verified"])
        self.assertTrue(any(e.note == "regression" for e in store.quarantined()))

    def test_independent_verifier_can_veto(self):
        store, guard, snap, out = self.run_code([reply("+")], lambda v: Verdict(0, 2, 2, 2))
        self.assertEqual(out.status, "independent_verifier_rejected")
        self.assertIsNone(out.patch)
        self.assertEqual(store.trainable(), [])

    def test_apply_stale_and_rollback(self):
        store, guard, snap, out = self.run_code([reply("+")], verifier("+", ""))
        tree = guard.apply(snap, out.patch)
        self.assertEqual(tree[PATH], source("+"))
        self.assertEqual(snap[PATH], source("-"))
        with self.assertRaises(RuntimeError):
            guard.apply(tree, out.patch)                    # stale base
        self.assertEqual(guard.rollback(tree, out.patch)[PATH], source("-"))

    def test_protected_paths(self):
        for p in ("vercel.json", ".github/workflows/x.yml", "vincent/security/a.py", "vincent/unified/promotion.py",
                  "models/candidate.pt", "AGENTS.md", "scripts/vercel_release_guard.py", "../x.py",
                  "vincent/learning_core/cycle.py", "tests/test_x.py"):
            self.assertTrue(is_protected(p), p)
            with self.assertRaises(PermissionError):
                SelfModGuard().check_path(p)
        SelfModGuard().check_path("vincent/agents/fixture_math.py")

    def test_candidate_writes_stay_in_research_dir(self):
        g = SelfModGuard()
        research = self.dir / "research"
        research.mkdir()
        g.write_candidate({PATH: source("+")}, research / "c1", research_root=research)
        self.assertTrue((research / "c1" / PATH).exists())
        with self.assertRaises(PermissionError):
            g.write_candidate({PATH: "x"}, self.dir / "prod", research_root=research)


def receipt(vals, ret=None, cor=None, ev=("e1", "e2"), tr=("t1",), indep=True):
    return EvalReceipt("hidden", [0, 1], dict(enumerate(vals)), dict(enumerate(ret or [])), dict(enumerate(cor or [])),
                       ev, tr, indep)


class PromotionTests(Dir):
    gate = PromotionGate()

    def test_accepts_real_gain_over_incumbent_and_control(self):
        d = self.gate.decide(receipt([.50, .52], [.80, .80]), receipt([.40, .41], [.80, .80]), receipt([.44, .45]))
        self.assertEqual(d["decision"], "accepted", d["reasons"])

    def test_rejects_gain_that_a_matched_control_explains(self):
        d = self.gate.decide(receipt([.50, .52], [.8, .8]), receipt([.40, .41], [.8, .8]), receipt([.50, .52]))
        self.assertEqual(d["decision"], "rejected")
        self.assertTrue(any("control" in r for r in d["reasons"]))

    def test_rejects_each_failure_mode(self):
        base, ctl = receipt([.4, .4], [.8, .8]), receipt([.4, .4])
        cases = {
            "one seed regresses": receipt([.6, .39], [.8, .8]),
            "retention": receipt([.6, .6], [.7, .7]),
            "leak": receipt([.6, .6], [.8, .8], tr=("e1",)),
            "dependent evaluator": receipt([.6, .6], [.8, .8], indep=False),
            "no retention measured": receipt([.6, .6]),
        }
        for name, cand in cases.items():
            self.assertEqual(self.gate.decide(cand, base, ctl)["decision"], "rejected", name)
        self.assertEqual(self.gate.decide(receipt([.6, .6], [.8, .8]), base, None)["decision"], "rejected")

    def test_correction_reliability_regression_blocks(self):
        d = self.gate.decide(receipt([.6, .6], [.8, .8], [.5, .5]), receipt([.4, .4], [.8, .8], [.7, .7]), receipt([.4, .4]))
        self.assertEqual(d["decision"], "rejected")

    def test_lineage_and_original_protection(self):
        orig = self.dir / "orig.bin"; orig.write_bytes(b"original")
        guard = CheckpointGuard(self.dir / "m.json")
        reg = CheckpointRegistry(self.dir / "reg", guard)
        o = reg.register_original(orig)
        cand = self.dir / "cand.bin"; cand.write_bytes(b"candidate")
        c = reg.register_candidate(cand, o, "cfg1")
        self.assertEqual(reg.lineage(c), [c, o])
        with self.assertRaises(RuntimeError):
            reg.register_candidate(orig, o, "cfg1")                 # an original is never a candidate target
        with self.assertRaises(ValueError):
            reg.register_candidate(cand, c, "cfg2")                 # byte-identical to its parent
        with self.assertRaises(ValueError):
            reg.register_candidate(cand, "0" * 64, "cfg3")
        reg.mark(c, "promoted_research")
        self.assertEqual(reg.research_incumbent(o), c)
        orig.write_bytes(b"tampered")
        with self.assertRaises(RuntimeError):
            guard.verify_originals()

    def test_production_pointer_is_read_only(self):
        with self.assertRaises(PermissionError):
            ProductionPointer(self.dir / "p").set("x")


class CurateTests(Dir):
    def test_gates_and_replay(self):
        s = ExperienceStore(self.dir / "s")
        ts = tasks(60, ("add", "sub", "mod"), split="train")
        for t in ts:
            s.add(gold_experience(t, MODE, lineage="x"))
        blocked = {ts[0].sid, ts[1].sid}
        ex, drops = C.curate(s, mode=MODE, blocked_sids=blocked, cap_per_cell=5)
        self.assertEqual(drops["decontaminated"], 2)
        self.assertTrue(all(e.task.split == "train" and e.task.sid not in blocked for e in ex))
        self.assertTrue(all(sum(1 for e in ex if (e.task.family, e.task.level) == c) <= 5 for c in {(e.task.family, e.task.level) for e in ex}))
        plan = C.mix_with_replay(ex[:5], ex[5:10], 4000, 0.3, random.Random(0))
        share = sum(p in ex[5:10] for p in plan) / len(plan)
        self.assertAlmostEqual(share, 0.3, delta=0.04)
        with self.assertRaises(ValueError):
            C.mix_with_replay(ex, ex, 10, 1.0, random.Random(0))

    def test_non_train_split_dropped(self):
        s = ExperienceStore(self.dir / "s")
        for t in tasks(10, split="test"):
            s.add(gold_experience(t, MODE, lineage="x"))
        ex, drops = C.curate(s, mode=MODE)
        self.assertEqual(ex, []); self.assertEqual(drops["not_train_split"], 10)


class BridgeTests(Dir):
    def test_identity_is_stable_and_shared(self):
        a = Hypothesis("B_learning_core", "x", {"resp": "scratch2", "seed": 0}, "ck")
        b = Hypothesis("B_learning_core", "x", {"resp": "scratch2", "seed": 7}, "ck")
        c = Hypothesis("C_adaptive_repair", "x", {"resp": "scratch2"}, "ck")
        self.assertEqual(a.experiment_id, b.experiment_id)
        self.assertNotEqual(a.experiment_id, c.experiment_id)
        self.assertNotEqual(a.experiment_id, Hypothesis("B_learning_core", "x", a.config, "other").experiment_id)

    def test_duplicate_prevention_and_negative_memory(self):
        st = SharedResearchState(self.dir / "r.jsonl")
        h = Hypothesis("B_learning_core", "x", {"a": 1, "hypothesis": "x"}, "ck")   # same shape propose_next builds
        self.assertTrue(st.admit(h))
        st.record(Receipt(h.experiment_id, h.system, h.name, h.config_hash, "ck", h.execution, "stand_in", "pending"))
        self.assertTrue(st.admit(h))                               # pending does not block
        st.record(Receipt(h.experiment_id, h.system, h.name, h.config_hash, "ck", h.execution, "stand_in", "rejected"))
        self.assertFalse(st.admit(h))
        reg = [{"name": "x", "mutation": {"a": 1}}, {"name": "y", "mutation": {"a": 2}}]
        self.assertEqual(propose_next(st, reg, "ck").name, "y")

    def test_receipts_never_invent_run_ids(self):
        with self.assertRaises(ValueError):
            Receipt("i", "B_learning_core", "h", "c", "p", "databricks_private_cpu", "actual_model", "accepted").validate()
        with self.assertRaises(ValueError):
            Receipt("i", "B_learning_core", "h", "c", "p", "github_public_cpu", "stand_in", "pending", run_id="abc").validate()
        Receipt("i", "B_learning_core", "h", "c", "p", "github_public_cpu", "public_proxy", "accepted", run_id="50460734285").validate()


class LoopTests(Dir):
    def make(self, generate, allow_gold=True, gain=True):
        store = ExperienceStore(self.dir / "s")
        state = SharedResearchState(self.dir / "r.jsonl")
        seen = {}

        def train(plan):
            seen["plan"] = plan
            return "h"

        def ev(handle, who):
            v = {"candidate": [.5, .5] if gain else [.4, .4], "incumbent": [.4, .4], "control": [.4, .4]}[who]
            return receipt(v, [.8, .8], [.6, .6])
        h = Hypothesis("U_unified", "loop", {"k": 1}, "ck")
        rep = run_iteration(store=store, state=state, hypothesis=h, tasks=tasks(24), generate=generate, train_fn=train,
                            eval_fn=ev, blocked_sids=set(), mode=MODE, n_train_items=64, allow_gold=allow_gold)
        return store, state, seen, rep, h

    def test_end_to_end_promotes_only_with_evidence(self):
        store, state, seen, rep, h = self.make(lambda t, p, k: "ANSWER: -1")
        self.assertEqual(rep.decision["decision"], "accepted")
        for ex in seen["plan"]:
            self.assertEqual(ex.response.strip(), T.render_response(ex.task, MODE).strip())
        quarantined = {e.id for e in store.quarantined()}
        self.assertFalse(quarantined & {ex.experience_id for ex in seen["plan"]})
        self.assertFalse(state.admit(h))

    def test_no_gain_is_rejected_and_remembered(self):
        _, state, _, rep, h = self.make(lambda t, p, k: "ANSWER: -1", gain=False)
        self.assertEqual(rep.decision["decision"], "rejected")
        self.assertFalse(state.admit(h))

    def test_nothing_trainable_blocks_training(self):
        _, state, seen, rep, _ = self.make(lambda t, p, k: "ANSWER: -1", allow_gold=False)
        self.assertEqual(rep.decision["decision"], "blocked")
        self.assertNotIn("plan", seen)

    def test_duplicate_iteration_refused(self):
        store, state, seen, rep, h = self.make(lambda t, p, k: "ANSWER: -1")
        with self.assertRaises(RuntimeError):
            run_iteration(store=store, state=state, hypothesis=h, tasks=tasks(4), generate=lambda t, p, k: "x",
                          train_fn=lambda p: None, eval_fn=lambda h, w: None, blocked_sids=set())


if __name__ == "__main__":
    unittest.main()
