"""Unit & adversarial tests for tokenizer alignment, training optimization, resume, and A10G preflight."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vincent.v11_research.experiments import build_synthetic_cached_teacher_shards, build_synthetic_screening_corpus
from vincent.v11_research.teacher_cache import fuse_cached_teachers
from vincent.v11_research.tokenizer_alignment import (
    NeutralByteTokenizer,
    align_sparse_teacher_steps,
    build_cross_tokenizer_vocab_map,
    extract_student_byte_spans,
    recommend_supervision_mode,
)
from vincent.v11_research.torch_v11_adapter import build_a10g_execution_plan, inspect_torch_preflight
from vincent.v11_research.training_optimizer import (
    AdaptiveCosinePlateauLR,
    BudgetGuard,
    CompactNeuralStudent,
    EarlyStoppingController,
    ResumableCPUScreeningTrainer,
    RunCacheRegistry,
    TrainingOptimizationConfig,
    estimate_training_memory_budget,
)


class TestTokenizerAndTrainingOptimizer(unittest.TestCase):
    def test_01_unicode_byte_span_roundtrip_and_low_coverage_fallback(self) -> None:
        text = "Net profit \u20b9500 after \u20ac12 fee & \u00a5300 rebate."
        tok = NeutralByteTokenizer.train([text, "Net profit after fee rebate."], num_merges=24)
        ids, spans = extract_student_byte_spans(tok, text)
        self.assertEqual(len(ids), len(spans))
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(text.encode("utf-8")))
        self.assertEqual(tok.decode(ids), text)

        # Save & reload tokenizer verifies SHA-256
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tok.json"
            tok.save(p)
            loaded = NeutralByteTokenizer.load(p)
            self.assertEqual(loaded.sha256(), tok.sha256())

        # Unmapped special tokens trigger low-mass masking and recommend sequence_level fallback
        vmap = build_cross_tokenizer_vocab_map(
            tok,
            teacher_id="t_unmapped",
            teacher_tokenizer_sha256="a" * 64,
            teacher_vocab_size=4,
            id_to_token={0: "<|s0|>", 1: "<|s1|>", 2: "<|s2|>", 3: "<|s3|>"},
        )
        aligned = align_sparse_teacher_steps(
            tok,
            prompt="Compute net profit.",
            target_response=text,
            teacher_byte_spans=[(0, len(text.encode("utf-8")))],
            step_distributions=[([0, 1], [0.6, 0.4])],
            vocab_map=vmap,
            min_mapped_mass=0.5,
        )
        self.assertIsNotNone(aligned)
        assert aligned is not None
        self.assertEqual(aligned["quality"].active_kd_positions, 0)
        self.assertEqual(aligned["quality"].recommended_mode, "sequence_level")
        self.assertEqual(recommend_supervision_mode(0.3, 0.2), "sequence_level")
        self.assertEqual(recommend_supervision_mode(0.9, 0.8), "top_k_logits")

    def test_byte_bpe_map_decodes_multibyte_pieces(self) -> None:
        tok = NeutralByteTokenizer.train(["é <div>"], num_merges=24)
        mapping = build_cross_tokenizer_vocab_map(
            tok, teacher_id="byte-map", teacher_tokenizer_sha256="a" * 64,
            teacher_vocab_size=3, id_to_token={0: "Ã©", 1: "<div>", 2: "☃"}, whitespace_style="byte_bpe",
        )
        self.assertEqual(mapping.teacher_to_student[0], tok.encode("é")[0])
        self.assertEqual(mapping.teacher_to_student[1], tok.encode("<div>")[0])
        self.assertNotIn(2, mapping.teacher_to_student)

    def test_02_adaptive_lr_early_stopping_budget_and_run_cache(self) -> None:
        sched = AdaptiveCosinePlateauLR(
            base_lr=0.1, min_lr=0.005, total_steps=20, warmup_steps=4, plateau_patience=2, plateau_factor=0.5
        )
        self.assertLess(sched.lr_for_step(0), sched.lr_for_step(3))
        sched.observe_validation(1.0)
        sched.observe_validation(1.01)
        ev = sched.observe_validation(1.02)
        self.assertTrue(ev["decayed"])
        self.assertEqual(sched.decay_events, 1)

        stopper = EarlyStoppingController(patience=2, min_delta=1e-3)
        self.assertFalse(stopper.observe(1, 1.0, {"w": 1}))
        self.assertFalse(stopper.observe(2, 1.05, {"w": 2}))
        self.assertTrue(stopper.observe(3, 1.06, {"w": 3}))
        self.assertEqual(stopper.best_step, 1)
        self.assertEqual(stopper.best_state, {"w": 1})

        fake_clock = [0.0]
        bg = BudgetGuard(seconds=100.0, clock=lambda: fake_clock[0])
        self.assertTrue(bg.check("step", reserve=10.0))
        fake_clock[0] = 95.0
        self.assertFalse(bg.check("step", reserve=10.0))

        with tempfile.TemporaryDirectory() as tmp:
            rc = RunCacheRegistry(Path(tmp))
            key = rc.compute_key(
                parent_sha256="1" * 64, dataset_sha256="2" * 64, teacher_sha256="3" * 64, config={"steps": 10}, arm_name="kd"
            )
            self.assertIsNone(rc.get(key))
            rc.put(key, {"mean_ce": 1.23})
            hit = rc.get(key)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit["mean_ce"], 1.23)

    def test_03_compact_student_finite_difference_gradcheck(self) -> None:
        corpus = build_synthetic_screening_corpus()
        tok = NeutralByteTokenizer.train([p + " " + r for _, _, _, p, r in corpus["train"]], num_merges=16)
        s1, _ = build_synthetic_cached_teacher_shards(corpus["train"][:2], supervision_mode="top_k_logits")
        recs, _ = fuse_cached_teachers(tok, [s1], max_seq_len=64)
        rec = recs[0]

        model = CompactNeuralStudent(vocab_size=tok.vocab_size, d_model=6, hidden_dim=8, seed=7)
        cfg = TrainingOptimizationConfig(max_steps=1, kd_weight=0.5, temperature=2.0, replay_kl_weight=0.0)
        trainer = ResumableCPUScreeningTrainer(model, cfg)
        _, cache, dlogits = trainer._compute_record_loss_and_dlogits(rec, is_replay=False, use_kd=True)
        grads = trainer.student.zero_grads()
        trainer.student.backward_from_dlogits(cache, dlogits, grads)

        eps = 1e-5
        for param_name, i, j in [("W_out", 0, rec.labels[-1]), ("W2", 1, 2), ("W1", 2, 3)]:
            mat = getattr(trainer.student, param_name)
            orig = mat[i][j]
            mat[i][j] = orig + eps
            loss_p, _, _ = trainer._compute_record_loss_and_dlogits(rec, is_replay=False, use_kd=True)
            mat[i][j] = orig - eps
            loss_m, _, _ = trainer._compute_record_loss_and_dlogits(rec, is_replay=False, use_kd=True)
            mat[i][j] = orig
            num_g = (loss_p["total"] - loss_m["total"]) / (2.0 * eps)
            ana_g = grads[param_name][i][j]
            self.assertAlmostEqual(ana_g, num_g, places=4, msg=f"Gradcheck mismatch at {param_name}[{i}][{j}]")

    def test_04_nan_rollback_exact_resume_tamper_and_a10g_plan(self) -> None:
        corpus = build_synthetic_screening_corpus()
        tok = NeutralByteTokenizer.train([p + " " + r for b in corpus.values() for _, _, _, p, r in b], num_merges=24)
        s1, s2 = build_synthetic_cached_teacher_shards(corpus["train"] + corpus["val"] + corpus["replay"], supervision_mode="top_k_logits")
        recs, _ = fuse_cached_teachers(tok, [s1, s2], max_seq_len=128)
        tr = [r for r in recs if r.split == "train"][:4]
        rp = [r for r in recs if r.split == "replay"][:2]

        parent = CompactNeuralStudent(vocab_size=tok.vocab_size, d_model=8, hidden_dim=12, seed=19)
        parent_sha = parent.weights_sha256()

        # NaN gradient injection must be safely rolled back without corrupting weights
        cfg_nan = TrainingOptimizationConfig(max_steps=4, batch_size=2, eval_every=10, seed=19)
        t_nan = ResumableCPUScreeningTrainer(parent, cfg_nan)
        _, rec_nan = t_nan.fit(
            tr,
            replay_records=rp,
            grad_hook=lambda step, g: g["b_out"].__setitem__(0, float("nan")) if step == 1 else None,
        )
        self.assertEqual(rec_nan["skipped_nonfinite_steps"], 1)
        self.assertEqual(rec_nan["steps_applied_in_call"], 3)
        self.assertEqual(parent.weights_sha256(), parent_sha)

        # Atomic checkpoint resume matches uninterrupted run bit-identically and catches tampering
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "resume.json"
            cfg_full = TrainingOptimizationConfig(max_steps=6, batch_size=2, eval_every=99, early_stop_patience=99, seed=21)

            m_full, _ = ResumableCPUScreeningTrainer(parent, cfg_full).fit(tr, replay_records=rp)
            t1 = ResumableCPUScreeningTrainer(parent, cfg_full)
            t1.fit(tr, replay_records=rp, checkpoint_path=ckpt, stop_at_step=3)
            t2 = ResumableCPUScreeningTrainer(parent, cfg_full)
            self.assertEqual(t2.load_checkpoint(ckpt), 3)
            m_resumed, _ = t2.fit(tr, replay_records=rp)
            self.assertEqual(m_full.weights_sha256(), m_resumed.weights_sha256())

            # Corrupt checkpoint -> SHA-256 mismatch
            ckpt.write_text(ckpt.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                ResumableCPUScreeningTrainer(parent, cfg_full).load_checkpoint(ckpt)

        # Conservative A10G memory budget & dry-run preflight
        a10g_fit = estimate_training_memory_budget(
            trainable_params=35_000_000, frozen_params=250_000_000, d_model=1024, num_layers=16, batch_size=2, seq_len=512, target_device="a10g"
        )
        self.assertTrue(a10g_fit.fits_budget)
        a10g_oom = estimate_training_memory_budget(
            trainable_params=3_000_000_000, frozen_params=0, d_model=4096, num_layers=32, batch_size=4, seq_len=2048, target_device="a10g"
        )
        self.assertFalse(a10g_oom.fits_budget)

        plan = build_a10g_execution_plan(prefer_gpu=True)
        self.assertTrue(plan.memory_budget.fits_budget)
        with tempfile.TemporaryDirectory() as tmp:
            preflight = inspect_torch_preflight([s1], prefer_gpu=False)
            self.assertEqual(preflight["status"], "DRY_RUN_PREFLIGHT_OK")
            self.assertEqual(preflight["steps_executed"], 0)


if __name__ == "__main__":
    unittest.main()
