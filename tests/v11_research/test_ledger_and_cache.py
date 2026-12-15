"""Unit & adversarial tests for the 27-model/29-dataset ledger and cached teacher shards."""
from __future__ import annotations

from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

from vincent.v11_research.experiments import build_synthetic_cached_teacher_shards, build_synthetic_screening_corpus
from vincent.v11_research.ledger_audit import (
    HISTORICAL_BASELINE_V7_V9B,
    REGISTERED_DATASETS_29,
    REGISTERED_MODELS_27,
    STRUCTURED_REFERENCE_SPLIT,
    build_complete_governance_ledger,
    verify_admission_gate,
)
from vincent.v11_research.teacher_cache import (
    CACHED_TEACHER_SCHEMA,
    CachedTeacherRow,
    CachedTeacherShard,
    TeacherLineage,
    build_shuffled_teacher_control,
    compute_shard_sha256,
    fuse_cached_teachers,
    load_cached_teacher_shard,
    save_cached_teacher_shard,
    screen_split_leakage,
    validate_cached_teacher_shard,
)
from vincent.v11_research.tokenizer_alignment import NeutralByteTokenizer


class TestLedgerAndTeacherCache(unittest.TestCase):
    def test_01_all_27_models_and_29_datasets_governed_strictly(self) -> None:
        self.assertEqual(len(REGISTERED_MODELS_27), 27)
        self.assertEqual(len(REGISTERED_DATASETS_29), 29)
        self.assertTrue(all(not m.admitted for m in REGISTERED_MODELS_27))
        self.assertTrue(all(not d.training_approved and not d.admitted for d in REGISTERED_DATASETS_29))
        self.assertTrue(all("muse" not in m.repo.lower() for m in REGISTERED_MODELS_27))

        ledger = build_complete_governance_ledger()
        self.assertEqual(ledger["models_audit"]["total_registered_models"], 27)
        self.assertEqual(ledger["datasets_audit"]["total_registered_datasets"], 29)
        self.assertEqual(ledger["datasets_audit"]["admitted_count"], 0)
        self.assertEqual(HISTORICAL_BASELINE_V7_V9B["versions"]["V7"]["overall_correct"], 12)
        self.assertEqual(STRUCTURED_REFERENCE_SPLIT["retained_rows"], 30509)

        # Declared permissive license (mit/apache-2.0) is NEVER admission
        with self.assertRaises(PermissionError):
            verify_admission_gate("zai-org/GLM-5", kind="model")
        with self.assertRaises(PermissionError):
            verify_admission_gate("nvidia/OpenMathReasoning", kind="dataset")
        # Hard HOLD datasets stay blocked even with a receipt
        with self.assertRaises(PermissionError):
            verify_admission_gate(
                "TheFinAI/FinCoT",
                kind="dataset",
                signed_admission_receipts={"TheFinAI/FinCoT": {"training_approved": True, "rights_receipt_sha256": "a" * 64}},
            )

    def test_02_cached_teacher_shard_roundtrip_and_tamper_rejection(self) -> None:
        corpus = build_synthetic_screening_corpus()
        s1, s2 = build_synthetic_cached_teacher_shards(corpus["train"] + corpus["replay"], supervision_mode="top_k_logits")
        audit1 = validate_cached_teacher_shard(s1)
        self.assertTrue(audit1["verified"])
        changed_map = {**s1.lineage.id_to_token, 0: "changed"}
        modified = replace(s1, lineage=replace(s1.lineage, id_to_token=changed_map))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            validate_cached_teacher_shard(modified)
        with self.assertRaisesRegex(PermissionError, "not admitted"):
            validate_cached_teacher_shard(replace(s1, lineage=replace(s1.lineage, admitted="false")))
        self.assertEqual(audit1["supervision_mode"], "top_k_logits")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "teacher_s1.json"
            save_cached_teacher_shard(s1, p)
            loaded = load_cached_teacher_shard(p)
            self.assertEqual(loaded.shard_sha256, s1.shard_sha256)

            # Tamper with file content -> fail closed
            txt = p.read_text(encoding="utf-8").replace("ANSWER: 31", "ANSWER: 99")
            p.write_text(txt, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cached_teacher_shard(p)

    def test_03_rejects_unadmitted_heldout_split_and_bad_revision(self) -> None:
        bad_row = CachedTeacherRow(
            sample_id="h1",
            domain="mathematics",
            split="heldout",
            prompt="What is 2 + 2?",
            teacher_response="ANSWER: 4",
        )
        lin = TeacherLineage(
            teacher_id="t_bad",
            source_repo="org/t",
            source_revision="a" * 40,
            declared_license="mit",
            verified_license_receipt_sha256="b" * 64,
            admitted=True,
            lineage_origin="test",
            supervision_mode="sequence_level",
            vocab_size=16,
            tokenizer_sha256="c" * 64,
        )
        shard_held = CachedTeacherShard(
            schema=CACHED_TEACHER_SCHEMA,
            lineage=lin,
            rows=(bad_row,),
            shard_sha256=compute_shard_sha256(lin, (bad_row,)),
        )
        with self.assertRaises(ValueError):
            validate_cached_teacher_shard(shard_held)

        # Unadmitted teacher rejected with PermissionError
        lin_unadm = TeacherLineage(**{**lin.__dict__, "admitted": False})
        ok_row = CachedTeacherRow(sample_id="t1", domain="mathematics", split="train", prompt="2+2?", teacher_response="4")
        shard_unadm = CachedTeacherShard(
            schema=CACHED_TEACHER_SCHEMA,
            lineage=lin_unadm,
            rows=(ok_row,),
            shard_sha256=compute_shard_sha256(lin_unadm, (ok_row,)),
        )
        with self.assertRaises(PermissionError):
            validate_cached_teacher_shard(shard_unadm)

    def test_04_multi_teacher_jsd_damping_sequence_fallback_and_leakage(self) -> None:
        corpus = build_synthetic_screening_corpus()
        texts = [p + " " + r for b in corpus.values() for _, _, _, p, r in b]
        tok = NeutralByteTokenizer.train(texts, num_merges=36)

        s1, s2 = build_synthetic_cached_teacher_shards(corpus["train"], supervision_mode="top_k_logits")
        fused_agree, audit_agree = fuse_cached_teachers(tok, [s1, s2], max_seq_len=128)
        self.assertEqual(audit_agree["teacher_count"], 2)
        self.assertGreater(audit_agree["top_k_logits_records"], 0)

        # Sequence-level shards fuse cleanly without requiring logits
        seq1, seq2 = build_synthetic_cached_teacher_shards(corpus["train"], supervision_mode="sequence_level")
        fused_seq, audit_seq = fuse_cached_teachers(tok, [seq1, seq2], max_seq_len=128)
        self.assertEqual(audit_seq["sequence_level_records"], len(fused_seq))
        self.assertTrue(all(r.supervision_mode == "sequence_level" for r in fused_seq))

        # Shuffled control deranges targets deterministically
        shuf = build_shuffled_teacher_control(fused_agree, seed=123)
        self.assertEqual(len(shuf), len(fused_agree))
        self.assertTrue(any(shuf[i].kd_positions != fused_agree[i].kd_positions for i in range(len(fused_agree))))

        # Leakage check rejects exact, n-gram, and parameter signature overlap
        with self.assertRaises(ValueError):
            screen_split_leakage(
                [("tr1", "alpha beta gamma delta epsilon extra", "sig:1")],
                [("ho1", "prefix alpha beta gamma delta epsilon tail", "sig:2")],
                ngram_n=5,
                fail_on_leak=True,
            )
        with self.assertRaises(ValueError):
            screen_split_leakage(
                [("tr1", "completely different prompt one", "sig:dup")],
                [("ho1", "completely unrelated prompt two", "sig:dup")],
                ngram_n=5,
                fail_on_leak=True,
            )


if __name__ == "__main__":
    unittest.main()
