import importlib.util
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from vincent.neural_fusion.expanded_fusion import install_blocks, restore_expanded_checkpoint
from vincent.neural_fusion.kimi_situ_expansion import branch_factory
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy, verified_checkpoint
from vincent.neural_fusion.v10_cpu_recovery import original_readonly_class, overlay_class
from vincent.neural_fusion.v10_diagnostics import (
    cached_outputs, compare_models, curriculum_quality, edit_parameters,
    exact_ascii_operand_tags, gradient_summary, masked_router_balance, paired_counts,
    score_outputs, training_draws, uniform_routing,
)
from vincent.neural_fusion.v10_fusion import v10_loss
from vincent.neural_fusion.v10_joint import encode_curriculum_row
from vincent.neural_fusion.v10_resume import Store, StagePaused
from vincent.neural_fusion.vincent_native.architecture import (
    CHECKPOINT_SCHEMA, VincentNativeLM, save_vincent_checkpoint,
)
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import SPECIAL_TOKENS, VincentNeutralTokenizer

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/57_vincent_v10_diagnostics.py"
SCRIPT = ROOT / "scripts/submit_v10_diagnostics.sh"
spec = importlib.util.spec_from_file_location("audit_notebook", NOTEBOOK)
notebook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notebook)


def never_pause(_stage):
    pass


def fixture(peer_count=2, extra_blocks=0, context=128):
    tok = VincentNeutralTokenizer([])
    peers = [dict(repo=f"fixture/{i}", revision="a" * 40, kind="swiglu_expert",
                  in_dim=8, out_dim=8, mid_dim=8, block_id=f"fixture-{i}") for i in range(peer_count)]
    config = dict(schema=CHECKPOINT_SCHEMA, source_backbone=None, vocab_size=tok.vocab_size,
                  d_model=8, num_heads=2, kv_latent_dim=4, max_seq_len=context,
                  layer_peer_specs=[peers])
    torch.manual_seed(7)
    expansions = {p["repo"]: [p] for p in peers}
    for peer in peers[:extra_blocks]:
        expansions[peer["repo"]].append(dict(peer, block_id=peer["block_id"] + "-extra"))
    model = install_blocks(VincentNativeLM(config), expansions, branch_factory)
    with torch.no_grad():
        for _, bank in model.iter_peers():
            for branch in (bank.base, *bank.blocks):
                for name, tensor in branch.named_buffers():
                    if name.endswith("_q"):
                        tensor.random_(-2, 3)
            bank.gains.fill_(0.5)
    return model.eval(), tok


class DiagnosticsTests(unittest.TestCase):
    def test_exact_committed_training_source_pin(self):
        notebook.assert_source_pin()

    def test_cached_batch_order_partial_coverage_and_token_text(self):
        tok = VincentNeutralTokenizer([])
        tasks = [{"id": str(i), "prompt": "x" * n, "family": "scanner", "expected": "1",
                  "panel": "test"} for i, n in enumerate((17, 1, 3, 2, 4))]
        def output(i):
            text = f"ANSWER: {i}"
            return {"generated_ids": tok.encode(text) + [tok.eos_token_id], "generated_text": text}
        with TemporaryDirectory() as tmp:
            journal = Store(Path(tmp), {"fixture": "gpu"})
            journal.put_json("fixed-0000", [output(i) for i in (1, 3, 2, 4)])
            ro = original_readonly_class(Store)(Path(tmp), {"fixture": "gpu"})
            values = cached_outputs(ro, "fixed", tok, tasks, never_pause)
            self.assertEqual(list(values), ["1", "3", "2", "4"])
            self.assertEqual(values["1"]["generated_text"], "ANSWER: 1")
            prior = {t["id"]: dict(t, candidate_correct=True) for t in tasks}
            totals, _ = score_outputs(tasks, values, prior=prior)
            self.assertEqual(totals["missing"], 1)
            self.assertEqual(totals["counts"]["scanner"]["candidate_correct"], 1)
            self.assertEqual(totals["counts"]["scanner"]["regressions_vs_v7"], 3)
            self.assertFalse(totals["complete"])
            journal.put_json("fixed-0004", [dict(output(0), generated_text="changed")])
            with self.assertRaisesRegex(ValueError, "token/text"):
                cached_outputs(ro, "fixed", tok, tasks, never_pause)
            with self.assertRaisesRegex(RuntimeError, "read-only"):
                ro.put_json("other", {})

    def test_legacy_gpu_cache_hole_blocks_before_cpu_generation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpu = Store(root / "gpu", {"scope": "gpu"})
            cpu = overlay_class(Store)(root / "cpu", {"scope": "cpu"}, original=gpu)
            with self.assertRaisesRegex(ValueError, "Missing required original GPU cache"):
                cpu.cached("fresh-v9b-0000", None, lambda: self.fail("unexpected generation"))
            self.assertEqual(cpu.progress()["records"], 0)

    def test_original_parsers_and_alternative_counts_stay_separate(self):
        task = {"id": "one", "expected": "1", "family": "test", "panel": "test"}
        prior = {"one": dict(task, candidate_correct=True)}
        replies = {"one": {"generated_ids": [1], "generated_text": "ANSWER: 0\nANSWER: 1"}}
        fixed, _ = score_outputs([task], replies, prior=prior)
        fresh, _ = score_outputs([task], replies)
        self.assertEqual(fixed["counts"]["overall"]["candidate_correct"], 0)
        self.assertEqual(fresh["counts"]["overall"]["candidate_correct"], 1)
        self.assertEqual(fresh["counts"]["overall"]["single_line_correct"], 0)
        self.assertEqual(paired_counts({"a": True, "b": False}, {"a": False, "b": True})["mcnemar_exact_p"], 1.0)
        with self.assertRaisesRegex(ValueError, "exact item"):
            paired_counts({"a": True}, {"b": True})

    def test_sampling_reproduces_exact_alternating_draws(self):
        g = torch.Generator().manual_seed(261232)
        expected = []
        for _ in range(5):
            expected.append((torch.randint(7, (2,), generator=g).tolist(),
                             torch.randint(19, (6,), generator=g).tolist()))
        self.assertEqual(list(training_draws(7, 19, 5)), expected)
        draws = list(training_draws(7, 8192))
        self.assertEqual(sum(len(i) for i, _ in draws), 2048)
        self.assertLess(len({index for _, js in draws for index in js}), 6144)

    def test_historical_bpe_prefix_offset_can_mislabel_space(self):
        offset = len(SPECIAL_TOKENS)
        tok = VincentNeutralTokenizer([(offset + ord("1"), offset + ord("2"))])
        task = {"operand_spans": [(0, 2), (8, 9)],
                "messages": [{"role": "user", "content": "12 plus 3"},
                             {"role": "assistant", "content": "ANSWER: 15"}]}
        ids, labels, tags = encode_curriculum_row(tok, task, 128)
        exact = exact_ascii_operand_tags(tok, task, {"input_ids": ids})
        space = ids.index(offset + ord(" "))
        self.assertEqual(tags[space], 1)
        self.assertEqual(exact[space], 0)
        self.assertEqual(sum(x != -100 for x in labels), len(tok.encode("ANSWER: 15")) + 2)

    def test_curriculum_arithmetic_oracle(self):
        task = {"op_name": "pnl", "operand_spans": [(0, 1), (2, 4), (5, 7), (8, 9)],
                "messages": [{"content": "2 10 20 3"}, {"content": "Operands: 2, 10, 20, 3.\nANSWER: 17"}]}
        good = curriculum_quality([task])["pnl"]
        self.assertEqual(good["arithmetic_mismatch"], 0)
        self.assertEqual(good["span_mismatch"], 0)
        task["messages"][1]["content"] = "Operands: 2, 10, 20, 3.\nANSWER: 20"
        self.assertEqual(curriculum_quality([task])["pnl"]["arithmetic_mismatch"], 1)

    def test_kl_gradient_support_and_gradient_cosines(self):
        torch.manual_seed(2)
        logits = torch.randn(2, 3, 5, requires_grad=True)
        teacher = torch.randn_like(logits)
        targets = torch.tensor([[1, -100, -100], [2, 3, -100]])
        mask = torch.tensor([True, False])
        loss = v10_loss(logits, targets, parent_logits=teacher, replay_mask=mask)["loss"]
        ce = v10_loss(logits, targets)["loss"]
        kl_grad, = torch.autograd.grad(loss - ce, logits)
        self.assertGreater(float(kl_grad[0, 0].norm()), 0)
        self.assertEqual(kl_grad[0, 1:].count_nonzero().item() + kl_grad[1].count_nonzero().item(), 0)
        stats = gradient_summary({"lm_head.weight": torch.ones(4)},
                                 {"lm_head.weight": -torch.ones(4)})
        self.assertEqual(stats["lm_head"]["cosine"], -1.0)

    def test_router_balance_matches_unmasked_objective_without_padding(self):
        model, tok = fixture()
        x = torch.tensor([tok.encode("1122"), tok.encode("aaab")])
        full = torch.ones_like(x, dtype=torch.bool)
        output, masked = masked_router_balance(model, x, full)
        torch.testing.assert_close(output["aux_loss"], masked)
        valid = full.clone()
        valid[1, 2:] = False
        _, masked = masked_router_balance(model, x, valid)
        with torch.no_grad():
            layer = model.layers[0]
            h = model.embed(x)
            residual = h + layer.attn(layer.attn_norm(h))
            probs = layer.router(layer.moe_norm(residual))[valid].softmax(-1)
            top = torch.nn.functional.one_hot(probs.argmax(-1), 2).float().mean(0)
            oracle = 2 * (probs.mean(0) * top).sum()
        torch.testing.assert_close(masked, oracle)

    def test_layer_swap_and_peer_router_hooks_revert_on_pause(self):
        model, tok = fixture()
        prompt = [{"id": "test", "prompt": "Compute 2+3.", "expected": "5", "family": "add", "panel": "test"}]
        intact = notebook.target_metrics(model, tok, prompt, never_pause, routing=True)
        parent, _ = fixture()
        parent.lm_head.weight.data.zero_()
        row = ("lm_head.weight", (model.lm_head.weight, parent.lm_head.weight))
        with self.assertRaises(StagePaused):
            with edit_parameters([row]), uniform_routing(model, True):
                changed = notebook.target_metrics(model, tok, prompt, never_pause, routing=True)
                self.assertFalse(torch.equal(intact["logits"][0], changed["logits"][0]))
                self.assertEqual(list(changed["routes_by_batch"][0]["0"]["mean_gates"].values()), [0.5, 0.5])
                raise StagePaused("test")
        reverted = notebook.target_metrics(model, tok, prompt, never_pause, routing=True)
        self.assertTrue(torch.equal(intact["logits"][0], reverted["logits"][0]))
        self.assertEqual(intact["routes_by_batch"], reverted["routes_by_batch"])
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            with edit_parameters([row, ("broken", (model.lm_head.weight, torch.zeros(1)))]):
                self.fail("unexpected edit")
        self.assertTrue(torch.equal(intact["logits"][0],
                                    notebook.target_metrics(model, tok, prompt, never_pause)["logits"][0]))

    def test_checkpoint_full_readback_roundtrip_and_corruption(self):
        model, tok = fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_vincent_checkpoint(model, tok, root / "stage")
            record = preserve_private_checkpoint(root / "stage", root / "private")
            path = root / "private"
            pin = record["manifest_sha256"]
            verified_checkpoint(path, pin)
            clone, recovered, _ = restore_expanded_checkpoint(path)
            self.assertEqual(tok.sha256(), recovered.sha256())
            inv = compare_models(model, clone, never_pause)
            self.assertEqual(sum(r["changed"] for r in inv["groups"].values()), 0)
            self.assertEqual(inv["buffer_changes"], 0)
            checkpoint = next(path.glob("*.safetensors"))
            with checkpoint.open("r+b") as f:
                first = f.read(1)
                f.seek(0)
                f.write(bytes([first[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "readback mismatch"):
                verified_checkpoint(path, pin)

    def test_teacher_loader_uses_v7_block_inventory(self):
        model, tok = fixture(peer_count=27, extra_blocks=2, context=512)
        with TemporaryDirectory() as tmp, patch.object(notebook, "VOLUME", Path(tmp)):
            root = Path(tmp)
            save_vincent_checkpoint(model, tok, root / "stage")
            record = preserve_private_checkpoint(root / "stage", root / "private")
            pin = record["manifest_sha256"]
            with patch.dict(notebook.CHECKPOINT_BLOCK_COUNTS, {pin: 29}):
                restored = notebook.load_model(root / "private", pin, tok, never_pause)
                self.assertEqual(len(restored.peer_ids), 27)
            with patch.dict(notebook.CHECKPOINT_BLOCK_COUNTS, {pin: 56}):
                with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                    notebook.load_model(root / "private", pin, tok, never_pause)

    def test_decode_pad_parity_on_fixture(self):
        model, tok = fixture()
        prompts = ["Hi", "Add two plus five."]
        batched = batch_greedy(model, tok, prompts, max_new_tokens=4, batch_size=2)
        singles = [model.generate(tok, prompt, max_new_tokens=4) for prompt in prompts]
        self.assertEqual([row["generated_ids"] for row in batched], [row["generated_ids"] for row in singles])
        self.assertEqual([row["generated_text"] for row in batched], [row["generated_text"] for row in singles])

    def test_cli_plan_targets_immutable_cpu_git_notebook(self):
        cmd = ["bash", str(SCRIPT), "--plan", "layers", "1", "a" * 40]
        first = json.loads(subprocess.check_output(cmd, text=True))
        self.assertEqual(first, json.loads(subprocess.check_output(cmd, text=True)))
        self.assertLessEqual(len(first["idempotency_token"]), 64)
        self.assertEqual(first["git_source"]["git_commit"], "a" * 40)
        self.assertEqual(first["tasks"][0]["max_retries"], 0)
        self.assertEqual(first["tasks"][0]["notebook_task"]["base_parameters"], {"profile": "layers", "layer": "1"})
        self.assertNotIn("new_cluster", first["tasks"][0])
        self.assertNotIn("compute", first["environments"][0]["spec"])
        self.assertFalse(first["queue"]["enabled"])
        self.assertNotEqual(subprocess.run(cmd[:4] + ["16", "a" * 40], capture_output=True).returncode, 0)

    def test_cli_leaves_an_active_original_run_alone(self):
        with TemporaryDirectory() as tmp:
            databricks = Path(tmp) / "databricks"
            databricks.write_text(
                '#!/bin/sh\n'
                'if [ "$2" = get-run ] && [ "$4" = --profile ] && [ "$5" = vincent-secondary ]'
                ' && [ "$DATABRICKS_AUTH_STORAGE" = plaintext ]; then\n'
                '  printf \'%s\\n\' \'{"run_id":74001960338856,"job_id":188634513501559,'
                '"state":{"life_cycle_state":"RUNNING"}}\'\n'
                'else\n  touch "' + tmp + '/submitted"\nfi\n'
            )
            databricks.chmod(0o755)
            cmd = ["bash", str(SCRIPT), "--submit", "cache", "0", "a" * 40]
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"])
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must be reconciled", result.stderr)
            self.assertFalse((Path(tmp) / "submitted").exists())


if __name__ == "__main__":
    unittest.main()
