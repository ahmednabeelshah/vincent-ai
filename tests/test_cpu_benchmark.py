import itertools
import unittest

from vincent.frontier_autonomy.cpu_benchmark import (
    compare_cpu_benchmarks,
    run_cpu_benchmark,
)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]


class FakeModel:
    device = "cpu"


class FakeClock:
    def __init__(self):
        self.value = 0.0
    def __call__(self):
        self.value += 0.01
        return self.value


def prompts(suffix=""):
    return [{"id": f"p{i:02d}", "prompt": f"prompt-{i}{suffix}", "expected": f"answer-{i}"} for i in range(50)]


def run(model_label, output=(1, 2, 3), *, records=None, clock=None, **kwargs):
    return run_cpu_benchmark(
        FakeModel(), FakeTokenizer(), records or prompts(),
        tokenizer_fingerprint="a" * 64,
        model_fingerprint=("b" if model_label == "reference" else "c") * 64,
        model_label=model_label,
        generate_fn=lambda _m, _t, _p, _n: list(output),
        clock=clock or FakeClock(),
        **kwargs,
    )



def run_distribution(model_label, logits, *, records=None):
    return run_cpu_benchmark(
        FakeModel(), FakeTokenizer(), records or prompts(),
        tokenizer_fingerprint="a" * 64,
        model_fingerprint=("b" if model_label == "reference" else "c") * 64,
        model_label=model_label,
        generate_fn=lambda _m, _t, _p, _n: [1, 2, 3],
        distribution_fn=lambda _m, _t, _prompt: list(logits),
        warmup_count=0,
        clock=FakeClock(),
    )


class CpuBenchmarkTests(unittest.TestCase):
    def test_exactly_50_prompts_and_cpu_receipt(self):
        result = run("reference")
        receipt = result.to_receipt()
        self.assertEqual(receipt["prompt_count"], 50)
        self.assertEqual(receipt["mode"], "cpu_only")
        self.assertEqual(receipt["device"], "cpu")
        self.assertEqual(receipt["metrics"]["output_tokens_total"], 150)
        self.assertEqual(len(receipt["prompts"]), 50)

    def test_receipt_contains_hashes_not_raw_prompt_or_output(self):
        result = run("reference")
        encoded = str(result.to_receipt())
        self.assertNotIn("prompt-0", encoded)
        self.assertNotIn("answer-0", encoded)
        self.assertNotIn("body", encoded)
        self.assertEqual(len(result.to_receipt()["prompts"][0]["prompt_sha256"]), 64)
        self.assertEqual(len(result.to_receipt()["prompts"][0]["output_token_sha256"]), 64)

    def test_streaming_path_measures_ttft_and_decode_rate(self):
        def stream(_m, _t, _p, _n):
            yield 11
            yield 12
            yield 13
        result = run_cpu_benchmark(
            FakeModel(), FakeTokenizer(), prompts(),
            tokenizer_fingerprint="a" * 64, model_fingerprint="b" * 64,
            model_label="stream", generate_fn=stream, warmup_count=0, clock=FakeClock(),
        )
        first = result.to_receipt()["prompts"][0]
        self.assertEqual(first["ttft_ms"], 10.0)
        self.assertEqual(first["decode_tokens_per_second"], 200.0)
        self.assertEqual(result.to_receipt()["metrics"]["p50_ttft_ms"], 10.0)

    def test_non_streaming_path_does_not_fabricate_ttft(self):
        result = run("reference")
        self.assertIsNone(result.to_receipt()["prompts"][0]["ttft_ms"])
        self.assertIsNone(result.to_receipt()["metrics"]["p50_ttft_ms"])

    def test_matched_comparison_checks_parity_and_speed(self):
        ref = run("reference")
        cand = run("candidate")
        comparison = compare_cpu_benchmarks(ref, cand)
        self.assertEqual(comparison["exact_output_matches"], 50)
        self.assertEqual(comparison["mean_token_edit_similarity"], 1.0)
        self.assertEqual(comparison["mean_latency_speedup"], 1.0)
        self.assertEqual(comparison["mean_throughput_ratio"], 1.0)

    def test_comparison_rejects_unmatched_prompt_corpus(self):
        ref = run("reference")
        cand = run("candidate", records=prompts("-changed"))
        with self.assertRaisesRegex(ValueError, "unmatched_benchmark_prompt_set_sha256"):
            compare_cpu_benchmarks(ref, cand)

    def test_non_cpu_model_is_rejected(self):
        class GpuModel:
            device = "cuda:0"
        with self.assertRaisesRegex(ValueError, "cpu_only_required"):
            run_cpu_benchmark(
                GpuModel(), FakeTokenizer(), prompts(),
                tokenizer_fingerprint="a" * 64, model_fingerprint="b" * 64,
                model_label="gpu",
            )

    def test_unverifiable_model_device_is_rejected(self):
        class UnknownModel:
            pass
        with self.assertRaisesRegex(ValueError, "model_device_unverified"):
            run_cpu_benchmark(
                UnknownModel(), FakeTokenizer(), prompts(),
                tokenizer_fingerprint="a" * 64, model_fingerprint="b" * 64,
                model_label="unknown",
            )

    def test_prompt_count_and_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly_50"):
            run("reference", records=prompts()[:49])
        duplicate = prompts()
        duplicate[1]["id"] = duplicate[0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate_prompt_id"):
            run("reference", records=duplicate)

    def test_quality_and_peak_rss_are_recorded_as_aggregates(self):
        rss = itertools.count(100, 10)
        result = run(
            "reference",
            quality_fn=lambda record, ids: len(ids) == 3 and record["expected"].startswith("answer-"),
            rss_reader=lambda: next(rss),
            rss_scope="ISOLATED_ARM",
        )
        metrics = result.to_receipt()["metrics"]
        self.assertEqual(metrics["quality_count"], 50)
        self.assertEqual(metrics["quality_pass_count"], 50)
        self.assertGreater(metrics["peak_rss_bytes"], 100)

    def test_process_wide_rss_is_not_accepted_as_isolated_arm_memory(self):
        with self.assertRaisesRegex(ValueError, "isolated_rss_scope_required"):
            run("reference", rss_reader=lambda: 100)

    def test_prompt_renderer_does_not_double_render_generation_input(self):
        generated = []
        result = run_cpu_benchmark(
            FakeModel(), FakeTokenizer(), prompts(),
            tokenizer_fingerprint="a" * 64, model_fingerprint="b" * 64,
            model_label="render-check", warmup_count=0, clock=FakeClock(),
            prompt_renderer=lambda _tok, prompt: "rendered:" + prompt,
            generate_fn=lambda _m, _t, prompt, _n: generated.append(prompt) or [1, 2],
        )
        self.assertEqual(generated[0], "prompt-0")
        self.assertEqual(result.to_receipt()["prompts"][0]["input_tokens"], len(FakeTokenizer().encode("rendered:prompt-0")))


    def test_first_token_kl_and_total_variation_are_computed_without_raw_logits(self):
        ref = run_distribution("reference", [0.0, 1.0, 2.0])
        cand = run_distribution("candidate", [2.0, 1.0, 0.0])
        comparison = compare_cpu_benchmarks(ref, cand)
        self.assertTrue(comparison["distribution_metrics_available"])
        self.assertGreater(comparison["mean_kl_reference_to_candidate"], 0.0)
        self.assertGreater(comparison["mean_kl_candidate_to_reference"], 0.0)
        self.assertGreater(comparison["mean_symmetric_kl"], 0.0)
        self.assertGreater(comparison["mean_total_variation"], 0.0)
        row = ref.to_receipt()["prompts"][0]
        self.assertEqual(row["distribution_vocab_size"], 3)
        self.assertEqual(len(row["logits_sha256"]), 64)
        self.assertNotIn("prompt-0", str(ref.to_receipt()))

    def test_identical_first_token_distributions_have_zero_kl_and_tv(self):
        ref = run_distribution("reference", [0.0, 1.0, 2.0])
        cand = run_distribution("candidate", [0.0, 1.0, 2.0])
        comparison = compare_cpu_benchmarks(ref, cand)
        self.assertAlmostEqual(comparison["mean_kl_reference_to_candidate"], 0.0, places=6)
        self.assertAlmostEqual(comparison["mean_kl_candidate_to_reference"], 0.0, places=6)
        self.assertAlmostEqual(comparison["mean_total_variation"], 0.0, places=6)

    def test_distribution_vocab_mismatch_is_rejected(self):
        ref = run_distribution("reference", [0.0, 1.0, 2.0])
        cand = run_distribution("candidate", [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "unmatched_distribution_vocab"):
            compare_cpu_benchmarks(ref, cand)

    def test_distribution_metrics_must_be_present_on_both_arms(self):
        ref = run_distribution("reference", [0.0, 1.0, 2.0])
        cand = run("candidate", warmup_count=0)
        with self.assertRaisesRegex(ValueError, "unmatched_distribution_metrics"):
            compare_cpu_benchmarks(ref, cand)

    def test_invalid_distribution_logits_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "distribution_probe_failed"):
            run_distribution("reference", [0.0, float("nan"), 2.0])

    def test_output_budget_and_fingerprint_validation(self):
        with self.assertRaisesRegex(RuntimeError, "generation_token_budget_exceeded"):
            run("reference", output=tuple(range(65)), max_new_tokens=64)
        with self.assertRaisesRegex(ValueError, "tokenizer_fingerprint_required"):
            run_cpu_benchmark(
                FakeModel(), FakeTokenizer(), prompts(),
                tokenizer_fingerprint="bad", model_fingerprint="b" * 64, model_label="bad",
            )


if __name__ == "__main__":
    unittest.main()
