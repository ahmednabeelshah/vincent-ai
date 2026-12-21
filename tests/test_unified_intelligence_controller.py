from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json

import pytest

from scripts.vincent_controller import create_intelligence_controller
from vincent.engine import HierarchicalMemory, NeuralRouter


class ScriptedBackend:
    name = "scripted"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def generate(self, messages, max_tokens=512, temperature=0.7):
        self.calls += 1
        text = self.outputs.pop(0) if self.outputs else "Final answer: 0"
        return {"text": text, "prompt_tokens": 4, "completion_tokens": 3}


class FakeCodingRunner:
    def __init__(self):
        self.calls = []

    def run(self, repo, task):
        self.calls.append((str(repo), task))
        return SimpleNamespace(
            ok=True,
            test_runs=1,
            verification="independent test command passed; git diff --check passed",
            changed_files=["src/example.py"],
            commit="a" * 40,
        )


def test_reasoning_route_verifies_corrects_and_remembers_only_checked_answer():
    backend = ScriptedBackend(["Final answer: 3"] * 4 + ["Final answer: 4"])
    controller = create_intelligence_controller(backend)
    outcome = controller.solve(
        "Compute 2 + 2",
        domain="general",
        effort="medium",
        verify_fn=lambda text: "Final answer: 4" in text,
    )

    assert outcome.domain == "general"
    assert outcome.result.answer == "4"
    assert outcome.result.verified is True
    assert "self_correct" in outcome.result.trace
    assert outcome.memory_written is True
    assert len(controller.memory.retrieve("Compute 2 + 2")) == 1
    assert outcome.receipt.verified is True
    assert outcome.receipt.prompt_sha256 != "Compute 2 + 2"


def test_coding_route_uses_existing_runner_and_requires_independent_test_evidence():
    runner = FakeCodingRunner()
    controller = create_intelligence_controller(ScriptedBackend([]), coding_runner=runner)
    outcome = controller.solve("Fix the parser edge case", domain="coding", repo=Path("/tmp/repo"))

    assert runner.calls == [("/tmp/repo", "Fix the parser edge case")]
    assert outcome.domain == "coding"
    assert outcome.result.ok is True
    assert outcome.receipt.verified is True
    assert outcome.memory_written is True


def test_coding_route_fails_closed_without_isolated_repository():
    controller = create_intelligence_controller(ScriptedBackend([]), coding_runner=FakeCodingRunner())
    with pytest.raises(ValueError, match="isolated repository"):
        controller.solve("Fix the parser edge case", domain="coding")


def test_explicit_feedback_trains_existing_router_and_persists_private_state():
    prompt = "write a python function to sort"
    with TemporaryDirectory(prefix="vincent-private-state-") as directory:
        router = NeuralRouter(["general", "coding", "trading"], hidden=0, seed=4)
        controller = create_intelligence_controller(
            ScriptedBackend([]), router=router, memory=HierarchicalMemory(), state_dir=directory
        )
        for _ in range(30):
            controller.feedback(prompt, correct_domain="coding")
        controller.feedback(prompt, verified_answer="Use a stable O(n log n) sort.")

        assert controller.router.route(prompt)[0] == "coding"
        root = Path(directory)
        assert (root / "memory.jsonl").exists()
        assert (root / "router.npz").exists()
        assert (root / "manifest.json").exists()
        assert (root / "events.jsonl").exists()
        assert (root / "events.jsonl").stat().st_mode & 0o777 == 0o600
        assert prompt not in (root / "events.jsonl").read_text(encoding="utf-8")

        runner = FakeCodingRunner()
        restored = create_intelligence_controller(
            ScriptedBackend([]),
            router=NeuralRouter(["general", "coding", "trading"], hidden=0, seed=4),
            memory=HierarchicalMemory(),
            coding_runner=runner,
            state_dir=directory,
        )
        assert restored.router.route(prompt)[0] == "coding"
        assert restored.memory.retrieve(prompt)[0]["answer"] == "Use a stable O(n log n) sort."
        outcome = restored.solve(prompt, repo=Path("/tmp/repo"))
        assert outcome.domain == "coding" and outcome.receipt.verified is True
        assert runner.calls == [("/tmp/repo", prompt)]


def test_trading_domain_uses_existing_reasoner_without_live_execution():
    controller = create_intelligence_controller(ScriptedBackend(["Final answer: review funding"]))
    outcome = controller.solve(
        "Review this funding-rate setup", domain="trading", effort="none"
    )
    assert outcome.domain == "trading"
    assert outcome.result.route == "trading"
    assert outcome.receipt.verified is None
    assert outcome.memory_written is False


def test_untrained_or_absent_router_defaults_to_general_and_does_not_learn_from_thumbs_up():
    controller = create_intelligence_controller(ScriptedBackend(["Final answer: 7"]))
    result = controller.solve("What is seven?", effort="none")

    assert result.domain == "general"
    with pytest.raises(ValueError, match="explicit domain label or verified answer"):
        controller.feedback("What is seven?")


def test_private_state_rejects_symlinked_files():
    with TemporaryDirectory(prefix="vincent-private-state-") as directory:
        root = Path(directory) / "state"
        root.mkdir(mode=0o700)
        victim = Path(directory) / "outside.jsonl"
        victim.write_text("private sentinel", encoding="utf-8")
        (root / "memory.jsonl").symlink_to(victim)
        with pytest.raises(ValueError, match="cannot be a symlink"):
            create_intelligence_controller(ScriptedBackend([]), state_dir=root)
