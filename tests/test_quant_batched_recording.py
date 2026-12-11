"""CPU contract tests: batched evaluation must preserve order, output and resume semantics."""
import json
from types import SimpleNamespace

import pytest

from vincent.quant.evaluation.notebook_api import record_replies, record_losses


class EvalSet:
    def items(self):
        return iter([SimpleNamespace(id=str(i), prompt=str(i), reference="answer") for i in range(5)])


def generate(messages):
    return messages[-1]["content"] + " answer"


def loss(messages):
    return float(messages[-2]["content"]) / 10


def test_batch_matches_sequential_and_resumes(tmp_path):
    es = EvalSet()
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    record_replies(generate, es, a)
    calls = []
    def batch(messages):
        calls.append(len(messages))
        return [generate(m) for m in messages]
    b.write_text(a.read_text().splitlines()[0] + "\n", encoding="utf-8")
    record_replies(generate, es, b, generate_batch=batch, batch_size=3)
    assert calls == [3, 1]
    assert a.read_bytes() == b.read_bytes()
    calls.clear()
    record_replies(generate, es, b, generate_batch=batch, batch_size=3)
    assert not calls


def test_batched_loss_matches_sequential(tmp_path):
    es = EvalSet()
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    expected = record_losses(loss, es, a)
    actual = record_losses(loss, es, b, loss_batch=lambda ms: [loss(m) for m in ms], batch_size=2)
    assert actual == expected
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("bad", [[], ["x"], [None, None]])
def test_invalid_generation_batch_writes_nothing(tmp_path, bad):
    path = tmp_path / "bad.jsonl"
    with pytest.raises(ValueError):
        record_replies(generate, EvalSet(), path, generate_batch=lambda _: bad, batch_size=2)
    assert path.read_bytes() == b""


def test_nonfinite_loss_batch_writes_nothing(tmp_path):
    path = tmp_path / "bad.jsonl"
    with pytest.raises(ValueError):
        record_losses(loss, EvalSet(), path, loss_batch=lambda _: [0.1, float("nan")], batch_size=2)
    assert path.read_bytes() == b""


def test_invalid_batch_size(tmp_path):
    with pytest.raises(ValueError):
        record_replies(generate, EvalSet(), tmp_path / "bad.jsonl", generate_batch=lambda _: [], batch_size=0)
