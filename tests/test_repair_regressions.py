"""Regression tests for defects found by the 2026-12-21 repair campaign (see docs/research_intelligence/ISSUE_REGISTER_20261221.md)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


def _backend(tmp_path):
    pytest.importorskip("transformers")
    from helpers import make_tiny_hf
    from vincent.serve.backends import TransformersBackend
    make_tiny_hf(tmp_path)
    return TransformersBackend(str(tmp_path), device="cpu")


def test_vr015_backend_drops_token_type_ids(tmp_path):
    """A tokenizer that returns token_type_ids must not reach generate()."""
    b = _backend(tmp_path)
    real = b.tok

    class WithTypeIds:
        def __getattr__(self, name):
            return getattr(real, name)

        def __call__(self, *a, **kw):
            enc = real(*a, **kw)
            if kw.get("return_tensors") == "pt":
                enc["token_type_ids"] = enc["input_ids"] * 0
            return enc

    b.tok = WithTypeIds()
    inputs = b._inputs([{"role": "user", "content": "1+2="}])
    assert set(inputs) == {"input_ids", "attention_mask"}
    assert list(b.stream([{"role": "user", "content": "1+2="}], max_tokens=4, temperature=0.0)) is not None


def test_vr016_stream_raises_instead_of_hanging_when_generate_fails(tmp_path):
    """A failure inside the generation thread must surface to the caller and must not block forever."""
    b = _backend(tmp_path)

    def boom(**kw):
        raise RuntimeError("generate failed")

    b.model.generate = boom
    with pytest.raises(RuntimeError, match="generate failed"):
        list(b.stream([{"role": "user", "content": "hi"}], max_tokens=4, temperature=0.0))
