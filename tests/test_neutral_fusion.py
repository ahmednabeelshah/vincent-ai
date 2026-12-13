import pytest
import torch

from vincent.neural_fusion.neutral_fusion import graph_class, manifest
from tests.test_vincent_native_unification import (
    test_neutral_tokenizer_roundtrip_masking_and_procrustes,
    test_quantization_exact_dedup_and_license_resolution,
    test_vincent_native_end_to_end_functional_checkpoint_and_pilot,
)


def weights(h, m):
    return {
        "gate_proj.weight": torch.randn(m, h),
        "up_proj.weight": torch.randn(m, h),
        "down_proj.weight": torch.randn(h, m),
    }


def test_neutral_graph():
    torch.manual_seed(5)
    m = manifest()
    assert m["target"]["source_backbone"] is None
    assert len(m["models"]) == 27 and len(m["datasets"]) == 29
    assert all(s["role"] == "peer_source" for s in m["models"])
    G = graph_class()
    g = G([("a", weights(7, 11)), ("b", weights(13, 5)), ("c", weights(4, 9))], latent=8)
    x = torch.randn(4, 8, requires_grad=True)
    y = g(x)
    (y * torch.randn_like(y)).sum().backward()
    for repo, p in zip(g.ids, g.peers):
        assert p.in_bridge.weight.grad.norm() > 0 and p.out_bridge.weight.grad.norm() > 0
        assert not torch.equal(y, g(x, omit=repo))
    with pytest.raises(ValueError):
        g(x, omit="unknown")
    with pytest.raises(ValueError):
        G([("a", weights(3, 4)), ("a", weights(3, 4))])
# Retrigger CI after multi-peer MoE layer routing fix


def test_actual_fallback_context_and_provenance():
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    rows, meta = load_verified_trading_corpus()
    tok=VincentNeutralTokenizer.train([m["content"] for r in rows if r["provenance"]["split"]=="train" for m in r["messages"]],num_merges=512)
    assert sum(tok.encode_chat(r["messages"],max_length=512) is not None for r in rows)>=16
    assert all(r["provenance"]["source_kind"]=="synthetic_reference" for r in rows)

def test_split_admission_rejects_missing_validation_and_leakage(tmp_path):
    from copy import deepcopy
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, partition_pilot_rows,
    )
    with pytest.raises(FileNotFoundError):
        load_verified_trading_corpus(tmp_path)
    rows, _ = load_verified_trading_corpus()
    tr, va = partition_pilot_rows(rows)
    assert len(tr) == 56 and len(va) == 8
    with pytest.raises(ValueError, match="Both explicitly"):
        partition_pilot_rows(tr)
    duplicate = deepcopy(va[0])
    duplicate["messages"][0]["content"] = "  " + tr[0]["messages"][0]["content"] + "  "
    with pytest.raises(ValueError, match="overlap"):
        partition_pilot_rows(tr + [duplicate])
    with pytest.raises(ValueError, match="duplicate row identity"):
        partition_pilot_rows(rows + [rows[0]])

def test_generated_references_and_stratified_training_selection():
    from copy import deepcopy
    from fractions import Fraction
    from vincent.neural_fusion.vincent_native.generated_references import (
        generate_reference_rows, verify_generated_rows, FAMILIES, solve, round_4,
    )
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        partition_pilot_rows, select_pilot_rows,
    )
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    rows = generate_reference_rows(8, 3)
    assert rows == generate_reference_rows(8, 3)
    receipt = verify_generated_rows(rows)
    assert receipt["rows"] == 88
    train, val = partition_pilot_rows(rows)
    assert len(train) == 64 and len(val) == 24
    assert all(v == 8 for v in receipt["split_family_counts"]["train"].values())
    assert all(v == 3 for v in receipt["split_family_counts"]["validation"].values())
    assert solve("funding", {"a": 1000, "b": 12, "c": 3}) == Fraction(18, 5)
    assert solve("microstructure", {"a": 99, "b": 2, "c": 1}) == 200
    assert solve("scanner", {"a": 10, "b": 10, "c": 9}) == 0
    assert round_4(Fraction(-1, 20000)) == "-0.0001"
    bad = deepcopy(rows)
    bad[0]["messages"][-1]["content"] = "ANSWER: 42"
    with pytest.raises(ValueError, match="answer mismatch"):
        verify_generated_rows(bad)
    tok = VincentNeutralTokenizer.train([m["content"] for r in train for m in r["messages"]], num_merges=64)
    picked, counts = select_pilot_rows(tok, train, max_length=512, per_kind=16)
    assert len(picked) == len({x["row_id"] for x in picked}) == 16
    assert set(counts["generated_reference"]["selected_families"]) == set(FAMILIES)
