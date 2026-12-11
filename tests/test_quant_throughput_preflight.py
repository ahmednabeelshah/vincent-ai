from types import SimpleNamespace
from unittest.mock import patch
import pytest
from vincent.quant.evaluation.throughput_preflight import benchmark_batch_callbacks, validation_probe_items


def test_exact_parity_and_measured_speed_required():
    msgs = ["a", "b"]
    with patch("vincent.quant.evaluation.throughput_preflight.time.perf_counter",
               side_effect=[0,4,4,8,8,9,9,10]):
        report = benchmark_batch_callbacks(msgs,msgs,generate=lambda m:m,
                 generate_batch=lambda ms,size:ms,loss=lambda m:1.0,
                 loss_batch=lambda ms,size:[1.0,1.0])
    assert report["generation_batch_size"] == report["loss_batch_size"] == 2


def test_output_drift_and_loss_drift_reject_acceleration():
    with patch("vincent.quant.evaluation.throughput_preflight.time.perf_counter",
               side_effect=[0,4,4,8,8,9,9,10]):
        r = benchmark_batch_callbacks(["a","b"],["a","b"],generate=lambda m:m,
            generate_batch=lambda ms,size:["wrong","b"],loss=lambda m:1.0,
            loss_batch=lambda ms,size:[1.001,1.0])
    assert r["generation_batch_size"] == r["loss_batch_size"] == 1


def test_test_split_refused_and_matching_length_pairs_selected():
    tok = SimpleNamespace(apply_chat_template=lambda messages,**kw:list(messages[0]["content"]))
    items = [SimpleNamespace(prompt=p) for p in ["aa","b","cc","ddd"]]
    es = SimpleNamespace(manifest={"split":"test"},items=lambda:items)
    with pytest.raises(ValueError):
        validation_probe_items(es,tok)
    es.manifest["split"]="validation"
    assert [it.prompt for it in validation_probe_items(es,tok)] == ["aa","cc"]
