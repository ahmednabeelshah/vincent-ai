import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("transformers")
HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)
from q480 import tinyfix  # noqa: E402


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("tinystage"))
    tinyfix.build_tiny(d, seed=9)
    # minimal tokenizer files so AutoTokenizer works: build a tiny byte-level BPE
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    vocab = {chr(i + 33): i for i in range(94)}
    tk = Tokenizer(models.BPE(vocab={**vocab, "<pad>": 94}, merges=[], unk_token="<pad>"))
    tk.pre_tokenizer = pre_tokenizers.Split(r".", "isolated")
    tk.save(os.path.join(d, "tokenizer.json"))
    json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 512}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    srv, base, _ = tinyfix.serve(d)
    yield base
    srv.shutdown()


def run(base, stage, tmp, *extra):
    out = os.path.join(str(tmp), f"{stage}.json")
    r = subprocess.run([sys.executable, os.path.join(HERE, "run_stage.py"), "--stage", stage, "--base", base,
                        "--repo", "o/m", "--revision", "tinyrev", "--work", os.path.join(str(tmp), "w_" + stage),
                        "--out", out, "--small-files", "config.json", "model.safetensors.index.json",
                        "tokenizer.json", "tokenizer_config.json", "--workers", "2", "--cache-gb", "0.01", *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return json.load(open(out))


def test_retrieval_stage(served, tmp_path):
    r = run(served, "retrieval", tmp_path, "--probe-expert", "1", "--hash-shard", "model-00001-of-00089.safetensors")
    c = r["checks"]
    assert c["header_names_equal_index"] and c["header_total_equals_index_total"]
    assert r["meter"]["cost_usd"] == 0.0


def test_router_expert_layer_full(served, tmp_path):
    assert run(served, "router", tmp_path)["all_bit_identical"]
    assert run(served, "expert", tmp_path, "--layers", "0,2", "--experts-per-layer", "2")["all_bit_identical"]
    assert run(served, "layer", tmp_path, "--layers", "0,2", "--tokens", "3")["eager_bit_identical"]
    r = run(served, "full", tmp_path, "--prompt", "abc", "--new-tokens", "3", "--compare", "--checkpoint")
    assert r["complete"] and len(r["generated_token_ids"]) == 3
    s = r["official_module_comparison"]
    assert s["layers_compared"] == 9 and s["layers_bit_identical"] == 9
