"""G02: pinned GPT-OSS-20B architecture and exact parameter accounting."""
from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import json
import shutil

import pytest

from vincent.gptoss import PINNED_REVISION
from vincent.gptoss import spec as S


def test_vendored_metadata_is_pinned_and_intact():
    v = S.verify_vendored_files()
    assert v["ok"], v
    assert v["revision"] == PINNED_REVISION
    prov = S.load_provenance()
    assert prov["license"] == "apache-2.0"
    assert "tokenizer.json" in prov["not_vendored"]


def test_tampered_metadata_is_detected(tmp_path):
    d = tmp_path / "spec"
    shutil.copytree(S.SPEC_DIR, d)
    cfg = json.loads((d / "config.json").read_text())
    cfg["num_local_experts"] = 31
    (d / "config.json").write_text(json.dumps(cfg))
    v = S.verify_vendored_files(d)
    assert not v["ok"] and "config.json" in v["mismatches"]


def test_exact_counts_match_official_metadata_four_ways():
    s = S.pinned_spec()
    c = s.counts()
    assert c["total_parameters"] == 20_914_757_184
    assert c["bf16_parameters_in_checkpoint"] == 1_804_459_584
    assert c["mxfp4_quantized_parameters"] == 19_110_297_600
    v = S.verify_against_official(s)
    assert v["ok"], {k: x for k, x in v["checks"].items() if not x["ok"]}
    assert s.checkpoint_bytes()["total_bytes"] == 13_761_264_768
    meta = S.meta_model_counts()
    assert meta["total_parameters"] == c["total_parameters"]
    assert meta["mxfp4_quantized_parameters"] == c["mxfp4_quantized_parameters"]


def test_active_parameters_per_token():
    a = S.pinned_spec().counts()["active_per_token"]
    assert a["experts_per_token"] == 4 and a["experts_per_layer"] == 32
    assert a["including_input_embedding"] == 4_187_440_704
    assert a["excluding_input_embedding"] == 3_608_307_264  # the model card's "3.6B active"
    assert a["experts_active_per_token"] == 24 * 4 * (24_883_200 + 8_640)


def test_structural_features():
    s = S.pinned_spec()
    assert s.layer_types[0] == "sliding_attention" and s.layer_types[1] == "full_attention"
    assert s.layer_types.count("sliding_attention") == 12
    assert s.rope_parameters["rope_type"] == "yarn" and s.rope_parameters["factor"] == 32.0
    assert s.rope_parameters["rope_theta"] == 150000
    assert s.quantization_config["quant_method"] == "mxfp4"
    assert "lm_head" in s.quantization_config["modules_to_not_convert"]
    assert s.mxfp4_shapes()["gate_up_proj_blocks"] == [32, 5760, 90, 16]
    assert s.router_aux_loss_coef == 0.9


def test_hf_config_is_20b_not_library_default():
    cfg = S.hf_config()
    assert cfg.num_hidden_layers == 24 and cfg.num_local_experts == 32
    from transformers import GptOssConfig
    assert GptOssConfig().num_hidden_layers != 24  # library default is the larger variant


def test_counts_respond_to_config_changes():
    cfg = S.load_official_config()
    cfg2 = dict(cfg, num_local_experts=16)
    a, b = S.GptOssSpec.from_config(cfg).counts(), S.GptOssSpec.from_config(cfg2).counts()
    assert a["total_parameters"] - b["total_parameters"] == 24 * 16 * (24_883_200 + 8_640 + 2_880 + 1)
    with pytest.raises(ValueError):
        S.GptOssSpec.from_config(dict(cfg, hidden_size=2881)).mxfp4_shapes()


def test_tiny_config_matches_meta_counts():
    import torch
    from transformers import GptOssForCausalLM
    cfg = S.tiny_config()
    spec = S.GptOssSpec.from_config(cfg.to_dict())
    torch.manual_seed(0)
    m = GptOssForCausalLM(cfg)
    assert sum(p.numel() for p in m.parameters()) == spec.counts()["total_parameters"]
