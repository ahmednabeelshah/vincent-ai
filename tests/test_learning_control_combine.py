"""Tests for vincent.learning_control.combine (merging result tables). CPU only, stdlib plus pytest."""
import json

import pytest


def _fake(arm, seed, accs, ce, secs=100.0):
    return {"arm": arm, "seed": seed, "enc": "digit", "resp": "trace", "steps": 10, "bs": 4, "lr": 0.002, "mechanisms": [], "seconds": secs,
            "trainable": {"trainable_fp32": 10},
            "final": {"v2_generation": {"task_accuracy": sum(accs) / len(accs), "per_task": accs, "valid_format_rate": 1.0},
                      "wide_teacher_forced": {"response_ce": ce}, "v2_forced_choice": None}}


def test_combine_merges_tables_and_rejects_duplicates(tmp_path):
    from vincent.learning_control import combine as K
    n = 64
    a = [_fake("control", s, [0.25] * n, 1.0) for s in (0, 1, 2)] + [_fake("good", s, [0.5] * n, 0.9) for s in (1, 2)]
    b = [_fake("good", 0, [0.5] * n, 0.9)]
    merged = K.merge([a, b])
    assert len(merged) == 6
    with pytest.raises(ValueError):
        K.merge([a, a[:1]])
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    (tmp_path / "m.json").write_text(json.dumps({"seeds": [0, 1, 2], "cells": [{"enc": "digit", "resp": "trace", "arms": ["control", "good"]}]}))
    out = tmp_path / "all.json"
    K.main([str(out), str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--manifest", str(tmp_path / "m.json")])
    assert out.exists() and (tmp_path / "all.independent.json").exists() and (tmp_path / "all.aggregate.md").exists()
