import pytest
from vincent.neural_fusion.training_performance import PARAMETERS,identity,assess,choose

def config():
    c={k:"verified_fixture" for keys in PARAMETERS.values() for k in keys}
    c.update(vram_bytes=1000,host_ram_bytes=1000,training_token_budget=100000,checkpoint_interval_steps=25,evaluation_interval_steps=50,microbatch_size=2)
    return c
def measured(c,seconds=20):
    return dict(config_key=identity(c),startup_seconds=5,train_seconds=seconds,training_tokens=5000,optimizer_steps=20,input_wait_seconds=2,checkpoint_seconds=3,checkpoint_count=1,evaluation_seconds=4,evaluation_count=1,peak_vram_bytes=800,peak_host_ram_bytes=800,gpu_utilization=.8,padding_fraction=.1,loss=.5,gradient_norm=1,representative_sequence_mix_verified=True,warmup_excluded=True,finite_gradients_verified=True,checkpoint_resume_verified=True,paired_quality_passed=True,complete_workload_accounting=True)
def test_projection_includes_overhead():
    c=config();r=assess(c,measured(c))
    assert r["ready"] and r["projected_steps"]==400
    assert r["projected_seconds"]==5+400+48+32
    assert r["nonpadding_tokens_per_second"]==250
def test_fastest_eligible_not_fastest_unsafe():
    c=config();b=dict(c,microbatch_size=4);d=dict(c,microbatch_size=8)
    fast=measured(d,5);fast["paired_quality_passed"]=False
    r=choose([(c,measured(c)),(b,measured(b,10)),(d,fast)])
    assert r["selected"]["key"]==identity(b)
def test_requires_headroom_representative_resume_and_quality():
    c=config();m=measured(c)
    m.update(peak_vram_bytes=950,representative_sequence_mix_verified=False,checkpoint_resume_verified=False,paired_quality_passed=False)
    r=assess(c,m)
    assert not r["ready"]
    assert {"VRAM_HEADROOM","UNREPRESENTATIVE_BATCHES","CHECKPOINT_RESTORE","QUALITY_EVIDENCE"}<=set(r["holds"])
def test_incomplete_configuration_and_changed_quality_objective_rejected():
    c=config();b=dict(c);del b["runtime_versions"]
    with pytest.raises(ValueError):identity(b)
    b=dict(c,training_token_budget=50000)
    with pytest.raises(ValueError):choose([(c,measured(c)),(b,measured(b))])
    with pytest.raises(ValueError):assess(c,measured(b))
