import torch
from experiments import factorized_program_planner as old
from experiments import structural_curriculum as c
from vincent.factory.contracts import model_state_digest

def test_schedule_and_compute():
    for arm in c.ARMS:
        n=sum(c.diverse_count(arm,i) for i in range(c.STEPS))
        assert n==(0 if arm=="replay" else 16*c.STEPS)
    assert len(c.FAMILY)*8+10==90
    assert [c.diverse_count("protected",i) for i in range(c.STEPS)] == [c.diverse_count("compute_matched",i) for i in range(c.STEPS)]
    assert c.kl_weight("protected")==.25 and c.kl_weight("compute_matched")==0.0

def test_templates_and_tokenization():
    r,d,f,s=c.template_sets()
    for tpl in r+d+f+s:
        row=old.render(old.TRAIN_PAIRS[0],(123,456,789,321),tpl,(0,1))
        assert len(row["ids"])==old.LENGTH
        assert old.UNK not in row["ids"]
    assert not (set(r+d)&set(f+s))

def test_paired_training_rows():
    a,b=c.training_rows()
    assert len(a)==len(b)==2560
    assert all(c.prior_v2.semantic(x)==c.prior_v2.semantic(y) for x,y in zip(a,b))

def test_teacher_immutable_and_kl_gradient():
    import copy
    teacher=old.FactorizedPlanner(17,c.PARENT).eval().requires_grad_(False)
    model=copy.deepcopy(teacher).requires_grad_(True)
    row=old.render(old.TRAIN_PAIRS[0],(123,456,789,321),old.templates("train")[0],(0,1))
    x=old.tensors([row])[0]
    before=model_state_digest(teacher)
    with torch.no_grad():
        model.roles.bias.add_(torch.tensor([.1,-.1,.2,-.2,.3]))
        model.lexical[2].bias.add_(torch.tensor([.2,-.2,.1,-.1]))
    loss=c.replay_kl(model,teacher,x)
    assert torch.isfinite(loss) and loss.item()>0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    assert before==model_state_digest(teacher)


def test_holm_family_accepts_ninety_prespecified_contrasts():
    from vincent.research_v2.search_gate import finalize_family
    panels = [
        dict(label=f"panel-{i}", binding=f"binding-{i}", comparisons=[
            dict(control=f"control-{j}", candidate="candidate",
                 two_sided_signflip_p=0.5, mean_delta=0.0, ci95_low=0.0)
            for j in range(10)
        ])
        for i in range(9)
    ]
    assert len(finalize_family(panels)) == 90
