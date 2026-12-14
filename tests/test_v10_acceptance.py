import pytest
import torch
from vincent.neural_fusion.v10_acceptance import correctness, majority_report, paired, temporary_zero


def result(*values):
    return dict(tested=len(values), correct=sum(values),
                details=[dict(id=str(i), correct=v) for i,v in enumerate(values)])


def test_paired_discordance_and_identity():
    assert paired(result(True,False,True),result(False,True,True)) == dict(wins=1,losses=1,delta=0,mcnemar_p=1.0)
    assert paired(result(*([True]*8)),result(*([False]*8)))["mcnemar_p"] == 2/256
    with pytest.raises(ValueError):
        paired(result(True),result(True,False))
    bad=result(True,False); bad["details"][1]["id"]="0"
    with pytest.raises(ValueError):
        correctness(bad)


def test_majority_and_strict_boundary():
    tasks=[dict(id=str(i),family="scanner",expected=str(int(i>=11))) for i in range(20)]
    equal=majority_report(tasks,result(*([True]*11+[False]*9)))
    better=majority_report(tasks,result(*([True]*12+[False]*8)))
    assert equal["majority_correct"] == equal["candidate_correct"] == 11
    assert better["candidate_correct"] > better["majority_correct"]


def test_ablation_restores_on_exception_and_normal_exit():
    a=torch.tensor([1.,2.]); b=torch.tensor([3.])
    with pytest.raises(RuntimeError), torch.no_grad(), temporary_zero([a,b]):
        assert not a.any() and not b.any()
        raise RuntimeError("injected")
    assert a.tolist()==[1.,2.] and b.tolist()==[3.]
    with torch.no_grad(),temporary_zero([a]):
        assert not a.any() and b.item()==3
    assert a.tolist()==[1.,2.]
