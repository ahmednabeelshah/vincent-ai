from vincent.neural_fusion.arithmetic_continuation import curriculum,score_outputs
def test_curriculum():
    train,ev,r=curriculum()
    assert len(train)==2048 and len(ev)==32
    assert not ({x["id"] for x in train}&{x["id"] for x in ev})
    assert len({x["id"] for x in train})==len(train)
    assert all(x["messages"][1]["content"]=="ANSWER: "+x["provenance"]["exact_answer"] for x in train)
    assert score_outputs(ev,["ANSWER: "+x["provenance"]["exact_answer"] for x in ev])["correct"]==32
    assert score_outputs(ev,["no answer"]*32)["correct"]==0
