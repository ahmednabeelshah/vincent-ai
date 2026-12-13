from vincent.neural_fusion.structured_arithmetic import make_curriculum,score,FAMILIES

def test_structured_arithmetic_split_and_score():
    train,val=make_curriculum()
    assert len(train)==1728 and len(val)==72
    assert len({r["id"] for r in train+val})==1800
    for rows in (train,val):
        scanner=[r["provenance"]["exact_answer"] for r in rows if r["provenance"]["family"]=="scanner"]
        assert scanner.count("0")==scanner.count("1")
    assert score(val,[r["messages"][1]["content"] for r in val])["correct"]==72
    assert score(val,["no answer"]*72)["correct"]==0
