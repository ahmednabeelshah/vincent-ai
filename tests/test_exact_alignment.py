import torch,pytest,json
from vincent.neural_fusion.exact_alignment import expert_permutation,exact_corpus_groups
from vincent.neural_fusion.compatibility_probe import parse_header,compare

def test_exact_expert_permutation_and_unique_preserved():
    a={"gate":torch.tensor([1.,2.]),"up":torch.tensor([3.])}
    b={"gate":torch.tensor([2.,1.]),"up":torch.tensor([4.])}
    c={"gate":torch.tensor([5.,1.]),"up":torch.tensor([4.])}
    r=expert_permutation([a,b],[b,a],semantic_group="layer.1.experts")
    assert r["complete_exact_permutation"] and r["reference_to_candidate"]==[1,0]
    r=expert_permutation([a,b],[b,c],semantic_group="layer.1.experts")
    assert r["unmatched_reference"]==[0] and r["unmatched_candidate"]==[1]
def test_corpus_preserves_alternatives_and_provenance():
    a={"prompt":"p","completion":"a","split":"train","source_repo":"s1"}
    r=exact_corpus_groups([a,dict(a,source_repo="s2"),dict(a,completion="b")])
    assert r["unique_rows"]==2 and r["multi_answer_prompts"]==1
    assert sorted(len(x["provenance"]) for x in r["groups"].values())==[1,2]
    with pytest.raises(ValueError):exact_corpus_groups([dict(a,split="test")])
def test_header_reject_invalid_extent():
    h=json.dumps({"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}).encode()
    assert parse_header(h,len(h)+12)["x"]["shape"]==[1]
    with pytest.raises(ValueError):parse_header(h,len(h)+11)
def test_compare_does_not_treat_missing_evidence_as_identity():
    a={"repo":"a","tokenizer_hashes":{"tokenizer.json":"UNVERIFIED:HTTPError"}}
    b=dict(a,repo="b")
    r=compare(a,b)
    assert not r["index_names_equal"] and not r["tokenizer_files_equal"] and not r["merge_approved"]
