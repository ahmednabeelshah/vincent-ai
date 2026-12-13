import pytest
from vincent.neural_fusion.unified_student import encode_chat,manifest
class Tokenizer:
    def apply_chat_template(self,messages,tokenize,add_generation_prompt,**kwargs):
        return "123" if add_generation_prompt else "12345"
    def encode(self,text,add_special_tokens):return list(map(int,text))
def test_single_target_and_exact_assistant_boundary():
    m=manifest()
    assert len(m["models"])==27 and len(m["datasets"])==29
    assert m["target"]["source_backbone"] is None
    assert all(x["role"]=="peer_source" for x in m["models"])
    assert m["training_ready"] is False
    chat=[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]
    x=encode_chat(Tokenizer(),chat)
    assert x["labels"]==[-100,-100,-100,4,5]
    assert encode_chat(Tokenizer(),chat,limit=4) is None
    with pytest.raises(ValueError):encode_chat(Tokenizer(),chat[::-1])
class WrongBoundary(Tokenizer):
    def apply_chat_template(self,messages,tokenize,add_generation_prompt,**kwargs):
        return "124" if add_generation_prompt else "12345"
def test_incompatible_boundary_rejected():
    with pytest.raises(ValueError):encode_chat(WrongBoundary(),[{"role":"user","content":"x"},{"role":"assistant","content":"y"}])
