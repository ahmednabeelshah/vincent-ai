from vincent.neural_fusion.expert_chunk_evidence import fingerprint,compare,CHUNK
def test_chunk_match_is_not_semantic_removal():
    raw=b"a"*CHUNK+b"b";other=b"a"*CHUNK+b"c"
    def row(data):
        return {"repo":"test/model","groups":{"w":["w"]},"tensors":{"w":{"shape":[len(data)],"dtype":"U8","bytes":len(data),**fingerprint(data)}}}
    r=compare(row(raw),row(other))
    assert r["aligned_matching_bytes"]==CHUNK and r["compared_bytes"]==CHUNK+1
    assert not r["groups"][0]["complete_group_digest_equal"]
    assert not r["groups"][0]["semantic_redundancy_verified"] and not r["merge_approved"]
