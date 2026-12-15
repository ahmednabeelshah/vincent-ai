import hashlib, json, tempfile, unittest
from pathlib import Path
from vincent.v11_round2.primary_bootstrap import assemble
class TestBootstrap(unittest.TestCase):
    def test_private_chunks_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            data={"model-00001.safetensors":b"a"*27,"config.json":b"{}", "model.safetensors.index.json":b"{}", "tokenizer.json":b"{}"}
            h=lambda x:hashlib.sha256(x).hexdigest()
            manifest={"shard_sha256":{"model-00001.safetensors":h(data["model-00001.safetensors"])},"config_sha256":h(b"{}"),"index_sha256":h(b"{}"),"tokenizer_file_sha256":h(b"{}")}
            raw=json.dumps(manifest).encode(); expected=h(raw)
            data["provenance_manifest.json"]=raw
            chunk=16
            for name,b in data.items():
                if name.startswith("model-"):
                    for i in range(0,len(b),chunk): (p/(name+".part-"+str(i//chunk).zfill(4))).write_bytes(b[i:i+chunk])
                else: (p/name).write_bytes(b)
            total=sum(map(len,data.values()))
            marker={"status":"PRIVATE_CHECKPOINT_READBACK_VERIFIED","manifest_sha256":expected,"files":{k:h(v) for k,v in data.items()},"bytes":total,"public_distribution":False}
            (p/"VINCent_SOURCE_COMPLETE.json").write_text(json.dumps(marker))
            (p/"VINCent_CHUNK_LAYOUT.json").write_text(json.dumps({"manifest_sha256":expected,"chunk_bytes":chunk,"total":total,"sizes":{k:len(v) for k,v in data.items()}}))
            self.assertTrue(assemble(p,expected,total,chunk)["verified"])
            self.assertTrue(assemble(p,expected,total,chunk)["verified"])
            (p/"model-00001.safetensors").write_bytes(b"wrong")
            with self.assertRaises(ValueError): assemble(p,expected,total,chunk)
