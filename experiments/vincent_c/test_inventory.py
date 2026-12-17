import copy,json,unittest
from pathlib import Path
from experiments.vincent_c.inventory import audit_inventory,header_inventory,capacity

DATA=json.loads((Path(__file__).resolve().parents[2]/"docs/research/vincent-c/source-inventory.json").read_text())

class InventoryTests(unittest.TestCase):
    def test_exact_historical_scope(self):
        a=audit_inventory(DATA)
        self.assertEqual(a["source_count"],27)
        self.assertEqual(a["indexed_storage_count"],25)
        self.assertEqual(a["partial_indexed_storage_bytes"],16990191357147)
        self.assertIsNone(a["complete_indexed_storage_bytes"])
        self.assertIsNone(a["exact_parameter_count"])
        self.assertFalse(a["full_training_admitted"])
    def test_duplicate_source(self):
        bad=copy.deepcopy(DATA)
        bad["models"][1]["repo"]=bad["models"][0]["repo"]
        with self.assertRaises(ValueError):
            audit_inventory(bad)
    def test_fake_training_authorization(self):
        bad=copy.deepcopy(DATA)
        bad["models"][0]["training_authorized"]=True
        with self.assertRaises(ValueError):
            audit_inventory(bad)
    def test_invalid_revision(self):
        bad=copy.deepcopy(DATA)
        bad["models"][0]["revision"]="main"
        with self.assertRaises(ValueError):
            audit_inventory(bad)
    def test_exact_physical_not_logical(self):
        header={"packed":{"dtype":"U8","shape":[2,4],"data_offsets":[0,8]},
                "scale":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}
        result=header_inventory(header,16)
        self.assertEqual(result["physical_elements"],10)
        self.assertIsNone(result["logical_parameters"])
    def test_bad_extent(self):
        for offsets in ([0,4],[1,9],[0,9]):
            with self.assertRaises(ValueError):
                header_inventory({"x":{"dtype":"F32","shape":[2],"data_offsets":offsets}},8)
    def test_overlap(self):
        with self.assertRaises(ValueError):
            header_inventory({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
                              "b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}},6)
    def test_unknown_dtype(self):
        with self.assertRaises(ValueError):
            header_inventory({"a":{"dtype":"PACKED_UNKNOWN","shape":[4],"data_offsets":[0,4]}},4)
    def test_capacity(self):
        self.assertEqual(capacity(100)["weight_gradient_moment_floor_bytes"],1600)
        self.assertFalse(capacity(100)["activation_and_runtime_overhead_included"])
if __name__=="__main__":
    unittest.main()
