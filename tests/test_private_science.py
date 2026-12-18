"""Public synthetic protocol tests only; never establish private execution or qualification."""
import copy
import hashlib
import hmac
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from tests.test_integrated_acceptance import fixture
from vincent.vri.acceptance import digest, qualify
from verification import private_science as v


def example():
    p, r = fixture("private-verifier-SYNTHETIC")
    p["scope"] = "private_actual"  # Only schema exercise; no true attestation/weights.
    d = dict(schema=v.SCHEMA, plan_id=digest(p), parser=p["parser"], expected={})
    for k in ("rights_receipt", "provenance_receipt", "semantic_split_receipt",
              "panel_generation_receipt", "parser_source_receipt"):
        d[k] = digest(k)
    for k in ("rights_verified", "independence_verified", "sealed_panels_verified",
              "prior_semantics_verified", "parser_verified"):
        d[k] = True
    for wave in p["waves"]:
        for block in wave:
            for i in list(block["items"]) + block["retention"]:
                d["expected"][i] = "answer"
    e = dict(schema=v.SCHEMA, plan_id=digest(p), data_proof=digest(d), source=p["source"],
        admission=p["admission"], parser=p["parser"], native_parent=dict(state=p["parent"],
        coefficients=617426443, banks=27, blocks=56), coordinator_run="123",
        provider_runs={"123":digest("fixture-not-provider")}, waves=[])
    for k in ("provider_inventory_receipt", "execution_review_receipt", "resource_receipt",
              "custody_receipt", "continuation_receipt", "parser_execution_receipt"):
        e[k] = digest(k)
    for k in ("execution_verified", "free_cpu_only", "parent_unchanged", "no_external_llm",
        "exact_restore", "parser_execution_verified", "private_actual_verified",
        "source_review_verified", "provider_registry_verified"):
        e[k] = True
    for wave in r["waves"]:
        out = []
        for block in wave:
            arms = {}
            for name, arm in block["arms"].items():
                arms[name] = dict(state=arm["state"], stable=arm["stable"], replayed=arm["replayed"],
                    metrics=arm["metrics"], parsed_generated={i: "answer" if ok else None
                    for i,ok in arm["generated"].items()}, parsed_retained={i:"answer"
                    for i in arm["retained"]}, run_id="123", raw_outputs_receipt=digest([name, block["seed"]]))
            out.append(dict(seed=block["seed"], panel=block["panel"], arms=arms))
        e["waves"].append(out)
    return p,d,e


class IndependentVerifier(unittest.TestCase):
    def test_authority_domain_and_tamper(self):
        key=b"k"*32
        payload={"synthetic":True}
        sig=hmac.new(key,(v.SCHEMA+":data:"+digest(payload)).encode(),hashlib.sha256).hexdigest()
        self.assertEqual(v.envelope(dict(payload=payload,signature=sig),key,"data"),payload)
        for role, body in (("execution",payload),("data",{"synthetic":False})):
            with self.assertRaises(ValueError):
                v.envelope(dict(payload=body,signature=sig),key,role)

    def test_independent_parser_grades_instead_of_caller_verdict(self):
        p,d,e=example()
        r=v.build_receipt(p,d,e)
        self.assertTrue(all(r["waves"][0][0]["arms"]["candidate"]["generated"].values()))
        self.assertFalse(any(r["waves"][0][0]["arms"]["conventional"]["generated"].values()))
        e["waves"][0][0]["arms"]["candidate"]["parsed_retained"][
            p["waves"][0][0]["retention"][0]] = "wrong"
        r=v.build_receipt(p,d,e)
        self.assertIn("retention_regression",qualify(p,r,.025)["reasons"])
        e["waves"][0][0]["arms"]["candidate"]["generated"] = {"forged": True}
        with self.assertRaises(ValueError):v.build_receipt(p,d,e)

    def test_unknown_provider_and_stale_data_rejected(self):
        p,d,e=example()
        bad=copy.deepcopy(e)
        bad["waves"][0][0]["arms"]["candidate"]["run_id"]="999"
        with self.assertRaises(ValueError):v.build_receipt(p,d,bad)
        bad=copy.deepcopy(e);bad["native_parent"]["banks"]=26
        with self.assertRaises(ValueError):v.build_receipt(p,d,bad)
        bad=copy.deepcopy(d);bad["rights_verified"]=False
        with self.assertRaises(ValueError):v.build_receipt(p,bad,e)
        bad=copy.deepcopy(d);bad["expected"].pop(next(iter(bad["expected"])))
        with self.assertRaises(ValueError):v.build_receipt(p,bad,e)

    def test_private_power_design_underpowered_fails_closed(self):
        p,d,_=example()
        d["power_design"]=dict(effect=.3,win_rate=.8,minimum_nontie_fraction=.9,
                                justification_receipt=digest("fixture"))
        with self.assertRaisesRegex(ValueError,"underpowered"):
            v.power_envelope(p,d,.025)

    def test_public_runner_never_runs_private_service(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ,{"GITHUB_ACTIONS":"true"}):
            with self.assertRaises(ValueError):v.run(Path(root),"reserve","a"*64)

    def test_symlink_and_permissive_evidence_file(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"file";p.write_bytes(b"secret-fixture");p.chmod(0o644)
            with self.assertRaises(ValueError):v.read_private(p)
            p.chmod(0o600)
            self.assertEqual(v.read_private(p),b"secret-fixture")
            link=Path(root)/"link";link.symlink_to(p)
            with self.assertRaises(OSError):v.read_private(link)


if __name__ == "__main__":
    unittest.main()
