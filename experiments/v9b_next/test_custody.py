"""Unit tests use empty slots and typed markers only. No sealed question set."""
from .custody import (DOMAINS, slots, layout, digest, message, verify, burn, ledger_keys,
                      validate_diagnostic, exclusion, CONTROLS, EXTRA, blind_scores, INV)
from .retention import regression, guardrail, boolean_grades, parity
from evaluation import fixed
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import unittest

def coordinates():
    return [dict(id=str(i),domain=d,topic=t,cluster=c,variant=v,family=f"{d}/{t}/{c}")
            for i,(d,t,c,v) in enumerate(slots())]

class Custody(unittest.TestCase):
    def test_current_hold(self):
        for x in (None,{},{"run_id":1079540832992874},{"run_id":532974384678282}):
            with self.assertRaises(ValueError):
                validate_diagnostic(x)

    def test_exact_layout(self):
        x=coordinates()
        layout(x)
        self.assertEqual(len(x),1024)
        self.assertEqual(len({r["family"] for r in x}),128)
        for field in ("id","topic","domain","family","cluster","variant"):
            bad=[dict(r) for r in x]
            bad[-1][field]=bad[0][field]
            with self.assertRaises(ValueError):
                layout(bad)
        with self.assertRaises(ValueError): layout(x[1:])

    def test_signature_and_role_separation(self):
        keys={role:Ed25519PrivateKey.generate() for role in ("repeat","science","custodian")}
        public={k:v.public_key().public_bytes_raw().hex() for k,v in keys.items()}
        marker={"type":"software_test"}
        sig=keys["science"].sign(message("freeze",marker)).hex()
        verify(public,"science","freeze",marker,sig)
        for args in (("custodian","freeze",marker),("science","sealed",marker),("science","freeze",{})):
            with self.assertRaises(ValueError): verify(public,*args,sig)
        with self.assertRaises(ValueError):
            verify(dict(public,repeat=public["science"]),"science","freeze",marker,sig)

    def test_durable_exclusive_spend(self):
        with TemporaryDirectory() as tmp:
            names=ledger_keys([dict(prompt="alpha")],dict(version=1))
            def attempt(_):
                try:
                    burn(tmp,names,digest("test"))
                    return True
                except FileExistsError:
                    return False
            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(sum(pool.map(attempt,range(2))),1)
            with self.assertRaises(FileExistsError):
                burn(tmp,ledger_keys([dict(prompt="ＡLPHA!")],dict(version=2)),digest("new"))

    def test_overlap(self):
        def make(i,q):
            return dict(id=i,prompt=q,family=i,source=digest(i),derivation=digest(i))
        old=make("past","Cost 11 today")
        new=make("next","Signal triad")
        exclusion([new],[old])
        for row in (dict(new,id=old["id"]),dict(new,derivation=old["derivation"]),
                    dict(new,prompt="Ｃost 87 TODAY."),dict(new,family=old["family"]),
                    dict(new,source=""),dict(new,prompt="Cost 11 today")):
            with self.assertRaises(ValueError): exclusion([row],[old])

    def test_analysis_ties_block(self):
        # Boolean matrix contract. No answer data, historical inference or release.
        x=coordinates()
        ids,domains,families=([r[k] for r in x] for k in ("id","domain","family"))
        labels=dict.fromkeys(ids,False)
        controls={k:labels for k in CONTROLS+EXTRA}
        def call():
            a={k:digest(k) for k in ("frozen_candidate","scorer","panel","exclusion_report","custody")}
            a.update({k:True for k in ("held_until_freeze","independent_review","unspent","overlap_cleared",
                                        "retention_pass","no_unsafe_increase")})
            a.update(ordered_keys=digest(list(zip(ids,domains,families))),
                     predictions_manifest=digest([labels,controls]))
            return blind_scores(labels,controls,ids,domains,families,a,peer_kd=False,additional=EXTRA)
        self.assertFalse(call()["evidence_gate"])
        controls.pop("wrong_record")
        with self.assertRaises(ValueError): call()

class Retention(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=str(i),domain=d) for i,d in enumerate(DOMAINS*2)]
        self.old={r["id"]:int(r["id"])<4 for r in self.rows}
    def test_increased_total_cannot_hide_forgetting(self):
        new={k:k!="1" for k in self.old}
        proof=regression(self.rows,self.old,new)
        self.assertGreater(sum(new.values()),sum(self.old.values()))
        self.assertEqual(proof["lost"],1)
        self.assertEqual(proof["by_domain"]["mathematics"]["lost"],1)

    def test_identity_and_types(self):
        for bad in ({},dict(self.old,extra=True),dict(self.old,**{"1":1})):
            with self.assertRaises(ValueError): regression(self.rows,self.old,bad)
        with self.assertRaises(ValueError):
            regression(self.rows,dict.fromkeys(self.old,False),self.old)
        with self.assertRaises(ValueError): boolean_grades(["a","a"],{"a":True})

    def test_historical_gains_with_one_loss(self):
        parent=[i<8 or 20<=i<24 for i in range(176)]
        scan=[i<20 for i in range(176)]
        for i in range(176):
            if parent[i]:
                new=[j!=i for j in range(176)]
                self.assertFalse(fixed(parent,new,scan,INV["blocked_panel"])["passes"])
        self.assertFalse(fixed(parent,parent,scan,INV["blocked_panel"])["passes"])
        with self.assertRaises(ValueError): fixed(parent,parent,scan,digest("wrong"))

    def test_disabled_and_repeat_must_match(self):
        v={k:digest(k) for k in self.old}
        parity(list(v),v,v,v,v)
        changed=dict(v,**{"0":digest("changed")})
        with self.assertRaises(ValueError): parity(list(v),v,changed,v,v)
        with self.assertRaises(ValueError): parity(list(v),v,v,v,changed)
        with self.assertRaises(ValueError): parity(list(v),v,v,{},{})

    def test_unsupported(self):
        rows=[dict(id=str(i),domain=d) for i,d in enumerate(DOMAINS*32)]
        assertions={r["id"]:r["id"]=="45" for r in rows}
        self.assertEqual(guardrail(rows,assertions)["assertions"],1)
        with self.assertRaises(ValueError): guardrail(rows[:-1],assertions)
