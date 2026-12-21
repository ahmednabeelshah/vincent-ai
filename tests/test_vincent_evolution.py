import json
import time
import base64
import hashlib
import io
from urllib.error import HTTPError
from unittest.mock import MagicMock, patch
import unittest
import numpy as np
from scripts import vincent_evolution as m
from scripts import vincent_evolution_runner as c
from scripts.vincent_controller import GateError

class Evolution(unittest.TestCase):
    def test_split_and_truth(self):
        for split in m.SPLITS:
            d,p,q=m.datasets(5,split,240)
            self.assertEqual(len(d),240)
            self.assertEqual(set(d),set(range(6)))
            self.assertFalse(np.array_equal(p,q))
        a=m.datasets(5,"train",240); b=m.datasets(5,"test",240)
        self.assertFalse(set(map(tuple,a[1]))&set(map(tuple,b[1])))
    def test_exact_checkpoint_and_optimizer(self):
        model=m.Model(m.Spec(),3)
        self.assertEqual(m.train(model,4,5,96,16),5)
        recovered=m.Model.unpack(model.pack())
        rows=m.datasets(8,"test",120)
        self.assertEqual(m.evaluate(model,rows)[0],m.evaluate(recovered,rows)[0])
        m.train(model,9,3,96,16);m.train(recovered,9,3,96,16)
        for a,b in zip(model.params,recovered.params): np.testing.assert_array_equal(a,b)
        self.assertEqual(model.step,8)
    def test_real_trial(self):
        model=m.Model(m.Spec(width=32),4)
        m.train(model,5,10,192,32)
        row,new=m.experiment(model,"rank",1,time.monotonic()+30,steps=10,n=192,ev=120,batch=32)
        self.assertEqual(row["status"],"COMPLETE")
        self.assertEqual(row["examples_seen"],1280)
        self.assertEqual(row["control_steps"],10)
        self.assertEqual(row["accepted"],new is not None)
        self.assertTrue(row["inherited"])
    def test_cycle_budget(self):
        self.assertEqual(c.CYCLE_SECONDS,660)
        self.assertLess(c.CYCLE_SECONDS,15*60)

    def test_mutation_and_deadline(self):
        model=m.Model(m.Spec(),6)
        for op in m.MUTATIONS: m.mutate(model.spec,op,4).validate()
        self.assertEqual(m.train(model,8,10,96,16,time.monotonic()-1),0)
        self.assertEqual(m.experiment(model,"widen",1,time.monotonic()-1,steps=10,n=96,ev=120,batch=16),(None,None))
    def test_dedup_and_archive(self):
        s=c.initial();s["champion"]=m.Model(m.Spec(),3).pack()
        c.begin(s,1,"123","2026-12-19")
        self.assertEqual(c.begin(s,1,"123","2026-12-19"),True)
        for i in range(50):
            row=dict(sequence=i+1,mutation="continue",status="COMPLETE",accepted=False,steps=2,examples_seen=32)
            c.record(s,row,None,0.1)
        c.validate(s);self.assertEqual(s["last_batch"]["end"],50)
        self.assertEqual(s["total"],50)
        self.assertEqual(s["run_trials"],50)
        self.assertNotIn("max_private_cpu_runs_per_24h",c.route(s))
        with self.assertRaises(Exception):c.record(s,row,None,.1)
        s["finished"]=True
        self.assertFalse(c.begin(s,s["run_number"],s["run_id"],"2026-12-19"))
        self.assertFalse(c.route(s)["private_submitted"])
    def test_checkpoints_read_back_at_immutable_commit(self):
        s=c.initial()
        api=MagicMock()
        revision="a"*40
        raw=json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        sha=hashlib.sha1(("blob "+str(len(raw))+chr(0)).encode()+raw).hexdigest()
        api.token="fixture"
        response=api.opener.open.return_value.__enter__.return_value
        response.read.return_value=json.dumps({"content":{"sha":sha},"commit":{"sha":revision}}).encode()
        api.get.return_value={"sha":sha,"content":base64.b64encode(raw).decode()}
        store=c.Store(api)
        store.save(s)
        api.get.assert_called_once_with("/contents/"+c.FILE+"?ref="+revision)
        self.assertEqual(store.sha,sha)

    @staticmethod
    def _file_object(raw,sha=None):
        return {"sha":sha or c.Store._expected_blob_sha(raw),
                "size":len(raw),"content":base64.b64encode(raw).decode()}

    @staticmethod
    def _put_response(sha,revision):
        response=MagicMock()
        response.__enter__.return_value.read.return_value=json.dumps(
            {"content":{"sha":sha},"commit":{"sha":revision}}).encode()
        return response

    def test_ambiguous_502_after_commit_is_reconciled_without_second_put(self):
        s=c.initial()
        raw=json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        expected=c.Store._expected_blob_sha(raw)
        revision="c"*40
        api=MagicMock();api.token="fixture"
        api.opener.open.side_effect=HTTPError("https://api.github.com",502,"bad gateway",None,io.BytesIO())
        def get(path):
            if path=="/contents/"+c.FILE+"?ref="+c.BRANCH:
                return self._file_object(raw,expected)
            if path.startswith("/commits?"):
                return [{"sha":revision}]
            if path=="/contents/"+c.FILE+"?ref="+revision:
                return self._file_object(raw,expected)
            raise AssertionError(path)
        api.get.side_effect=get
        store=c.Store(api)
        with patch.object(c.time,"sleep"):
            store.save(s)
        self.assertEqual(api.opener.open.call_count,1)
        self.assertEqual(store.sha,expected)

    def test_ambiguous_502_before_commit_retries_only_after_cas_check(self):
        s=c.initial()
        raw=json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        expected=c.Store._expected_blob_sha(raw)
        old_raw=b"previous-valid-state"
        old_sha="b"*40
        revision="d"*40
        api=MagicMock();api.token="fixture"
        api.opener.open.side_effect=[
            HTTPError("https://api.github.com",502,"bad gateway",None,io.BytesIO()),
            self._put_response(expected,revision)]
        def get(path):
            if path=="/contents/"+c.FILE+"?ref="+c.BRANCH:
                return self._file_object(old_raw,old_sha)
            if path=="/contents/"+c.FILE+"?ref="+revision:
                return self._file_object(raw,expected)
            raise AssertionError(path)
        api.get.side_effect=get
        store=c.Store(api);store.sha=old_sha
        with patch.object(c.time,"sleep"):
            store.save(s)
        self.assertEqual(api.opener.open.call_count,2)
        self.assertEqual(store.sha,expected)

    def test_ambiguous_write_refuses_unexpected_branch_state(self):
        s=c.initial()
        other_raw=b"concurrent-writer-state"
        api=MagicMock();api.token="fixture"
        api.opener.open.side_effect=HTTPError("https://api.github.com",502,"bad gateway",None,io.BytesIO())
        api.get.return_value=self._file_object(other_raw,"e"*40)
        store=c.Store(api);store.sha="b"*40
        with self.assertRaisesRegex(GateError,"changed unexpectedly"):
            store.save(s)
        self.assertEqual(api.opener.open.call_count,1)

    def test_immutable_readback_retries_get_without_repeating_put(self):
        s=c.initial()
        raw=json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        expected=c.Store._expected_blob_sha(raw)
        revision="f"*40
        api=MagicMock();api.token="fixture"
        api.opener.open.return_value=self._put_response(expected,revision)
        api.get.side_effect=[GateError("GitHub HTTP 502"),
                            self._file_object(raw,expected)]
        store=c.Store(api)
        with patch.object(c.time,"sleep"):
            store.save(s)
        self.assertEqual(api.opener.open.call_count,1)
        self.assertEqual(store.sha,expected)

    def test_paired_statistic(self):
        self.assertEqual(m.paired_p(np.ones(10,dtype=bool),np.ones(10,dtype=bool)),1.)
        self.assertLess(m.paired_p(np.zeros(64,dtype=bool),np.ones(64,dtype=bool)),.001)
    def test_invalid_checkpoint(self):
        blob=m.Model(m.Spec(),2).pack();blob["sha256"]="0"*64
        with self.assertRaises(ValueError):m.Model.unpack(blob)

if __name__=="__main__":unittest.main()
