import copy, hashlib, json, tempfile, threading, unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from vincent.datafactory.shared_runtime import *
from scripts.run_frontier_production import stage_records, claim_hour

class MemoryCAS:
    def __init__(self, policy=None):
        self.lock=threading.Lock()
        self.files={QUOTA_FILE:{"schema":1,"policy":policy or {},"entries":[],"blocked":False}}
    def change(self,path,fn,*,create=False):
        with self.lock:
            if not create and path not in self.files:raise AdmissionError("missing")
            new,res=fn(copy.deepcopy(self.files.get(path,{})))
            self.files[path]=copy.deepcopy(new)
            return res

def policy():
    return {"free_only_confirmed":True,"exclusive_account_confirmed":True,"ready_after":0,
            "expires_at":10**9,"external_day_upper":0,"external_5h_upper":0}

def create_data(d):
    metas=[]
    for i in range(1,61):
        path=d/f"batch_{i}.jsonl"
        raw=(json.dumps({"problem":f"Historical task {i}","solution":"Old"})+"\n").encode()
        path.write_bytes(raw)
        metas.append({"file":path.name,"count":1,"sha256":hashlib.sha256(raw).hexdigest()})
    (d/"verification_manifest.json").write_text(json.dumps({"total":60,"batches":metas,"historic":"preserve"}))

class Tests(unittest.TestCase):
    def setUp(self):
        self.now=100000;self.s=MemoryCAS(policy());self.q=SharedQuota(self.s,lambda:self.now)
    def test_gitcas_conflict_reloads_and_preserves_winner(self):
        import base64, urllib.error
        from unittest.mock import patch
        cas=object.__new__(GitCAS)
        def obj(d,sha):return {"content":base64.b64encode(json.dumps(d).encode()).decode(),"sha":sha}
        calls=[obj({"n":0},"first"),urllib.error.HTTPError("url",409,"conflict",None,None),obj({"n":1},"winner"),{}]
        with patch.object(cas,"_request",side_effect=calls) as req, patch("time.sleep"):
            result=cas.change("state",lambda old:({"n":old["n"]+1},old["n"]+1))
        self.assertEqual(result,2)
        self.assertEqual(req.call_args.args[1]["sha"],"winner")
    def test_gitcas_ambiguous_write_is_not_replayed(self):
        import base64
        from unittest.mock import patch
        cas=object.__new__(GitCAS)
        with patch.object(cas,"_request",side_effect=[{"content":base64.b64encode(b"{}").decode(),"sha":"a"},TimeoutError()]) as req:
            with self.assertRaises(AdmissionError):cas.change("state",lambda old:({"new":1},True))
        self.assertEqual(req.call_count,2)
    def test_unknown_state_denies_before_call(self):
        q=SharedQuota(MemoryCAS(),lambda:self.now);calls=[]
        with self.assertRaises(AdmissionError):q.invoke("dataset",{"max_tokens":200},lambda:calls.append(1))
        self.assertEqual(calls,[])
    def test_shared_teacher_dataset_cap_and_coding_reserve(self):
        self.q.reserve("teacher",{"max_tokens":1_300_000})
        with self.assertRaises(AdmissionError):self.q.reserve("dataset",{"max_tokens":700_000})
        self.q.reserve("coding",{"max_tokens":1_900_000})
        with self.assertRaises(AdmissionError):self.q.reserve("coding",{"max_tokens":100_000})
    def test_aggregate_concurrent(self):
        def work(i):
            try:return self.q.reserve("teacher" if i%2 else "dataset",{"max_tokens":490_000})
            except AdmissionError:return None
        with ThreadPoolExecutor(max_workers=20) as p:success=[r for r in p.map(work,range(20)) if r]
        self.assertEqual(len(success),4)
    def test_actual_and_rolling(self):
        r=self.q.reserve("teacher",{"max_tokens":1_500_000});self.q.finish(r,100)
        self.q.reserve("dataset",{"max_tokens":1_900_000})
        self.now+=FIVE+1
        # Unknown in-flight request still counted; cannot re-spend it.
        with self.assertRaises(AdmissionError):self.q.reserve("dataset",{"max_tokens":200_000})
    def test_uncertain_not_refunded(self):
        with self.assertRaises(TimeoutError):
            self.q.invoke("teacher",{"max_tokens":1_900_000},lambda:(_ for _ in ()).throw(TimeoutError()))
        self.now+=DAY+1
        with self.assertRaises(AdmissionError):self.q.reserve("dataset",{"max_tokens":200_000})
    def test_billing_latch(self):
        class Bill(Exception):code=402
        with self.assertRaises(Bill):
            self.q.invoke("teacher",{"max_tokens":100},lambda:(_ for _ in ()).throw(Bill()))
        with self.assertRaises(AdmissionError):self.q.reserve("coding",{"max_tokens":100})
    def test_over_reservation_blocks(self):
        r=self.q.reserve("teacher",{"max_tokens":10});self.q.finish(r,100000)
        with self.assertRaises(AdmissionError):self.q.reserve("coding",{"max_tokens":100})
    def test_missing_usage_full_charge(self):
        self.q.invoke("teacher",{"max_tokens":900000},lambda:{"usage":{}})
        self.assertGreaterEqual(self.s.files[QUOTA_FILE]["entries"][0]["tokens"],900000)
    def test_external_usage_and_stale_cutover(self):
        self.s.files[QUOTA_FILE]["policy"]["external_5h_upper"]=1_900_000
        with self.assertRaises(AdmissionError):self.q.reserve("teacher",{"max_tokens":100000})
        self.s.files[QUOTA_FILE]["policy"]["expires_at"]=self.now
        with self.assertRaises(AdmissionError):self.q.reserve("coding",{"max_tokens":1})
    def test_global_history_and_cross_consumer(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp);create_data(d)
            n=Novelty(d,self.s)
            self.assertFalse(n.claim(" Historical TASK 999 "))
            self.assertTrue(n.claim("Prove that a graph of size 14 satisfies the invariant."))
            self.assertFalse(Novelty(d,self.s).claim("Prove that a graph of size 25 satisfies the invariant."))
            self.assertEqual(Novelty(d,self.s).filter_teacher(["unstructured","Problem: Find paths of length 22. Solution: Count cases."]),["Problem: Find paths of length 22. Solution: Count cases."])
            self.assertFalse(Novelty(d,self.s).claim("Find paths of length 23."))
            (d/"batch_1.jsonl").write_text("changed")
            with self.assertRaises(AdmissionError):Novelty(d,self.s)
    def test_stage_resume_preserve_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp);create_data(d)
            row={"prompt":"New","domain":"math","task":"p"}
            self.assertEqual(stage_records(d,[row],2),([],1))
            self.assertEqual(stage_records(d,[{**row,"prompt":"Next"}],2),(["batch_61.jsonl"],0))
            m=json.loads((d/"verification_manifest.json").read_text())
            self.assertEqual(m["historic"],"preserve");self.assertEqual(m["total"],62)
            self.assertEqual(hashlib.sha256((d/"batch_61.jsonl").read_bytes()).hexdigest(),m["batches"][-1]["sha256"])
            historical(d)
    def test_hour_restart(self):
        self.assertTrue(claim_hour(self.s,12));self.assertFalse(claim_hour(self.s,12));self.assertTrue(claim_hour(self.s,13))
    def test_no_stdout_rejected(self):
        from unittest.mock import patch
        from vincent.datafactory.frontier_verifier import verify_example
        r={"domain":"mathematics","prompt":"Find the number of vertices that satisfy the mathematical constraints in this graph.",
           "response":"We compute the count by following a full derivation using several numbered steps, then sum across all disjoint cases. Final answer: 7.",
           "answer":7,"verifier_code":"pass"}
        with patch("vincent.datafactory.frontier_verifier._run_sandboxed_python",return_value=(True,"","")):
            self.assertEqual(verify_example(r).reason,"NO_VERIFIER_OUTPUT")

if __name__=="__main__":unittest.main()
