import copy
import json
import unittest
from cpu_acquisition import COMMIT, NOTEBOOK, REPO, RUNNER, PARAMS, GATES, verified_cpu_policy, launch_cpu
from core import fingerprint

NOW=1800000000
def fixture():
    s={"max_concurrent_runs":1,"queue":{"enabled":False},"timeout_seconds":3600,
       "git_source":{"git_url":REPO,"git_provider":"gitHub","git_commit":COMMIT},
       "tasks":[{"task_key":"acquire","max_retries":0,"timeout_seconds":3600,
       "notebook_task":{"source":"GIT","notebook_path":NOTEBOOK,"base_parameters":PARAMS.copy()}}]}
    j={"job_id":9,"run_as_user_name":RUNNER,"settings":s}
    p={"schema":"vincent-native-cpu-v1","job_id":9,"settings_sha256":fingerprint(s),
       "not_before":NOW-1,"expires":NOW+7200,"nonce":"a"*64,**dict.fromkeys(GATES,True)}
    return j,p

class CPUChecks(unittest.TestCase):
    def test_policy(self):
        j,p=fixture()
        self.assertTrue(verified_cpu_policy(json.dumps(p),j,9,NOW))
        for k in GATES:
            self.assertIsNone(verified_cpu_policy(json.dumps({**p,k:False}),j,9,NOW))
    def test_gpu_and_mutable_refs_rejected_even_if_digest_matches(self):
        for patch in ("compute","git_branch","override"):
            j,p=fixture()
            if patch=="compute": j["settings"]["tasks"][0]["compute"]={"hardware_accelerator":"GPU_1xA10"}
            if patch=="git_branch": j["settings"]["git_source"]["git_branch"]="main"
            if patch=="override": j["settings"]["tasks"][0]["notebook_task"]["base_parameters"]["FILE_WORKERS"]="99"
            p["settings_sha256"]=fingerprint(j["settings"])
            self.assertIsNone(verified_cpu_policy(json.dumps(p),j,9,NOW))
    def test_no_submission_with_active_run(self):
        j,p=fixture()
        class API:
            def get_job(self,_): return j
            def active_runs(self): return [{"run_id":123}]
            def run_now(self,*_): raise AssertionError("must not submit")
        with self.assertRaises(RuntimeError): launch_cpu(API(),9,json.dumps(p),NOW)
