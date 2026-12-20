"""Fail-closed dataset provenance, A0-A4 manifests and GitHub public CPU admission."""
import os,platform
EXPERIMENTS={"A0":"baseline reproducibility","A1":"single-mechanism ablation","A2":"matched-compute comparison","A3":"retention evaluation","A4":"independent replication"}
def dataset_evidence(dataset_id,source_uri,content_sha256,license_ref,provenance_ref):
 if not all(type(x) is str and x.strip() for x in (dataset_id,source_uri,content_sha256,license_ref,provenance_ref)): raise ValueError("INCOMPLETE_DATASET_PROVENANCE")
 if len(content_sha256)!=64 or any(c not in "0123456789abcdef" for c in content_sha256): raise ValueError("INVALID_DATASET_DIGEST")
 return {"schema":"vincent-dataset-admission-v1","dataset_id":dataset_id,"source_uri":source_uri,"content_sha256":content_sha256,"license_evidence_ref":license_ref,"provenance_evidence_ref":provenance_ref,"status":"QUARANTINED","admitted":False,"admission_authority":None}
def experiment_manifest(stage,source_commit,parent_checkpoint_sha256,dataset_manifest_sha256,trust_registry_version):
 if stage not in EXPERIMENTS: raise ValueError("UNKNOWN_A0_A4_STAGE")
 if not all(type(x) is str and x for x in (source_commit,parent_checkpoint_sha256,dataset_manifest_sha256)) or type(trust_registry_version) is not int or trust_registry_version<1: raise ValueError("MISSING_EXPERIMENT_PIN")
 return {"schema":"vincent-a0-a4-experiment-v1","stage":stage,"purpose":EXPERIMENTS[stage],"source_commit":source_commit,"parent_checkpoint_sha256":parent_checkpoint_sha256,"dataset_manifest_sha256":dataset_manifest_sha256,"trust_registry_version":trust_registry_version,"free_only":True,"gpu_allowed":False,"paid_compute_allowed":False,"owner_approval_required":True,"dataset_admission_required":True,"promotion_allowed":False}
def admit_github_public_cpu(environ=None,cpu_count=None,available_memory_bytes=None):
 env=os.environ if environ is None else environ; cpus=os.cpu_count() if cpu_count is None else cpu_count
 if env.get("GITHUB_ACTIONS")!="true" or env.get("RUNNER_OS")!="Linux" or platform.system()!="Linux": return {"status":"HOLD","reason":"NOT_GITHUB_PUBLIC_LINUX"}
 if env.get("VINCENT_CPU_PROFILE")!="github-public": return {"status":"HOLD","reason":"CPU_PROFILE_NOT_AUTHORIZED"}
 if type(cpus) is not int or cpus<1: return {"status":"HOLD","reason":"CPU_INVENTORY_UNAVAILABLE"}
 mem=available_memory_bytes
 if mem is None:
  try:
   import psutil; mem=int(psutil.virtual_memory().available)
  except Exception: return {"status":"HOLD","reason":"AVAILABLE_MEMORY_UNAVAILABLE"}
 limit=max(0,min(int(mem*.85),int(mem)-2*1024**3,13*1024**3))
 if limit<=0: return {"status":"HOLD","reason":"INSUFFICIENT_AVAILABLE_MEMORY"}
 return {"status":"READY","cpu_count":min(cpus,4),"memory_limit_bytes":limit,"private_data_allowed":False,"paid_compute":False,"accelerator":"CPU"}
