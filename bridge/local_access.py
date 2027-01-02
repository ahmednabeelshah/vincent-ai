"""Offline dependency bootstrap and read-only V9B admission. Never transfers weights."""
import argparse, hashlib, importlib.metadata as md, json, os, platform, re, shutil, sys, time, zipfile
from pathlib import Path, PurePosixPath
from restore_source import tree_oid, MAX_BYTES, MAX_FILES

MANIFEST = 'bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661'
PANEL = '99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec'
SIZE = 839101658
SOURCE_TREE = "2d3d6aa47e55e784c583f1b2640f3f79bbcbae17"
LOCK_SHA256 = "d9901f64a3d335c8ff8a7c011a672d5ffced22cc5d4d5324960594ec8cf848bb"
WHEELS = {
    'transformers-4.57.3-py3-none-any.whl': ('transformers==4.57.3', 'c77d353a4851b1880191603d36acb313411d3577f6e2897814f333841f7003f4'),
    'tokenizers-0.22.1-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl': ('tokenizers==0.22.1', 'e2ef6063d7a84994129732b47e7915e8710f27f99f3a3260b8a38fc7ccd083f4'),
    'huggingface_hub-0.36.0-py3-none-any.whl': ('huggingface-hub==0.36.0', '7bcc9ad17d5b3f07b57c78e79d527102d08313caa278a641993acddcb894548d'),
}

def prepare_wheels(archive, dest):
    dest = Path(dest)
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(['manifest.json', *WHEELS]):
            raise ValueError('Unexpected wheel artifact inventory')
        if sum(x.file_size for x in z.infolist()) > 32*1024**2:
            raise ValueError('Wheel archive size cap')
        payloads = {}
        for name, (_, digest) in WHEELS.items():
            b = z.read(name)
            if hashlib.sha256(b).hexdigest() != digest:
                raise ValueError('Pinned wheel digest mismatch')
            payloads[name] = b
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        (dest/name).write_bytes(data)
    (dest/'requirements.txt').write_text(''.join(f'{p} --hash=sha256:{h}\n' for p,h in WHEELS.values()))
    return {'verified_wheels': len(payloads), 'bytes': sum(map(len,payloads.values()))}

def read_cgroup(name):
    try: return (Path('/sys/fs/cgroup')/name).read_text().strip()
    except OSError: return None

def resources():
    limit, current = read_cgroup('memory.max'), read_cgroup('memory.current')
    quota = read_cgroup('cpu.max')
    affinity = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()
    return {'affinity':affinity,'cpu_max':quota,'memory_limit':int(limit) if limit and limit.isdigit() else None,'memory_current':int(current) if current and current.isdigit() else None,'disk_free':shutil.disk_usage(Path.cwd()).free}

def dependencies(lock):
    if sys.version_info[:3] != (3,13,5) or platform.machine() != 'x86_64':
        raise RuntimeError('Unverified Python/platform; revalidate pins before execution')
    raw = Path(lock).read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA256: raise ValueError("Dependency lock drift")
    rows = raw.decode().splitlines()
    pins = dict(x.split('==',1) for x in rows if x.strip() and not x.startswith('#'))
    for name, version in pins.items():
        if md.version(name) != version: raise RuntimeError('Dependency pin mismatch: '+name)
    import torch, numpy, numba, safetensors, transformers, tokenizers
    from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeMLP
    if torch.version.cuda is not None or torch.cuda.is_available(): raise RuntimeError('CPU build required')
    return {'pinned_distributions':len(pins),'torch':torch.__version__,'transformers':transformers.__version__,'cpu_only':True}

def verify_source(source):
    source=Path(source).resolve(); files={}; total=0
    for p in source.rglob("*"):
        if p.is_symlink(): raise ValueError("Source symlink")
        if p.is_dir(): continue
        if not p.is_file(): raise ValueError("Unsupported source member")
        total+=p.stat().st_size
        if total>MAX_BYTES or len(files)>=MAX_FILES: raise ValueError("Source bound exceeded")
        files[PurePosixPath(p.relative_to(source).as_posix())]=("100755" if p.stat().st_mode & 0o111 else "100644",p.read_bytes())
    if tree_oid(files)!=SOURCE_TREE: raise ValueError("Source tree mismatch; reconstruct fresh pinned revision")
    return SOURCE_TREE

def admit(source, volume, lock, baseline=False, max_seconds=600):
    report={'source_tree':verify_source(source),'environment':dependencies(lock),'resources':resources(),'checkpoint_verified':False,'trained_model_loaded':False,'baseline_verified':False,'training_ready':False}
    if volume is None:
        report['status']='PRIVATE_VOLUME_REQUIRED'; return report
    source, volume = Path(source).resolve(), Path(volume).resolve()
    if volume == source or volume.is_relative_to(source) or source.is_relative_to(volume): raise ValueError('Private volume must be separate from source checkout')
    checkpoint=volume/'native_sampled_recovery_v9b'
    inputs=volume/'native_unification_inputs_v2'
    if not checkpoint.is_dir() or not inputs.is_dir():
        report['status']='PRIVATE_ASSETS_MISSING'; return report
    for root in (checkpoint, inputs):
        if root.is_symlink() or any(p.is_symlink() for p in root.rglob('*')): raise ValueError('Symlink in private input')
    sys.path.insert(0,str(source))
    import torch
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint,build_panels,batch_greedy
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from decimal import Decimal
    verified_checkpoint(checkpoint,MANIFEST)
    marker=json.loads((checkpoint/'VINCent_COMPLETE.json').read_text())
    if marker['bytes']!=SIZE: raise ValueError('Pinned parent byte count mismatch')
    report['checkpoint_verified']=True
    train,_=load_verified_trading_corpus(inputs/'corpus'); val,_=load_pinned_validation(inputs/'validation')
    tasks,evidence=build_panels(train,val)
    if len(tasks)!=176 or evidence['task_sha256']!=PANEL: raise ValueError('Historical panel mismatch')
    report['panel_verified']=True
    if not baseline:
        report['status']='VERIFIED_PRIVATE_INPUTS_ONLY'; return report
    del train,val
    r=resources(); limit,current=r['memory_limit'],r['memory_current']
    if limit is None or current is None or limit-current < 2*SIZE+512*1024**2:
        report['status']='INSUFFICIENT_OR_UNKNOWN_RESTORE_HEADROOM'; return report
    # This conservative admission check is not a proof that restoration or training fits.
    torch.set_num_threads(min(2,r['affinity'])); started=time.monotonic()
    def guard():
        if time.monotonic()-started>max_seconds: raise TimeoutError('Baseline budget exceeded')
    model,tok,_=restore_expanded_checkpoint(checkpoint)
    model.eval().requires_grad_(False).to('cpu'); guard()
    banks=[p for _,p in model.iter_peers() if isinstance(p,PeerBlockBank)]
    if len(model.peer_ids)!=27 or sum(len(p.blocks) for p in banks)!=56: raise ValueError('Parent graph drift')
    report['trained_model_loaded']=True
    out=batch_greedy(model,tok,[x['prompt'] for x in tasks],batch_size=1,progress_check=guard)
    for panel in sorted({t['panel'] for t in tasks}):
        inds=[i for i,t in enumerate(tasks) if t['panel']==panel]
        for i in {inds[0],inds[-1]}:
            guard(); one=model.generate(tok,tasks[i]['prompt'],max_new_tokens=64,temperature=0.0)
            if one['generated_ids']!=out[i]['generated_ids']: raise ValueError('Greedy parity mismatch')
    verified_checkpoint(checkpoint,MANIFEST)
    score=sum(numeric_answer(o['generated_text'])==Decimal(str(t['expected'])) for t,o in zip(tasks,out))
    report.update(status='BASELINE_MATCH' if score==12 else 'BASELINE_DRIFT',baseline_verified=score==12,score=score,tested=176,peers=27,blocks=56,checkpoint_after_verified=True,seconds=time.monotonic()-started)
    return report

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='action',required=True)
    w=sub.add_parser('wheels'); w.add_argument('archive'); w.add_argument('dest')
    a=sub.add_parser('preflight'); a.add_argument('--source',required=True); a.add_argument('--lock',required=True); a.add_argument('--volume'); a.add_argument('--baseline',action='store_true'); a.add_argument('--max-seconds',type=int,default=600)
    x=p.parse_args()
    if x.action=='wheels': result=prepare_wheels(x.archive,x.dest)
    else:
        if not 60<=x.max_seconds<=7200: p.error('invalid baseline budget')
        result=admit(x.source,x.volume,x.lock,x.baseline,x.max_seconds)
    print(json.dumps(result,indent=2))
    if x.action=='preflight' and result['status'] not in ('BASELINE_MATCH','VERIFIED_PRIVATE_INPUTS_ONLY'): sys.exit(2)

if __name__=='__main__': main()
