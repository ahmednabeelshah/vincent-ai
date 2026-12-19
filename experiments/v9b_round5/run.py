"""Offline entry. No network, private discovery, panel scoring or automatic promotion."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from .hardware import start, require, memory, machine, MIB
from .scope import require_fixture_scope


def blocked_keys(train, validation, extra=None):
    # One-way firewall: the only outputs are fingerprints of questions.
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, fresh_tasks
    from .curriculum import keys
    tasks, identity = build_panels(train, validation)
    require(identity['task_sha256']=='99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec'
            and len(tasks)==176, 'historical identity')
    deny = set()
    for item in tasks + fresh_tasks(seed=261219, per_family=4):
        deny.update(keys(item['prompt']))
    if extra:
        more = json.loads(Path(extra).read_text())
        require(isinstance(more,list) and more, 'additional blocked fingerprints')
        deny.update(more)
    return deny


def balanced(rows, count):
    from collections import defaultdict
    buckets = defaultdict(list)
    for row in sorted(rows,key=lambda r:r.key):
        buckets[row.domain].append(row)
    result = []
    while buckets and len(result)<count:
        for name in sorted(buckets):
            result.append(buckets[name].pop())
            if not buckets[name]:
                del buckets[name]
            if len(result)==count:
                break
    require(len(result)==count, 'insufficient evaluation rows')
    return result


def check_inventory(m, tok):
    from experiments.v9b_engine.train import graph
    graph(m)
    params = list(m.parameters())
    require(all(p.requires_grad for p in params) and len(params)==395
            and sum(p.numel() for p in params)==73586059 and len(list(m.buffers()))==256
            and len(m.state_dict())==645 and m.vocab_size==tok.vocab_size, 'V9B inventory drift')


def private_factory(volume, plan, threads, root):
    require_fixture_scope(False)
    from bridge.private_v9b_bundle import INPUTS, PARENT, inventory
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation, build_29_dataset_readiness_ledger)
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from .curriculum import prepare, Pools, digest
    from .continuous import write_json
    import resource

    before = inventory(volume)
    require(len(before)==16, 'original inventory')
    ledger = build_29_dataset_readiness_ledger()
    require(ledger['total_datasets']==29 and ledger['admitted_external_datasets']==0,
            'unreviewed registration')
    corpus = volume/INPUTS
    train, receipt = load_verified_trading_corpus(corpus/'corpus')
    val, _ = load_pinned_validation(corpus/'validation')
    require(receipt['source']=='repaired-reference-corpus' and len(val)==2069, 'fallback denied')
    tok = VincentNeutralTokenizer.load(volume/PARENT/'tokenizer.json')
    deny = blocked_keys(train, val, plan.get('blocked_hashes'))
    workers = min(threads, plan.get('workers',1))
    width = plan.get('width',140)
    require(16 <= width <= 512, 'training width')
    data, audit = prepare(tok,train,val,deny,width,workers)
    count = plan.get('evaluation_rows',6)
    require(1 <= count <= 512, 'evaluation size')
    pools = Pools(data.current,data.replay,balanced(data.dev,count),balanced(data.retention,count))
    lineage = digest([before,sorted(deny),receipt,ledger,audit])
    write_json(root/'corpus.json',dict(partitions=audit, registered=29, outside_sources=0,
                                       extra_firewall=bool(plan.get('blocked_hashes')), lineage=lineage))

    def make():
        gc.collect()
        require(min(machine()['available_bytes'],resource.getrlimit(resource.RLIMIT_AS)[0]
                    -memory()['virtual']) > 1850*MIB, 'insufficient private restore headroom')
        model,tokenizer,_ = restore_expanded_checkpoint(volume/PARENT)
        check_inventory(model, tokenizer)
        require(tok.sha256()==tokenizer.sha256(), 'tokenizer changed')
        return model,tokenizer,pools

    def verify():
        require(inventory(volume)==before, 'original volume drift')
    return make, verify, 'verified-private-'+lineage


def execute(args, plan, host, started):
    from .continuous import Run, Stage, Policy, drive, private_dir, source_digest, write_json
    from .fixture import synthetic
    from .performance import calibrate, decoder, choose
    from .diagnostics import probe
    from .curriculum import digest
    from experiments.v9b_engine.checkpoint import regular
    from experiments.v9b_engine.workload import tensors
    import torch

    def check():
        if time.monotonic()-started >= args.seconds:
            raise TimeoutError('execution budget exhausted')

    threads = host['cpu_count']
    root = private_dir(args.run)
    if args.fixture:
        make, verify, kind = synthetic, lambda:None, 'fixture'
    else:
        make, verify, kind = private_factory(Path(args.volume).resolve(),plan,threads,root)
    cfg = Run(stages=tuple(Stage(**s) for s in plan['stages']),arm=plan['arm'],
              interval=plan['interval'],seed=plan.get('seed',261220),counts=tuple(plan.get('counts',[1,1])),
              budget=plan.get('budget',64),adaptive=plan.get('adaptive',False),
              max_ce_rise=plan.get('max_ce_rise',.1),workstation=bool(args.workstation_gib))
    require(args.fixture or cfg.budget==64, 'preserve private generation budget')
    opt = plan.get('optimizer','paged')
    policy = Policy('native',(0,1,2),opt,micro=1)
    mode = 'reference'
    try:
        if args.auto:
            binding = digest([kind,threads,host['torch'],host['profile'],source_digest(),plan,
                              torch.backends.cpu.get_cpu_capability()])
            path = root/'calibration.json'
            if path.exists():
                regular(path)
                screen = json.loads(path.read_text())
                require(screen['binding']==binding,'calibration changed')
            else:
                screen = calibrate(make,threads,arm=cfg.arm,optimizer=opt,horizon=cfg.total,
                                   budget=cfg.budget,scratch=root,workstation=cfg.workstation,
                                   counts=cfg.counts,check=check)
                write_json(path,dict(screen,binding=binding))
            winner = choose(screen['train'],screen['train'][0]['proof'])
            layout = winner['policy']
            policy = Policy(**{**layout,'cuts':tuple(layout['cuts'])})
            mode = choose(screen['generate'],screen['generate'][0]['proof'])['name']
            # Workspace patches and inference caches were screened separately.
            if policy.backend != 'native' and mode=='cache':
                mode = 'reference'
        if args.calibrate_only:
            require(args.auto,'use --auto for calibration')
            return dict(status='screened',backend=policy.backend,decoder=mode,kind=kind)
        check()
        m,tok,pools = make()
        if args.probe:
            frozen = tensors(m.state_dict().items())
            report = probe(m,pools.dev[0],pairs=3,check=check)
            require(frozen==tensors(m.state_dict().items()), 'probe mutated student')
            write_json(root/'diagnostics.json',report)
            return dict(status='diagnosed',kind=kind)
        remaining = args.seconds-(time.monotonic()-started)
        require(remaining>0,'budget used during setup')
        return drive(m,tok,pools,cfg,root,policy=policy,until=args.until,seconds=remaining,
                     decoder=None if mode=='reference' else decoder(mode),decoding=mode,admission=kind)
    finally:
        verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--fixture',action='store_true')
    source.add_argument('--volume',type=Path)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--until',type=int)
    parser.add_argument('--seconds',type=int,default=240)
    parser.add_argument('--threads',type=int,default=0)
    parser.add_argument('--workstation-gib',type=int,default=0)
    parser.add_argument('--auto',action='store_true')
    parser.add_argument('--calibrate-only',action='store_true')
    parser.add_argument('--probe',action='store_true')
    args = parser.parse_args()
    require_fixture_scope(args.fixture, workstation_gib=args.workstation_gib)
    os.umask(0o077)
    started = time.monotonic()
    require(1<=args.seconds<=604800,'bounded execution')
    plan = json.loads(args.plan.read_text())
    require_fixture_scope(args.fixture, plan=plan, workstation_gib=args.workstation_gib)
    require(set(plan)<=set('stages arm interval seed counts budget adaptive max_ce_rise optimizer '
                            'blocked_hashes workers width evaluation_rows'.split()), 'unknown plan key')
    if args.volume:
        a,b = args.volume.resolve(),args.run.resolve()
        require(not args.volume.is_symlink() and not a.is_relative_to(b) and not b.is_relative_to(a)
                and not a.is_relative_to(Path(__file__).resolve().parents[2]),'parent/run separation')
    host = start(args.threads,workstation_gib=args.workstation_gib)
    result = execute(args,plan,host,started)
    print(json.dumps({k:v for k,v in result.items() if k in
        ('completed','resumed','status','memory','seconds','kind','reason','backend','decoder')}))
    if result['status'] in ('rolled_back','time_limit'):
        sys.exit(2)


if __name__ == '__main__':
    main()
