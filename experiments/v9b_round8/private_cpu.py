"""Authenticated Free Edition CPU notebook only. No submission or storage credentials."""
from pathlib import Path
import os
from time import monotonic

VOLUME = Path('/Volumes/workspace/default/vincent_checkpoints')


def execute(protocol,guard,metrics):
    if 'GITHUB_ACTIONS' in os.environ or os.getenv('VINCENT_CPU_PROFILE')=='github-public' or not VOLUME.is_dir():
        raise PermissionError('private worker only')
    metrics['stage'] = 'ADMISSION'
    start = monotonic()
    from .capacity import limits
    from .notebook import bootstrap
    cpus = sorted(os.sched_getaffinity(0))[:limits()['cores']]
    os.sched_setaffinity(0,cpus)
    host = bootstrap()
    from experiments.v9b_engine.resources import require,MIB
    from experiments.v9b_round5.run import check_inventory
    from bridge.private_v9b_bundle import inventory,PARENT
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    from vincent.neural_fusion.vincent_native.training_and_datasets import build_29_dataset_readiness_ledger
    from .reuse import Parent
    from .qualification import qualify
    require(host['threads']==len(cpus) and host['interop']==1,'CPU budget changed')
    metrics.update(bootstrap_s=monotonic()-start,stage='INVENTORY')
    guard()
    t = monotonic()
    before = inventory(VOLUME)
    ledger = build_29_dataset_readiness_ledger()
    require(len(before)==16 and ledger['total_datasets']==29 and
            ledger['admitted_external_datasets']==0,'original inventory')
    metrics.update(inventory_s=monotonic()-t,stage='LOAD')
    require(limits()['headroom']>4800*MIB,'initial headroom')
    t = monotonic()
    m,tok,_ = restore_expanded_checkpoint(VOLUME/PARENT)
    check_inventory(m,tok)
    parent = Parent(m,tok)
    metrics.update(actual_model=True,load_original_s=monotonic()-t,stage='TRIAL')
    def fresh():
        guard()
        require(limits()['headroom']>3200*MIB,'worker headroom')
        return parent.copy()
    try:
        qualify(fresh,protocol,guard,metrics)
    finally:
        parent.verify()
        require(inventory(VOLUME)==before,'inventory changed')
        metrics['parent_unchanged'] = True
    require(metrics['steps_completed']==10 and metrics['continuation_match'] and
            metrics['first_pass_match'] and metrics['matched'] and metrics['scratch_removed'],
            'incomplete diagnostic')
    metrics['stage'] = 'COMPLETE'
    return 'R8_A_PARITY_COMPLETE' if metrics['cache_active'] else 'R8_A_HOLD_CACHE_INACTIVE'
