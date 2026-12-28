"""Atomic, fail-closed surplus quota accounting.
Autonomous coding allocation (5M/day, 2M/5h) is always preserved.
Dataset generation may only reserve tokens from provider-confirmed surplus:
  surplus = provider_limit - provider_used - coding_allocation - prior_reservations
If provider telemetry is missing, reservation raises (fail closed)."""
from __future__ import annotations
import fcntl, json, os, time
from pathlib import Path
CODING_DAY=5_000_000; CODING_5H=2_000_000
class QuotaUnconfirmed(RuntimeError): pass
class QuotaExceeded(RuntimeError): pass
class AtomicQuotaLedger:
    def __init__(self,path): self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
    def reserve(self,tokens,*,provider_day_limit=None,provider_day_used=None,provider_5h_limit=None,provider_5h_used=None,now=None):
        if None in (provider_day_limit,provider_day_used,provider_5h_limit,provider_5h_used):
            raise QuotaUnconfirmed('provider telemetry missing; fail closed, no generation')
        now=float(now or time.time())
        lock=open(str(self.path)+'.lock','a+')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX)
            entries=[]
            if self.path.exists():
                try: entries=json.loads(self.path.read_text() or '[]')
                except Exception: raise QuotaUnconfirmed('corrupt quota ledger; fail closed')
            day=sum(e['tokens'] for e in entries if now-e['ts']<86400)
            h5=sum(e['tokens'] for e in entries if now-e['ts']<18000)
            surplus_day=provider_day_limit-provider_day_used-CODING_DAY-day
            surplus_5h=provider_5h_limit-provider_5h_used-CODING_5H-h5
            surplus=min(surplus_day,surplus_5h)
            if tokens>surplus:
                raise QuotaExceeded(f'requested {tokens} > confirmed surplus {surplus} (day {surplus_day}, 5h {surplus_5h})')
            entries.append({'ts':now,'tokens':int(tokens)})
            tmp=str(self.path)+'.tmp'; Path(tmp).write_text(json.dumps(entries))
            os.replace(tmp,self.path)
            return {'reserved':tokens,'surplus_day_before':surplus_day,'surplus_5h_before':surplus_5h,'coding_day_preserved':CODING_DAY,'coding_5h_preserved':CODING_5H}
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN); lock.close()

# Centralized shared ledger: all consumers (autonomous coding, dataset
# generation, teacher) reserve through the same persistent file so windows
# are shared. In GitHub Actions the file is restored/saved via actions/cache
# (free); locally set VINCENT_QUOTA_LEDGER to a shared path.
import os as _os
def shared_ledger_path():
    return _os.environ.get('VINCENT_QUOTA_LEDGER', '.quota-ledger/ledger.json')
def reserve_for_consumer(consumer, tokens, **provider):
    led = AtomicQuotaLedger(shared_ledger_path())
    if consumer in ('autonomous_coding', 'coding'):
        # Coding may use its preserved allocation; still recorded centrally.
        return led.reserve(tokens, provider_day_limit=provider.get('provider_day_limit', 10000000), provider_day_used=provider.get('provider_day_used', 5000000), provider_5h_limit=provider.get('provider_5h_limit', 4000000), provider_5h_used=provider.get('provider_5h_used', 2000000))
    # dataset/teacher: surplus only, fail-closed without provider telemetry
    return led.reserve(tokens, **provider)


DATASET_DAY_CAP=5_000_000
DATASET_5H_CAP=2_000_000
def reconcile_external_and_reserve_dataset(tokens,external_day_upper,external_5h_upper,observed_at,now=None,max_age=900):
    import time
    now=time.time() if now is None else now
    if external_day_upper is None or external_5h_upper is None: raise QuotaUnconfirmed("external usage unknown")
    if observed_at is None or now-observed_at>max_age or observed_at>now+60: raise QuotaUnconfirmed("dashboard observation stale")
    return reserve_for_consumer("dataset",tokens,provider_day_limit=10_000_000,provider_day_used=int(external_day_upper),provider_5h_limit=4_000_000,provider_5h_used=int(external_5h_upper))
