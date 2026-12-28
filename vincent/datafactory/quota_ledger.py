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
