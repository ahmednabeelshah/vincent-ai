# Central ledger coding/teacher/dataset. Persistence: git state branch quota-state CAS push retry; limitations push latency, commit spam, no server lock. Cache last-writer, artifacts immutable. Corrupt fails closed.
import fcntl,json,os,time,uuid
from pathlib import Path
DAY=86400;H5=18000
CAPS={'coding':(5000000,2000000),'dataset':(5000000,2000000),'teacher':(5000000,2000000)}
class LedgerError(RuntimeError):
	pass
class CentralLedger:
	def __init__(self,path):
		self.path=Path(path)
	def _load(self):
		if not self.path.exists():
			return {'baseline':None,'entries':[]}
		try:
			d=json.loads(self.path.read_text())
		except Exception as e:
			raise LedgerError('corrupt') from e
		if not isinstance(d,dict) or 'entries' not in d:
			raise LedgerError('invalid')
		return d
	def _save(self,d):
		self.path.parent.mkdir(parents=True,exist_ok=True)
		tmp=self.path.with_suffix('.tmp')
		tmp.write_text(json.dumps(d));os.replace(tmp,self.path)
	def _locked(self,fn):
		self.path.parent.mkdir(parents=True,exist_ok=True)
		with open(str(self.path)+'.lock','w') as lk:
			fcntl.flock(lk,fcntl.LOCK_EX)
			d=self._load();r=fn(d);self._save(d);return r
	def set_baseline(self,day_upper,h5_upper,observed_at):
		def f(d):
			d['baseline']={'external_day_upper':day_upper,'external_5h_upper':h5_upper,'observed_at':observed_at,'ledger_start':time.time()}
			return d['baseline']
		return self._locked(f)
	def _used(self,d,consumer,window,now):
		total=0
		for e in d['entries']:
			if e['consumer']!=consumer or now-e['ts']>=window:
				continue
			if e['status']=='settled':
				total+=e['tokens']
			elif e['status']=='reserved' and e.get('expires_at',0)>now:
				total+=e['tokens']
		return total
	def reserve(self,consumer,tokens,ttl=3600,now=None):
		now=time.time() if now is None else now
		if consumer not in CAPS:
			raise LedgerError('unknown consumer')
		def f(d):
			if consumer!='coding':
				b=d.get('baseline')
				if not b or now-b['observed_at']>900:
					raise LedgerError('no fresh baseline')
			for window,cap in zip((DAY,H5),CAPS[consumer]):
				ext=0 if consumer=='coding' else d['baseline']['external_day_upper' if window==DAY else 'external_5h_upper']
				if self._used(d,consumer,window,now)+tokens+ext>cap:
					raise LedgerError('quota exceeded')
			rid=uuid.uuid4().hex
			d['entries'].append({'id':rid,'consumer':consumer,'tokens':tokens,'ts':now,'expires_at':now+ttl,'status':'reserved'})
			return rid
		return self._locked(f)
	def settle(self,rid,actual):
		def f(d):
			for e in d['entries']:
				if e['id']==rid:
					e['tokens']=int(actual);e['status']='settled';return e
			raise LedgerError('unknown reservation')
		return self._locked(f)
	def release(self,rid):
		def f(d):
			for e in d['entries']:
				if e['id']==rid:
					e['status']='released';e['tokens']=0;return e
			raise LedgerError('unknown reservation')
		return self._locked(f)
