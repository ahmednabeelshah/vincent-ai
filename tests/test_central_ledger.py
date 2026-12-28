import threading,time,pytest
from vincent.datafactory.central_ledger import CentralLedger,LedgerError
def mk(tmp_path):
	l=CentralLedger(tmp_path/'l.json');l.set_baseline(150000,150000,time.time());return l
def test_reserve_settle_release(tmp_path):
	l=mk(tmp_path);r=l.reserve('dataset',1000000);l.settle(r,400000)
	r2=l.reserve('dataset',1000000);l.release(r2)
	l.reserve('coding',1000000)
def test_no_baseline_fail_closed(tmp_path):
	l=CentralLedger(tmp_path/'l.json')
	with pytest.raises(LedgerError):
		l.reserve('dataset',1000)
def test_corrupt_fail_closed(tmp_path):
	p=tmp_path/'l.json';p.write_text('{bad')
	with pytest.raises(LedgerError):
		CentralLedger(p).reserve('coding',1000)
def test_concurrent(tmp_path):
	l=mk(tmp_path);ok=[]
	def w():
		try:
			l.reserve('dataset',1000000);ok.append(1)
		except LedgerError:
			pass
	ts=[threading.Thread(target=w) for _ in range(10)]
	[t.start() for t in ts];[t.join() for t in ts]
	assert len(ok)==1
def test_expired(tmp_path):
	l=mk(tmp_path);l.reserve('dataset',1800000,ttl=-1)
	l.reserve('dataset',1000000)
