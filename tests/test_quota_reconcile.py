import json,time,pytest
from vincent.datafactory.quota_ledger import AtomicQuotaLedger,QuotaUnconfirmed,QuotaExceeded,reconcile_external_and_reserve_dataset
def test_external_unknown_fail_closed():
 with pytest.raises(QuotaUnconfirmed): reconcile_external_and_reserve_dataset(1000,None,0,time.time())
def test_external_stale_fail_closed():
 with pytest.raises(QuotaUnconfirmed): reconcile_external_and_reserve_dataset(1000,150000,150000,time.time()-10000)
def test_corrupt_ledger_fail_closed(tmp_path):
 p=tmp_path/'l.json';p.write_text('{bad')
 with pytest.raises(Exception): AtomicQuotaLedger(p).reserve(1000,provider_day_limit=10000000,provider_day_used=0,provider_5h_limit=4000000,provider_5h_used=0)
def test_expired_reservation_released(tmp_path):
 p=tmp_path/'l.json';p.write_text(json.dumps([{'ts':time.time()-90000,'tokens':4000000}]))
 AtomicQuotaLedger(p).reserve(1000000,provider_day_limit=10000000,provider_day_used=0,provider_5h_limit=4000000,provider_5h_used=0)
def test_teacher_default_ledger(monkeypatch,tmp_path):
 monkeypatch.delenv('VINCENT_QUOTA_STATE_DIR',raising=False);monkeypatch.chdir(tmp_path)
 from vincent.optimization_engine.deepseek_teacher import _resolve_ledger
 assert _resolve_ledger(None,None) is not None
