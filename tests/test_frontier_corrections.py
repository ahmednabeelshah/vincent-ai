import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import pytest
sys.path.insert(0, '.')
from vincent.datafactory.os_sandbox import run_os_sandboxed, sandbox_mechanism
from vincent.datafactory.quota_ledger import AtomicQuotaLedger, QuotaUnconfirmed, QuotaExceeded
from vincent.datafactory.frontier_loader import load_frontier_texts

@pytest.mark.skipif(sandbox_mechanism() != 'bubblewrap', reason='bubblewrap required')
def test_os_sandbox_escape_attempts_blocked():
    os.environ['PROBE_SECRET'] = 'should-not-leak'
    lines = [
        'import os,socket,subprocess',
        "print('uid',os.getuid())",
        "print('etc_passwd',os.path.exists('/etc/passwd'))",
        "print('secret',os.environ.get('PROBE_SECRET'))",
        "s=socket.socket();s.settimeout(2);print('net',s.connect_ex(('1.1.1.1',53)))",
        "print('etc_write',end=' ')",
        "exec(\"try:\\n open('/etc/pwn','w')\\n print('ALLOWED')\\nexcept Exception as e:\\n print(type(e).__name__)\")",
        "r=subprocess.run(['cat','/etc/passwd'],capture_output=True,text=True);print('sub_etc',r.returncode,bool(r.stdout))",
        "print('cwd',os.getcwd())",
    ]
    r = run_os_sandboxed([sys.executable, '-c', '\n'.join(lines)], timeout=15)
    print(r.stdout, r.stderr)
    assert 'uid 65534' in r.stdout
    assert 'etc_passwd False' in r.stdout
    assert 'secret None' in r.stdout
    assert 'net 0' not in r.stdout
    assert 'ALLOWED' not in r.stdout
    assert 'root:' not in r.stdout
    assert 'sub_etc 0 True' not in r.stdout

def test_quota_fail_closed_without_telemetry(tmp_path):
    led = AtomicQuotaLedger(tmp_path / 'q.json')
    with pytest.raises(QuotaUnconfirmed):
        led.reserve(1000)

def test_quota_preserves_coding_allocation_and_atomic(tmp_path):
    led = AtomicQuotaLedger(tmp_path / 'q.json')
    kw = dict(provider_day_limit=10000000, provider_day_used=0, provider_5h_limit=4000000, provider_5h_used=0)
    def attempt(_):
        try:
            led.reserve(1500000, **kw); return 'ok'
        except QuotaExceeded:
            return 'exceeded'
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(attempt, range(4)))
    assert results.count('ok') == 1, results

def test_local_fallback_forbidden_with_deepseek():
    r = subprocess.run([sys.executable, 'scripts/run_frontier_dataset_generation.py', '--use-deepseek', '--allow-local-fallback'], capture_output=True, text=True)
    assert r.returncode == 2 and 'FAIL_CLOSED' in r.stdout

def test_frontier_loader_consumes_batch(tmp_path):
    (tmp_path / 'batch_1.jsonl').write_text(json.dumps({'prompt':'Q1','answer':'A1'}) + '\n' + json.dumps({'text':'hello'}) + '\n')
    texts, stats = load_frontier_texts(tmp_path)
    assert stats == {'files':1, 'rows':2, 'consumed':2} and 'Q1' in texts[0]

def test_shared_ledger_consumers(tmp_path, monkeypatch):
    monkeypatch.setenv('VINCENT_QUOTA_LEDGER', str(tmp_path / 'shared.json'))
    from vincent.datafactory.quota_ledger import reserve_for_consumer
    with pytest.raises(QuotaUnconfirmed):
        reserve_for_consumer('dataset', 1000)
    r = reserve_for_consumer('dataset', 1000, provider_day_limit=10000000, provider_day_used=0, provider_5h_limit=4000000, provider_5h_used=0)
    assert r['reserved'] == 1000 and r['coding_day_preserved'] == 5000000
