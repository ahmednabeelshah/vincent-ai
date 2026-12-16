import pytest
from checkpoint_export_client import ORIGIN, PrivateExportSession


class Response:
    status_code = 206
    def __init__(self, digest):
        self.headers = {'X-Checkpoint-SHA256': digest}
        self.closed = False
    def close(self):
        self.closed = True


class Session:
    def __init__(self, digest):
        self.response = Response(digest)
        self.calls = []
    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.response


NAME = 'native_sampled_recovery_v9b/config.json'
DIGEST = 'a' * 64


def test_exact_route_and_range():
    s = Session(DIGEST); adapter = PrivateExportSession(s, NAME, DIGEST)
    h = {'Range': 'bytes=0-3', 'If-Unmodified-Since': 'Wed, 16 Dec 2026 00:00:00 GMT'}
    assert adapter.get(adapter.source_url, allow_redirects=False, headers=h) is s.response
    assert s.calls == [('GET', ORIGIN + '/v1/checkpoint-export/' + NAME, {'allow_redirects': False, 'headers': h})]


def test_redirect_or_foreign_host_rejected():
    s = Session(DIGEST); adapter = PrivateExportSession(s, NAME, DIGEST)
    with pytest.raises(PermissionError): adapter.head(adapter.source_url, allow_redirects=True)
    with pytest.raises(PermissionError): adapter.head('https://example.invalid', allow_redirects=False)
    assert not s.calls


def test_digest_mismatch_rejected():
    s = Session('b' * 64); adapter = PrivateExportSession(s, NAME, DIGEST)
    with pytest.raises(ValueError): adapter.get(adapter.source_url, allow_redirects=False)
    assert s.response.closed
