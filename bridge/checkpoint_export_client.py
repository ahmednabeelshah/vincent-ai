"""Use the existing bounded downloader with the owner-scoped MCP binary route."""
import argparse
import json
import os
from urllib.parse import quote

ORIGIN = 'https://vincent-general-mcp.shahnabeel9210.workers.dev'
VOLUME = '/Volumes/workspace/default/vincent_checkpoints/'


class PrivateExportSession:
    def __init__(self, session, name, digest):
        self.session = session
        self.source_url = ORIGIN + '/api/2.0/fs/files' + quote(VOLUME + name, safe='/')
        self.export_url = ORIGIN + '/v1/checkpoint-export/' + quote(name, safe='/')
        self.digest = digest

    def _request(self, method, url, **kwargs):
        if url != self.source_url or kwargs.get('allow_redirects') is not False:
            raise PermissionError('Unexpected export destination or redirect policy')
        response = self.session.request(method, self.export_url, **kwargs)
        if response.status_code in (200, 206) and response.headers.get('X-Checkpoint-SHA256') != self.digest:
            response.close()
            raise ValueError('Export inventory digest mismatch')
        return response

    def head(self, url, **kwargs):
        return self._request('HEAD', url, **kwargs)

    def get(self, url, **kwargs):
        return self._request('GET', url, **kwargs)


def main():
    from native_recovery import download, member
    import requests
    p = argparse.ArgumentParser()
    p.add_argument('name'); p.add_argument('root')
    p.add_argument('--sha256', required=True); p.add_argument('--size', type=int, required=True)
    p.add_argument('--verified-free-transfer', action='store_true')
    a = p.parse_args()
    try:
        if not a.verified_free_transfer:
            raise PermissionError('Zero-cost attestation required')
        member(a.name)
        token = os.environ['VINCENT_CHECKPOINT_ACCESS_TOKEN']
        if not token or len(token) > 16000 or any(c.isspace() for c in token):
            raise PermissionError('Invalid scoped caller token')
        with requests.Session() as s:
            s.trust_env = False
            s.headers['Authorization'] = 'Bearer ' + token
            adapter = PrivateExportSession(s, a.name, a.sha256)
            count = download(adapter, ORIGIN, a.name, a.root, a.sha256, a.size, free_verified=True)
        print(json.dumps({'verified_bytes': count}))
    except Exception as e:
        p.exit(2, 'Private export stopped: ' + type(e).__name__ + '\n')


if __name__ == '__main__':
    main()
