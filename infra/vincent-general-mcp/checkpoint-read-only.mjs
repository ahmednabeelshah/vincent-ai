// Read-only Databricks Files API adapter for the dedicated checkpoint export principal.
// This module never writes, promotes, deletes, or returns checkpoint tensor bytes.
const HOST = 'https://dbc-4f65fcb3-c7e8.cloud.databricks.com';
const VOLUMES = Object.freeze({
  checkpoint_sync: '/Volumes/workspace/default/vincent_checkpoint_sync',
  checkpoints: '/Volumes/workspace/default/vincent_checkpoints',
  parent_readonly: '/Volumes/workspace/default/vincent_parent_readonly'
});
const DEFAULT_VOLUME = 'checkpoint_sync';
const MAX_MANIFEST_BYTES = 4 * 1024 * 1024;
const TOKEN_MAX_BYTES = 64 * 1024;
const tokenOK = x => typeof x === 'string' && x.length > 0 && x.length <= 16384 && !/\s/.test(x);

async function readBounded(response, maxBytes) {
  const reader = response.body?.getReader();
  if (!reader) throw new Error('CHECKPOINT_READ_BODY_MISSING');
  const chunks = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) throw new Error('CHECKPOINT_READ_TOO_LARGE');
      chunks.push(value);
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
  const out = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.byteLength; }
  return out;
}

function safeManifestName(name) {
  return typeof name === 'string'
    && name.length > 0 && name.length <= 240
    && name.endsWith('.json')
    && !name.startsWith('/')
    && !name.includes('\\')
    && name.split('/').every(part => part && part !== '.' && part !== '..' && /^[A-Za-z0-9._-]+$/.test(part));
}

export function createCheckpointReadOnly(env, {
  volume = DEFAULT_VOLUME,
  fetcher = (...args) => globalThis.fetch(...args),
  cryptoImpl = globalThis.crypto,
  clock = Date.now
} = {}) {
  const volumePath = VOLUMES[volume];
  if (!volumePath) throw new Error('CHECKPOINT_VOLUME_DENIED');
  let accessToken = null;
  let expiresAt = 0;

  async function token() {
    if (accessToken && clock() < expiresAt) return accessToken;
    const id = env.VINCENT_CHECKPOINT_EXPORT_CLIENT_ID;
    const secret = env.VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET;
    if (typeof id !== 'string' || !/^[A-Za-z0-9-]{16,64}$/.test(id) || !tokenOK(secret) || secret.length > 2048)
      throw new Error('CHECKPOINT_EXPORT_CREDENTIALS_UNAVAILABLE');
    const response = await fetcher(HOST + '/oidc/v1/token', {
      method: 'POST',
      headers: {
        Authorization: 'Basic ' + btoa(id + ':' + secret),
        'Content-Type': 'application/x-www-form-urlencoded'
      },
      body: 'grant_type=client_credentials&scope=files:read',
      redirect: 'error',
      signal: AbortSignal.timeout(8000)
    });
    if (!response.ok) { const status=response.status; await response.body?.cancel(); throw new Error(`CHECKPOINT_EXPORT_AUTH_HTTP_${status}`); }
    const bytes = await readBounded(response, TOKEN_MAX_BYTES);
    const result = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
    if (!tokenOK(result.access_token) || String(result.token_type).toLowerCase() !== 'bearer'
      || !Number.isFinite(result.expires_in) || result.expires_in <= 0 || result.expires_in > 86400
      || (result.scope !== undefined && result.scope !== 'files:read'))
      throw new Error('CHECKPOINT_EXPORT_AUTH_FAILED');
    accessToken = result.access_token;
    expiresAt = clock() + Math.max(0, Math.floor(result.expires_in) - 60) * 1000;
    return accessToken;
  }

  async function requestRead(path, maxBytes) {
    const bearer = await token();
    const response = await fetcher(HOST + path, {
      method: 'GET',
      headers: { Authorization: 'Bearer ' + bearer, Accept: 'application/json, application/octet-stream' },
      redirect: 'error',
      signal: AbortSignal.timeout(15000)
    });
    if (!response.ok) { const status=response.status; await response.body?.cancel(); throw new Error(`CHECKPOINT_VOLUME_HTTP_${status}`); }
    const declared = Number(response.headers?.get?.('content-length'));
    if (Number.isFinite(declared) && declared > maxBytes) {
      await response.body?.cancel();
      throw new Error('CHECKPOINT_READ_TOO_LARGE');
    }
    return response;
  }

  return Object.freeze({
    async listRoot() {
      const contents = [];
      let pageToken = null;
      for (let page = 0; page < 4; page++) {
        const query = new URLSearchParams({ page_size: '1000' });
        if (pageToken) query.set('page_token', pageToken);
        const response = await requestRead('/api/2.0/fs/directories' + volumePath + '?' + query.toString(), 1024 * 1024);
        const bytes = await readBounded(response, 1024 * 1024);
        const value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
        if (!Array.isArray(value.contents) || contents.length + value.contents.length > 4096)
          throw new Error('CHECKPOINT_DIRECTORY_INVALID');
        contents.push(...value.contents);
        if (!value.next_page_token) {
          return contents.map(entry => ({
            name: typeof entry.name === 'string' ? entry.name : null,
            is_directory: entry.is_directory === true,
            file_size: Number.isSafeInteger(entry.file_size) && entry.file_size >= 0 ? entry.file_size : null,
            last_modified: Number.isSafeInteger(entry.last_modified) ? entry.last_modified : null
          }));
        }
        if (typeof value.next_page_token !== 'string' || value.next_page_token.length > 2048)
          throw new Error('CHECKPOINT_DIRECTORY_INVALID');
        pageToken = value.next_page_token;
      }
      throw new Error('CHECKPOINT_DIRECTORY_PAGINATION_LIMIT');
    },

    async readManifest(relativePath) {
      if (!safeManifestName(relativePath)) throw new Error('CHECKPOINT_MANIFEST_PATH_DENIED');
      const encoded = relativePath.split('/').map(encodeURIComponent).join('/');
      const response = await requestRead('/api/2.0/fs/files' + volumePath + '/' + encoded, MAX_MANIFEST_BYTES);
      const bytes = await readBounded(response, MAX_MANIFEST_BYTES);
      const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
      let manifest;
      try { manifest = JSON.parse(text); } catch { throw new Error('CHECKPOINT_MANIFEST_INVALID'); }
      if (!manifest || Array.isArray(manifest) || typeof manifest !== 'object') throw new Error('CHECKPOINT_MANIFEST_INVALID');
      const digest = await cryptoImpl.subtle.digest('SHA-256', bytes);
      const sha256 = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
      const allowed = [
        'schema', 'version', 'checkpoint_id', 'manifest_sha256', 'parent_manifest_sha256',
        'parent_checkpoint_sha256', 'base_checkpoint_sha256', 'checkpoint_sha256',
        'created_at', 'step', 'tensor_count', 'shard_count', 'immutable_base',
        'base_uri', 'state'
      ];
      const summary = {};
      for (const key of allowed) {
        const value = manifest[key];
        if (typeof value === 'string' && value.length <= 512) summary[key] = value;
        else if (typeof value === 'number' && Number.isFinite(value)) summary[key] = value;
        else if (typeof value === 'boolean') summary[key] = value;
      }
      return { path: relativePath, bytes: bytes.byteLength, sha256, manifest: summary };
    }
  });
}

export const CHECKPOINT_VOLUME = VOLUMES[DEFAULT_VOLUME];
export const CHECKPOINT_VOLUMES = Object.freeze(Object.keys(VOLUMES));

export const CHECKPOINT_READ_TOOL = 'vincent_general_checkpoint_read';
export const checkpointReadDefinition = Object.freeze({
  name: CHECKPOINT_READ_TOOL,
  description: 'Read-only inventory and bounded manifest digest from one of three allowlisted checkpoint Volumes (sync, original checkpoints, or read-only parent vault). Requires vincent:checkpoint:read only; no execution, upload, promotion or deletion.',
  inputSchema: {
    type: 'object',
    properties: {
      action: { type: 'string', enum: ['list', 'read_manifest'] },
      path: { type: 'string', maxLength: 240 },
      volume: { type: 'string', enum: ['checkpoint_sync', 'checkpoints', 'parent_readonly'] }
    },
    required: ['action'],
    additionalProperties: false
  },
  annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  securitySchemes: [{ type: 'oauth2', scopes: ['vincent:checkpoint:read'] }],
  _meta: { securitySchemes: [{ type: 'oauth2', scopes: ['vincent:checkpoint:read'] }] }
});

export async function checkpointReadTool(header, cfg, authenticate, env, args = {}, readerFactory = createCheckpointReadOnly) {
  if (!args || Array.isArray(args) || typeof args !== 'object') return { isError: true, content: [{ type: 'text', text: 'Invalid arguments' }] };
  const keys = Object.keys(args).sort().join(',');
  if (args.action === 'list' && !['action', 'action,volume'].includes(keys)) return { isError: true, content: [{ type: 'text', text: 'Invalid arguments' }] };
  if (args.action === 'read_manifest' && !['action,path', 'action,path,volume'].includes(keys)) return { isError: true, content: [{ type: 'text', text: 'Invalid arguments' }] };
  if (!['list', 'read_manifest'].includes(args.action)) return { isError: true, content: [{ type: 'text', text: 'Invalid arguments' }] };
  if (!await authenticate(header, cfg, 'vincent:checkpoint:read')) return { isError: true, content: [{ type: 'text', text: 'Checkpoint read scope required' }] };
  try {
    const reader = readerFactory(env, { volume: args.volume ?? DEFAULT_VOLUME });
    const result = args.action === 'list' ? await reader.listRoot() : await reader.readManifest(args.path);
    return { content: [{ type: 'text', text: JSON.stringify(result) }] };
  } catch (error) {
    const raw = error && typeof error.message === 'string' ? error.message : '';
    const safe = /^CHECKPOINT_[A-Z0-9_]{1,80}$/.test(raw) ? raw : 'CHECKPOINT_UPSTREAM_UNEXPECTED';
    return { isError: true, content: [{ type: 'text', text: `Checkpoint read failed (${safe}); no write operation was attempted.` }] };
  }
}
