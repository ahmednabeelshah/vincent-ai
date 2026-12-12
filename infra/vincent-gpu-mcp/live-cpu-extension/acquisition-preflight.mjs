// Pure validation helper; not yet wired into production submission.
// Evidence must originate from trusted server-side probes, never caller assertions.
export function acquisitionPreflight({files, freeBytes, creditVerified, sharedStorageVerified, connectivityVerified, activeCount} = {}) {
  const reasons = [];
  if (creditVerified !== true) reasons.push('CREDIT_UNVERIFIED');
  if (sharedStorageVerified !== true) reasons.push('SHARED_STORAGE_UNVERIFIED');
  if (connectivityVerified !== true) reasons.push('HF_CONNECTIVITY_UNVERIFIED');
  if (activeCount !== 0) reasons.push('ACTIVE_OR_UNKNOWN_RUNS');
  const valid = Array.isArray(files) && files.length > 0 && files.every(f => f && typeof f.path === 'string' && f.path.length > 0 && !f.path.startsWith('/') && !f.path.includes('\\') && !f.path.split('/').includes('..') && Number.isSafeInteger(f.bytes) && f.bytes > 0);
  const total = valid ? files.reduce((n,f)=>n+f.bytes,0) : null;
  if (!valid || new Set(files.map(f=>f.path)).size !== files.length || !Number.isSafeInteger(total) || total > 10_000_000_000) reasons.push('INVALID_OR_OVERSIZE_BATCH');
  if (!Number.isSafeInteger(freeBytes) || total === null || freeBytes < total * 2) reasons.push('INSUFFICIENT_OR_UNKNOWN_STORAGE');
  return {ready: reasons.length === 0, reasons, totalBytes: total};
}
