const encoder = new TextEncoder();
const toBase64Url = bytes => btoa(String.fromCharCode(...bytes)).replace(/\+/g,"-").replace(/\//g,"_").replace(/=+$/,"");
const fromBase64Url = value => Uint8Array.from(atob(value.replace(/-/g,"+").replace(/_/g,"/")+"=".repeat((4-value.length%4)%4)), c=>c.charCodeAt(0));

async function keyFor(secret) {
  return crypto.subtle.importKey("raw", encoder.encode(secret), { name:"HMAC", hash:"SHA-256" }, false, ["sign","verify"]);
}
export async function issueApprovalToken(secret, claims) {
  if (typeof secret !== "string" || secret.length < 32) throw new Error("APPROVAL_SECRET_TOO_WEAK");
  const payload = toBase64Url(encoder.encode(JSON.stringify(claims)));
  const signature = new Uint8Array(await crypto.subtle.sign("HMAC", await keyFor(secret), encoder.encode(payload)));
  return payload+"."+toBase64Url(signature);
}
export async function verifyApprovalToken(secret, token, now = Date.now()) {
  if (typeof secret !== "string" || secret.length < 32 || typeof token !== "string" || token.length > 4096) throw new Error("INVALID_APPROVAL");
  const parts = token.split(".");
  if (parts.length !== 2) throw new Error("INVALID_APPROVAL");
  const valid = await crypto.subtle.verify("HMAC", await keyFor(secret), fromBase64Url(parts[1]), encoder.encode(parts[0]));
  if (!valid) throw new Error("INVALID_APPROVAL_SIGNATURE");
  let claims;
  try { claims = JSON.parse(new TextDecoder().decode(fromBase64Url(parts[0]))); } catch { throw new Error("INVALID_APPROVAL"); }
  if (!claims || !Number.isInteger(claims.expiresAt) || claims.expiresAt <= now || claims.expiresAt > now + 6*60*1000) throw new Error("APPROVAL_EXPIRED_OR_INVALID");
  return claims;
}
