const DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file";
const encoder = new TextEncoder();
const decoder = new TextDecoder();
const b64 = bytes => btoa(String.fromCharCode(...bytes));
const unb64 = value => Uint8Array.from(atob(value), c => c.charCodeAt(0));

export function createDriveAuthorizationUrl({ clientId, redirectUri, state }) {
  if (!clientId || !redirectUri || !state) throw new Error("DRIVE_OAUTH_CONFIG_MISSING");
  const url = new URL("https://accounts.google.com/o/oauth2/v2/auth");
  url.search = new URLSearchParams({
    client_id:clientId, redirect_uri:redirectUri, response_type:"code",
    scope:DRIVE_SCOPE, access_type:"offline", prompt:"consent",
    include_granted_scopes:"true", state
  });
  return url.toString();
}

export async function exchangeDriveCode({ code, clientId, clientSecret, redirectUri, fetchImpl = fetch }) {
  if (!code || !clientId || !clientSecret || !redirectUri) throw new Error("DRIVE_OAUTH_CONFIG_MISSING");
  const response = await fetchImpl("https://oauth2.googleapis.com/token", {
    method:"POST", headers:{"content-type":"application/x-www-form-urlencoded"},
    body:new URLSearchParams({code,client_id:clientId,client_secret:clientSecret,redirect_uri:redirectUri,grant_type:"authorization_code"})
  });
  const data = await response.json();
  if (!response.ok || !data.refresh_token || !data.access_token) throw new Error("DRIVE_TOKEN_EXCHANGE_FAILED");
  return { accessToken:data.access_token, refreshToken:data.refresh_token, expiresAt:Date.now()+Number(data.expires_in||3600)*1000 };
}

export async function refreshDriveAccessToken({ refreshToken, clientId, clientSecret, fetchImpl = fetch }) {
  const response = await fetchImpl("https://oauth2.googleapis.com/token", {
    method:"POST", headers:{"content-type":"application/x-www-form-urlencoded"},
    body:new URLSearchParams({refresh_token:refreshToken,client_id:clientId,client_secret:clientSecret,grant_type:"refresh_token"})
  });
  const data = await response.json();
  if (!response.ok || !data.access_token) throw new Error("DRIVE_TOKEN_REFRESH_FAILED");
  return { accessToken:data.access_token, expiresAt:Date.now()+Number(data.expires_in||3600)*1000 };
}

async function encryptionKey(encodedKey) {
  let raw;
  try { raw = unb64(encodedKey); } catch { throw new Error("DRIVE_ENCRYPTION_KEY_INVALID"); }
  if (raw.byteLength !== 32) throw new Error("DRIVE_ENCRYPTION_KEY_INVALID");
  return crypto.subtle.importKey("raw",raw,{name:"AES-GCM"},false,["encrypt","decrypt"]);
}

export async function encryptDriveTokens(tokens, encodedKey) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const encrypted = await crypto.subtle.encrypt({name:"AES-GCM",iv},await encryptionKey(encodedKey),encoder.encode(JSON.stringify(tokens)));
  return b64(iv)+"."+b64(new Uint8Array(encrypted));
}

export async function decryptDriveTokens(value, encodedKey) {
  const parts = String(value).split(".");
  if (parts.length !== 2) throw new Error("DRIVE_TOKEN_CIPHERTEXT_INVALID");
  const clear = await crypto.subtle.decrypt({name:"AES-GCM",iv:unb64(parts[0])},await encryptionKey(encodedKey),unb64(parts[1]));
  return JSON.parse(decoder.decode(clear));
}

export async function uploadDriveFile({ accessToken, fileName, mimeType, bytes, folderId, fetchImpl = fetch }) {
  if (!accessToken || !fileName || !mimeType || !(bytes instanceof ArrayBuffer) || bytes.byteLength < 1 || bytes.byteLength > 5*1024*1024) throw new Error("DRIVE_UPLOAD_INPUT_INVALID");
  const safeName = fileName.replace(/[^a-zA-Z0-9 .()_-]/g,"_").slice(0,180);
  const metadata = { name:safeName, mimeType };
  if (folderId) metadata.parents = [folderId];
  const init = await fetchImpl("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,name,mimeType,size,md5Checksum", {
    method:"POST", headers:{authorization:"Bearer "+accessToken,"content-type":"application/json; charset=UTF-8","x-upload-content-type":mimeType,"x-upload-content-length":String(bytes.byteLength)},
    body:JSON.stringify(metadata)
  });
  if (!init.ok) throw new Error("DRIVE_UPLOAD_SESSION_FAILED");
  const location = init.headers.get("location");
  if (!location || new URL(location).origin !== "https://www.googleapis.com") throw new Error("DRIVE_UPLOAD_LOCATION_INVALID");
  const uploaded = await fetchImpl(location,{method:"PUT",headers:{"content-type":mimeType,"content-length":String(bytes.byteLength)},body:bytes});
  if (!uploaded.ok) throw new Error("DRIVE_UPLOAD_FAILED");
  return uploaded.json();
}

export { DRIVE_SCOPE };
