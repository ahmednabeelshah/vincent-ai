import test from "node:test";
import assert from "node:assert/strict";
import { createDriveAuthorizationUrl, exchangeDriveCode, encryptDriveTokens, decryptDriveTokens, uploadDriveFile, DRIVE_SCOPE } from "../src/integrations/google-drive.mjs";

test("Drive OAuth requests only the per-file scope and offline access", () => {
  const url = new URL(createDriveAuthorizationUrl({clientId:"client",redirectUri:"https://studio.example/api/drive/callback",state:"random-state"}));
  assert.equal(url.searchParams.get("scope"),DRIVE_SCOPE);
  assert.equal(url.searchParams.get("access_type"),"offline");
  assert.equal(url.searchParams.get("state"),"random-state");
});

test("Drive OAuth code exchange requires refresh and access tokens", async () => {
  const tokens = await exchangeDriveCode({code:"code",clientId:"client",clientSecret:"secret",redirectUri:"https://studio.example/callback",fetchImpl:async()=>Response.json({access_token:"access",refresh_token:"refresh",expires_in:3600})});
  assert.equal(tokens.accessToken,"access");
  assert.equal(tokens.refreshToken,"refresh");
  await assert.rejects(()=>exchangeDriveCode({code:"code",clientId:"client",clientSecret:"secret",redirectUri:"https://studio.example/callback",fetchImpl:async()=>Response.json({access_token:"access"})}));
});

test("Drive refresh tokens are encrypted with AES-GCM", async () => {
  const key = Buffer.alloc(32,7).toString("base64");
  const tokens = {accessToken:"private-access",refreshToken:"private-refresh",expiresAt:12345};
  const ciphertext = await encryptDriveTokens(tokens,key);
  assert.equal(ciphertext.includes("private-refresh"),false);
  assert.deepEqual(await decryptDriveTokens(ciphertext,key),tokens);
  await assert.rejects(()=>decryptDriveTokens(ciphertext,Buffer.alloc(32,8).toString("base64")));
});

test("Drive upload uses a resumable session and refuses external upload locations", async () => {
  const calls=[];
  const result = await uploadDriveFile({
    accessToken:"access",fileName:"checkpoint.json",mimeType:"application/json",bytes:new TextEncoder().encode("{}").buffer,folderId:"selected-folder",
    fetchImpl:async(url,init)=> {
      calls.push({url:String(url),init});
      if(calls.length===1) return new Response(null,{status:200,headers:{location:"https://www.googleapis.com/upload/session/abc"}});
      return Response.json({id:"drive-file-id",name:"checkpoint.json"});
    }
  });
  assert.equal(result.id,"drive-file-id");
  assert.equal(calls.length,2);
  assert.equal(JSON.parse(calls[0].init.body).parents[0],"selected-folder");
  await assert.rejects(()=>uploadDriveFile({accessToken:"x",fileName:"a",mimeType:"text/plain",bytes:new ArrayBuffer(1),fetchImpl:async()=>new Response(null,{status:200,headers:{location:"https://attacker.example/upload"}})}));
});
