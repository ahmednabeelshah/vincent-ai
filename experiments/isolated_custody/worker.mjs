// Isolated metadata authority only. No checkpoint bytes or training access.
import { DurableObject } from "cloudflare:workers";
import { authenticate, transition, receiptSignature } from "./protocol.mjs";
export class Custody extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.storage = ctx.storage;
    const sql = ctx.storage.sql;
    sql.exec("CREATE TABLE IF NOT EXISTS state (slot INTEGER PRIMARY KEY CHECK(slot=1), body TEXT NOT NULL)");
    sql.exec("CREATE TABLE IF NOT EXISTS event (nonce TEXT PRIMARY KEY, body TEXT NOT NULL)");
    sql.exec("CREATE TABLE IF NOT EXISTS runs (run TEXT PRIMARY KEY, nonce TEXT NOT NULL)");
    sql.exec("CREATE TABLE IF NOT EXISTS manifest (sha TEXT PRIMARY KEY, body TEXT NOT NULL)");
  }
  async apply(envelope) {
    const { body, signer } = await authenticate(envelope, this.env);
    const sql = this.storage.sql;
    const receipt = this.storage.transactionSync(() => {
      const now = Math.floor(Date.now()/1000);
      if (body.expires_at <= now || body.issued_at > now) throw Error("EXPIRED");
      if (sql.exec("SELECT nonce FROM event WHERE nonce=?", body.nonce).toArray().length) throw Error("REPLAY");
      const current = sql.exec("SELECT body FROM state WHERE slot=1").toArray()[0];
      const state = current ? JSON.parse(current.body) : null;
      if (body.action === "acquire" && sql.exec("SELECT run FROM runs WHERE run=?",body.run).toArray().length) throw Error("DUPLICATE_RUN");
      if (state && state.authority_id !== body.authority_id) throw Error("AUTHORITY_MIGRATION_REQUIRED");
      const next = {...transition(state, body, now),authority_id:body.authority_id};
      if (body.action === "acquire") sql.exec("INSERT INTO runs VALUES (?,?)",body.run,body.nonce);
      if (body.action === "commit") {
        const existing = sql.exec("SELECT body FROM manifest WHERE sha=?", body.manifest).toArray()[0];
        const record = JSON.stringify({sha:body.manifest,bytes:body.used_bytes,parent:body.expected_root,checkpoint_evidence:body.checkpoint_evidence});
        if (existing) throw Error("IMMUTABLE_MANIFEST");
        if (!existing) sql.exec("INSERT INTO manifest VALUES (?,?)",body.manifest,record);
      }
      const out = {schema:"vincent-fence-receipt-v1",request:body, state:next, observed_at:now};
      sql.exec("INSERT INTO state VALUES (1,?) ON CONFLICT(slot) DO UPDATE SET body=excluded.body",JSON.stringify(next));
      sql.exec("INSERT INTO event VALUES (?,?)",body.nonce,JSON.stringify(out));
      return out;
    });
    // If response signing fails, the transaction is NOT rolled back; recover by nonce.
    return {receipt, signature:await receiptSignature(receipt, signer)};
  }
  async inspect(envelope) {
    const {body, signer}=await authenticate(envelope,this.env);
    if(body.action!=="inspect")throw Error("INVALID_ACTION");
    const now=Math.floor(Date.now()/1000);
    if(body.expires_at<=now)throw Error("EXPIRED");
    const row=this.storage.sql.exec("SELECT body FROM state WHERE slot=1").toArray()[0];
    if(!row)throw Error("NO_LEASE");
    const state=JSON.parse(row.body);
    if(state.authority_id!==body.authority_id||state.run!==body.run||state.fence!==body.fence||state.expires_at<=now)
      throw Error("STALE_OR_EXPIRED_LEASE");
    const receipt={schema:"vincent-fence-receipt-v1",request:body,state,observed_at:now};
    return {receipt,signature:await receiptSignature(receipt,signer)};
  }
  async recover(envelope) {
    const {body, signer} = await authenticate(envelope,this.env);
    if (body.action !== "recover") throw Error("INVALID_ACTION");
    if (body.expires_at <= Math.floor(Date.now()/1000)) throw Error("EXPIRED");
    const row = this.storage.sql.exec("SELECT body FROM event WHERE nonce=?",body.target_nonce).toArray()[0];
    if (!row) throw Error("UNKNOWN_RECEIPT");
    const receipt=JSON.parse(row.body);
    if(receipt.request.authority_id!==body.authority_id)throw Error("AUTHORITY_SCOPE");
    return {receipt,signature:await receiptSignature(receipt,signer)};
  }
}
// No public HTTP mutation surface. Future restricted service binding required.
export default {fetch(){return new Response("Not found",{status:404});}};
