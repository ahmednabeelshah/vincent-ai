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
      const next = transition(state, body, now);
      if (body.action === "commit") {
        const existing = sql.exec("SELECT body FROM manifest WHERE sha=?", body.manifest).toArray()[0];
        const record = JSON.stringify({sha:body.manifest,bytes:body.used_bytes,parent:body.expected_root});
        if (existing && existing.body !== record) throw Error("IMMUTABLE_MANIFEST");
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
  async recover(envelope) {
    const {body, signer} = await authenticate(envelope,this.env);
    if (body.action !== "recover") throw Error("INVALID_ACTION");
    const row = this.storage.sql.exec("SELECT body FROM event WHERE nonce=?",body.target_nonce).toArray()[0];
    if (!row) throw Error("UNKNOWN_RECEIPT");
    const receipt=JSON.parse(row.body);
    return {receipt,signature:await receiptSignature(receipt,signer)};
  }
}
// No public HTTP mutation surface. Future restricted service binding required.
export default {fetch(){return new Response("Not found",{status:404});}};
