"use client";
import { useEffect, useState } from "react";

export default function Home() {
  const [api, setApi] = useState("Checking API…");
  const [model, setModel] = useState("qwen/qwen3-coder:free");
  const [prompt, setPrompt] = useState("");
  const [reply, setReply] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { fetch(process.env.NEXT_PUBLIC_VINCENT_API_URL || "http://localhost:8787/health").then(r => r.json()).then(() => setApi("API reachable")).catch(() => setApi("API not connected")); }, []);
  async function send() {
    if (!prompt.trim() || busy) return;
    setBusy(true); setReply("Requesting exact Qwen model; response is rejected unless zero cost is proven.");
    try {
      const base = process.env.NEXT_PUBLIC_VINCENT_API_URL || "http://localhost:8787";
      const res = await fetch(base + "/api/chat", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ model, messages: [{ role: "user", content: prompt }] }) });
      const data = await res.json();
      setReply(res.ok ? data.content : `Blocked: ${data.error || "request failed"}`);
    } catch { setReply("API connection failed."); } finally { setBusy(false); }
  }
  return <main className="shell">
    <header><div><p className="eyebrow">VINCENT / ENGINEERING WORKSPACE</p><h1>Qwen Coding Studio</h1><p className="muted">Isolated workspace · Qwen-only inference · hard zero-cost admission</p></div><span className="status">{api}</span></header>
    <section className="grid">
      <aside className="panel"><h2>Runtime controls</h2><label>Model allowlist</label><select value={model} onChange={e => setModel(e.target.value)}><option value="qwen/qwen3-coder:free">Qwen3 Coder · free route</option><option value="qwen/qwen3-coder-480b-a35b-instruct:free" disabled>Qwen3 Coder 480B · disabled pending verification</option></select><div className="metric"><span>Cost policy</span><b>₹0 only</b></div><div className="metric"><span>Non-Qwen fallback</span><b>Disabled</b></div><div className="metric"><span>Autonomous repository writes</span><b>Not enabled</b></div><p className="note">Provider calls fail closed if the returned model identity or explicit zero-cost metadata cannot be verified.</p></aside>
      <section className="panel chat"><div className="panel-head"><h2>Qwen workspace</h2><span className="pill">Inference gated</span></div><label htmlFor="prompt">Task prompt</label><textarea id="prompt" value={prompt} onChange={e => setPrompt(e.target.value)} placeholder="Describe a coding task…" rows={8}/><button onClick={send} disabled={busy || !prompt.trim()}>{busy ? "Working…" : "Send to Qwen"}</button><div className="output"><label>Response / gate result</label><pre>{reply || "No request submitted."}</pre></div></section>
    </section>
    <footer>Studio foundation · no production Vincent/Rupaiyya Worker access · no deployment automation on push</footer>
  </main>;
}
