const $ = s => document.querySelector(s);
const store = chrome.storage.local;
let cfg = { url: "", key: "" }, state = { messages: [], model: "auto", verify: false }, busy = false;
if (location.search.includes("panel") || window.innerWidth > 500) document.body.classList.add("panel");

const base = () => cfg.url.replace(/\/+$/, "");
const hdrs = () => { const h = { "Content-Type": "application/json" }; if (cfg.key) h["X-Vincent-Key"] = cfg.key; return h; };
const persist = () => store.set({ state });

function render() {
  const box = $("#msgs"); box.innerHTML = "";
  if (!cfg.url) { box.innerHTML = '<div class="m assistant">Open ⚙ and enter your deployed Vincent URL.</div>'; return; }
  for (const m of state.messages) {
    const d = document.createElement("div");
    d.className = "m " + m.role + (m.error ? " err" : "");
    d.textContent = m.content;
    if (m.meta) { const t = document.createElement("div"); t.className = "meta"; t.textContent = m.meta; d.appendChild(t); }
    box.appendChild(d);
  }
  box.scrollTop = box.scrollHeight;
}

async function loadModels() {
  if (!cfg.url) return;
  try {
    const r = await fetch(base() + "/api/models", { headers: hdrs() });
    if (!r.ok) return;
    const d = await r.json(), s = $("#model"); s.length = 1;
    d.models.filter(m => m.available).forEach(m => s.add(new Option(m.label, m.id)));
    s.value = state.model; if (s.value !== state.model) s.value = "auto";
  } catch (e) {}
}

async function ask(message, history, exclude) {
  const r = await fetch(base() + "/api/chat", { method: "POST", headers: hdrs(), body: JSON.stringify({
    message, history, model: $("#model").value, verify: $("#verify").checked, exclude_models: exclude || [] }) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || "Request failed (" + r.status + ")");
  return d;
}
const clean = () => state.messages.filter(m => !m.error).map(m => ({ role: m.role, content: m.content }));
function setBusy(b) { busy = b; $("#send").disabled = b; }

async function run(message, history, exclude, retry) {
  setBusy(true); persist(); render();
  try {
    const d = await ask(message, history, exclude);
    state.messages.push({ role: "assistant", content: d.reply, tried: (exclude || []).concat(d.models_used || [d.model]),
      meta: d.model_label + " · " + d.task + (d.verified ? " · verified" : "") + (retry ? " · retry" : "") });
  } catch (e) { state.messages.push({ role: "assistant", content: e.message, error: true }); }
  setBusy(false); persist(); render();
}

function send() {
  const t = $("#input").value.trim(); if (!t || busy || !cfg.url) return;
  $("#input").value = "";
  const history = clean();
  state.messages.push({ role: "user", content: t });
  run(t, history, []);
}
function retry() {
  if (busy) return;
  let i = state.messages.length - 1;
  while (i >= 0 && state.messages[i].role !== "user") i--;
  if (i < 0) return;
  const q = state.messages[i].content;
  const tried = state.messages.slice(i + 1).reduce((a, m) => m.tried || a, []);
  state.messages = state.messages.slice(0, i);
  const history = clean();
  state.messages.push({ role: "user", content: q });
  run(q, history, tried, true);
}

$("#send").onclick = send;
$("#input").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
$("#retry").onclick = retry;
$("#clear").onclick = () => { state.messages = []; persist(); render(); };
$("#cfg").onclick = () => { $("#cfgbox").hidden = !$("#cfgbox").hidden; };
$("#saveCfg").onclick = () => {
  cfg = { url: $("#url").value.trim(), key: $("#key").value.trim() };
  store.set({ cfg }); $("#cfgbox").hidden = true; loadModels(); render();
};
$("#model").onchange = () => { state.model = $("#model").value; persist(); };
$("#verify").onchange = () => { state.verify = $("#verify").checked; persist(); };
$("#panel").onclick = async () => {
  try { const w = await chrome.windows.getCurrent(); await chrome.sidePanel.open({ windowId: w.id }); window.close(); } catch (e) {}
};

store.get(["cfg", "state"], v => {
  if (v.cfg) cfg = v.cfg;
  if (v.state) state = Object.assign(state, v.state);
  $("#url").value = cfg.url; $("#key").value = cfg.key; $("#verify").checked = state.verify;
  $("#cfgbox").hidden = !!cfg.url;
  render(); loadModels();
});
