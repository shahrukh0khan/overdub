// Overdub front end: a sample-accurate Web Audio looper. The loop never stops;
// new or regenerated layers join at the current loop position.
const $ = (s, el = document) => el.querySelector(s);
const ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: "interactive" });
const master = ctx.createGain(); master.connect(ctx.destination);
const COLORS = { you: "var(--you)", small: "var(--small)", large: "var(--large)" };

let session = null;
let playing = false;
let t0 = 0;                      // ctx time at loop position 0
const tracks = new Map();        // id -> { version, buffer, peaks, src, gain }
let pending = [];                // names of layers being generated
let micStream = null;
let recording = false;

const L = () => session ? session.loop_seconds : 2.4;
const beatDur = () => 60 / session.bpm;
const pos = (t = ctx.currentTime) => (((t - t0) % L()) + L()) % L();

// ---------------- API ----------------
async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {},
    ...opts,
    body: opts.body && !(opts.body instanceof FormData) ? JSON.stringify(opts.body) : opts.body,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || data.detail || res.statusText);
  return data;
}

function status(msg, busy = false) {
  const el = $("#status"); el.textContent = msg; el.classList.toggle("busy", busy);
}

async function guarded(label, fn) {
  status(label, true);
  try { const r = await fn(); return r; }
  catch (e) { status("⚠ " + e.message); throw e; }
}

// ---------------- sync state from server ----------------
async function sync(state) {
  session = state;
  $("#bpm").value = Math.round(state.bpm);
  $("#bars").value = state.bars;
  if (document.activeElement !== $("#key")) $("#key").value = state.key || "";
  const g = $("#genre");
  if (g.options.length === 1) {
    for (const name of state.genres) g.add(new Option(name, name));
    $("#presets").innerHTML = state.presets.map(p => `<option value="${p}">`).join("");
  }
  if (state.style && ![...g.options].some(o => o.value === state.style)) g.add(new Option(state.style, state.style));
  g.value = state.style || "";
  const recorded = state.layers.some(l => l.source === "you");
  $("#bpm").disabled = $("#bars").disabled = recorded;   // locked once a loop exists
  const llm = state.llm;
  $("#llm-label").textContent = llm
    ? `(${llm.provider}: ${llm.chat_model})`
    : "";
  renderTiers(state.tiers);
  renderBeats();

  const ids = new Set(state.layers.map(l => l.id));
  for (const [id, t] of tracks) if (!ids.has(id)) { stopTrack(t); tracks.delete(id); }

  await Promise.all(state.layers.map(async l => {
    let t = tracks.get(l.id);
    if (!t || t.version !== l.version) {
      const buf = await ctx.decodeAudioData(await (await fetch(l.url)).arrayBuffer());
      if (t) stopTrack(t);
      t = { version: l.version, buffer: buf, peaks: peaks(buf), src: null, gain: ctx.createGain() };
      t.gain.connect(master);
      tracks.set(l.id, t);
      if (playing) startTrack(t);
    }
    const g = l.muted ? 0 : Math.pow(10, l.gain_db / 20);
    t.gain.gain.setTargetAtTime(g, ctx.currentTime, 0.02);
  }));
  renderLayers();
}

// ---------------- transport ----------------
function startTrack(t) {
  const src = ctx.createBufferSource();
  src.buffer = t.buffer; src.loop = true; src.loopStart = 0; src.loopEnd = Math.min(L(), t.buffer.duration);
  src.connect(t.gain);
  const when = ctx.currentTime + 0.03;
  src.start(when, pos(when) % src.loopEnd);
  t.src = src;
}
function stopTrack(t) { if (t.src) { try { t.src.stop(); } catch {} t.src.disconnect(); t.src = null; } }

function play(at = ctx.currentTime + 0.05) {
  if (ctx.state === "suspended") ctx.resume();
  t0 = at; playing = true;
  for (const t of tracks.values()) startTrack(t);
  $("#play").textContent = "■";
}
function stop() {
  playing = false;
  for (const t of tracks.values()) stopTrack(t);
  $("#play").textContent = "▶";
}

// metronome: lookahead scheduler
let nextBeat = 0;
function click(time, accent) {
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.frequency.value = accent ? 1600 : 1000;
  g.gain.setValueAtTime(0.25, time); g.gain.exponentialRampToValueAtTime(0.001, time + 0.05);
  o.connect(g).connect(ctx.destination); o.start(time); o.stop(time + 0.06);
}
setInterval(() => {
  if (!session || (!playing && !recording)) return;
  const bd = beatDur();
  if (nextBeat < ctx.currentTime) nextBeat = t0 + Math.ceil((ctx.currentTime - t0) / bd) * bd;
  while (nextBeat < ctx.currentTime + 0.12) {
    const n = Math.round((nextBeat - t0) / bd);
    if ($("#metro").checked) click(nextBeat, ((n % session.beats_per_bar) + session.beats_per_bar) % session.beats_per_bar === 0);
    nextBeat += bd;
  }
}, 25);

// ---------------- recording ----------------
async function record() {
  if (recording) return;
  if (ctx.state === "suspended") await ctx.resume();
  if (!micStream) {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  }
  const loopLen = L();
  let start;
  if (playing) {
    start = t0 + Math.ceil((ctx.currentTime + 0.05 - t0) / loopLen) * loopLen; // next loop boundary
  } else {
    const countIn = session.beats_per_bar * beatDur();
    t0 = ctx.currentTime + 0.1 + countIn; start = t0;   // one bar count-in
    nextBeat = t0 - countIn;
  }
  recording = true; $("#rec").classList.add("on");
  status(playing ? "Recording from the top of the next loop…" : "Count-in… play from beat 1");

  const src = ctx.createMediaStreamSource(micStream);
  const proc = ctx.createScriptProcessor(2048, 1, 1);
  const mute = ctx.createGain(); mute.gain.value = 0;
  const total = Math.round(loopLen * ctx.sampleRate);
  const out = new Float32Array(total);
  const lat = (ctx.baseLatency || 0) + (ctx.outputLatency || 0);   // rough round-trip compensation
  let filled = 0;
  await new Promise(resolve => {
    proc.onaudioprocess = e => {
      const data = e.inputBuffer.getChannelData(0);
      const blockStart = e.playbackTime - lat;
      for (let i = 0; i < data.length; i++) {
        const idx = Math.round((blockStart + i / ctx.sampleRate - start) * ctx.sampleRate);
        if (idx >= 0 && idx < total) { out[idx] = data[i]; filled = Math.max(filled, idx + 1); }
      }
      if (ctx.currentTime > start && status.recShown !== true) { status("● Recording — play your loop"); status.recShown = true; }
      if (filled >= total) resolve();
    };
    src.connect(proc); proc.connect(mute).connect(ctx.destination);
  });
  proc.disconnect(); src.disconnect(); status.recShown = false;
  recording = false; $("#rec").classList.remove("on");

  const fd = new FormData();
  fd.append("file", new Blob([wav(out, ctx.sampleRate)], { type: "audio/wav" }), "input.wav");
  const st = await guarded("Analysing your loop…", () => api("/api/input", { method: "POST", body: fd }));
  if (!playing) play(t0 + Math.ceil((ctx.currentTime + 0.05 - t0) / loopLen) * loopLen);
  await sync(st);
  status(`Got it${st.key ? " — " + st.key : ""}${st.chords && st.chords.length ? ", heard " + st.chords.join(" | ") : ""}. Add a layer or ask the bandleader.`);
}

function wav(samples, sr) {
  const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 0x7fff, true);
  return buf;
}

// ---------------- rendering ----------------
function peaks(buf, n = 600) {
  const d = buf.getChannelData(0), step = Math.floor(d.length / n), p = new Float32Array(n);
  for (let i = 0; i < n; i++) { let m = 0; for (let j = i * step; j < (i + 1) * step; j++) m = Math.max(m, Math.abs(d[j])); p[i] = m; }
  return p;
}

function renderTiers(t) {
  $("#tiers").innerHTML = ["small", "large"].map(k =>
    `<span class="tier ${t[k].ok ? "" : "off"}" style="border-color:${COLORS[k]}"><b style="color:${COLORS[k]}">${k}</b> ${t[k].via}</span>`).join("");
}

function renderBeats() {
  const ch = $("#chords");
  ch.innerHTML = (session.chords || []).map(c => `<div>${c}</div>`).join("");
  const n = session.bars * session.beats_per_bar, el = $("#beats");
  if (el.children.length !== n) el.innerHTML = Array.from({ length: n }, (_, i) => `<div class="${i % session.beats_per_bar === 0 ? "bar" : ""}"></div>`).join("");
}

function renderLayers() {
  const el = $("#layers"); el.innerHTML = "";
  for (const l of session.layers) {
    const node = $("#layer-tpl").content.firstElementChild.cloneNode(true);
    const color = l.source === "you" ? COLORS.you : COLORS[l.tier] || COLORS.small;
    node.style.setProperty("--c", color);
    node.dataset.id = l.id;
    node.classList.toggle("muted", l.muted);
    $(".name", node).textContent = l.name;
    $(".badges", node).innerHTML = l.source === "you" ? `<span class="badge">you</span>` :
      `<span class="badge tier-${l.tier}">${l.tier}</span><span class="badge">${l.gen_seconds}s</span>` +
      (l.follow !== "none" ? `<span class="badge">follows ${l.follow}</span>` : "");
    $(".prompt", node).textContent = l.description || l.prompt;
    $(".prompt", node).title = l.prompt;
    const gain = $(".gain", node); gain.value = l.gain_db;
    gain.onchange = () => act(`/api/layers/${l.id}`, "PATCH", { gain_db: +gain.value });
    gain.oninput = () => { const t = tracks.get(l.id); if (t) t.gain.gain.setTargetAtTime(Math.pow(10, gain.value / 20), ctx.currentTime, 0.02); };
    const mute = $(".mute", node); mute.classList.toggle("on", l.muted);
    mute.onclick = () => act(`/api/layers/${l.id}`, "PATCH", { muted: !l.muted });
    $(".del", node).onclick = () => act(`/api/layers/${l.id}`, "DELETE");
    if (l.source === "you") { for (const c of [".vary", ".regen", ".regen-tier"]) $(c, node).remove(); }
    else {
      const wave = $(".wave", node);
      wave.title = "click a bar to redo just that bar (punch-in)";
      wave.style.cursor = "pointer";
      wave.onclick = e => {
        const r = wave.getBoundingClientRect();
        const bar = Math.min(session.bars, Math.floor((e.clientX - r.left) / r.width * session.bars) + 1);
        gen(`redoing bar ${bar} of ${l.name}`, `/api/layers/${l.id}/punch`, { bar_from: bar, tier: "small" });
      };
      $(".regen-tier", node).value = l.tier;
      $(".vary", node).onclick = () => gen(`varying ${l.name}`, `/api/layers/${l.id}/regenerate`, { variation: 0.3, tier: $(".regen-tier", node).value });
      $(".regen", node).onclick = () => gen(`regenerating ${l.name}`, `/api/layers/${l.id}/regenerate`, { tier: $(".regen-tier", node).value });
    }
    el.appendChild(node);
  }
  for (const name of pending) {
    const node = $("#layer-tpl").content.firstElementChild.cloneNode(true);
    node.classList.add("pending"); $(".name", node).textContent = name; $(".prompt", node).textContent = "generating…";
    $(".ctrls", node).remove(); el.appendChild(node);
  }
}

function draw() {
  requestAnimationFrame(draw);
  if (!session) return;
  const p = playing || recording ? pos() / L() : 0;
  const beats = $("#beats").children, n = beats.length;
  const cur = Math.floor(p * n);
  for (let i = 0; i < n; i++) beats[i].classList.toggle("on", (playing || recording) && i === cur);
  const chords = $("#chords").children, bar = Math.floor(p * session.bars);
  for (let i = 0; i < chords.length; i++) chords[i].classList.toggle("on", playing && i === bar);
  for (const node of document.querySelectorAll(".layer[data-id]")) {
    const t = tracks.get(node.dataset.id); if (!t) continue;
    const c = $("canvas", node), g = c.getContext("2d"), W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    g.fillStyle = getComputedStyle(node).getPropertyValue("--c") || "#4cc9a6";
    const pk = t.peaks;
    for (let x = 0; x < W; x++) { const v = pk[Math.floor(x / W * pk.length)] * H * 0.9; g.fillRect(x, (H - v) / 2, 1, Math.max(1, v)); }
    g.fillStyle = "rgba(255,255,255,0.12)";
    for (let b = 1; b < session.bars; b++) g.fillRect(b / session.bars * W, 0, 1, H);
    if (playing) { g.fillStyle = "#fff"; g.fillRect(p * W, 0, 2, H); }
  }
}
requestAnimationFrame(draw);

// ---------------- actions ----------------
async function act(path, method, body) {
  try { await sync(await api(path, { method, body })); } catch (e) { status("⚠ " + e.message); }
}

async function gen(label, path, body, pendingName) {
  if (pendingName) { pending.push(pendingName); renderLayers(); }
  const t = performance.now();
  try {
    const st = await guarded(label + "… (the loop keeps playing)", () => api(path, { method: "POST", body }));
    await sync(st);
    status(`Done in ${((performance.now() - t) / 1000).toFixed(1)}s`);
  } catch {} finally {
    if (pendingName) { pending = pending.filter(n => n !== pendingName); renderLayers(); }
  }
}

$("#add").onsubmit = e => {
  e.preventDefault();
  const instrument = $("#instrument").value.trim();
  gen(`adding ${instrument} (${$("#tier").value})`, "/api/layers", {
    instrument, description: $("#description").value, tier: $("#tier").value,
  }, instrument);
  $("#instrument").value = ""; $("#description").value = "";
};

function addMsg(cls, text, acts) {
  const m = document.createElement("div"); m.className = "msg " + cls; m.textContent = text;
  if (acts && acts.length) { const a = document.createElement("div"); a.className = "acts"; a.textContent = acts.join("\n"); m.appendChild(a); }
  $("#chatlog").appendChild(m); $("#chatlog").scrollTop = 1e9;
}
async function say(text) {
  addMsg("user", text);
  const t = performance.now();
  try {
    const out = await guarded("Bandleader is working… (the loop keeps playing)", () => api("/api/chat", { method: "POST", body: { message: text } }));
    addMsg("bot", out.reply || "Done.", out.actions);
    await sync(out.session);
    status(`Bandleader done in ${((performance.now() - t) / 1000).toFixed(1)}s`);
  } catch (e) { addMsg("bot", "⚠ " + e.message); }
}
$("#chat").onsubmit = e => { e.preventDefault(); const v = $("#say").value.trim(); if (v) { $("#say").value = ""; say(v); } };
document.querySelectorAll(".quick button").forEach(b => b.onclick = () => say(b.dataset.say));

$("#play").onclick = () => playing ? stop() : play();
$("#rec").onclick = () => record().catch(e => { recording = false; $("#rec").classList.remove("on"); status("⚠ " + e.message); });
$("#reset").onclick = () => { stop(); act("/api/reset", "POST"); };
for (const id of ["bpm", "bars", "key", "genre"]) $("#" + id).onchange = () => act("/api/session", "POST", {
  bpm: +$("#bpm").value, bars: +$("#bars").value, style: $("#genre").value,
  // only send the key when you changed it, so a detected key stays "auto"; type "auto" to re-detect
  ...(id === "key" ? { key: $("#key").value } : {}),
});
document.addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); $("#play").click(); }
  if (e.key === "r") $("#rec").click();
});

api("/api/session").then(sync);
api("/api/warm", { method: "POST" }).catch(() => {});  // load the small model in the background
