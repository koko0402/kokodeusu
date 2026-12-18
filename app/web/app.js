"use strict";

/* ===== 基本 ===== */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const hhmm = (t) => { const d = new Date(t * 1000); return d.toTimeString().slice(0, 5); };
const hhmmss = (t) => { const d = new Date(t * 1000); return d.toTimeString().slice(0, 8); };

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || "エラーが起きました");
  return j;
}

let toastTimer;
function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 3600);
}

const EMO_COLOR = {
  "嬉しい": "#d99a1e", "穏やか": "#3f9a6e", "そわそわ": "#d9672b", "ふつう": "#8b939d",
  "不機嫌": "#c4372f", "悲しい": "#4a6fb5", "寂しい": "#7a5bb5", "眠い": "#6b7785",
};
const EVENT_LABEL = {
  birth: "誕生", read: "聞かせた", sleep: "睡眠", taught: "教えた", praised: "ほめた", scolded: "叱った",
  learned: "連想が育った", experience: "経験", heard_concepts: "考えが動いた", initiative_answered: "返事をもらえた",
  initiative_ignored: "無視された", error: "エラー",
};

/* キャンバスを画面の解像度に合わせる */
function fit(canvas) {
  const dpr = window.devicePixelRatio || 1;
  if (!canvas.dataset.h) canvas.dataset.h = canvas.getAttribute("height");
  const w = canvas.clientWidth, h = +canvas.dataset.h;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = h + "px";
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/* ===== 状態 ===== */
const S = {
  profile: {}, state: null, messages: [], thoughts: [], events: [], moodHist: [],
  trail: [], frames: [], graph: { nodes: [], edges: [] }, layout: null, files: [],
  view: "chat", lastAi: null, showCands: false,
};

/* ===== 画面の切り替え ===== */
function show(view) {
  S.view = view;
  $$("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
  if (view === "grow") loadExperiences();
  if (view === "profile") renderProfile();
  if (view === "settings") renderSettings();
  if (view === "history") renderTimeline();
  lastDraw = 0;
}
$("#nav").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) show(b.dataset.view); });

/* ===== 起動 ===== */
async function boot() {
  const d = await api("/api/init");
  if (!d.exists) {
    $("#onboard").hidden = false;
    $("#app").hidden = true;
    setTimeout(() => $("#birth-name").focus(), 50);
    return;
  }
  apply(d);
  $("#onboard").hidden = true;
  $("#app").hidden = false;
  $("#chat").scrollTop = $("#chat").scrollHeight;
  connect();
}

function apply(d) {
  S.profile = d.profile || {};
  S.messages = d.messages || [];
  S.thoughts = d.thoughts || [];
  S.events = d.events || [];
  S.moodHist = d.mood_hist || [];
  S.state = d.state;
  S.files = d.files || [];
  setGraph(d.graph || { nodes: [], edges: [] });
  S.lastAi = [...S.messages].reverse().find((m) => m.role === "ai") || null;
  renderHeader();
  renderChat();
  renderFiles();
  renderThoughtLists();
  if (S.state) renderState(S.state);
}

$("#birth-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const d = await api("/api/birth", { name: $("#birth-name").value.trim() });
  apply(d);
  $("#onboard").hidden = true;
  $("#app").hidden = false;
  connect();
});

/* ===== サーバーからの知らせ ===== */
let es;
function connect() {
  if (es) return;
  es = new EventSource("/api/stream");
  es.addEventListener("state", (e) => { S.state = JSON.parse(e.data); renderState(S.state); });
  es.addEventListener("brain", (e) => onFrame(JSON.parse(e.data)));
  es.addEventListener("thought", (e) => { S.thoughts.push(JSON.parse(e.data)); S.thoughts = S.thoughts.slice(-200); renderThoughtLists(); });
  es.addEventListener("message", (e) => onMessage(JSON.parse(e.data)));
  es.addEventListener("event", (e) => onEvent(JSON.parse(e.data)));
  es.addEventListener("graph", (e) => setGraph(JSON.parse(e.data)));
}

function onMessage(m) {
  if (S.messages.some((x) => x.id === m.id)) return;
  S.messages.push(m);
  if (m.role === "ai") { S.lastAi = m; if (m.text) Voice.say(m.text, S.state && S.state.affect); }
  renderChat();
}

function onEvent(ev) {
  S.events.push(ev);
  if (["read", "sleep", "learned", "experience", "initiative_answered", "initiative_ignored", "error"].includes(ev.kind)) toast(ev.text);
  if (["read", "sleep", "taught", "praised", "scolded", "learned"].includes(ev.kind)) refreshProfile();
  if (S.view === "history") renderTimeline();
}

async function refreshProfile() {
  S.profile = await api("/api/profile");
  renderHeader();
  if (S.view === "profile") renderProfile();
}

/* ===== ヘッダー・サイドバー ===== */
function renderHeader() {
  const p = S.profile;
  $("#who-name").textContent = p.name || "—";
  $("#avatar").textContent = (p.name || "A").slice(0, 1);
  $("#chat-title").textContent = p.name || "会話";
  document.title = (p.name || "Amadeus");
}

function renderState(st) {
  const a = st.affect;
  const col = EMO_COLOR[a.emotion] || "#9aa3ad";
  $("#emo-name").textContent = a.emotion;
  $("#emo-dot").style.background = col;
  $("#side-emo").textContent = a.emotion;
  $("#side-emo-dot").style.background = col;

  let status = "起きています", cls = "";
  if (st.sleeping) { status = "眠っています"; cls = "sleep"; }
  else if (st.waiting_reply) { status = "返事を待っています"; cls = "wait"; }
  $("#who-status").textContent = status;
  $("#who-dot").className = "dot " + cls;

  $("#side-think").textContent = st.thinker_ready
    ? `動いています（実時間の${Math.round(st.speed * 100)}%）`
    : (st.jobs.find((j) => j.kind === "learn") ? "連想を育てています" : "準備中");
  $("#live-think").className = "live" + (st.thinker_ready ? "" : " off");

  renderMeters(a, st.urge);
  renderJobs(st.jobs);

  S.trail.push([a.valence, a.arousal]);
  if (S.trail.length > 120) S.trail.shift();
  const last = S.moodHist[S.moodHist.length - 1];
  if (!last || a.time - last.time >= 2) S.moodHist.push({ ...a, urge: st.urge });
  if (S.view === "chat") drawCircumplex();
  if (S.view === "history") drawHistory();
}

function renderMeters(a, urge) {
  const rows = [
    ["ドーパミン", a.dopamine, true], ["セロトニン", a.serotonin, true],
    ["ノルアドレナリン", a.noradrenaline, false], ["寂しさ", a.loneliness, false],
    ["元気", a.energy, false], ["話しかけたい", urge, false],
  ];
  $("#meters").innerHTML = rows.map(([k, v, c]) => {
    let style;
    if (c) {
      const x = Math.max(-1, Math.min(1, v));
      style = x >= 0 ? `left:50%;width:${x * 50}%` : `left:${50 + x * 50}%;width:${-x * 50}%`;
    } else style = `left:0;width:${Math.max(0, Math.min(1, v)) * 100}%`;
    return `<div class="meter"><span class="lbl">${k}</span><span class="track${c ? " center" : ""}"><i style="${style}"></i></span><span class="val">${(c && v > 0 ? "+" : "") + v.toFixed(2)}</span></div>`;
  }).join("");
}

function renderJobs(jobs) {
  $("#jobs").innerHTML = jobs.map((j) => {
    const pct = j.total ? Math.round((j.done / j.total) * 100) : 0;
    let eta = "";
    if (j.done > 2 && j.total) {
      const rest = (j.elapsed / j.done) * (j.total - j.done);
      eta = rest > 60 ? `あと約${Math.ceil(rest / 60)}分` : `あと約${Math.ceil(rest)}秒`;
    }
    return `<div class="job">${esc(j.label)}　${pct}%　<span style="opacity:.6">${eta}</span><div class="job-bar"><i style="width:${pct}%"></i></div></div>`;
  }).join("");
}

/* ===== 会話 ===== */
function renderChat() {
  const box = $("#chat");
  if (!S.messages.length) {
    const noWords = (S.profile.vocab || 0) === 0;
    box.innerHTML = `<div class="empty">
      <h2>${esc(S.profile.name || "")}が生まれました</h2>
      <p>${noWords ? "まだ言葉を何も知りません。最初の言葉を聞かせると、あいさつくらいは返せるようになります（数十秒）。" : "話しかけてみてください。"}</p>
      ${noWords ? `<button class="btn primary" id="btn-first">最初の言葉を聞かせる</button>` : ""}
    </div>`;
    const b = $("#btn-first");
    if (b) b.onclick = async () => { b.disabled = true; toast((await api("/api/read", { file: "first_words.txt,thoughts.txt", reps: 5 })).message); };
  } else {
    box.innerHTML = S.messages.map(msgHtml).join("");
  }
  const showTools = S.lastAi && S.lastAi.kind !== "thought" && S.messages[S.messages.length - 1] === S.lastAi;
  $("#reply-tools").hidden = !showTools;
  box.scrollTop = box.scrollHeight;
}

function msgHtml(m) {
  if (m.role === "user") {
    return `<div class="msg user"><div class="meta">${hhmm(m.t)}</div><div class="bubble">${esc(m.text)}</div></div>`;
  }
  const kindTag = m.kind === "initiative" ? `<span class="kind">自分から</span>`
    : m.kind === "thought" ? `<span class="kind">考えていたことを口にした</span>` : "";
  const col = EMO_COLOR[m.emotion] || "#9aa3ad";
  const silent = !m.text;
  const cands = S.showCands && m === S.lastAi && m.candidates && m.candidates.length
    ? `<div class="cands">${m.candidates.map((step, i) => `${i + 1}語目: ${step.map(([w, s]) => `${esc(w)}(${s})`).join("  ") || "—"}`).join("<br>")}</div>` : "";
  return `<div class="msg ai${silent ? " silent" : ""}${m.kind === "thought" ? " thought" : ""}">
    <div class="meta"><span class="emo-dot" style="background:${col}"></span>${esc(S.profile.name || "")}・${esc(m.emotion || "")}　${hhmm(m.t)} ${kindTag}</div>
    <div class="bubble">${silent ? "……" : esc(m.text)}</div>
    ${m.hint ? `<div class="hint">${esc(m.hint)}</div>` : ""}${m.thinking && m.thinking.length ? `<div class="hint">そのとき考えていたこと：${m.thinking.map(esc).join("・")}</div>` : ""}${cands}
  </div>`;
}

$("#say-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = $("#say-input");
  const text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  $("#say-btn").disabled = true;
  hideTeach();
  try {
    const m = await api("/api/say", { text });
    if (m.id) onMessage(m);
  } catch (err) { toast(err.message); }
  $("#say-btn").disabled = false;
  inp.focus();
});

$("#reply-tools").addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const act = b.dataset.act;
  if (act === "good" || act === "bad") {
    toast((await api("/api/feedback", { good: act === "good" })).message);
    if (act === "bad") openTeach();
  } else if (act === "teach") openTeach();
  else if (act === "cands") { S.showCands = !S.showCands; renderChat(); }
});

function openTeach() {
  const prevUser = [...S.messages].reverse().find((m) => m.role === "user");
  $("#teach-label").textContent = prevUser && S.lastAi && S.lastAi.kind === "reply" ? `「${prevUser.text}」には` : "自分から話すときに";
  $("#teach-row").hidden = false;
  $("#teach-input").focus();
}
function hideTeach() { $("#teach-row").hidden = true; $("#teach-input").value = ""; }
$("#teach-cancel").onclick = hideTeach;
$("#teach-row").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#teach-input").value.trim();
  if (!text) return;
  toast((await api("/api/teach", { text })).message);
  hideTeach();
});

$("#btn-initiate").onclick = async () => {
  const m = await api("/api/initiate", {});
  if (m.id) onMessage(m); else toast(m.message);
};

/* ===== 気分の円環 ===== */
function drawCircumplex() {
  const c = $("#circumplex");
  if (!c.clientWidth) return;
  const { ctx, w, h } = fit(c);
  ctx.clearRect(0, 0, w, h);
  const X = (v) => ((v + 1) / 2) * w, Y = (a) => h - a * h;
  ctx.strokeStyle = "#e4e7eb";
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  ctx.beginPath();
  ctx.moveTo(X(-0.25), 0); ctx.lineTo(X(-0.25), h);
  ctx.moveTo(X(0.25), 0); ctx.lineTo(X(0.25), h);
  ctx.moveTo(0, Y(0.5)); ctx.lineTo(X(-0.25), Y(0.5));
  ctx.moveTo(X(0.25), Y(0.5)); ctx.lineTo(w, Y(0.5));
  ctx.moveTo(X(-0.25), Y(0.6)); ctx.lineTo(X(0.25), Y(0.6));
  ctx.stroke();
  ctx.font = "11px " + getComputedStyle(document.body).fontFamily;
  ctx.fillStyle = "#a3aab3";
  ctx.textAlign = "center";
  const lab = [["不機嫌", -0.62, 0.78], ["悲しい", -0.62, 0.22], ["そわそわ", 0, 0.82], ["ふつう", 0, 0.28], ["嬉しい", 0.62, 0.78], ["穏やか", 0.62, 0.22]];
  lab.forEach(([t, v, a]) => ctx.fillText(t, X(v), Y(a)));
  const tr = S.trail;
  for (let i = 1; i < tr.length; i++) {
    ctx.strokeStyle = `rgba(47,95,208,${(i / tr.length) * 0.5})`;
    ctx.beginPath();
    ctx.moveTo(X(tr[i - 1][0]), Y(tr[i - 1][1]));
    ctx.lineTo(X(tr[i][0]), Y(tr[i][1]));
    ctx.stroke();
  }
  if (tr.length) {
    const [v, a] = tr[tr.length - 1];
    const emo = S.state && S.state.affect.emotion;
    ctx.fillStyle = EMO_COLOR[emo] || "#2f5fd0";
    ctx.beginPath(); ctx.arc(X(v), Y(a), 5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
  }
}

/* ===== 考える回路 ===== */
function onFrame(f) {
  S.frames.push(f);
  if (S.frames.length > 600) S.frames.shift();
  renderTopic(f);
  if (S.view === "brain") renderTiles(f);
}

function renderWM(f) {
  const wm = f.wm || [];
  const html = wm.length ? wm.map(([w, st]) => `<span class="wmchip">${esc(w)}<i style="width:${Math.round(st * 22)}px"></i></span>`).join("") : `<span class="muted">なし</span>`;
  $("#wm").innerHTML = html;
  $("#wm-brain").innerHTML = wm.length ? `<span class="wm-label">覚えている話題</span> ${html}` : "";
}

function renderTopic(f) {
  renderWM(f);
  const el = $("#topic");
  if (!f.top.length) { el.innerHTML = `<span class="muted">静かです</span>`; return; }
  const mx = Math.max(...f.top.map((x) => x[1]), 1);
  el.innerHTML = f.top.slice(0, 6).map(([w, hz]) =>
    `<span class="concept">${esc(w)}<span class="heat"><i style="width:${Math.round((hz / mx) * 100)}%"></i></span></span>`).join("");
}

function renderThoughtLists() {
  const recent = S.thoughts.slice(-6).reverse();
  $("#thought-mini").innerHTML = recent.length
    ? recent.map((u) => `<div class="thought-row"><time>${hhmmss(u.t)}</time><span>${u.words.map(esc).join("　")}</span></div>`).join("")
    : `<div class="muted" style="font-size:12px">まだ考えがまとまっていません</div>`;
  const all = S.thoughts.slice(-120).reverse();
  $("#thought-full").innerHTML = all.length
    ? all.map((u) => `<div class="thought-row"><time>${hhmmss(u.t)}</time><span>${u.words.map(esc).join("　")}</span></div>`).join("")
    : `<div class="muted">まだありません</div>`;
}

function renderTiles(f) {
  const p = S.profile.neurons || {};
  const tiles = [
    ["皮質の平均発火率", f.c_rate.toFixed(1), "Hz"],
    ["考えの舞台の平均発火率", f.g_rate.toFixed(1), "Hz"],
    ["実時間に対する速さ", Math.round(f.speed * 100), "%"],
    ["考える回路のニューロン", (p.thinker || 0).toLocaleString(), `個・${p.concepts || 0}概念`],
  ];
  $("#tiles").innerHTML = tiles.map(([k, v, u]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}<small>${u}</small></div></div>`).join("");
}

function drawStream() {
  const c = $("#stream");
  if (!c.clientWidth) return;
  const { ctx, w, h } = fit(c);
  ctx.clearRect(0, 0, w, h);
  const F = S.frames, nodes = S.graph.nodes;
  if (!F.length || !nodes.length) { emptyText(ctx, w, h, "考える回路を準備しています"); return; }
  const m = nodes.length;
  const first = new Array(m).fill(-1), total = new Array(m).fill(0);
  F.forEach((f, t) => f.stage.forEach((hz, i) => { if (hz >= 40) { total[i] += hz; if (first[i] < 0) first[i] = t; } }));
  let rows = [...Array(m).keys()].filter((i) => total[i] > 0).sort((a, b) => total[b] - total[a]).slice(0, 18);
  rows.sort((a, b) => first[a] - first[b]);
  if (!rows.length) { emptyText(ctx, w, h, "まだ何も燃えていません"); return; }
  const left = 84, top = 6, bottom = 20;
  const rh = Math.min(22, (h - top - bottom) / rows.length);
  const cw = (w - left - 8) / 600;
  const x0 = left + (600 - F.length) * cw;
  ctx.font = "12px " + getComputedStyle(document.body).fontFamily;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  rows.forEach((ci, r) => {
    const y = top + r * rh;
    ctx.fillStyle = "#f5f6f8";
    ctx.fillRect(left, y + 1, w - left - 8, rh - 2);
    const wmNow = new Set((F[F.length - 1].wm || []).map((x) => x[0]));
    ctx.fillStyle = wmNow.has(nodes[ci]) ? "#2f5fd0" : "#555d68";
    ctx.fillText(nodes[ci], left - 8, y + rh / 2);
    for (let t = 0; t < F.length; t++) {
      const hz = F[t].stage[ci];
      if (hz < 8) continue;
      const a = Math.min(1, hz / 110);
      ctx.fillStyle = `rgba(224,117,45,${0.15 + 0.85 * a})`;
      ctx.fillRect(x0 + t * cw, y + 2, Math.ceil(cw), rh - 4);
    }
  });
  ctx.fillStyle = "#8b939d"; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  for (let s = 0; s <= 60; s += 10) {
    const x = left + (s / 60) * (w - left - 8);
    ctx.textAlign = s === 0 ? "left" : s === 60 ? "right" : "center";
    ctx.fillText(s === 60 ? "いま" : `${60 - s}秒前`, x, h - 4);
  }
}

function drawRaster() {
  const c = $("#raster");
  if (!c.clientWidth) return;
  const { ctx, w, h } = fit(c);
  ctx.clearRect(0, 0, w, h);
  const F = S.frames.slice(-30), nodes = S.graph.nodes;
  if (!F.length || !nodes.length) { emptyText(ctx, w, h, "考える回路を準備しています"); return; }
  const m = nodes.length, left = 70, bottom = 18;
  const rh = (h - bottom) / m, span = 30 * 100, cw = (w - left - 6) / span;
  const topic = new Set(F[F.length - 1].topic);
  topic.forEach((wd) => {
    const i = nodes.indexOf(wd);
    if (i < 0) return;
    ctx.fillStyle = "#fdf1e8";
    ctx.fillRect(left, i * rh, w - left - 6, Math.max(rh, 2));
  });
  F.forEach((f, k) => {
    const base = (30 - F.length + k) * 100;
    f.raster.forEach(([ms, rows]) => {
      const x = left + (base + ms) * cw;
      rows.forEach((r) => {
        ctx.fillStyle = topic.has(nodes[r]) ? "#d9672b" : "#1c1f24";
        ctx.fillRect(x, r * rh, Math.max(1, cw * 1.2), Math.max(1.2, rh * 0.8));
      });
    });
  });
  ctx.font = "11px " + getComputedStyle(document.body).fontFamily;
  ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillStyle = "#d9672b";
  topic.forEach((wd) => { const i = nodes.indexOf(wd); if (i >= 0) ctx.fillText(wd, left - 6, i * rh + rh / 2); });
  ctx.fillStyle = "#8b939d"; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  ["3秒前", "2秒前", "1秒前", "いま"].forEach((t, i) => { ctx.textAlign = i === 0 ? "left" : i === 3 ? "right" : "center"; ctx.fillText(t, left + (i / 3) * (w - left - 6), h - 3); });
}

function setGraph(g) {
  S.graph = g;
  S.layout = null;
}

function layoutGraph() {
  const g = S.graph, n = g.nodes.length;
  if (!n) return null;
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const P = g.nodes.map(() => [rnd() - 0.5, rnd() - 0.5]);
  const deg = new Array(n).fill(0);
  g.edges.forEach(([i, j]) => { deg[i]++; deg[j]++; });
  for (let it = 0; it < 350; it++) {
    const F = P.map(() => [0, 0]);
    const k = 0.09, cool = 1 - it / 350;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      let dx = P[i][0] - P[j][0], dy = P[i][1] - P[j][1];
      const d2 = dx * dx + dy * dy + 1e-4, f = (k * k) / d2;
      F[i][0] += dx * f; F[i][1] += dy * f; F[j][0] -= dx * f; F[j][1] -= dy * f;
    }
    g.edges.forEach(([i, j]) => {
      const dx = P[i][0] - P[j][0], dy = P[i][1] - P[j][1];
      const d = Math.sqrt(dx * dx + dy * dy) + 1e-4, f = (d * d) / k * 0.6;
      F[i][0] -= (dx / d) * f; F[i][1] -= (dy / d) * f; F[j][0] += (dx / d) * f; F[j][1] += (dy / d) * f;
    });
    for (let i = 0; i < n; i++) {
      F[i][0] -= P[i][0] * 0.08; F[i][1] -= P[i][1] * 0.08;
      const fl = Math.hypot(F[i][0], F[i][1]) + 1e-9, step = Math.min(fl, 0.03 * cool + 0.002);
      P[i][0] += (F[i][0] / fl) * step; P[i][1] += (F[i][1] / fl) * step;
    }
  }
  const xs = P.map((p) => p[0]), ys = P.map((p) => p[1]);
  const mnx = Math.min(...xs), mxx = Math.max(...xs), mny = Math.min(...ys), mxy = Math.max(...ys);
  return { pos: P.map(([x, y]) => [(x - mnx) / (mxx - mnx || 1), (y - mny) / (mxy - mny || 1)]), deg };
}

function drawGraph() {
  const c = $("#graph");
  if (!c.clientWidth) return;
  const { ctx, w, h } = fit(c);
  ctx.clearRect(0, 0, w, h);
  const g = S.graph;
  if (!g.nodes.length) { emptyText(ctx, w, h, "連想を育てています"); return; }
  if (!S.layout) S.layout = layoutGraph();
  const { pos, deg } = S.layout, pad = 30;
  const X = (i) => pad + pos[i][0] * (w - pad * 2), Y = (i) => pad + pos[i][1] * (h - pad * 2);
  const f = S.frames[S.frames.length - 1];
  const hz = f ? f.stage : new Array(g.nodes.length).fill(0);
  const maxW = Math.max(...g.edges.map((e) => e[2]), 1e-6);
  g.edges.forEach(([i, j, wt]) => {
    const hot = hz[i] >= 40 && hz[j] >= 40;
    ctx.strokeStyle = hot ? "rgba(217,103,43,.75)" : `rgba(120,130,145,${0.08 + 0.25 * (wt / maxW)})`;
    ctx.lineWidth = hot ? 2 : 1;
    ctx.beginPath(); ctx.moveTo(X(i), Y(i)); ctx.lineTo(X(j), Y(j)); ctx.stroke();
  });
  const font = getComputedStyle(document.body).fontFamily;
  g.nodes.forEach((name, i) => {
    const a = Math.min(1, hz[i] / 100), r = 2.5 + Math.min(4, deg[i] * 0.4) + a * 5;
    if (a > 0.3) {
      ctx.fillStyle = `rgba(224,117,45,${0.18 * a})`;
      ctx.beginPath(); ctx.arc(X(i), Y(i), r + 9, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = a > 0.3 ? "#d9672b" : "#9aa3ad";
    ctx.beginPath(); ctx.arc(X(i), Y(i), r, 0, Math.PI * 2); ctx.fill();
    if (a > 0.3 || deg[i] >= 6) {
      ctx.font = (a > 0.3 ? "600 12px " : "11px ") + font;
      ctx.fillStyle = a > 0.3 ? "#1c1f24" : "#6b7280";
      ctx.textAlign = "center";
      ctx.fillText(name, X(i), Y(i) - r - 4);
    }
  });
}

function emptyText(ctx, w, h, t) {
  ctx.fillStyle = "#8b939d";
  ctx.font = "13px " + getComputedStyle(document.body).fontFamily;
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(t, w / 2, h / 2);
  ctx.textBaseline = "alphabetic";
}

/* ===== 記録 ===== */
const HIST = [["快", "valence", "#2f5fd0"], ["覚醒", "arousal", "#d9672b"], ["寂しさ", "loneliness", "#7a5bb5"], ["元気", "energy", "#3f9a6e"], ["話しかけたい", "urge", "#9aa3ad"]];
$("#hist-legend").innerHTML = HIST.map(([k, , c]) => `<span><i style="background:${c}"></i>${k}</span>`).join("");

function drawHistory() {
  const c = $("#history");
  if (!c.clientWidth) return;
  const { ctx, w, h } = fit(c);
  ctx.clearRect(0, 0, w, h);
  const D = S.moodHist;
  if (D.length < 2) { emptyText(ctx, w, h, "記録がたまるまで少し待ってください"); return; }
  const left = 34, right = 8, top = 8, bottom = 22;
  const t0 = D[0].time, t1 = D[D.length - 1].time;
  const X = (t) => left + ((t - t0) / (t1 - t0 || 1)) * (w - left - right);
  const Y = (v) => top + (1 - (v + 1) / 2) * (h - top - bottom);
  const font = getComputedStyle(document.body).fontFamily;
  ctx.font = "11px " + font; ctx.fillStyle = "#8b939d"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  [-1, -0.5, 0, 0.5, 1].forEach((v) => {
    ctx.strokeStyle = v === 0 ? "#cdd3da" : "#eef0f3";
    ctx.beginPath(); ctx.moveTo(left, Y(v)); ctx.lineTo(w - right, Y(v)); ctx.stroke();
    ctx.fillText(v.toFixed(1), left - 6, Y(v));
  });
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  for (let i = 0; i <= 4; i++) { const t = t0 + ((t1 - t0) * i) / 4; ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center"; ctx.fillText(hhmm(t), X(t), h - 4); }
  HIST.forEach(([, key, col]) => {
    ctx.strokeStyle = col; ctx.lineWidth = key === "valence" ? 2 : 1.4;
    ctx.beginPath();
    D.forEach((d, i) => { const v = d[key] ?? 0; i ? ctx.lineTo(X(d.time), Y(v)) : ctx.moveTo(X(d.time), Y(v)); });
    ctx.stroke();
  });
}

function renderTimeline() {
  const ev = S.events.filter((e) => e.kind !== "heard_concepts").slice(-150).reverse();
  $("#timeline").innerHTML = ev.length
    ? ev.map((e) => `<div class="tl-row"><time>${hhmm(e.t)}</time><span class="k">${EVENT_LABEL[e.kind] || e.kind}</span><span>${esc(e.text)}</span></div>`).join("")
    : `<div class="muted">まだ出来事はありません</div>`;
  requestAnimationFrame(drawHistory);
}

/* ===== 育てる ===== */
function renderFiles() {
  $("#file-select").innerHTML = S.files.map((f) => `<option value="${esc(f.name)}">${esc(f.name)}（${f.pairs}組）</option>`).join("");
}
$("#btn-read").onclick = async () => {
  toast((await api("/api/read", { file: $("#file-select").value, reps: +$("#file-reps").value || 5 })).message);
};
$("#btn-sleep").onclick = async () => toast((await api("/api/sleep", {})).message);
$("#exp-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const t = $("#exp-input").value.trim();
  if (!t) return;
  toast((await api("/api/experience", { text: t })).message);
  $("#exp-input").value = "";
  loadExperiences();
});
async function loadExperiences() {
  const d = await api("/api/experiences");
  $("#exp-count").textContent = d.lines.length;
  $("#exp-lines").innerHTML = d.lines.map(esc).join("<br>");
}
$("#assoc-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const w = $("#assoc-input").value.trim();
  if (!w) return;
  const d = await api("/api/assoc?word=" + encodeURIComponent(w));
  const chips = (lst) => lst && lst.length ? lst.map(([x, v]) => `<span class="wchip">${esc(x)}<b>${(+v).toFixed(1)}</b></span>`).join("") : `<span class="muted">なし</span>`;
  $("#assoc-out").innerHTML = `<dl class="assoc-grid">
    <dt>次に来やすい</dt><dd>${chips(d.next)}</dd>
    <dt>その話題で出やすい</dt><dd>${chips(d.context)}</dd>
    <dt>考える回路での連想</dt><dd>${d.thinker ? chips(d.thinker) : `<span class="muted">概念にない言葉です</span>`}</dd>
    <dt>好き嫌い</dt><dd>${d.valence == null ? `<span class="muted">まだない</span>` : (d.valence > 0 ? "+" : "") + d.valence.toFixed(2)}</dd>
  </dl>`;
});

/* ===== プロフィール ===== */
function renderProfile() {
  const p = S.profile;
  if (!p.temperament) return;
  const t = p.temperament;
  const traits = [["社交性", t.sociability, t.words[0]], ["感受性", t.sensitivity, t.words[1]], ["好奇心", t.curiosity, t.words[2]], ["楽観性", t.optimism, t.words[3]]];
  $("#temper").innerHTML = traits.map(([k, v, wd]) =>
    `<div class="trait"><span>${k}</span><span class="track"><i style="left:${v * 100}%"></i></span><span class="w">${esc(wd)}（${v.toFixed(2)}）</span></div>`).join("");
  const s = p.stats;
  $("#growth").innerHTML = [
    ["生まれた日", p.born], ["覚えた言葉", `${p.vocab} 語`], ["覚えた会話", `${p.episodes} 組`],
    ["聞いた文", `${s.heard} 回（教わった分を含む）`], ["教わった", `${s.taught} 回（ファイルを含む）`], ["ほめられた", `${s.praised} 回`], ["叱られた", `${s.scolded} 回`],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");
  const chips = (l) => l.length ? l.map((x) => `<span class="wchip">${esc(x)}</span>`).join("") : `<span class="muted">まだない</span>`;
  $("#likes").innerHTML = `<dl class="assoc-grid" style="margin-top:0"><dt>好きな言葉</dt><dd>${chips(p.likes)}</dd><dt>苦手な言葉</dt><dd>${chips(p.dislikes)}</dd></dl>
    <p class="desc" style="margin:10px 0 0">ほめられた・叱られたときに関わっていた言葉に、快・不快が結びつきます。</p>`;
  const n = p.neurons;
  $("#sizes").innerHTML = [
    ["ことばの回路", `LIF ${n.language.toLocaleString()} 個`], ["考える回路", `LIF ${n.thinker.toLocaleString()} 個`],
    ["概念", `${n.concepts} 個`], ["結合（ことば）", `${p.synapses.toLocaleString()} 本`],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

/* ===== 設定 ===== */
const SETTINGS = [
  ["spontaneous", "自分から話しかける", "寂しさ・退屈・好奇心が高まると、向こうから話しかけてきます。"],
  ["voice_thoughts", "考えていたことを口に出す", "話しかけるとき、考えの舞台で燃えている話題をそのまま言うことがあります（二語文の段階）。"],
  ["hear_to_think", "聞いた言葉で考えを動かす", "話しかけた文に知っている概念があれば、その概念を考えの舞台に入れます。聞いた概念は燃えやすくなりますが、話題は長くは続きません。"],
  ["working_memory", "聞いた話題を覚えておく", "聞いた概念を数秒間作業記憶に残し、その連想に近い概念を考えの舞台に上がりやすくします。話題に沿って考え続けやすくなります。"],
  ["thought_to_speech", "考えていることを返事に生かす", "返事を作るとき、考えの舞台で燃えている概念の言葉を選びやすくします。「何考えてるの?」と聞くと、そのとき考えていることで答えます。"],
  ["mood_to_think", "気分で考えのゆらぎを変える", "覚醒が高いほど、考えの舞台のゆらぎを少し強めます（仮説）。"],
];
function renderSettings() {
  const st = (S.state && S.state.settings) || {};
  $("#settings").innerHTML = SETTINGS.map(([k, t, d]) => `<div class="set-row"><div><div class="t">${t}</div><div class="d">${d}</div></div>
    <label class="switch"><input type="checkbox" data-key="${k}" ${st[k] ? "checked" : ""}><span></span></label></div>`).join("");
}
$("#settings").addEventListener("change", async (e) => {
  const k = e.target.dataset.key;
  if (!k) return;
  const s = await api("/api/settings", { [k]: e.target.checked });
  if (S.state) S.state.settings = s;
});
$("#btn-rebuild").onclick = async () => toast((await api("/api/rebuild", {})).message);
$("#btn-sentences").onclick = async () => toast((await api("/api/sentences", {})).message);
$("#reset-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const d = await api("/api/reset", { confirm: $("#reset-input").value.trim() });
    $("#reset-input").value = "";
    apply(d);
    toast("生まれ直しました");
    show("chat");
  } catch (err) { toast(err.message); }
});

/* ===== 声 =====
   ブラウザに入っている「このパソコンの声」（localService）を使う。なければ macOS の say をサーバー経由で使う。
   気分 → 声：覚醒が高いほど速く、快いほど少し高く（仮説の設計）。 */
const Voice = {
  on: localStorage.getItem("voice_on") === "1",
  choice: localStorage.getItem("voice_choice") || "",
  voices: [],
  hasSay: false,
  async init() {
    try { this.hasSay = !!(await api("/api/voice")).say; } catch (e) { this.hasSay = false; }
    const load = () => {
      this.voices = ("speechSynthesis" in window ? speechSynthesis.getVoices() : [])
        .filter((v) => v.lang && v.lang.startsWith("ja") && v.localService);
      this.render();
    };
    load();
    if ("speechSynthesis" in window) speechSynthesis.onvoiceschanged = load;
  },
  options() {
    const o = this.voices.map((v) => ({ id: "web:" + v.name, label: v.name }));
    if (this.hasSay) o.push({ id: "say", label: "macOS の say" });
    return o;
  },
  render() {
    const o = this.options();
    if (!o.find((x) => x.id === this.choice)) this.choice = o.length ? o[0].id : "";
    $("#voice-select").innerHTML = o.map((x) => `<option value="${esc(x.id)}" ${x.id === this.choice ? "selected" : ""}>${esc(x.label)}</option>`).join("");
    $("#voice-select").disabled = !o.length;
    $("#voice-on").checked = this.on && !!o.length;
    $("#voice-on").disabled = !o.length;
    $("#voice-status").textContent = o.length ? "返事と、自分から話しかけた言葉を読み上げます"
      : "このパソコンに日本語の声が見つかりません（Mac では システム設定 → アクセシビリティ → 読み上げコンテンツ で追加できます）";
  },
  prosody(a) {
    const ar = a ? a.arousal : 0.4, va = a ? a.valence : 0;
    return { rate: 0.85 + 0.4 * ar, pitch: 1 + 0.25 * va };
  },
  say(text, affect, force) {
    if (!(this.on || force) || !this.choice) return;
    const t = text.replace(/[.…]{2,}/g, "、").replace(/^、+/, "");
    const p = this.prosody(affect);
    if (this.choice === "say") { api("/api/speak", { text: t, rate: p.rate }).catch(() => {}); return; }
    const v = this.voices.find((x) => "web:" + x.name === this.choice);
    if (!v) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(t);
    u.voice = v; u.lang = v.lang; u.rate = p.rate; u.pitch = p.pitch;
    speechSynthesis.speak(u);
  },
};
$("#voice-on").addEventListener("change", (e) => { Voice.on = e.target.checked; localStorage.setItem("voice_on", Voice.on ? "1" : "0"); });
$("#voice-select").addEventListener("change", (e) => { Voice.choice = e.target.value; localStorage.setItem("voice_choice", Voice.choice); });
$("#voice-test").onclick = () => Voice.say("こんにちは。わたしの声、聞こえる?", S.state && S.state.affect, true);
Voice.init();

/* ===== 描画ループ ===== */
let lastDraw = 0;
function draw(ts) {
  if (ts - lastDraw > 180 || !ts) {
    lastDraw = ts || 0;
    if (S.view === "brain") { drawStream(); drawRaster(); drawGraph(); }
    if (S.view === "chat") drawCircumplex();
  }
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
window.addEventListener("resize", () => { lastDraw = 0; drawHistory(); });

boot().catch((e) => { document.body.innerHTML = `<p style="padding:40px">起動できませんでした：${esc(e.message)}</p>`; });
