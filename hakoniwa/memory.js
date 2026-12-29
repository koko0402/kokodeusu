// シェエが出来事を覚える場面。体の動きは筋書き、発火と答えは脳の計算の記録（memory-data.js）
(() => {
const T = THREE, D = window.HAKONIWA_MEMORY, $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), lerp = (a, b, f) => a + (b - a) * f, ease = (f) => f * f * (3 - 2 * f);
const NAME = ["ノヴァ", "ニア", "シェエ", "ネオ"], SHE = 2;
const ITEM = { book: "本", bread: "パン", cup: "コップ" };
const EVC = ["#2a6fd0", "#d9722b", "#2f9a6a"];            // 出来事1〜3に選ばれた細胞の色
const fatal = (m) => { $("fatal").hidden = false; $("fatal").textContent = m; };
if (!D) { fatal("memory-data.js が読み込めませんでした。"); return; }

const canvas = $("view"), stage = $("stage");
let renderer;
try { renderer = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true }); }
catch (e) { fatal("このブラウザでは3D表示が使えません。"); return; }
renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
const scene = new T.Scene(), camera = new T.PerspectiveCamera(30, 1, 0.5, 220), world = HK.buildWorld(scene);
world.setTime(15.2, false);
const who = HK.COLORS.map((c, k) => new HK.Avatar(k, c, scene));

// ---- 立ち位置 ----
const HOME = [[7.8, 10.2], [12.4, 10.2], [6.1, 11.6], [10.1, 9.7]];
const faceTo = (a, b) => Math.atan2(b[0] - a[0], b[1] - a[1]);
const near = (from, to, d = 1.15) => { const dx = from[0] - to[0], dz = from[1] - to[1], l = Math.hypot(dx, dz); return [to[0] + dx / l * d, to[1] + dz / l * d]; };

// ---- 筋書き：区切りを順に並べる ----
const SEGS = []; let END = 0;
const seg = (o) => { o.t0 = END; END += o.d; SEGS.push(o); return o; };
seg({ kind: "intro", d: 3.2 });
const evOf = []; let nAsk = 0;
D.steps.forEach((s, i) => {
  if (s.kind === "listen") {
    const g = s.giver, r = s.receiver, to = near(HOME[g], HOME[r]), dist = Math.hypot(to[0] - HOME[g][0], to[1] - HOME[g][1]);
    const e = evOf.length; evOf.push(i);
    seg({ kind: "walk", step: i, ev: e, d: dist / 1.35 + 0.6, from: HOME[g], to });
    seg({ kind: "give", step: i, ev: e, d: 2.2, at: to });
    seg({ kind: "learn", step: i, ev: e, d: s.bins.length * 0.1 + 0.6, at: to });
    seg({ kind: "back", step: i, ev: e, d: dist / 1.35 + 0.6, from: to, to: HOME[g] });
  } else {
    if (!nAsk++) seg({ kind: "later", d: 2.6 });
    seg({ kind: "ask", step: i, d: 2.4 });
    seg({ kind: "recall", step: i, d: s.bins.length * 0.1 + 0.6 });
    seg({ kind: "speak", step: i, d: s.said.length * 0.38 + 0.6 });
    seg({ kind: "answer", step: i, d: 2.6 });
  }
});
seg({ kind: "end", d: 5 });

// 出来事ごとに選ばれた細胞（覚えるときに発火した出来事の細胞）
const owner = new Int8Array(D.n_event).fill(-1);
evOf.forEach((i, e) => D.steps[i].bins.forEach((b) => b[1].forEach((c) => { if (owner[c] < 0) owner[c] = e; })));

// ---- 体の動き（時刻から決まるので、戻しても同じ姿になる） ----
const pose = (t) => {
  const P = who.map((A, k) => ({ x: HOME[k][0], z: HOME[k][1], yaw: faceTo(HOME[k], [9.4, 15]), v: 0, dist: 0, gesture: "none", item: null, talk: 0, nod: 0, look: null, bubble: null, think: false }));
  P[SHE].yaw = faceTo(HOME[SHE], HOME[3]);
  const cur = SEGS.find((s) => t >= s.t0 && t < s.t0 + s.d) || SEGS[SEGS.length - 1], f = clamp((t - cur.t0) / cur.d, 0, 1);
  const st = cur.step != null ? D.steps[cur.step] : null;
  if (st && st.kind === "listen") {
    const g = st.giver, r = st.receiver, it = ITEM[st.item];
    P[SHE].look = g; P[r].look = g;
    if (cur.kind === "walk" || cur.kind === "back") {
      const w = clamp((t - cur.t0 - 0.3) / (cur.d - 0.6), 0, 1), e = ease(w), L = Math.hypot(cur.to[0] - cur.from[0], cur.to[1] - cur.from[1]);
      // 間にいる人をよけて、手前へふくらむ道を歩く
      const A0 = cur.from, A1 = cur.to, C = [(A0[0] + A1[0]) / 2, (A0[1] + A1[1]) / 2 + L * 0.28], u = 1 - e;
      P[g].x = u * u * A0[0] + 2 * u * e * C[0] + e * e * A1[0]; P[g].z = u * u * A0[1] + 2 * u * e * C[1] + e * e * A1[1];
      const tx = u * (C[0] - A0[0]) + e * (A1[0] - C[0]), tz = u * (C[1] - A0[1]) + e * (A1[1] - C[1]);
      P[g].yaw = w > 0 && w < 1 ? Math.atan2(tx, tz) : w <= 0 ? faceTo(A0, C) : cur.kind === "back" ? faceTo(HOME[g], [9.4, 15]) : faceTo(cur.to, HOME[r]);
      P[g].v = w > 0 && w < 1 ? L * 1.15 * 6 * w * (1 - w) / (cur.d - 0.6) : 0; P[g].dist = L * 1.15 * e;
      if (cur.kind === "back") { P[r].item = st.item; P[r].gesture = "pet"; P[SHE].look = r; P[r].look = SHE; }
      else P[SHE].look = g;
    } else {
      P[g].x = cur.at[0]; P[g].z = cur.at[1]; P[g].yaw = faceTo(cur.at, HOME[r]); P[r].yaw = faceTo(HOME[r], cur.at); P[r].look = g;
      if (cur.kind === "give") {
        const own = f < 0.55 ? g : r; P[own].item = st.item; P[own].gesture = "pet";
        if (f < 0.55) { P[g].bubble = { text: `はい、${it}。`, sub: `${NAME[r]}へ` }; P[g].talk = 1; }
        else { P[r].bubble = { text: "ありがとう！" }; P[r].talk = 1; P[r].nod = 1; }
        P[SHE].look = r;
      } else { P[r].item = st.item; P[r].gesture = "pet"; P[SHE].think = true; P[SHE].bubble = { text: "…", think: true }; P[SHE].look = r; }
    }
  } else if (st) {
    const a = st.asker; P[a].yaw = faceTo(HOME[a], HOME[SHE]); P[SHE].yaw = faceTo(HOME[SHE], HOME[a]); P[a].look = SHE; P[SHE].look = a;
    if (cur.kind === "ask") { P[a].bubble = { text: st.text }; P[a].talk = 1; }
    else if (cur.kind === "recall") { P[SHE].gesture = "think"; P[SHE].bubble = { text: "えっと…", think: true }; }
    else if (cur.kind === "speak") { const n = clamp(Math.floor((t - cur.t0 - 0.3) / 0.38) + 1, 1, st.said.length); P[SHE].bubble = { text: st.said.slice(0, n).join("") }; P[SHE].talk = 1; }
    else { P[SHE].bubble = { text: st.said.join(""), ok: st.answer === st.truth }; P[SHE].talk = f < 0.4 ? 1 : 0; P[a].nod = st.answer === st.truth ? 1 : 0; }
  } else if (cur.kind === "later") { for (const k of [0, 1, 3]) P[k].look = SHE; }
  return { P, cur, f };
};

// ---- カメラ ----
const cam = { x: 9.15, y: 1.0, z: 10.5, d: 13.5, az: 0.18, el: 0.7 };
let W = 1, Hh = 1, drag = null;
const placeCam = () => {
  const wide = Math.min(1, camera.aspect / 1.45), d = cam.d / wide;
  camera.position.set(cam.x + Math.sin(cam.az) * Math.cos(cam.el) * d, cam.y + Math.sin(cam.el) * d, cam.z + Math.cos(cam.az) * Math.cos(cam.el) * d);
  camera.lookAt(cam.x, cam.y, cam.z);
};
canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); drag = [e.clientX, e.clientY]; });
canvas.addEventListener("pointermove", (e) => { if (!drag) return; cam.az = clamp(cam.az - (e.clientX - drag[0]) * 0.005, -0.7, 1.1); cam.el = clamp(cam.el + (e.clientY - drag[1]) * 0.004, 0.25, 1.2); drag = [e.clientX, e.clientY]; });
for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => (drag = null));
canvas.addEventListener("wheel", (e) => { e.preventDefault(); cam.d = clamp(cam.d * Math.exp(e.deltaY * 0.0012), 8, 30); }, { passive: false });
const resize = () => { W = stage.clientWidth; Hh = stage.clientHeight; renderer.setPixelRatio(Math.min(2, devicePixelRatio)); renderer.setSize(W, Hh, false); camera.aspect = W / Hh; camera.updateProjectionMatrix(); };
new ResizeObserver(resize).observe(stage); resize();

// ---- 名札と吹き出し ----
const over = $("over"), tags = [], bubs = [];
who.forEach((A, k) => {
  const t = document.createElement("div"); t.className = "tag"; t.style.setProperty("--c", HK.CSS[k]); t.textContent = NAME[k]; over.appendChild(t); tags.push(t);
  const b = document.createElement("div"); b.className = "bubble"; b.style.setProperty("--c", HK.CSS[k]); b.hidden = true; b.innerHTML = "<p></p><i></i>"; over.appendChild(b); bubs.push(b);
});
const v3 = new T.Vector3();
const project = (A, up) => { A.head.getWorldPosition(v3); v3.y += up; v3.project(camera); return [(v3.x + 1) / 2 * W, (1 - v3.y) / 2 * Hh]; };
const overlay = (P) => {
  const boxes = [];
  who.forEach((A, k) => {
    const [x, y] = project(A, 0.62), t = tags[k];
    t.style.transform = `translate(${Math.round(x - t.offsetWidth / 2)}px,${Math.round(y - 12)}px)`;
    const b = bubs[k], o = P[k].bubble;
    if (!o) { b.hidden = true; return; }
    b.hidden = false; b.classList.toggle("think", !!o.think);
    b.firstChild.textContent = o.text; b.lastChild.textContent = o.sub || ""; b.lastChild.hidden = !o.sub;
    let bx = clamp(x - b.offsetWidth / 2, 6, W - b.offsetWidth - 6), by = y - 22 - b.offsetHeight;
    for (const q of boxes) if (bx < q[0] + q[2] && bx + b.offsetWidth > q[0] && by < q[1] + q[3] && by + b.offsetHeight > q[1]) by = q[1] - b.offsetHeight - 8;
    boxes.push([bx, by, b.offsetWidth, b.offsetHeight]);
    b.style.transform = `translate(${Math.round(bx)}px,${Math.round(Math.max(64, by))}px)`;
  });
};

// ---- 脳の画面 ----
const PC = 120, PR = D.n_pair / PC, EC = 60, ER = D.n_event / EC, CS = 4;
const cP = $("cPair"), cE = $("cEvent"); cP.width = PC * CS; cP.height = PR * CS; cE.width = EC * CS * 2; cE.height = ER * CS;
cP.style.aspectRatio = `${PC} / ${PR}`; cE.style.aspectRatio = `${EC * 2} / ${ER}`;
$("np").textContent = `${D.n_pair.toLocaleString()}個`; $("ne").textContent = `${D.n_event.toLocaleString()}個`;
const gP = cP.getContext("2d"), gE = cE.getContext("2d");
const SC = 200, cS = $("cSeq"), gS = cS.getContext("2d"); cS.width = SC * 3; cS.height = D.n_seq / SC * 3; cS.style.aspectRatio = `${SC} / ${D.n_seq / SC}`;
$("ns").textContent = `${D.n_seq.toLocaleString()}個`;
const wordsBox = $("words"), wbar = {};
D.words.forEach((w, i) => { const l = document.createElement("b"); l.textContent = w; l.style.fontWeight = 400; const s = document.createElement("span"); s.innerHTML = "<i></i>"; wordsBox.append(l, s); wbar[i] = [l, s.firstChild]; });
const label = (m) => m.replace("渡す＋まし", "渡し＋まし");
const drawBrain = (cur, t) => {
  gP.fillStyle = "#eef0f4"; gP.fillRect(0, 0, cP.width, cP.height);
  gE.fillStyle = "#eef0f4"; gE.fillRect(0, 0, cE.width, cE.height);
  // 選ばれた細胞は、薄くその出来事の色で塗っておく（覚えた跡）
  const learned = cur.kind === "intro" ? 0 : evOf.filter((i, e) => SEGS.some((s) => s.ev === e && s.kind === "learn" && t >= s.t0 + 0.3)).length;
  for (let c = 0; c < D.n_event; c++) if (owner[c] >= 0 && owner[c] < learned) { gE.fillStyle = EVC[owner[c]] + "40"; gE.fillRect((c % EC) * CS * 2, Math.floor(c / EC) * CS, CS * 2 - 1, CS - 1); }
  const live = cur.kind === "learn" || cur.kind === "recall";
  const st = cur.step != null ? D.steps[cur.step] : null;
  let bi = -1;
  if (live) bi = Math.floor((t - cur.t0 - 0.3) / 0.1);
  const sums = new Float32Array(D.words.length);
  if (st && (live || cur.kind === "answer" || cur.kind === "back")) {
    const M = st.marks, upto = Math.min(live ? bi : st.bins.length - 1, st.kind === "ask" ? M[M.length - 1][0] - 1 : 1e9);
    const from = st.kind === "ask" ? M[M.length - 3][0] : 0;   // 質問のときは、手がかりを読んだあと「役の語を思い出す」間の発火だけ数える
    for (let j = from; j <= Math.min(upto, st.bins.length - 1); j++) for (const [w, n] of st.bins[j][2]) sums[w] += n;
  }
  if (live && bi >= 0 && bi < st.bins.length) {
    for (let back = 2; back >= 0; back--) {
      const b = st.bins[bi - back]; if (!b) continue; const a = [1, 0.45, 0.2][back];
      gP.fillStyle = `rgba(28,36,51,${a})`; for (const c of b[0]) gP.fillRect((c % PC) * CS, Math.floor(c / PC) * CS, CS - 1, CS - 1);
      for (const c of b[1]) { gE.globalAlpha = a; gE.fillStyle = owner[c] >= 0 ? EVC[owner[c]] : "#1c2433"; gE.fillRect((c % EC) * CS * 2, Math.floor(c / EC) * CS, CS * 2 - 1, CS - 1); }
      gE.globalAlpha = 1;
    }
  }
  const mx = Math.max(1, ...sums);
  D.words.forEach((w, i) => { const [l, bar] = wbar[i]; bar.style.width = (sums[i] / mx * 100).toFixed(1) + "%"; const ans = st && st.kind === "ask" && (cur.kind === "answer" || cur.kind === "speak") && st.answer === w; bar.style.background = ans ? "var(--ok)" : "var(--act)"; l.style.fontWeight = ans ? 700 : 400; });
  // いま何をしているか
  let now = "";
  if (cur.kind === "intro") now = "シェエはまだ何も聞いていない。出来事の細胞には何も割り当てられていない。";
  else if (cur.kind === "later") now = "3つの出来事は、それぞれ別の細胞の組（色）として残っている。";
  else if (cur.kind === "end") now = `${asks.length}問中<b>${asks.filter((s) => s.answer === s.truth).length}問</b>を正しく答えた。同じ文を「言葉の集まり」として覚えた脳は${asks.filter((s) => s.bag === s.truth).length}問。`;
  else if (st && st.kind === "listen") {
    if (cur.kind === "learn" && bi >= 0) { const m = [...st.marks].reverse().find((x) => x[0] <= bi); now = m ? (m[1].includes("＋") ? `<b>${label(m[1])}</b> が同時に来た → 結びつきの細胞が発火` : `<b>${m[1]}</b>：発火した細胞どうしを STDP でつなぐ（1回だけ）`) : ""; }
    else if (cur.kind === "give" || cur.kind === "walk") now = `<b>${NAME[st.giver]}</b>が<b>${NAME[st.receiver]}</b>に${ITEM[st.item]}を渡すところを見ている`;
    else now = `出来事${evOf.indexOf(cur.step) + 1}として覚えた`;
  } else if (st) {
    if (cur.kind === "ask") now = `質問の手がかり：${st.open === "が" ? "「誰が」＝が の前の語を答える" : st.open === "に" ? "「誰に」＝に の前の語を答える" : "「何を」＝を の前の語を答える"}`;
    else if (cur.kind === "recall" && bi >= 0) { const m = [...st.marks].reverse().find((x) => x[0] <= bi); now = m ? (m[1].includes("＋") && !m[1].startsWith("「") ? `手がかり <b>${label(m[1])}</b> を入れる` : `<b>${m[1]}</b>`) : ""; }
    else if (cur.kind === "speak") { const n = clamp(Math.floor((t - cur.t0 - 0.3) / 0.38) + 1, 1, st.said.length); now = `語順の記憶から、次の語を1つずつ言う：<b>${st.said.slice(0, n).join(" → ")}</b>`; }
    else if (cur.kind === "answer") now = `思い出す間にいちばん多く発火した語は <b>${st.answer}</b>${st.answer === st.truth ? "（正解）" : `（正しくは ${st.truth}）`}`;
  }
  $("now").innerHTML = now;
  gS.fillStyle = "#eef0f4"; gS.fillRect(0, 0, cS.width, cS.height);
  if (st && st.kind === "ask" && cur.kind === "speak") {
    const n = clamp(Math.floor((t - cur.t0 - 0.3) / 0.38), 0, st.seq.length - 1);
    gS.fillStyle = HK.CSS[SHE]; for (const c of st.seq[n]) gS.fillRect((c % SC) * 3 - 2, Math.floor(c / SC) * 3 - 2, 6, 6);
  }
};

// ---- 答え合わせの表 ----
const asks = D.steps.filter((s) => s.kind === "ask");
const drawScore = (t) => {
  const done = SEGS.filter((s) => s.kind === "answer" && t >= s.t0 + 0.1).map((s) => D.steps[s.step]);
  $("score").hidden = !done.length; if (!done.length) return;
  const ok = (s, a) => (a === s.truth ? `<span class="ok">○ ${a}</span>` : `<span class="ng">× ${a || "なし"}</span>`);
  let h = `<h2>答え合わせ</h2><table><tr><th>質問</th><th>シェエ</th><th>言葉の集まりの脳</th></tr>`;
  for (const s of done) h += `<tr><td>${s.text}</td><td>${ok(s, s.answer)}</td><td>${ok(s, s.bag)}</td></tr>`;
  if (done.length === asks.length) h += `<tr><td><b>合計</b></td><td><b>${asks.filter((s) => s.answer === s.truth).length} / ${asks.length}</b></td><td><b>${asks.filter((s) => s.bag === s.truth).length} / ${asks.length}</b></td></tr>`;
  $("score").innerHTML = h + "</table>";
};

// ---- 上の字幕 ----
const cap = $("cap");
const caption = (cur) => {
  const st = cur.step != null ? D.steps[cur.step] : null; let a = "", b = "";
  if (cur.kind === "intro") { a = "公園で"; b = "シェエが3人のやりとりを見ている"; }
  else if (st && st.kind === "listen") { a = `出来事${evOf.indexOf(cur.step) + 1}（シェエが聞いた文）`; b = cur.kind === "walk" ? "…" : st.text; }
  else if (cur.kind === "later") { a = "しばらくして"; b = "みんながシェエに聞いてみる"; }
  else if (cur.kind === "end") { a = "結果"; b = `シェエ ${asks.filter((s) => s.answer === s.truth).length}/${asks.length}　言葉の集まりの脳 ${asks.filter((s) => s.bag === s.truth).length}/${asks.length}`; }
  else { cap.hidden = true; return; }
  cap.hidden = false; cap.firstChild.textContent = a; cap.lastChild.textContent = b;
};

// ---- 再生 ----
let t = 0, playing = !window.HK_TEST, last = performance.now(), speed = 1;
const seek = $("seek"); seek.max = END;
const setPlay = (p) => { playing = p; $("play").classList.toggle("on", p); $("play").setAttribute("aria-label", p ? "止める" : "再生する"); };
$("play").onclick = () => { if (!playing && t >= END - 0.05) t = 0; setPlay(!playing); };
$("speed").onchange = (e) => (speed = +e.target.value);
seek.oninput = () => { t = +seek.value; snap = true; };
let snap = true;
const frame = (dt) => {
  const { P, cur } = pose(t);
  who.forEach((A, k) => {
    const p = P[k];
    A.ext = { x: p.x, z: p.z, yaw: p.yaw, v: p.v, phase: p.dist / 0.8, rate: Math.max(0.6, p.v / 0.8) };
    A.gesture = p.gesture; A.item = p.item; A.talk = p.talk; A.nod = p.nod; A.look = p.look != null ? who[p.look].pos : null;
    A.update(snap ? 0.5 : dt, 0);
  });
  snap = false;
  placeCam(); renderer.render(scene, camera); overlay(P); drawBrain(cur, t); drawScore(t); caption(cur);
  if (document.activeElement !== seek || playing) seek.value = t;
  const i = SEGS.indexOf(cur);
  $("phase").textContent = { intro: "はじめ", walk: "見る", give: "見る", learn: "覚える", back: "見る", later: "しばらくして", ask: "聞かれる", recall: "思い出す", speak: "文で言う", answer: "答える", end: "結果" }[cur.kind] + `　${Math.floor(t)}秒 / ${Math.floor(END)}秒`;
};
const loop = (now) => {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (playing) { t += dt * speed; if (t >= END) { t = END - 0.01; setPlay(false); } }
  frame(dt); requestAnimationFrame(loop);
};
setPlay(playing); requestAnimationFrame(loop);
HK.memory = { seek: (x) => { t = x; snap = true; frame(0.016); }, SEGS, END, settle: (x, n = 30) => { t = x; for (let i = 0; i < n; i++) frame(0.033); } };
})();
