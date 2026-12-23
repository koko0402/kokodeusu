// 記録（data.js）を読み、1日の流れどおりに4体を動かす。
(() => {
"use strict";
const T = THREE, HK = window.HK, $ = (i) => document.getElementById(i), clamp = HK.clamp;
const DATA = window.HAKONIWA;
if (!DATA || !DATA.runs.length) { $("fatal").hidden = false; $("fatal").textContent = "data.js がありません。experiments/export_hakoniwa.py で記録を書き出してください。"; return; }
const N = 4, TURN = 6, HALF = Math.PI / 2;
const PHASES = [["朝", 0, 4, 6.5, 8], ["学校", 4, 28, 8.5, 15.5], ["放課後", 28, 40, 16, 18], ["家", 40, 45, 18.5, 20], ["夜", 45, 50, 20, 21.5]];
const phaseOf = (t) => PHASES.find((p) => t >= p[1] && t < p[2]) || PHASES[4];

// ---- 1日の時間割: ターン → 再生時間。場所を移る前には歩く時間をはさむ ----
const MOVE = { 4: 20, 28: 10, 40: 18, 45: 5 }, REF = 7, segs = [];
{ let at = 0; const push = (o, d) => { segs.push({ ...o, at, d }); at += d; };
  for (let t = 0; t < 50; t++) { if (MOVE[t]) push({ kind: "move", t }, MOVE[t]); push({ kind: "turn", t }, TURN); }
  for (let k = 0; k < N; k++) push({ kind: "think", t: 50, k }, REF + (k ? 0 : 5));
  push({ kind: "sleep", t: 50 }, 7); }
const DAYLEN = segs.at(-1).at + segs.at(-1).d;
const segAt = (s) => segs.findLast((g) => g.at <= s) || segs[0];
const clockAt = (s) => {
  const g = segAt(s), f = clamp((s - g.at) / g.d, 0, 1);
  const h = (t) => { const p = phaseOf(t); return p[3] + (t - p[1]) / (p[2] - p[1]) * (p[4] - p[3]); };
  if (g.kind === "turn") return h(g.t) + f * (phaseOf(g.t)[4] - phaseOf(g.t)[3]) / (phaseOf(g.t)[2] - phaseOf(g.t)[1]);
  if (g.kind === "move") return phaseOf(g.t - 1)[4] + f * (h(g.t) - phaseOf(g.t - 1)[4]);
  return 21.5 + 2 * (s - segs.find((x) => x.kind === "think").at) / (DAYLEN - segs.find((x) => x.kind === "think").at);
};

// ---- 舞台 ----
const stage = $("stage"), canvas = $("view");
let renderer;
try { renderer = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: !!window.HK_TEST }); }
catch (e) { $("fatal").hidden = false; $("fatal").textContent = "この端末のブラウザでは3D表示（WebGL）が使えません。Chrome か Safari の新しい版で開いてください。"; return; }
renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
const scene = new T.Scene(), camera = new T.PerspectiveCamera(30, 1, 0.5, 220), world = HK.buildWorld(scene);
const who = HK.COLORS.map((c, k) => new HK.Avatar(k, c, scene));

// ---- 出来事 → 居場所としぐさ ----
const SPOT = {
  window: [[-9.4, -8.3, Math.PI], [-8.0, -8.3, Math.PI], [-18.2, -4.1 + 0.05, -HALF], [-10.4, -7.6, Math.PI]],
  chat: [[9.6, -1.7, HALF], [11.4, -1.7, -HALF], [10.5, -2.6, 0], [10.5, -0.7, Math.PI]],
  lab: [0, 1, 2, 3].map((i) => [12.5 + i, -7.6, 0]),
  sofa: [[-17.95, -3.2, HALF], [-17.95, -1.7, HALF], [-15.2, -1.5, -2.2], [-15.0, -3.4, -1.2]],
  alone: [[-17.0, -5.2, 0.5], [-7.6, -0.2, -2.3], [-11.0, -0.1, 0.3], [-14.3, -0.2, 0.3]],
  classWindow: [[5.6, -8.2, Math.PI], [6.7, -8.2, Math.PI], [7.8, -8.2, Math.PI], [9.2, -8.2, Math.PI]],
  pet: [[-0.4, 6.8, 0.8], [0.8, 6.9, -0.9], [0.9, 8.0, -2.3], [-0.5, 8.0, 2.2]],
  flower: [[1.4, 10.35, 0.5], [2.5, 10.35, 0.2], [3.6, 10.35, -0.2], [4.9, 10.5, -0.7]],
  sky: [[-15.2, 8.4, 0.3], [-13.8, 7.6, 0.15], [-12.3, 8.5, -0.1], [-10.9, 7.7, -0.3]],
  bird: [[12.4, 11.2, -0.5], [13.6, 11.0, -0.4], [14.8, 11.4, -0.6], [6.2, 11.8, 0.4]],
  rain: [[4.0, 5.4, 0.2], [5.4, 5.6, -0.1], [12.8, 5.4, 0.2], [14.4, 5.5, -0.2]],
};
const at = (list, k, pose, gesture, label, item) => ({ x: list[k][0], z: list[k][1], yaw: list[k][2], pose, gesture, label, item });
const loop = (k, run, label, rain) => ({ loop: true, off: (run ? 0.09 : 0.25) * k, run, pose: "stand", gesture: rain ? "umbrella" : "none", label, item: rain ? "umbrella" : null });
const bedOf = (k) => { const b = world.beds[k]; return { x: b.x, z: b.z + 0.02, yaw: 0 }; };
const has = (w, ...a) => a.some((x) => w.includes(x));
const activity = (k, words, t, day) => {
  const w = words, ph = phaseOf(t)[0], rain = day.rain;
  const desk = (g, l, it) => at(world.desks, k, "sit", g, l, it), dine = (g, l, it) => at(world.dining, k, "sit", g, l, it), read = (l) => at(world.stools, k, "sit", "read", l, "book");
  if (t === 1) return dine("eat", "朝ごはん", "bread");
  if (t === 16) return desk("eat", "昼ごはん", "bread");
  if (t === 41) return dine("eat", "夕ごはん", "bread");
  if (ph === "朝") {
    if (has(w, "コーヒー")) return dine("eat", "コーヒーを飲む", "cup");
    if (has(w, "窓")) return at(SPOT.window, k, "stand", "stretch", "窓の光をあびる");
    const b = world.beds[k]; return { x: b.x + 0.95, z: b.z + 0.9, yaw: 0.2, pose: "stand", gesture: "stretch", label: "起きる" };
  }
  if (ph === "学校") {
    if (has(w, "成功")) return at(SPOT.lab, k, "stand", "cheer", "実験に成功");
    if (has(w, "失敗")) return at(SPOT.lab, k, "stand", "droop", "実験に失敗");
    if (has(w, "友達")) return at(SPOT.chat, k, "stand", "none", "友達と話す");
    if (has(w, "本")) return read("本を読む");
    if (has(w, "疲れる")) return desk("think", "疲れて休む");
    if (has(w, "難しい")) return desk("think", "授業（難しい）");
    return desk("write", has(w, "名前") ? "名前を覚える" : "授業を受ける", "pen");
  }
  if (ph === "放課後") {
    if (rain) {
      if (has(w, "濡れる")) return loop(k, false, "傘をさして歩く", true);
      if (has(w, "窓")) return at(SPOT.classWindow, k, "stand", "think", "教室の窓から雨を見る");
      return at(SPOT.rain, k, "stand", "umbrella", "雨の音を聞く", "umbrella");
    }
    if (has(w, "猫")) return at(SPOT.pet, k, "crouch", "pet", "猫をなでる");
    if (has(w, "犬")) return { ...loop(k, true, "犬と走る"), dog: true };
    if (has(w, "走る")) return loop(k, true, "友達と走る");
    if (has(w, "花")) return at(SPOT.flower, k, "crouch", "none", "花の香りをかぐ");
    if (has(w, "鳥")) return at(SPOT.bird, k, "stand", "point", "鳥を見上げる");
    return loop(k, false, "公園を散歩");
  }
  if (ph === "家") {
    if (has(w, "音楽")) return at(SPOT.sofa, k, k < 2 ? "sit" : "floor", "music", "音楽を聞く");
    if (has(w, "本")) return at(SPOT.sofa, k, k < 2 ? "sit" : "floor", "read", "本を読む", "book");
    return at(SPOT.alone, k, "floor", "hug", has(w, "さみしい") ? "ひとりでさみしい" : "ひとりで考える");
  }
  if (has(w, "布団")) return { ...bedOf(k), pose: "lie", gesture: "none", label: "布団に入る", bed: true };
  if (rain) return at(SPOT.window, k, "stand", "lookup", has(w, "月") ? "窓から月を見る" : "窓から空を見る");
  return at(SPOT.sky, k, "stand", has(w, "月") ? "lookup" : "point", has(w, "月") ? "月を見る" : "星を見る");
};
const LONELY = "友達 話す";                                   // 話しかけられて、さみしさがとけたときの記録
const buildPlan = (day) => {
  const plan = [], feels = [];
  for (let t = 0; t < 50; t++) { plan.push([]); feels.push([]); }
  feels.push([]);
  day.events.forEach(([t, k, ep, v]) => { if (v) feels[t].push([k, ep, v]); });
  for (let k = 0; k < N; k++) {
    let cur = [];
    for (let t = 0; t < 50; t++) {
      if (phaseOf(t)[1] === t) cur = (day.events.find((e) => e[1] === k && e[0] >= t && e[0] < t + 2 && e[2] !== LONELY) || [0, 0, ""])[2].split(" ");
      const e = day.events.find((x) => x[0] === t && x[1] === k && x[2] !== LONELY);
      if (e) cur = e[2].split(" ");
      let a = activity(k, cur, t, day);
      if (t === 0 || t === 40) a = t ? { ...at(SPOT.sofa, k, k < 2 ? "sit" : "floor", "none", "家に帰る") } : a;
      // 図書館：実験と同じターンに読んだ本は、次のターンで見せる
      const rd = day.reads.find((r) => r[1] === k && (r[0] === t && t !== 20 || r[0] === 20 && t === 21));
      if (rd) a = { ...at(world.stools, k, "sit", "read", rd[2] ? "図書館で「" + rd[2] + "」を読む" : "図書館で本を読む", "book") };
      plan[t][k] = a;
    }
  }
  // 放課後と家では、話し手が相手のそばまで行く
  day.turns.forEach(([s, kind, tx, a], t) => {
    const ph = phaseOf(t)[0];
    if (a < 0 || t === 41 || t === 40 || !(ph === "放課後" || ph === "家")) return;
    let B = plan[t][a]; const A = plan[t][s];
    if (B.loop) { const an = 0.6 + t * 1.3, x = 9 + Math.cos(an) * 6.2, z = 7.8 + Math.sin(an) * 3; B = plan[t][a] = { ...B, loop: false, stop: true, x, z, yaw: 0, run: false }; }
    let best = null;
    for (let i = 0; i < 16; i++) {
      const g = i / 16 * 6.283, x = B.x + Math.sin(g) * 1.35, z = B.z + Math.cos(g) * 1.35;
      if (!world.free(x, z) || plan[t].some((o, j) => j !== s && j !== a && !o.loop && Math.hypot(o.x - x, o.z - z) < 0.9)) continue;
      const c = Math.cos(g - 0.5) * 0.8 + (world.indoors(x, z) === world.indoors(B.x, B.z) ? 0 : -5); if (!best || c > best[0]) best = [c, x, z];
    }
    if (best) plan[t][s] = { x: best[1], z: best[2], yaw: Math.atan2(B.x - best[1], B.z - best[2]), pose: "stand", gesture: A.item === "umbrella" ? "umbrella" : "none", item: A.item === "umbrella" ? "umbrella" : null, label: names[a] + "と話す", near: a };
  });
  plan.push(Array.from({ length: N }, (_, k) => ({ ...bedOf(k), pose: "lie", gesture: "none", label: "布団で1日を思い返す", bed: true })));
  return { plan, feels };
};

// ---- 状態 ----
let brain = false, run = DATA.runs[0], dayI = 0, day, P, time = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, speed = 1, seg = null, focus = "auto", chips = [], loopA = 0;
const names = run.names;
const labels = names.map((n, k) => { const d = document.createElement("div"); d.className = "tag"; d.style.setProperty("--c", HK.CSS[k]); d.innerHTML = "<b></b><span></span><u hidden></u>"; d.firstChild.textContent = n; $("over").append(d); return d; });
const over = $("over"), bubble = $("bubble"), v3 = new T.Vector3(), scratch = new T.Vector3();
const act = (k) => P.plan[seg.t][k];
const ellipse = (a) => [9 + Math.cos(a) * 6.2, 7.8 + Math.sin(a) * 3];
const send = (k, hard, a = act(k)) => {
  const A = who[k];
  A.pose = a.pose; A.gesture = a.gesture; A.item = a.item || null; A.run = !!a.run; A.act = a; A.air = 0;
  if (a.loop) {
    const start = Math.atan2((A.pos.z - 7.8) / 3, (A.pos.x - 9) / 6.2);
    A.la = hard ? loopA + a.off * 3 : start; if (hard) { const p = ellipse(A.la); A.snap(p[0], p[1], 0); }
    const p = ellipse(A.la); A.goto(Math.hypot(p[0] - A.pos.x, p[1] - A.pos.z) > 1.2 ? world.path([A.pos.x, A.pos.z], p) : []); return;
  }
  A.face = a.yaw;
  if (hard) A.snap(a.x, a.z, a.yaw);
  else if (Math.hypot(a.x - A.pos.x, a.z - A.pos.z) > 0.12) A.goto(world.path([A.pos.x, A.pos.z], [a.x, a.z])); else A.path = [];
};
const enter = (g, hard) => {
  const old = seg; seg = g;
  for (let k = 0; k < N; k++) if (hard || !old || old.t !== g.t) {
    // 移動の途中から見るときは、出発する場所に置いてから歩かせる
    if (hard && g.kind === "move") { send(k, true, P.plan[g.t - 1][k]); send(k, false); }
    else if (hard || who[k].act !== act(k)) send(k, hard);
  }
  if (g.kind === "turn" && !hard) for (const [k, ep, v] of P.feels[g.t]) chip(k, v, ep === LONELY ? "話しかけられた" : "");
  drawPanel(); drawBubble();
};
const chip = (k, v, why) => {                                 // 名札の右に、起きた快・不快を少しのあいだ出す
  const u = labels[k].lastChild; u.className = v > 0 ? "up" : "down"; u.hidden = false;
  u.textContent = (why ? why + " " : "") + (v > 0 ? "快 +" : "不快 −") + Math.abs(v).toFixed(2); chips[k] = 3.6;
};
const clearChips = () => { chips = [0, 0, 0, 0]; labels.forEach((d) => (d.lastChild.hidden = true)); };
const seek = (s) => { time = clamp(s, 0, DAYLEN - 0.01); clearChips(); enter(segAt(time), true); for (let i = 0; i < 3; i++) step(1 / 30, false); snapCam = true; };
const setDay = (i, s = 0) => {
  dayI = clamp(i, 0, run.days.length - 1); day = run.days[dayI]; P = buildPlan(day); seg = null;
  $("day").textContent = day.day + "日目"; $("rain").textContent = day.rain ? "雨" : "晴れ"; $("prev").disabled = dayI === 0; $("next").disabled = dayI === run.days.length - 1;
  seek(s);
};

// ---- 吹き出しと右の欄 ----
const drawBubble = () => {
  bubble.className = "bubble"; bubble.hidden = true; bubble.k = -1;
  if (seg.kind === "turn") {
    const [s, kind, tx, a] = day.turns[seg.t];
    bubble.k = s; bubble.hidden = false; bubble.style.setProperty("--c", HK.CSS[s]);
    bubble.querySelector("i").textContent = a >= 0 ? names[a] + "へ" + (kind === "ask" ? "（聞き返し）" : kind === "answer" ? "（答え）" : "") : "";
    bubble.querySelector("p").textContent = tx || "……（言葉が出ない）";
  } else if (seg.kind === "think") {
    const r = (day.night[seg.k] || []).find((x) => x[1]) || (day.night[seg.k] || [])[0]; if (!r) return;
    bubble.k = seg.k; bubble.hidden = false; bubble.classList.add("think"); bubble.style.setProperty("--c", HK.CSS[seg.k]);
    bubble.querySelector("i").textContent = "「" + r[0] + "」を思い返す"; bubble.querySelector("p").textContent = r[1] || "……（何も浮かばない）";
  }
};
const METERS = [["空腹", "hunger"], ["疲れ", "fatigue"], ["さみしさ", "lonely"], ["機嫌", "mood"]];
$("cards").innerHTML = names.map((_, k) => `<button class="card" data-k="${k}" aria-pressed="false" style="--c:${HK.CSS[k]}"><span class="nm"><b></b><em></em></span>${METERS.map(([n, c]) => `<span class="m ${c}"><small>${n}</small><span class="bar"><i></i></span></span>`).join("")}</button>`).join("");
const cards = [...document.querySelectorAll(".card")]; cards.forEach((c, k) => (c.querySelector("b").textContent = names[k]));
const stateAt = (t) => day.state[Math.min(50, t)];
const drawPanel = () => {
  const st = stateAt(seg.kind === "move" ? seg.t - 1 : seg.kind === "sleep" ? 50 : Math.min(49, seg.t));
  cards.forEach((c, k) => {
    c.querySelector("em").textContent = seg.kind === "sleep" ? "眠っている" : seg.kind === "move" ? "移動中" : act(k).label;
    const b = c.querySelectorAll(".bar i");
    for (let j = 0; j < 3; j++) { b[j].style.width = clamp(st[k][j], 0, 1) * 100 + "%"; b[j].parentNode.parentNode.classList.toggle("high", st[k][j] > 0.6); }
    const m = clamp(st[k][3] / 0.4, -1, 1); b[3].style.left = (m < 0 ? 50 + m * 50 : 50) + "%"; b[3].style.width = Math.abs(m) * 50 + "%"; b[3].className = m < 0 ? "neg" : "";
    who[k].mood = clamp(st[k][3] * 1.6, -0.6, 0.6); who[k].fatigue = st[k][1];
  });
  const upto = seg.kind === "turn" ? seg.t : seg.kind === "move" ? seg.t - 1 : 49, ul = $("log"); ul.textContent = "";
  for (let t = upto; t >= Math.max(0, upto - 11); t--) {
    const [s, , tx, a] = day.turns[t], li = document.createElement("li"), b = document.createElement("b"), q = document.createElement("span");
    li.style.setProperty("--c", HK.CSS[s]); b.textContent = names[s] + (a >= 0 ? " → " + names[a] : ""); q.textContent = tx || "……"; li.append(b, q); ul.append(li);
  }
};

// ---- 毎フレーム ----
const step = (dt, advance = true) => {
  if (advance) {
    time += dt;
    if (time >= DAYLEN) { if (dayI < run.days.length - 1) { setDay(dayI + 1); return; } time = DAYLEN - 0.01; setPlay(false); }
    const g = segAt(time); if (g !== seg) enter(g, false);
  }
  const into = time - seg.at, h = clockAt(time), meal = [1, 16, 41].includes(seg.t) && seg.kind === "turn";
  loopA += dt * 0.3;
  const say = seg.kind === "turn" ? day.turns[seg.t] : null, S = say && say[2] ? say[0] : -1, L = say ? say[3] : -1;
  who.forEach((A, k) => {
    const a = act(k);
    A.asleep = (seg.kind === "sleep" || (seg.kind === "think" && k < seg.k)) && a.bed;
    if (a.loop && A.path.length < 2) { for (let i = 0; i < 3; i++) { A.la += 0.16; A.path.push(ellipse(A.la)); } }
    A.talk = k === S && into > 0.5 && into < TURN - 1.2 ? 1 : 0; A.nod = k === L && into > 1.6 && into < TURN - 0.6 ? 1 : 0;
    const o = k === S ? L : k === L ? S : -1; A.look = o >= 0 ? who[o].pos : seg.kind === "turn" && S >= 0 && phaseOf(seg.t)[0] !== "学校" && !a.loop ? who[S].pos : null;
    if (a.bed) A.look = null;
    if (a.gesture === "cheer" && !A.path.length && into > 1) A.air = into < 3.6 ? A.air + dt : 0; else A.air = 0;
    let left = 0, q = [A.pos.x, A.pos.z]; for (const p of A.path) { left += Math.hypot(p[0] - q[0], p[1] - q[1]); q = p; }
    const base = a.loop ? (a.run ? 3.4 : 1.35) : 1.75, budget = Math.max(1.2, seg.d - into - (seg.kind === "move" ? 0 : 2.2));
    const want = a.loop && left < 3 ? base : clamp(left / budget, base, 4.6); A.run = a.run || want > 2.5;
    // 雨の日は、外にいるあいだだけ傘をさす
    const wet = day.rain && h > 15.4 && h < 18.8 && !world.indoors(A.pos.x, A.pos.z);
    A.gesture = wet ? "umbrella" : a.gesture === "umbrella" ? "none" : a.gesture; A.item = wet ? "umbrella" : a.item === "umbrella" ? null : a.item;
    A.update(dt, want);
    world.beds[k].quilt.scale.y = a.bed && !A.path.length ? 3.8 : 1; world.beds[k].quilt.position.y = a.bed && !A.path.length ? 0.75 : 0.61;
    world.plates[k].g.visible = seg.kind === "turn" && (seg.t <= 3 || seg.t === 41 || seg.t === 42); world.plates[k].f.visible = meal && seg.t !== 16;
  });
  // 歩いているときに体が重ならないよう、少しずつ横へよける
  for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) {
    const A = who[i], B = who[j]; let dx = B.pos.x - A.pos.x, dz = B.pos.z - A.pos.z; const d = Math.hypot(dx, dz);
    if (d > 0.95 || !(A.path.length || B.path.length)) continue;
    if (d < 0.05) { dx = Math.cos(A.yaw); dz = -Math.sin(A.yaw); } else { dx /= d; dz /= d; }
    const s = (0.95 - d) * 1.6 * dt;
    for (const [M, g] of [[A, -1], [B, 1]]) if (M.path.length > 1 && world.free(M.pos.x + dx * g * s, M.pos.z + dz * g * s)) { M.pos.x += dx * g * s; M.pos.z += dz * g * s; }
  }
  // 犬と猫
  const D = world.dog, lead = who.findIndex((_, k) => act(k).dog); D.path = D.path || []; D.t = (D.t || 0) + dt;
  if (lead >= 0) { const A = who[lead], x = A.pos.x + Math.sin(A.yaw + 0.5) * 1.3, z = A.pos.z + Math.cos(A.yaw + 0.5) * 1.3; D.path = [[x, z]]; }
  else if (!D.path.length && D.t > 5) { D.t = 0; const p = world.nearest(12 + Math.random() * 5, 4.5 + Math.random() * 7); D.path = world.path([D.position.x, D.position.z], p); }
  let dv = 0;
  if (D.path.length) { const p = D.path[0], dx = p[0] - D.position.x, dz = p[1] - D.position.z, d = Math.hypot(dx, dz); dv = lead >= 0 ? Math.min(5, d * 2.5) : 1.1; const s = Math.min(d, dv * dt);
    if (d > 0.05) { D.position.x += dx / d * s; D.position.z += dz / d * s; const y = Math.atan2(dx, dz) - D.rotation.y; D.rotation.y += Math.atan2(Math.sin(y), Math.cos(y)) * Math.min(1, 8 * dt); } if (d - s < 0.08) D.path.shift(); }
  D.g = (D.g || 0) + dv * dt * 5; D.legs.forEach((l, i) => (l.rotation.x = Math.sin(D.g + (i === 0 || i === 3 ? 0 : Math.PI)) * Math.min(0.6, dv * 0.35))); D.tail.rotation.z = Math.sin(D.t * 11) * 0.5;
  world.cat.tail.rotation.z = Math.sin(time * 1.6) * 0.5;
  world.setTime(h, day.rain); world.setRain(day.rain && h > 15.4 && h < 18.8, dt);
  chips.forEach((c, k) => { if (c > 0 && (chips[k] = c - dt) <= 0) labels[k].lastChild.hidden = true; });
  $("clock").textContent = Math.floor(h) + ":" + String(Math.floor(h % 1 * 60)).padStart(2, "0");
  if (document.activeElement !== $("seek") || playing) $("seek").value = time; $("seek").style.setProperty("--p", time / DAYLEN * 100 + "%");
  $("phase").textContent = seg.kind === "think" ? "寝る前" : seg.kind === "sleep" ? "おやすみ" : phaseOf(seg.t)[0];
};

// ---- カメラ ----
const VIEW = { all: [-0.3, 0, 1.2, 58], home: [-13, 0.4, -3.6, 25], school: [10.8, 0.4, -4, 27], park: [9, 0.4, 7.6, 24] };
const cam = { x: 0, y: 0, z: 1, d: 50, az: 0.3, el: 0.72 }, goal = { ...cam }; let snapCam = true, W = 1, Hh = 1;
const aim = (dt) => {
  const wide = Math.min(1, camera.aspect / 1.5);
  if (focus === "auto") {
    let x0 = 99, x1 = -99, z0 = 99, z1 = -99; who.forEach((A) => { x0 = Math.min(x0, A.pos.x); x1 = Math.max(x1, A.pos.x); z0 = Math.min(z0, A.pos.z); z1 = Math.max(z1, A.pos.z); });
    goal.x = (x0 + x1) / 2; goal.z = (z0 + z1) / 2; goal.y = 1; goal.d = clamp(Math.max((x1 - x0) * 1.55 / wide, (z1 - z0) * 1.75) + 10.5, 14, 52 / wide) * zoom;
  } else if (typeof focus === "number") { const p = who[focus].pos; goal.x = p.x; goal.y = 1.05; goal.z = p.z; goal.d = 9.5 * zoom; }
  else { const v = VIEW[focus]; goal.x = v[0] + pan[0]; goal.y = v[1]; goal.z = v[2] + pan[1]; goal.d = v[3] / wide * zoom; }
  const f = snapCam ? 1 : 1 - Math.exp(-dt * (typeof focus === "number" ? 4 : 1.7)); snapCam = false;
  for (const n of ["x", "y", "z", "d"]) cam[n] += (goal[n] - cam[n]) * f; const g = 1 - Math.exp(-dt * 12) || 1; cam.az += (goal.az - cam.az) * g; cam.el += (goal.el - cam.el) * g;
  camera.position.set(cam.x + Math.sin(cam.az) * Math.cos(cam.el) * cam.d, cam.y + Math.sin(cam.el) * cam.d, cam.z + Math.cos(cam.az) * Math.cos(cam.el) * cam.d);
  camera.lookAt(cam.x, cam.y, cam.z);
  // 1体を追うときは、手前をふさぐ木を隠す
  for (const t of world.trees) {
    const ax = cam.x - camera.position.x, az = cam.z - camera.position.z, f = ((t.x - camera.position.x) * ax + (t.z - camera.position.z) * az) / (ax * ax + az * az);
    t.g.visible = !(typeof focus === "number" && f > -0.2 && f < 0.95 && Math.hypot(camera.position.x + ax * f - t.x, camera.position.z + az * f - t.z) < 2.2);
  }
};
let zoom = 1, pan = [0, 0];
const setFocus = (f) => { focus = f; zoom = 1; pan = [0, 0]; document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === f)); cards.forEach((c, k) => c.setAttribute("aria-pressed", k === f)); if (HK.body) HK.body.focus(f); };
{ const pts = new Map(); let pinch = 0;
  canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); pinch = 0; });
  canvas.addEventListener("pointermove", (e) => {
    const o = pts.get(e.pointerId); if (!o) return; const dx = e.clientX - o[0], dy = e.clientY - o[1]; pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (pts.size === 2) { const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) zoom = clamp(zoom * pinch / d, 0.35, 1.8); pinch = d; return; }
    if (e.shiftKey || e.buttons === 2) { if (typeof focus !== "string" || focus === "auto") { VIEW.free = [cam.x, cam.y, cam.z, cam.d]; setFocus("free"); } const s = cam.d / Hh * 0.55, c = Math.cos(cam.az), n = Math.sin(cam.az); pan[0] -= (dx * c + dy * n * 1.4) * s; pan[1] -= (-dx * n + dy * c * 1.4) * s; return; }
    goal.az = clamp(goal.az - dx * 0.005, -0.55, 1.25); goal.el = clamp(goal.el + dy * 0.004, 0.3, 1.35);
  });
  for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, (e) => { pts.delete(e.pointerId); pinch = 0; });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom = clamp(zoom * Math.exp(e.deltaY * 0.0012), 0.35, 1.8); }, { passive: false }); }
const resize = () => { W = stage.clientWidth; Hh = stage.clientHeight; renderer.setPixelRatio(Math.min(2, devicePixelRatio)); renderer.setSize(W, Hh, false); camera.aspect = W / Hh; camera.updateProjectionMatrix(); snapCam = true; };
const ro = new ResizeObserver(resize); ro.observe(stage);

// ---- 画面の上に重ねる文字。名札どうし・吹き出しとの重なりをよける ----
const project = (A, up) => { A.head.getWorldPosition(v3); v3.y += up; scratch.copy(v3).project(camera); return [(scratch.x + 1) / 2 * W, (1 - scratch.y) / 2 * Hh]; };
const overlay = () => {
  const placed = [];
  const put = (d, x, y, w, h) => { x = clamp(x, w / 2 + 6, W - w / 2 - 6); y = clamp(y, h + 6, Hh - 6);
    for (let n = 0; n < 6; n++) { const hit = placed.find((r) => Math.abs(r[0] - x) < (r[2] + w) / 2 + 3 && Math.abs(r[1] - r[3] / 2 - (y - h / 2)) < (r[3] + h) / 2 + 2); if (!hit) break; y = hit[1] - hit[3] - 4; }
    if (y - h < 4) y = h + 4; placed.push([x, y, w, h]); d.style.transform = `translate(${x - w / 2}px,${y - h}px)`; };
  over.classList.toggle("far", cam.d > 36);
  const order = who.map((_, k) => k).sort((a, b) => project(who[b], 0.62)[1] - project(who[a], 0.62)[1]), pos = [];
  for (const k of order) { const p = project(who[k], (brain ? who[k].pose === "lie" : act(k).bed && !who[k].path.length) ? 0.55 : 0.72); pos[k] = p; const d = labels[k]; const tx = brain ? HK.body.label[k] : seg.kind === "sleep" ? "" : seg.kind === "move" ? "" : act(k).label; const sp = d.children[1]; if (sp.textContent !== tx) sp.textContent = tx; put(d, p[0], p[1], d.offsetWidth, d.offsetHeight); }
  if (!bubble.hidden) { const p = pos[bubble.k]; put(bubble, p[0], p[1] - 40, bubble.offsetWidth, bubble.offsetHeight); }
};

// ---- 操作 ----
const setPlay = (p) => { playing = p; $("play").setAttribute("aria-label", p ? "止める" : "再生する"); $("play").classList.toggle("on", p); };
$("play").onclick = () => { if (brain) { if (!playing && HK.body.done) HK.body.seek(0); } else if (!playing && time >= DAYLEN - 0.05) seek(0); setPlay(!playing); };
$("seek").max = DAYLEN; $("seek").oninput = (e) => (brain ? HK.body.seek(+e.target.value) : seek(+e.target.value));
$("prev").onclick = () => setDay(dayI - 1); $("next").onclick = () => setDay(dayI + 1);
$("speed").onchange = (e) => (speed = +e.target.value);
$("run").innerHTML = DATA.runs.map((r, i) => `<option value="${i}"></option>`).join(""); [...$("run").options].forEach((o, i) => (o.textContent = DATA.runs[i].label)); $("run").hidden = DATA.runs.length < 2;
$("run").onchange = (e) => { run = DATA.runs[+e.target.value]; setDay(Math.min(dayI, run.days.length - 1)); };
document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => setFocus(b.dataset.view)));
cards.forEach((c, k) => (c.onclick = () => setFocus(focus === k ? "auto" : k)));
$("wide").onclick = () => { const on = document.body.classList.toggle("show"); $("wide").textContent = on ? "欄を出す" : "大きく見る"; $("wide").setAttribute("aria-pressed", on); };
addEventListener("keydown", (e) => { if (/SELECT|INPUT/.test(e.target.tagName) && e.key !== " ") return; if (e.key === " ") { if (e.target.tagName === "BUTTON") return; e.preventDefault(); $("play").click(); } else if (brain && /^Arrow(Left|Right)$/.test(e.key)) HK.body.seek(HK.body.time + (e.key === "ArrowLeft" ? -5 : 5)); else if (e.key === "ArrowRight") seek((segs.find((g) => g.at > time + 0.01 && g.kind !== "move") || segs.at(-1)).at); else if (e.key === "ArrowLeft") seek((segs.findLast((g) => g.at < time - 1.5 && g.kind !== "move") || segs[0]).at); else if (e.key === "f") $("wide").click(); });
$("bands").innerHTML = PHASES.map((p, i) => { const s = segs.find((g) => g.t === p[1]).at, e = i < 4 ? segs.find((g) => g.t === PHASES[i + 1][1]).at : segs.find((g) => g.kind === "think").at; return `<span class="b${i}" style="width:${(e - s) / DAYLEN * 100}%">${p[0]}</span>`; }).join("") + `<span class="b5" style="flex:1">寝る前</span>`;

resize(); setFocus("auto"); setPlay(playing); setDay(0);
// 「会話のある1日」と「脳が動かす体」の切り替え
const setMode = (b) => {
  if (b && !HK.body) return;
  brain = b; document.body.classList.toggle("brain", b); $("mLife").setAttribute("aria-pressed", !b); $("mBrain").setAttribute("aria-pressed", b); $("seek").setAttribute("aria-label", b ? "再生の位置" : "1日の中の時刻");
  if (b) { bubble.hidden = true; clearChips(); world.dog.visible = true; HK.body.enter(); } else { if (HK.body) HK.body.leave(); range(DAYLEN); seek(time); }
  setFocus("auto"); setPlay(!matchMedia("(prefers-reduced-motion: reduce)").matches); resize();
};
$("mLife").onclick = () => setMode(false); $("mBrain").onclick = () => setMode(true);
let last = 0;
const frame = (now) => { requestAnimationFrame(frame); const dt = Math.min(0.1, (now - last) / 1000 || 0); last = now; if (document.hidden) return; tick(dt); };
const range = (t) => { $("seek").max = t; };
const tick = (dt) => {
  if (playing) { let r = dt * speed; while (r > 0) { const s = Math.min(r, 1 / 30); brain ? HK.body.step(s) : step(s); r -= s; } }
  if (brain) { const t = HK.body.time; $("seek").value = t; $("seek").style.setProperty("--p", t / HK.body.len() * 100 + "%"); if (playing && HK.body.done) setPlay(false); }
  aim(dt); renderer.render(scene, camera); overlay(); };
HK.app = { setMode, ranged: (t) => { range(t); snapCam = true; }, seek, setDay, setFocus, step, tick, setPlay, setZoom: (z) => (zoom = z), setAngle: (a, e) => { goal.az = cam.az = a; goal.el = cam.el = e; }, segs, who, world, DAYLEN, get plan() { return P; }, get seg() { return seg; }, get time() { return time; }, info: renderer.info };
if (!window.HK_TEST) requestAnimationFrame(frame);
})();
