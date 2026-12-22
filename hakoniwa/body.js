// 「脳が動かす体」: 発火の計算で動いた体の記録（body-data.js）を、箱庭の中で再生する。
// 位置・向き・一歩ごとの足の運び・行動・欲求・発火率は計算の値。座る・食べるなどの姿勢だけを足している。
(() => {
"use strict";
const HK = window.HK, B = window.HAKONIWA_BODY, $ = (i) => document.getElementById(i), clamp = HK.clamp, lerp = HK.lerp;
if (!B || !HK.app) return;
const { who, world } = HK.app, N = 4, HZ = B.hz, DOING = 4, ACT = 5, NEED = 10, MOT = 14, DOP = 17, NHZ = 18;
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const DO = ["食べている", "眠っている", "話している", "猫をなでている", "本を読んでいる"], GO = ["食卓へ", "寝床へ", "友だちのほうへ", "猫のほうへ", "本棚へ"];
let clip = B.clips[0], time = 0, sel = 0, on = false;
const len = () => clip.rows[0].length / HZ - 0.4;
const label = Array(N).fill(""), hold = Array(N).fill(0), last = Array(N).fill(-1), blend = Array(N).fill(0), off = who.map(() => [0, 0, 0]);
const row = (k, t) => { const i = clamp(Math.floor(t * HZ), 0, clip.rows[k].length - 2), a = clip.rows[k][i], b = clip.rows[k][i + 1]; return [a, b, clamp(t * HZ - i, 0, 1)]; };
const mid = (r, i) => lerp(r[0][i], r[1][i], r[2]);
const actOf = (a) => { let m = 0; for (let i = 1; i < 5; i++) if (a[ACT + i] > a[ACT + m]) m = i; return a[ACT + m] > 15 ? m : -1; };

// その場所での姿勢。行き着いた体を、いすや布団の上へ30cm〜1mほど寄せる
const seat = (k, d, x, z) => {
  if (d === 0) { const s = world.dining[k]; return { x: s[0], z: s[1], yaw: s[2], pose: "sit", gesture: "eat", item: "bread" }; }
  if (d === 1) { const b = world.beds[k]; return { x: b.x, z: b.z + 0.02, yaw: 0, pose: "lie", gesture: "none" }; }
  if (d === 3) return { x, z, yaw: Math.atan2(0.2 - x, 7.4 - z), pose: "crouch", gesture: "pet" };
  if (d === 4) { const s = world.stools[k]; return { x: s[0], z: s[1], yaw: s[2], pose: "sit", gesture: "read", item: "book" }; }
  return null;
};
const step = (dt, hard) => {
  time = clamp(time + dt, 0, len());
  for (let k = 0; k < N; k++) {
    const A = who[k], r = row(k, time), d = r[0][DOING];
    // 記録の途中で一瞬だけ途切れても、姿勢は0.5秒保つ
    if (d === last[k]) hold[k] = 0.5; else if (hard || (hold[k] -= dt) <= 0) { last[k] = d; hold[k] = 0.5; }
    const D = last[k], x = mid(r, 0) / 100, z = mid(r, 1) / 100, yaw = (r[0][2] + wrap((r[1][2] - r[0][2]) * Math.PI / 180) * 180 / Math.PI * r[2]) * Math.PI / 180;
    const s = seat(k, D, x, z), O = off[k], f = hard ? 1 : 1 - Math.exp(-3.5 * dt);
    const t = s ? [s.x - x, s.z - z, wrap(s.yaw - yaw)] : [0, 0, 0];
    for (let i = 0; i < 3; i++) O[i] += (i === 2 ? wrap(t[i] - O[i]) : t[i] - O[i]) * f;
    const v = Math.hypot(r[1][0] - r[0][0], r[1][1] - r[0][1]) / 100 * HZ, ph = mid(r, 3) / 100, rate = Math.max(0, (r[1][3] - r[0][3]) / 100 * HZ);
    A.pose = s ? s.pose : "stand"; A.gesture = s ? s.gesture : "none"; A.item = (s && s.item) || null; A.asleep = D === 1; A.path = []; A.run = false; A.air = 0;
    A.talk = D === 2 ? 1 : 0; A.nod = 0; A.look = null;
    if (D === 2 || D < 0) { let best = 2.2; who.forEach((O2, j) => { if (j === k) return; const q = row(j, time), dd = Math.hypot(mid(q, 0) / 100 - x, mid(q, 1) / 100 - z); if (dd < best && (D === 2 || last[j] === 2)) { best = dd; A.look = O2.pos; if (D < 0) A.nod = 1; } }); }
    const worst = Math.max(r[0][NEED], r[0][NEED + 1], r[0][NEED + 2], r[0][NEED + 3]) / 100;
    A.mood = clamp(0.35 - worst * 0.75, -0.5, 0.4) + (r[0][DOP] > 20 ? 0.3 : 0); A.fatigue = r[0][NEED + 1] / 100;
    A.ext = { x: x + O[0], z: z + O[1], yaw: yaw + O[2], v: s ? 0 : v, phase: ph, rate };
    A.update(Math.max(dt, 1e-4));
    const a = actOf(r[0]); label[k] = D >= 0 ? DO[D] : a >= 0 ? GO[a] : "立ち止まる";
    world.beds[k].quilt.scale.y = D === 1 ? 3.8 : 1; world.beds[k].quilt.position.y = D === 1 ? 0.75 : 0.61;
    world.plates[k].g.visible = true; world.plates[k].f.visible = D === 0;
  }
  world.cat.tail.rotation.z = Math.sin(time * 1.6) * 0.5;
  world.setTime(11, false); world.setRain(false, 0);
  draw(); talk();
};

// ---- 右の欄：選んだ1体の回路を、発火の強さで光らせる ----
const W = 290, X = { need: 44, act: 152, mot: 252 }, ny = (i) => 44 + i * 68, ay = (i) => 28 + i * 58, my = (i) => 60 + i * 84;
const el = (t, a, p) => { const e = document.createElementNS("http://www.w3.org/2000/svg", t); for (const n in a) e.setAttribute(n, a[n]); p && p.append(e); return e; };
const svg = $("net"), wires = [], out = [], node = (x, y, t, g) => { const c = el("circle", { cx: x, cy: y, r: 19, class: "cell" }, svg); const tx = el("text", { x, y: y + 34, "text-anchor": "middle" }, svg); tx.textContent = t; return c; };
for (let q = 0; q < 4; q++) { wires.push([]); for (let a = 0; a < 5; a++) wires[q].push(el("line", { x1: X.need + 19, y1: ny(q), x2: X.act - 19, y2: ay(a), class: "wire" }, svg)); }
for (let a = 0; a < 5; a++) out.push(el("path", { d: `M${X.act + 19} ${ay(a)}C${X.act + 50} ${ay(a)} ${X.mot - 50} ${my(1)} ${X.mot - 19} ${my(1)}`, class: "wire out" }, svg));
const needC = B.needs.map((t, i) => node(X.need, ny(i), t)), actC = B.places.map((t, i) => node(X.act, ay(i), t)), motC = ["左へ", "前へ", "右へ"].map((t, i) => node(X.mot, my(i), t));
const glow = (c, hz, top) => { c.style.fillOpacity = clamp(hz / top, 0, 1).toFixed(2); };
const cards = $("bcards");
cards.innerHTML = B.names.map((n, k) => `<button class="card" data-k="${k}" aria-pressed="false" style="--c:${HK.CSS[k]}"><span class="nm"><b>${n}</b><em></em></span>${B.needs.map((q) => `<span class="m"><small>${q}</small><span class="bar"><i></i></span></span>`).join("")}</button>`).join("");
const cb = [...cards.children];
cb.forEach((c, k) => (c.onclick = () => { const same = sel === k && c.getAttribute("aria-pressed") === "true"; sel = k; HK.app.setFocus(same ? "auto" : k); }));
const draw = () => {
  const r = clip.rows[sel][clamp(Math.floor(time * HZ), 0, clip.rows[0].length - 1)], w = clip.w[clamp(Math.floor(time / 5), 0, clip.w.length - 1)][sel];
  svg.style.setProperty("--c", HK.CSS[sel]); $("bwho").textContent = B.names[sel]; $("bwho").style.color = HK.CSS[sel];
  const a = actOf(r);
  for (let q = 0; q < 4; q++) { glow(needC[q], r[NHZ + q], 45); for (let i = 0; i < 5; i++) { const L = wires[q][i], s = w[q][i] / 100; L.style.strokeWidth = (0.4 + Math.pow(s / B.wmax, 1.6) * 11).toFixed(2); L.classList.toggle("hot", i === a && r[NHZ + q] > 8 && s > B.w0 * 0.9); } }
  for (let i = 0; i < 5; i++) { glow(actC[i], r[ACT + i], 60); out[i].classList.toggle("hot", i === a && r[DOING] < 0); }
  [0, 2, 1].forEach((m, i) => glow(motC[i], r[MOT + m], 60));
  const dp = r[DOP], P = $("dop"); P.textContent = last[sel] < 0 ? "まだ結果が出ていない" : dp > 4 ? "思ったより楽。結びつきを強める" : dp < -4 ? "もう楽にならない。弱める" : "ふだんどおり"; P.className = last[sel] < 0 ? "" : dp > 4 ? "up" : dp < -4 ? "down" : "";
  cb.forEach((c, k) => { const q = clip.rows[k][clamp(Math.floor(time * HZ), 0, clip.rows[0].length - 1)]; c.querySelector("em").textContent = label[k]; c.querySelectorAll(".bar i").forEach((b, i) => { b.style.width = q[NEED + i] + "%"; b.parentNode.parentNode.classList.toggle("high", q[NEED + i] > 60); }); });
  const s = clip.from + time; $("bclock").textContent = `${Math.floor(s / 60)}分${String(Math.floor(s % 60)).padStart(2, "0")}秒`;
};
// 4体の言葉：教師なしの場面だけ。回路が出した言葉をそのまま出す
const bub = $("bubble"), HOLD = 2.6;
const talk = () => {
  let q = null; for (const e of clip.talk || []) { if (e[0] > time) break; q = e; }
  const show = !!q && time - q[0] < HOLD; bub.hidden = !show; if (!show) return;
  bub.className = "bubble"; bub.k = q[1]; bub.style.setProperty("--c", HK.CSS[q[1]]);
  const i = bub.querySelector("i"), p = bub.querySelector("p"), to = q[2] >= 0 ? B.names[q[2]] + "へ" : "ひとりごと";
  if (i.textContent !== to) i.textContent = to; if (p.textContent !== q[3]) p.textContent = q[3];
};
const pick = (i) => { clip = B.clips[i]; time = 0; last.fill(-1); [...$("clips").children].forEach((b, j) => b.setAttribute("aria-pressed", i === j)); step(0, true); HK.app.ranged(len()); };
$("clips").innerHTML = B.clips.map((c) => `<button aria-pressed="false">${c.label}<small>${Math.floor(c.from / 60)}〜${Math.round((c.from + c.rows[0].length / HZ) / 60)}分</small></button>`).join("");
[...$("clips").children].forEach((b, i) => (b.onclick = () => pick(i)));

HK.body = {
  step, label, pick, get on() { return on; }, get time() { return time; }, get done() { return time >= len() - 0.01; }, len,
  seek: (t) => { time = t; step(0, true); },
  focus: (k) => { if (typeof k === "number") sel = k; cb.forEach((c, i) => c.setAttribute("aria-pressed", i === k)); },
  enter: () => { on = true; pick(B.clips.indexOf(clip)); }, leave: () => { on = false; bub.hidden = true; who.forEach((A) => { A.ext = null; A.talk = 0; A.asleep = false; }); },
};
})();
