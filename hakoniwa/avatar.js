// 関節のある体。足は「足先の置き場所」から膝と股関節の角度を逆算するので、歩いても足がすべらない。
(() => {
"use strict";
const T = THREE, HK = (window.HK = window.HK || {});
const THIGH = 0.43, SHIN = 0.43, ANKLE = 0.1, HIPX = 0.13;
const lerp = (a, b, f) => a + (b - a) * f, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
HK.clamp = clamp; HK.lerp = lerp;

// 姿勢の目標値。角度はラジアン、前に出す・前にかがむ向きを正にそろえてある
const POSE = {
  stand: { h: 0.93 },
  sit: { h: 0.58, legs: [1.5, 1.5, 1.5, 1.5], torso: 0.06 },
  bench: { h: 0.62, legs: [1.45, 1.35, 1.4, 1.3] },
  floor: { h: 0.17, legs: [1.95, 2.3, 1.95, 2.3], torso: 0.3 },
  crouch: { h: 0.42, legs: [1.9, 2.35, 1.15, 2.3], torso: 0.35 },
  lie: { h: 0.69, legs: [0.05, 0.1, 0.02, 0.06], pitch: -Math.PI / 2 },
};
const GEST = {
  none: {},
  write: { sR: [0.75, 0.1], eR: 0.95, sL: [0.7, 0.15], eL: 1.1, torso: 0.2, head: 0.3 },
  think: { sR: [0.95, -0.12], eR: 2.15, sL: [0.55, -0.2], eL: 1.5, head: 0.08, tilt: 0.14 },
  eat: { sR: [0.7, 0.1], eR: 1.3, sL: [0.65, 0.12], eL: 1.0, torso: 0.1, head: 0.12 },
  read: { sR: [0.72, 0.02], eR: 1.35, sL: [0.72, 0.02], eL: 1.35, head: 0.38, torso: 0.05 },
  lab: { sR: [0.8, 0.1], eR: 0.75, sL: [0.65, 0.2], eL: 0.9, torso: 0.14, head: 0.25 },
  cheer: { sR: [2.85, 0.3], eR: 0.25, sL: [2.85, 0.3], eL: 0.25, torso: -0.08, head: -0.2 },
  droop: { sR: [0.12, 0.02], eR: 0.1, sL: [0.12, 0.02], eL: 0.1, torso: 0.34, head: 0.55 },
  hug: { sR: [1.0, -0.15], eR: 0.75, sL: [1.0, -0.15], eL: 0.75, torso: 0.38, head: 0.45 },
  pet: { sR: [1.05, 0.0], eR: 0.35, sL: [0.7, 0.05], eL: 1.0, torso: 0.35, head: 0.25 },
  lookup: { sR: [0.1, 0.1], eR: 0.2, sL: [0.1, 0.1], eL: 0.2, torso: -0.12, head: -0.6 },
  point: { sR: [2.3, 0.1], eR: 0.1, sL: [0.1, 0.1], eL: 0.2, torso: -0.1, head: -0.55 },
  stretch: { sR: [2.95, 0.25], eR: 0.5, sL: [2.95, 0.25], eL: 0.5, torso: -0.15, head: -0.25 },
  umbrella: { sR: [0.75, 0.02], eR: 1.65 },
  music: { sR: [0.45, 0.05], eR: 0.9, sL: [0.45, 0.05], eL: 0.9, head: 0.05 },
};

HK.Avatar = class {
  constructor(k, color, scene) {
    this.k = k; this.seed = k * 1.7 + 0.3; this.t = k * 3.1;
    this.pos = new T.Vector3(); this.yaw = 0; this.speed = 0; this.phase = k * 0.23; this.path = []; this.pose = "stand"; this.gesture = "none";
    this.talk = 0; this.nod = 0; this.mood = 0; this.look = null; this.item = null; this.run = false; this.asleep = false; this.fatigue = 0; this.air = 0;
    const m = HK.mat, skin = [0xf6cfae, 0xf3c7a2, 0xe9b58c, 0xf8d6b8][k], hair = [0x5a2d23, 0x23304d, 0xb9793a, 0x3a3142][k], dark = 0x323a4c;
    const g = (this.root = new T.Group()); scene.add(g);
    const J = (p, x, y, z) => { const o = new T.Group(); o.position.set(x, y, z); p.add(o); return o; };
    const mesh = (p, geo, c, x = 0, y = 0, z = 0) => { const o = new T.Mesh(geo, typeof c === "number" ? m(c) : c); o.position.set(x, y, z); o.castShadow = true; o.receiveShadow = true; p.add(o); return o; };
    const cap = (r, l) => new T.CapsuleGeometry(r, l - 0.02, 4, 12);
    this.hips = J(g, 0, 0.93, 0);
    mesh(this.hips, cap(0.17, 0.14), dark, 0, 0.02, 0).rotation.z = Math.PI / 2;
    this.torso = J(this.hips, 0, 0.08, 0);
    const chest = mesh(this.torso, new T.CylinderGeometry(0.215, 0.2, 0.46, 18), color, 0, 0.25, 0); chest.scale.z = 0.78;
    const sh = mesh(this.torso, new T.SphereGeometry(0.215, 18, 10, 0, 6.3, 0, 1.6), color, 0, 0.475, 0); sh.scale.set(1.05, 0.5, 0.8);
    mesh(this.torso, new T.CylinderGeometry(0.075, 0.08, 0.12, 12), skin, 0, 0.6, 0);
    this.head = J(this.torso, 0, 0.64, 0);
    const H = mesh(this.head, new T.SphereGeometry(0.265, 26, 20), skin, 0, 0.22, 0); H.scale.set(0.95, 1.02, 0.95);
    const hp = m(hair);
    const top = mesh(this.head, new T.SphereGeometry(0.29, 24, 14, 0, 6.3, 0, 1.35), hp, 0, 0.245, -0.022); top.rotation.x = -0.32;
    if (k === 0) { const tail = mesh(this.head, new T.SphereGeometry(0.13, 12, 10), hp, 0, 0.27, -0.36); tail.scale.set(0.8, 1.7, 0.8); }
    if (k === 1) { const b = mesh(this.head, new T.CylinderGeometry(0.285, 0.29, 0.3, 24, 1, true, 1.15, 4.0), new T.MeshLambertMaterial({ color: hair, side: T.DoubleSide }), 0, 0.12, -0.01); b.rotation.y = 0; }
    if (k === 2) for (const [x, y, z] of [[-0.14, 0.5, 0], [0.13, 0.52, -0.03], [0, 0.55, 0.06], [0.02, 0.48, -0.19]]) mesh(this.head, new T.ConeGeometry(0.09, 0.2, 7), hp, x, y, z).rotation.z = -x * 2.5;
    if (k === 3) for (const s of [-1, 1]) mesh(this.head, new T.SphereGeometry(0.115, 12, 10), hp, 0.22 * s, 0.45, -0.08);
    this.eyes = []; this.brows = [];
    for (const s of [-1, 1]) {
      this.eyes.push(mesh(this.head, new T.SphereGeometry(0.036, 10, 10), 0x1d2028, 0.095 * s, 0.225, 0.235));
      const b = mesh(this.head, new T.BoxGeometry(0.085, 0.016, 0.02), hp, 0.098 * s, 0.3, 0.245); this.brows.push(b);
      const c = mesh(this.head, new T.SphereGeometry(0.04, 8, 8), 0xf0a08c, 0.155 * s, 0.155, 0.19); c.scale.z = 0.35;
      mesh(this.head, new T.SphereGeometry(0.05, 8, 8), skin, 0.25 * s, 0.2, 0);
    }
    const arc = (r, a) => new T.TorusGeometry(r, 0.011, 6, 14, a);
    const mm = new T.MeshBasicMaterial({ color: 0x7a2f2a });
    this.mouths = { smile: mesh(this.head, arc(0.065, 2.2), mm, 0, 0.175, 0.245), flat: mesh(this.head, new T.BoxGeometry(0.075, 0.014, 0.012), mm, 0, 0.12, 0.248), sad: mesh(this.head, arc(0.055, 2.0), mm, 0, 0.075, 0.245) };
    this.mouths.smile.rotation.z = Math.PI + (Math.PI - 2.2) / 2; this.mouths.sad.rotation.z = (Math.PI - 2.0) / 2;
    this.open = mesh(this.head, new T.SphereGeometry(0.045, 12, 10), mm, 0, 0.12, 0.235); this.open.scale.z = 0.4;
    this.arms = []; this.legs = [];
    for (const s of [1, -1]) {                                 // 0 = 本人の左, 1 = 右
      const a = J(this.torso, 0.265 * s, 0.5, 0); mesh(a, cap(0.075, 0.24), color, 0, -0.13, 0);
      const e = J(a, 0, -0.29, 0); mesh(e, cap(0.058, 0.2), skin, 0, -0.11, 0);
      const h = J(e, 0, -0.27, 0); mesh(h, new T.SphereGeometry(0.075, 12, 10), skin, 0, -0.02, 0);
      this.arms.push({ a, e, h, s });
      const th = J(this.hips, HIPX * s, 0, 0); mesh(th, cap(0.1, 0.32), dark, 0, -0.21, 0);
      const kn = J(th, 0, -THIGH, 0); mesh(kn, cap(0.08, 0.32), dark, 0, -0.2, 0);
      const f = J(kn, 0, -SHIN, 0); const shoe = mesh(f, new T.BoxGeometry(0.15, 0.1, 0.31), 0xffffff, 0, -0.045, 0.06); shoe.geometry.translate(0, 0, 0);
      this.legs.push({ th, kn, f, s });
    }
    // 手に持つもの
    const R = this.arms[1].h, items = (this.items = {});
    const it = (n, p) => (items[n] = J(p, 0, 0, 0));
    { const o = it("book", this.torso); o.position.set(0, 0.32, 0.5); o.rotation.x = 0.85;
      for (const s of [-1, 1]) { const c = mesh(o, new T.BoxGeometry(0.21, 0.02, 0.3), 0xd8553d, 0.1 * s, 0, 0); c.rotation.z = 0.22 * s; const p = mesh(o, new T.BoxGeometry(0.19, 0.03, 0.27), 0xffffff, 0.1 * s, 0.02, 0); p.rotation.z = 0.22 * s; } }
    mesh(it("cup", R), new T.CylinderGeometry(0.06, 0.05, 0.13, 14), 0xffffff, 0, -0.05, 0.08);
    mesh(it("bread", R), new T.SphereGeometry(0.075, 10, 8), 0xd98d3d, 0, -0.05, 0.08);
    mesh(it("pen", R), new T.CylinderGeometry(0.012, 0.012, 0.22, 6), 0xf2b632, 0, -0.06, 0.05).rotation.x = 0.5;
    { const o = (items.umbrella = J(g, 0, 0, 0)); mesh(o, new T.CylinderGeometry(0.016, 0.016, 1.15, 6), 0x555555, -0.3, 1.72, 0.27);
      const c = mesh(o, new T.SphereGeometry(0.86, 12, 6, 0, 6.3, 0, 1.0), new T.MeshLambertMaterial({ color, side: T.DoubleSide, flatShading: true, transparent: true, opacity: 0.5, depthWrite: false }), -0.18, 1.6, 0.12); c.scale.y = 0.85; }
    this.q = { h: 0.93, pitch: 0, legs: [0, 0, 0, 0], foot: [0, 0], sL: [0.05, 0.1], sR: [0.05, 0.1], eL: 0.15, eR: 0.15, torso: 0, twist: 0, roll: 0, head: 0, hyaw: 0, tilt: 0, smile: 0 };
  }
  // 足首を (前後 z, 高さ y) に置くための股関節と膝の角度
  static leg(z, y, h) {
    const dy = h - y, d = Math.min(Math.hypot(z, dy), THIGH + SHIN - 0.004);
    const knee = Math.PI - Math.acos(clamp((THIGH * THIGH + SHIN * SHIN - d * d) / (2 * THIGH * SHIN), -1, 1));
    return [Math.atan2(z, dy) + knee / 2, knee];
  }
  arrived() { return this.path.length === 0; }
  goto(path) { this.path = path; }
  snap(x, z, yaw) { this.pos.set(x, 0, z); this.yaw = yaw; this.path = []; this.speed = 0; this.fresh = true; }

  update(dt, want) {
    this.t += dt;
    // 移動
    let v = 0;
    const ext = this.ext;                                      // 脳の記録で動かすとき。位置・向き・足の運びを外から受け取る
    if (ext) { this.pos.set(ext.x, 0, ext.z); this.yaw = ext.yaw; v = ext.v; }
    else if (this.path.length) {
      const p = this.path[0], dx = p[0] - this.pos.x, dz = p[1] - this.pos.z, d = Math.hypot(dx, dz);
      const last = this.path.length === 1, ty = Math.atan2(dx, dz), da = wrap(ty - this.yaw);
      this.yaw += clamp(da, -7 * dt, 7 * dt);
      v = want * (Math.abs(da) > 1.2 ? 0.25 : 1); if (last) v = Math.min(v, 0.5 + d * 2.6);
      const acc = 5 * dt; v = clamp(v, this.speed - acc * 1.6, this.speed + acc);
      const step = Math.min(d, v * dt);
      if (d > 1e-5) { this.pos.x += dx / d * step; this.pos.z += dz / d * step; }
      if (d - step < (last ? 0.02 : 0.16)) this.path.shift();
    } else if (this.face != null) this.yaw += clamp(wrap(this.face - this.yaw), -5 * dt, 5 * dt);
    this.speed = ext ? lerp(this.speed, v, 1 - Math.exp(-10 * dt)) : this.path.length ? v : Math.max(0, this.speed - 7 * dt);
    const moving = ext ? this.pose === "stand" && this.speed > 0.12 : this.path.length > 0, w = clamp(this.speed / 0.9, 0, 1), running = this.run && this.speed > 2.1;
    const P = POSE[moving ? "stand" : this.pose], G = moving ? (this.gesture === "umbrella" ? GEST.umbrella : GEST.none) : GEST[this.gesture];
    const q = this.q, s = this.seed, t = this.t, goal = { h: P.h, pitch: P.pitch || 0, legs: [0, 0, 0, 0], foot: [0, 0], torso: (P.torso || 0) + (G.torso || 0), twist: 0, roll: 0, head: G.head || 0, hyaw: 0, tilt: G.tilt || 0 };
    for (const n of ["sL", "sR"]) goal[n] = [...(G[n] || (this.pose === "sit" && !moving ? [0.55, 0.02] : this.pose === "floor" ? [0.9, 0] : [0.05, 0.1]))];
    for (const n of ["eL", "eR"]) goal[n] = G[n] ?? (this.pose === "sit" && !moving ? 0.75 : 0.18);
    let fast = 9;
    if (!P.legs) {                                             // 立つ・歩く・走る
      const duty = running ? 0.36 : 0.6; let S = running ? clamp(0.3 * this.speed, 0.6, 0.98) : clamp(0.34 + 0.2 * this.speed, 0.3, 0.74);
      if (ext) { this.phase = ext.phase % 1; this.cad = lerp(this.cad || 1, Math.max(0.6, ext.rate), 1 - Math.exp(-4 * dt)); S = clamp(this.speed * duty / this.cad, 0.1, 0.85); }
      else this.phase = (this.phase + this.speed * dt / (S / duty)) % 1;
      goal.h = lerp(0.93, running ? 0.86 : 0.9, w) + (running ? Math.sin(this.phase * 4 * Math.PI + 0.7) * 0.05 : -Math.cos(this.phase * 4 * Math.PI) * 0.032) * w;
      if (this.air > 0) goal.h += Math.max(0, Math.sin(this.air * 7)) * 0.2;
      for (let i = 0; i < 2; i++) {
        const p = (this.phase + i * 0.5) % 1; let z, y, r;
        if (p < duty) { const u = p / duty; z = S * (0.5 - u); r = u < 0.18 ? -0.28 * (1 - u / 0.18) : u > 0.62 ? 0.75 * ((u - 0.62) / 0.38) : 0; y = ANKLE + Math.max(0, r) * 0.13; }
        else { const u = (p - duty) / (1 - duty), e = u * u * (3 - 2 * u); z = S * (e - 0.5); y = ANKLE + 0.097 * (1 - u) + Math.sin(Math.PI * u) * (running ? 0.24 : 0.085); r = lerp(0.75, -0.28, e); }
        z *= w; r *= w; y = lerp(ANKLE, y, w); if (this.air > 0) y += Math.max(0, Math.sin(this.air * 7)) * 0.2;
        const [a, b] = HK.Avatar.leg(z, y, goal.h);
        goal.legs[i * 2] = a; goal.legs[i * 2 + 1] = b; goal.foot[i] = r;
      }
      const sw = Math.cos(this.phase * 2 * Math.PI) * w;        // 腕は反対の足と一緒に振る
      const amp = running ? 0.75 : 0.42 + 0.06 * this.speed;
      if (!G.sL) { goal.sL[0] += -sw * amp; goal.eL += (running ? 1.35 : 0.22) * w; }
      if (!G.sR) { goal.sR[0] += sw * amp; goal.eR += (running ? 1.35 : 0.22) * w; }
      goal.twist += sw * 0.13; goal.roll += Math.sin(this.phase * 2 * Math.PI) * 0.035 * w; goal.torso += (running ? 0.2 : 0.045) * w;
      if (w > 0.05) fast = 40;
    } else { goal.legs = [...P.legs]; goal.foot = this.pose === "lie" ? [0.5, 0.5] : [0, 0]; }

    // 呼吸、重心の揺れ、疲れと機嫌による姿勢
    const br = Math.sin(t * (this.asleep ? 1.3 : 1.9) + s) * (this.asleep ? 0.03 : 0.014);
    goal.torso += br; goal.h += br * 0.15;
    if (!this.asleep) {
      goal.roll += Math.sin(t * 0.5 + s) * 0.018; goal.hyaw += Math.sin(t * 0.33 + s * 2) * 0.12 * (this.look ? 0.2 : 1); goal.head += Math.sin(t * 0.43 + s) * 0.03;
      goal.torso += this.fatigue * 0.09 + clamp(-this.mood, 0, 0.6) * 0.18; goal.head += this.fatigue * 0.1 + clamp(-this.mood, 0, 0.6) * 0.25;
    }
    // 動作ごとの細かい動き
    const gs = moving ? "" : this.gesture, bite = Math.max(0, Math.sin(t * 1.5 + s)) ** 2;
    if (gs === "eat") { goal.eR += bite * 0.95; goal.sR[0] += bite * 0.35; goal.head += bite * 0.05; }
    if (gs === "write") { goal.sR[1] += Math.sin(t * 6) * 0.05; goal.eR += Math.sin(t * 9.3) * 0.05; if (Math.sin(t * 0.55 + s) > 0.72) goal.head -= 0.42; }
    if (gs === "read") { goal.hyaw += Math.sin(t * 1.4) * 0.1; if (t * 0.21 % 1 < 0.08) goal.sR[1] -= 0.3; }
    if (gs === "lab") { goal.eR += Math.sin(t * 3) * 0.12; goal.sR[1] += Math.sin(t * 1.7) * 0.12; }
    if (gs === "pet") { goal.sR[0] += Math.sin(t * 3.2) * 0.14; goal.eR += Math.cos(t * 3.2) * 0.12; }
    if (gs === "music") { goal.head += Math.sin(t * 4.4) * 0.1; goal.roll += Math.sin(t * 2.2) * 0.05; }
    if (gs === "cheer") { goal.sL[1] += Math.sin(t * 9) * 0.14; goal.sR[1] += Math.sin(t * 9) * 0.14; }
    if (gs === "stretch") goal.roll += Math.sin(t * 1.6) * 0.12;
    // 話す・聞く
    if (this.talk > 0 && !this.asleep) {
      const e = Math.min(1, this.talk), a = 0.5 + 0.5 * Math.sin(t * 2.3 + s), b = 0.5 + 0.5 * Math.sin(t * 3.1 + 1.3);
      goal.sR = [lerp(goal.sR[0], 0.45 + a * 0.45, e), lerp(goal.sR[1], 0.12 + b * 0.22, e)]; goal.eR = lerp(goal.eR, 1.25 + 0.45 * Math.sin(t * 4.1), e);
      if (!moving && !["read", "umbrella"].includes(gs)) { goal.sL = [0.3 + b * 0.35, 0.15 + a * 0.12]; goal.eL = 1.05 + 0.35 * Math.sin(t * 3.4 + 2); }
      goal.head += Math.sin(t * 5.2) * 0.05 - (goal.head > 0.2 ? goal.head * 0.6 : 0); goal.tilt += Math.sin(t * 1.7) * 0.07;
    }
    if (this.nod > 0) goal.head += Math.max(0, Math.sin(t * 6.5)) * 0.18 * this.nod;
    if (this.look && !this.asleep) {
      const da = wrap(Math.atan2(this.look.x - this.pos.x, this.look.z - this.pos.z) - this.yaw);
      if (Math.abs(da) < 2.5) { goal.hyaw = clamp(da * 0.62, -1.0, 1.0); goal.twist += clamp(da * 0.38, -0.5, 0.5); if (goal.head > 0.15) goal.head *= 0.45; }
    }
    // なめらかに近づける
    const f = this.fresh ? 1 : 1 - Math.exp(-9 * dt), fl = this.fresh ? 1 : 1 - Math.exp(-fast * dt); this.fresh = false;
    for (const n of ["torso", "twist", "roll", "head", "hyaw", "tilt", "eL", "eR"]) q[n] = lerp(q[n], goal[n], f);
    q.pitch = lerp(q.pitch, goal.pitch, 1 - Math.exp(-5 * dt) + (f === 1 ? 1 : 0)); q.pitch = clamp(q.pitch, -1.6, 0);
    for (const n of ["sL", "sR"]) for (const i of [0, 1]) q[n][i] = lerp(q[n][i], goal[n][i], f);
    q.h = lerp(q.h, goal.h, fl); for (let i = 0; i < 4; i++) q.legs[i] = lerp(q.legs[i], goal.legs[i], fl); for (const i of [0, 1]) q.foot[i] = lerp(q.foot[i], goal.foot[i], fl);
    q.smile = lerp(q.smile, this.mood, 1 - Math.exp(-3 * dt));

    this.root.position.copy(this.pos); this.root.rotation.y = this.yaw;
    this.hips.position.y = q.h; this.hips.rotation.set(q.pitch, -q.twist * 0.5, 0);
    this.torso.rotation.set(q.torso, q.twist * 1.5, q.roll);
    this.head.rotation.set(q.head - q.torso * 0.6, q.hyaw, q.tilt, "YXZ");
    this.arms.forEach((A, i) => { const S = i ? q.sR : q.sL; A.a.rotation.set(-S[0], 0, A.s * S[1]); A.e.rotation.x = -(i ? q.eR : q.eL); });
    this.legs.forEach((L, i) => { const a = q.legs[i * 2], b = q.legs[i * 2 + 1]; L.th.rotation.x = -a; L.kn.rotation.x = b; L.f.rotation.x = q.foot[i] + a - b; });
    // 顔
    const blink = this.asleep || (t * 0.31 + s) % 1 < 0.035; this.eyes.forEach((e) => (e.scale.y = blink ? 0.12 : 1.15));
    const talking = this.talk > 0.2 && !this.asleep, o = Math.abs(Math.sin(t * 9)) * (0.6 + 0.4 * Math.sin(t * 5.3));
    this.open.visible = talking && o > 0.22; this.open.scale.y = 0.35 + o * 0.8;
    const md = q.smile; this.mouths.smile.visible = !this.open.visible && md > 0.05; this.mouths.sad.visible = !this.open.visible && md < -0.08; this.mouths.flat.visible = !this.open.visible && md <= 0.05 && md >= -0.08;
    this.brows.forEach((b, i) => { b.rotation.z = (i ? -1 : 1) * clamp(-md, 0, 0.5) * 0.9; b.position.y = 0.3 + clamp(md, 0, 0.4) * 0.04; });
    for (const n in this.items) this.items[n].visible = !this.asleep && (this.item === n) && (n === "umbrella" || !moving);
  }
  headTop(v) { return this.head.getWorldPosition(v).setY(v.y + 0.72); }
};
})();
