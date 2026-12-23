// 箱庭の地形と建物、歩ける場所の地図（経路さがし）、時刻による明るさ。
// 座標の向き: x は右、z は手前、y は上。1 = およそ1m。体の身長が約1.9。
(() => {
"use strict";
const T = THREE;
const HK = (window.HK = window.HK || {});
const mats = new Map();
const mat = (c, o = {}) => {
  const key = c + JSON.stringify(o);
  if (!mats.has(key)) mats.set(key, new T.MeshLambertMaterial({ color: c, ...o }));
  return mats.get(key);
};
HK.mat = mat;
const X0 = -20, Z0 = -10, X1 = 20, Z1 = 13, CELL = 0.35;
const NX = Math.round((X1 - X0) / CELL), NZ = Math.round((Z1 - Z0) / CELL);

HK.buildWorld = (scene) => {
  const root = new T.Group();
  scene.add(root);
  const blocked = new Uint8Array(NX * NZ);
  const block = (x0, z0, x1, z1, pad = 0.28) => {
    for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) {
      const x = X0 + (i + 0.5) * CELL, z = Z0 + (j + 0.5) * CELL;
      if (x > x0 - pad && x < x1 + pad && z > z0 - pad && z < z1 + pad) blocked[j * NX + i] = 1;
    }
  };
  const add = (geo, m, x, y, z, parent = root, cast = true) => {
    const o = new T.Mesh(geo, m);
    o.position.set(x, y, z);
    o.castShadow = cast; o.receiveShadow = true;
    parent.add(o);
    return o;
  };
  const box = (w, h, d, c, x, y, z, parent, cast) => add(new T.BoxGeometry(w, h, d), mat(c), x, y + h / 2, z, parent, cast);
  const cyl = (r0, r1, h, c, x, y, z, seg = 14, parent) => add(new T.CylinderGeometry(r0, r1, h, seg), mat(c), x, y + h / 2, z, parent);
  const flat = (w, d, c, x, z, y = 0.02) => box(w, 0.04, d, c, x, y - 0.02, z, root, false);
  const slab = (w, d, r, h, c, y) => {
    const s = new T.Shape(), a = w / 2, b = d / 2;
    s.moveTo(-a + r, -b); s.lineTo(a - r, -b); s.quadraticCurveTo(a, -b, a, -b + r); s.lineTo(a, b - r);
    s.quadraticCurveTo(a, b, a - r, b); s.lineTo(-a + r, b); s.quadraticCurveTo(-a, b, -a, b - r);
    s.lineTo(-a, -b + r); s.quadraticCurveTo(-a, -b, -a + r, -b);
    const g = new T.ExtrudeGeometry(s, { depth: h, bevelEnabled: false });
    const m = new T.Mesh(g, mat(c));
    m.rotation.x = Math.PI / 2;
    m.position.set((X0 + X1) / 2, y, (Z0 + Z1) / 2);
    m.receiveShadow = true;
    root.add(m);
  };
  // 箱庭の台（木の箱に土と芝）
  slab(41, 24, 1.6, 0.5, 0x8fbf6a, 0);
  slab(41, 24, 1.6, 0.7, 0xa9784f, -0.5);
  slab(43, 26, 2, 0.6, 0x7a4f30, -1.2);

  // 道
  const road = 0xe6d3ac;
  flat(37, 1.9, road, 0, 2.4, 0.025);
  flat(1.8, 1.6, road, -13, 1.2, 0.03);
  flat(1.8, 1.6, road, 10.5, 1.2, 0.03);
  {
    const pts = [];
    for (let i = 0; i <= 64; i++) { const a = i / 64 * Math.PI * 2; pts.push(new T.Vector3(9 + Math.cos(a) * 6.2, 0, 7.8 + Math.sin(a) * 3)); }
    const g = new T.RingGeometry(0.86, 1.1, 64);
    const m = add(g, mat(road), 9, 0.03, 7.8, root, false);
    m.rotation.x = -Math.PI / 2; m.scale.set(6.35, 3.05, 1);
    flat(1.7, 2.6, road, 9, 4.0, 0.028);
  }

  // 建物の外形。手前と右の壁は低くして中が見えるようにする
  const building = (x0, z0, x1, z1, wall, floor, doorX) => {
    const w = x1 - x0, d = z1 - z0, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, H = 2.7, L = 0.45, t = 0.2;
    flat(w, d, floor, cx, cz, 0.045);
    box(w + t, H, t, wall, cx, 0, z0); block(x0, z0 - 0.1, x1, z0 + 0.1);
    box(t, H, d, wall, x0, 0, cz); block(x0 - 0.1, z0, x0 + 0.1, z1);
    box(t, L, d, wall, x1, 0, cz); block(x1 - 0.1, z0, x1 + 0.1, z1);
    const a = doorX - 0.95, b = doorX + 0.95;
    box(a - x0, L, t, wall, (x0 + a) / 2, 0, z1); block(x0, z1 - 0.1, a, z1 + 0.1);
    box(x1 - b, L, t, wall, (b + x1) / 2, 0, z1); block(b, z1 - 0.1, x1, z1 + 0.1);
    box(0.16, 1.0, 0.3, 0x7a5236, a, 0, z1); box(0.16, 1.0, 0.3, 0x7a5236, b, 0, z1);
  };
  const windows = [];
  const windowAt = (x, y, z, w, h, side) => {
    const g = new T.Group();
    g.position.set(x, y, z);
    if (side) g.rotation.y = Math.PI / 2;
    root.add(g);
    box(w + 0.2, h + 0.2, 0.08, 0xffffff, 0, -h / 2 - 0.1, 0, g, false);
    const pane = new T.Mesh(new T.BoxGeometry(w, h, 0.1), new T.MeshBasicMaterial({ color: 0xbfe3ff }));
    pane.position.z = 0.02; g.add(pane); windows.push(pane);
    box(0.06, h, 0.14, 0xffffff, 0, -h / 2, 0.02, g, false);
  };

  // ---- 家 ----
  building(-19, -9, -6.5, 1, 0xf6e7d2, 0xd9ab7c, -13);
  windowAt(-8.6, 1.65, -8.88, 2.2, 1.0);
  windowAt(-18.88, 1.65, -3.4, 2.2, 1.0, true);
  const HOUSE = { x0: -19, x1: -6.5, z0: -9, z1: 1 };
  const SCHOOL = { x0: 3, x1: 18.6, z0: -9, z1: 1 };
  const beds = [];
  for (let k = 0; k < 4; k++) {
    const x = -17.8 + k * 1.95;
    box(1.3, 0.32, 2.6, 0x9a6a43, x, 0.05, -7.55);
    box(1.2, 0.2, 2.5, 0xfffdf6, x, 0.37, -7.55);
    box(1.3, 0.95, 0.12, 0x9a6a43, x, 0.05, -8.82);
    box(0.85, 0.14, 0.45, 0xffffff, x, 0.55, -8.45);
    const q = box(1.24, 0.1, 1.5, HK.COLORS[k], x, 0.56, -7.0);
    block(x - 0.65, -8.9, x + 0.65, -6.25, 0.1);
    beds.push({ x, z: -7.55, quilt: q });
  }
  // 食卓
  const chair = (x, z, yaw, c) => {
    const g = new T.Group(); g.position.set(x, 0, z); g.rotation.y = yaw; root.add(g);
    box(0.55, 0.07, 0.52, c, 0, 0.45, 0, g);
    box(0.55, 0.55, 0.07, c, 0, 0.52, -0.27, g);
    for (const sx of [-0.22, 0.22]) for (const sz of [-0.2, 0.2]) box(0.06, 0.45, 0.06, c, sx, 0, sz, g);
  };
  const table = (x, z, w, d, c, h = 0.82) => {
    box(w, 0.08, d, c, x, h - 0.08, z);
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) box(0.09, h - 0.08, 0.09, c, x + sx * (w / 2 - 0.12), 0, z + sz * (d / 2 - 0.12));
    block(x - w / 2, z - d / 2, x + w / 2, z + d / 2);
  };
  table(-8.9, -3.7, 1.5, 2.7, 0xb67a48);
  const dining = [[-10.0, -4.35, Math.PI / 2], [-10.0, -3.0, Math.PI / 2], [-7.8, -4.35, -Math.PI / 2], [-7.8, -3.0, -Math.PI / 2]];
  dining.forEach(([x, z, y]) => { chair(x, z, y, 0xd99a5b); block(x - 0.25, z - 0.25, x + 0.25, z + 0.25, 0.1); });
  const plates = dining.map(([x, z, y]) => {
    const g = new T.Group(); g.position.set(x + Math.sin(y) * 0.68, 0.82, z); root.add(g);
    cyl(0.24, 0.17, 0.04, 0xffffff, 0, 0, 0, 18, g);
    const f = cyl(0.12, 0.14, 0.09, 0xd98d3d, 0, 0.04, 0, 12, g);
    return { g, f };
  });
  // 居間
  flat(4.6, 3.4, 0xc9d9e8, -15.6, -2.6, 0.06);
  box(0.95, 0.42, 3.0, 0x5b7fa6, -18.2, 0.05, -2.4); box(0.25, 0.9, 3.0, 0x4d6e93, -18.65, 0.05, -2.4);
  block(-18.7, -3.9, -17.72, -0.9, 0.12);
  box(1.1, 0.5, 0.5, 0x3a3f4a, -14.6, 0.05, -5.0); block(-15.1, -5.2, -14.1, -4.8);          // 音楽を鳴らす台
  cyl(0.16, 0.16, 0.05, 0xf2b632, -14.6, 0.56, -5.0);
  box(0.55, 1.5, 1.4, 0x8a5c38, -6.95, 0.05, -7.6); block(-7.3, -8.4, -6.6, -6.8);
  for (let i = 0; i < 12; i++) box(0.34, 0.34, 0.09, [0xd8553d, 0x3f77b5, 0xe8b23a, 0x5a9a68][i % 4], -7.12, 0.25 + Math.floor(i / 6) * 0.62, -8.15 + (i % 6) * 0.2);

  // ---- 学校 ----
  building(3, -9, 18.6, 1, 0xeef0ea, 0xc99e6f, 10.5);
  windowAt(6.4, 1.7, -8.88, 2.4, 1.0); windowAt(13.6, 1.7, -8.88, 3.4, 1.0);
  box(0.1, 1.4, 4.6, 0x2f5d4a, 3.16, 0.95, -4.4); box(0.12, 0.08, 4.8, 0xb98556, 3.2, 0.85, -4.4);
  {
    const c = document.createElement("canvas"); c.width = 512; c.height = 156;
    const g = c.getContext("2d"); g.fillStyle = "#2f5d4a"; g.fillRect(0, 0, 512, 156);
    g.strokeStyle = g.fillStyle = "#f4f7ef"; g.lineWidth = 4; g.font = "700 40px sans-serif";
    g.fillText("脳と電気", 24, 58); g.beginPath();
    for (let i = 0; i <= 200; i++) { const x = 30 + i * 2.2, u = i % 66, y = 118 - (u > 28 && u < 33 ? 42 : u >= 33 && u < 38 ? -14 : 0); i ? g.lineTo(x, y) : g.moveTo(x, y); }
    g.stroke();
    const tx = new T.CanvasTexture(c); tx.colorSpace = T.SRGBColorSpace;
    const m = new T.Mesh(new T.PlaneGeometry(4.5, 1.37), new T.MeshLambertMaterial({ map: tx }));
    m.rotation.y = Math.PI / 2; m.position.set(3.23, 1.65, -4.4); root.add(m);
  }
  const desks = [];
  for (let k = 0; k < 4; k++) {
    const x = 5.7 + (k % 2) * 2.4, z = -5.7 + Math.floor(k / 2) * 2.6;
    table(x, z, 0.8, 1.25, 0xd9b27c); chair(x + 0.85, z, -Math.PI / 2, 0x6f8fae);
    block(x + 0.6, z - 0.25, x + 1.1, z + 0.25, 0.1);
    box(0.36, 0.02, 0.5, 0xffffff, x + 0.12, 0.82, z);
    desks.push([x + 0.85, z, -Math.PI / 2]);
  }
  table(14.0, -6.5, 4.4, 0.95, 0xe9ecef, 0.9);
  const flask = [];
  for (let i = 0; i < 4; i++) {
    const x = 12.5 + i * 1.0;
    const f = add(new T.ConeGeometry(0.15, 0.3, 14), new T.MeshLambertMaterial({ color: 0x7fd0e8, transparent: true, opacity: 0.9 }), x, 1.05, -6.4);
    cyl(0.045, 0.045, 0.14, 0xffffff, x, 1.17, -6.4, 10);
    flask.push(f);
  }
  // 図書館（学校の中の本棚）
  for (const x of [13.0, 15.0, 17.0]) {
    box(1.8, 1.25, 0.42, 0x8a5c38, x, 0.05, -4.1);
    for (let r = 0; r < 2; r++) for (let i = 0; i < 9; i++)
      box(0.13, 0.36 + ((i * 7 + r) % 3) * 0.04, 0.12, [0xd8553d, 0x3f77b5, 0xe8b23a, 0x5a9a68, 0xf4f0e6][(i * 3 + r + Math.round(x)) % 5], x - 0.7 + i * 0.175, 0.18 + r * 0.56, -3.86);
    block(x - 0.9, -4.3, x + 0.9, -3.85);
  }
  flat(6.0, 2.6, 0xe9c9b0, 15.0, -2.1, 0.06);
  const stools = [];
  for (let k = 0; k < 4; k++) { const x = 12.9 + k * 1.4; cyl(0.27, 0.27, 0.5, 0xf3f0e7, x, 0.05, -2.5, 18); stools.push([x, -2.5, 0]); block(x - 0.2, -2.7, x + 0.2, -2.3, 0.05); }

  // ---- 公園 ----
  const pond = add(new T.CylinderGeometry(1.75, 1.75, 0.06, 40), mat(0x6db7dc), 9, 0.03, 7.8, root, false);
  pond.scale.set(1.5, 1, 0.75); block(6.6, 6.7, 11.4, 8.9, 0);
  const trees = [];
  const tree = (x, z, s, c = 0x4f9150) => {
    const g = new T.Group(); g.position.set(x, 0, z); root.add(g); trees.push({ g, x, z });
    cyl(0.14 * s, 0.2 * s, 1.1 * s, 0x7a5236, 0, 0, 0, 8, g);
    for (const [dx, dy, dz, r] of [[0, 1.8, 0, 0.95], [0.5, 1.45, 0.2, 0.65], [-0.5, 1.5, -0.1, 0.7]])
      add(new T.IcosahedronGeometry(r * s, 1), mat(c), dx * s, dy * s, dz * s, g);
    block(x - 0.2, z - 0.2, x + 0.2, z + 0.2);
  };
  tree(17.9, 4.8, 1.25); tree(18.2, 10.8, 1.4, 0x5fa257); tree(1.2, 11.3, 1.3); tree(-1.2, -6.8, 1.35, 0x5fa257); tree(0.6, -3.2, 1.0);
  tree(-4.3, -8, 1.1); tree(-18.6, 11, 1.2); tree(-2.6, 7.4, 1.0, 0xe79bb0);
  const bench = (x, z, yaw) => {
    const g = new T.Group(); g.position.set(x, 0, z); g.rotation.y = yaw; root.add(g);
    box(1.8, 0.09, 0.5, 0xb67a48, 0, 0.42, 0, g); box(1.8, 0.4, 0.08, 0xb67a48, 0, 0.62, -0.26, g);
    box(0.1, 0.42, 0.4, 0x5a6068, -0.7, 0, 0, g); box(0.1, 0.42, 0.4, 0x5a6068, 0.7, 0, 0, g);
    block(x - 0.9, z - 0.3, x + 0.9, z + 0.3);
  };
  bench(13.6, 4.2, 0); bench(4.6, 4.2, 0);
  for (let i = 0; i < 46; i++) {
    const a = i * 2.4, r = Math.sqrt(i / 46), x = 3.2 + Math.cos(a) * r * 1.6, z = 11.4 + Math.sin(a) * r * 0.75;
    cyl(0.015, 0.015, 0.26, 0x4f9150, x, 0, z, 5);
    add(new T.SphereGeometry(0.085, 8, 6), mat([0xe8506a, 0xf7c948, 0xffffff, 0xb07ad9][i % 4]), x, 0.29, z);
  }
  block(1.7, 10.7, 4.7, 12.1, 0);
  // 庭（星を見る場所）
  flat(6.2, 2.7, 0xd6795c, -13, 8.1, 0.04);
  for (let i = 0; i < 26; i++) box(0.12, 0.55, 0.12, 0xffffff, -19.6 + i * 0.52, 0, 12.4);
  box(13.1, 0.09, 0.07, 0xffffff, -13.1, 0.32, 12.4);

  // 街灯
  const lamps = [];
  for (const [x, z] of [[-3.6, 3.8], [1.4, 3.8], [16.2, 3.8], [-18.4, 3.8]]) {
    cyl(0.05, 0.07, 2.5, 0x4a5058, x, 0, z, 8);
    const b = new T.Mesh(new T.SphereGeometry(0.19, 14, 10), new T.MeshBasicMaterial({ color: 0xffffff }));
    b.position.set(x, 2.6, z); root.add(b); lamps.push(b); block(x - 0.05, z - 0.05, x + 0.05, z + 0.05);
  }
  // 猫と犬
  const cat = new T.Group();
  { const c = 0x4b4a52;
    const b = add(new T.SphereGeometry(0.24, 14, 10), mat(c), 0, 0.22, 0, cat); b.scale.set(0.85, 0.9, 1.35);
    add(new T.SphereGeometry(0.17, 14, 10), mat(c), 0, 0.46, 0.27, cat);
    for (const s of [-1, 1]) { const e = add(new T.ConeGeometry(0.06, 0.13, 4), mat(c), 0.1 * s, 0.62, 0.25, cat); e.rotation.y = 0.8;
      add(new T.SphereGeometry(0.022, 6, 6), mat(0xffe27a), 0.06 * s, 0.49, 0.425, cat); }
    const t = add(new T.CylinderGeometry(0.035, 0.035, 0.5, 6), mat(c), 0, 0.42, -0.38, cat); t.rotation.x = 0.5; cat.tail = t; }
  cat.position.set(0.2, 0, 7.4); cat.rotation.y = 0.5; root.add(cat); block(0, 7.2, 0.4, 7.6, 0.1);
  const dog = new T.Group();
  { const c = 0xc98a4b, legs = [];
    box(0.3, 0.28, 0.66, c, 0, 0.3, 0, dog); box(0.27, 0.27, 0.3, c, 0, 0.5, 0.4, dog); box(0.14, 0.12, 0.16, 0xfaf1e2, 0, 0.51, 0.6, dog);
    box(0.05, 0.05, 0.04, 0x222222, 0, 0.6, 0.68, dog);
    for (const s of [-1, 1]) box(0.07, 0.2, 0.12, 0x7f5128, 0.16 * s, 0.56, 0.38, dog);
    for (const [x, z] of [[-0.1, 0.24], [0.1, 0.24], [-0.1, -0.24], [0.1, -0.24]]) {
      const p = new T.Group(); p.position.set(x, 0.34, z); dog.add(p);
      add(new T.BoxGeometry(0.09, 0.34, 0.09), mat(c), 0, -0.17, 0, p); legs.push(p);
    }
    const t = add(new T.BoxGeometry(0.06, 0.3, 0.06), mat(c), 0, 0.66, -0.36, dog); t.rotation.x = -0.5; dog.tail = t; dog.legs = legs; }
  dog.position.set(15, 0, 9); root.add(dog);

  // 雨・星・月
  const rainN = 1100, rp = new Float32Array(rainN * 6), rs = [];
  for (let i = 0; i < rainN; i++) rs.push([X0 + Math.random() * 40, Math.random() * 12, Z0 + Math.random() * 23]);
  const rg = new T.BufferGeometry(); rg.setAttribute("position", new T.BufferAttribute(rp, 3));
  const rain = new T.LineSegments(rg, new T.LineBasicMaterial({ color: 0xc8dcf0, transparent: true, opacity: 0.55 }));
  rain.frustumCulled = false; rain.visible = false; scene.add(rain);
  const sg = new T.BufferGeometry(), sp = [];
  for (let i = 0; i < 260; i++) { const a = Math.random() * 6.283, r = 45 + Math.random() * 30; sp.push(Math.cos(a) * r, -18 + Math.random() * 60, Math.sin(a) * r); }
  sg.setAttribute("position", new T.Float32BufferAttribute(sp, 3));
  const stars = new T.Points(sg, new T.PointsMaterial({ color: 0xffffff, size: 2.2, sizeAttenuation: false, transparent: true, opacity: 0 }));
  scene.add(stars);

  // 明かり
  const hemi = new T.HemisphereLight(0xffffff, 0x8a7a5a, 1.2); scene.add(hemi);
  const sun = new T.DirectionalLight(0xffffff, 2); scene.add(sun, sun.target);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.03;
  Object.assign(sun.shadow.camera, { left: -24, right: 24, top: 20, bottom: -20, near: 1, far: 90 });
  const roomA = new T.PointLight(0xffc98a, 0, 16, 1.2); roomA.position.set(-13, 3.2, -4); scene.add(roomA);
  const garden = new T.PointLight(0xffd9a8, 0, 15, 1.3); garden.position.set(-10, 3, 5); scene.add(garden);
  // 時刻, 空, 太陽の色, 太陽の強さ, 全体光の色, 全体光の強さ, 部屋の明かり
  const KEY = [
    [6, 0xf7c9a4, 0xffc89a, 1.2, 0xffe3cc, 1.3, 0.5], [7.5, 0xbfe0f2, 0xfff0d6, 2.2, 0xffffff, 1.55, 0], [12, 0xa9d8f2, 0xffffff, 2.6, 0xffffff, 1.7, 0],
    [15.5, 0xb4dcf0, 0xfff1d8, 2.4, 0xffffff, 1.6, 0], [17.3, 0xf5b183, 0xff9d5c, 2.1, 0xffdcc0, 1.25, 0.3], [18.6, 0x55598c, 0xc08aa0, 0.8, 0xb9b8e8, 1.15, 1],
    [20, 0x1d2750, 0x9fb4ff, 0.75, 0x8f9ee0, 1.05, 1], [22, 0x131b3d, 0x9fb4ff, 0.6, 0x7f90d8, 0.9, 0.75], [23.5, 0x0f1633, 0x9fb4ff, 0.55, 0x7685cc, 0.8, 0.12]];
  const ca = new T.Color(), cb = new T.Color(), sky = new T.Color();
  const mix = (a, b, f, out) => out.copy(ca.set(a)).lerp(cb.set(b), f);
  const setTime = (h, rainy) => {
    h = Math.min(23.49, Math.max(6, h));
    let i = 0; while (i < KEY.length - 2 && KEY[i + 1][0] <= h) i++;
    const A = KEY[i], B = KEY[i + 1], f = (h - A[0]) / (B[0] - A[0]), L = (n) => A[n] + (B[n] - A[n]) * f;
    mix(A[1], B[1], f, sky); if (rainy) sky.lerp(cb.set(h > 18 ? 0x2a3150 : 0x93a4b0), 0.8);
    scene.background = sky;
    mix(A[2], B[2], f, sun.color); sun.intensity = L(3) * (rainy ? 0.35 : 1);
    mix(A[4], B[4], f, hemi.color); hemi.intensity = L(5);
    const a = (h - 6) / 12.6 * Math.PI, night = h > 18.6;
    if (night) sun.position.set(14, 26, 14); else sun.position.set(-Math.cos(a) * 24, 9 + Math.sin(a) * 24, 16);
    roomA.intensity = L(6) * 34; garden.intensity = L(6) * 7;
    const lit = L(6) > 0.25;
    lamps.forEach((b) => b.material.color.set(lit ? 0xffe9b8 : 0xf4f4f0));
    windows.forEach((b) => b.material.color.copy(sky).lerp(cb.set(0xffffff), 0.25));
    stars.material.opacity = rainy ? 0 : Math.max(0, Math.min(1, (h - 18.6) / 1.2));
    return sky;
  };
  const setRain = (on, dt) => {
    rain.visible = on; if (!on) return;
    for (let i = 0; i < rainN; i++) {
      const s = rs[i]; s[1] -= dt * 14; if (s[1] < 0) s[1] += 12;
      // 屋根のある所（家と学校）の中には降らせない
      const inside = [HOUSE, SCHOOL].some((b) => s[0] > b.x0 && s[0] < b.x1 && s[2] > b.z0 && s[2] < b.z1);
      const y = inside ? -50 : s[1], o = i * 6;
      rp[o] = rp[o + 3] = s[0]; rp[o + 1] = y; rp[o + 4] = y + 0.42; rp[o + 2] = rp[o + 5] = s[2];
    }
    rg.attributes.position.needsUpdate = true;
  };

  // ---- 経路さがし（A*） ----
  const cx = (x) => Math.max(0, Math.min(NX - 1, Math.floor((x - X0) / CELL))), cz = (z) => Math.max(0, Math.min(NZ - 1, Math.floor((z - Z0) / CELL)));
  const px = (i) => X0 + (i + 0.5) * CELL, pz = (j) => Z0 + (j + 0.5) * CELL;
  const free = (x, z) => !blocked[cz(z) * NX + cx(x)];
  // いちばん近い歩ける場所。from があるときは、そこに近い側を選ぶ
  const nearest = (x, z, from) => {
    if (free(x, z)) return [x, z];
    let best = null, bd = 1e9;
    for (let j = Math.max(0, cz(z) - 8); j <= Math.min(NZ - 1, cz(z) + 8); j++) for (let i = Math.max(0, cx(x) - 8); i <= Math.min(NX - 1, cx(x) + 8); i++) {
      if (blocked[j * NX + i]) continue;
      let d = Math.hypot(px(i) - x, pz(j) - z);
      if (from) d += Math.hypot(px(i) - from[0], pz(j) - from[1]) * 0.05;
      if (d < bd) { bd = d; best = [px(i), pz(j)]; }
    }
    return best || [x, z];
  };
  const clear = (a, b) => {
    const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / (CELL * 0.4));
    for (let i = 0; i <= n; i++) if (!free(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)) return false;
    return true;
  };
  const DIR = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1.414], [1, -1, 1.414], [-1, 1, 1.414], [-1, -1, 1.414]];
  const path = (from, to) => {
    const S = nearest(from[0], from[1], to), E = nearest(to[0], to[1], S), tail = E[0] === to[0] && E[1] === to[1] ? [] : [to];
    if (clear(S, E)) return [E, ...tail];
    const s = cz(S[1]) * NX + cx(S[0]), e = cz(E[1]) * NX + cx(E[0]), ei = e % NX, ej = (e - ei) / NX;
    const g = new Float32Array(NX * NZ).fill(1e9), prev = new Int32Array(NX * NZ).fill(-1), heap = [[0, s]];
    g[s] = 0;
    const push = (v) => { let i = heap.push(v) - 1; while (i) { const p = (i - 1) >> 1; if (heap[p][0] <= v[0]) break; heap[i] = heap[p]; i = p; } heap[i] = v; };
    const pop = () => { const r = heap[0], v = heap.pop(); if (heap.length) { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && heap[c + 1][0] < heap[c][0]) c++; if (heap[c][0] >= v[0]) break; heap[i] = heap[c]; i = c; } heap[i] = v; } return r; };
    while (heap.length) {
      const c = pop()[1]; if (c === e) break;
      const i = c % NX, j = (c - i) / NX;
      for (const [di, dj, w] of DIR) {
        const a = i + di, b = j + dj; if (a < 0 || b < 0 || a >= NX || b >= NZ) continue;
        const n = b * NX + a; if (blocked[n] || (di && dj && (blocked[j * NX + a] || blocked[b * NX + i]))) continue;
        const v = g[c] + w; if (v < g[n] - 1e-4) { g[n] = v; prev[n] = c; push([v + Math.hypot(a - ei, b - ej), n]); }
      }
    }
    if (prev[e] < 0) return [E, ...tail];
    const cells = []; for (let c = e; c !== s; c = prev[c]) cells.push([px(c % NX), pz(Math.floor(c / NX))]);
    cells.reverse(); cells[cells.length - 1] = E;
    const out = []; let cur = S, i = 0;                       // まっすぐ行ける所はまとめて、角を減らす
    while (i < cells.length) { let j = cells.length - 1; while (j > i && !clear(cur, cells[j])) j--; out.push(cur = cells[j]); i = j + 1; }
    return [...out, ...tail];
  };
  const indoors = (x, z) => [HOUSE, SCHOOL].some((b) => x > b.x0 && x < b.x1 && z > b.z0 && z < b.z1);
  return { root, beds, dining, plates, desks, stools, flask, cat, dog, trees, setTime, setRain, path, free, nearest, indoors };
};
})();
