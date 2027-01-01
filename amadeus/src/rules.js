// 考え方を自分で見つける回路。
//   1) 知っている事実を1つ伏せて、ほかの記憶を1〜2歩たどり、同じ答えに行き着く道をさがす
//   2) 道から固有の言葉を外して型にする（「AはBより大きい、BはCより大きい → AはCより大きい」など）
//   3) 型をほかの事実で試し、当たり・はずれを数える。当たる型だけを、まだ聞いていないことに使う
// 人が決めたこと：道の長さは2歩まで、数え方、使い始める基準。決めていないこと：どんな型があるか。
const g = (p, r) => p.f.find((x) => x[1] === r)?.[0];
export const USE = 0.6, NEED = 3, UNK = 0.2;
// 事実 → 二つのもののあいだの関係 [関係, 誰が, 何に]。日付のある出来事は使わない
export function rels(e) {
  if (e.rl) return e.rl; const o = [], x = g(e, '主'), v = g(e, '述');
  if (x && v && e.day === undefined && !e.neg && !e.want && !e.past) {
    const L = e.f.filter((z) => z[1] !== '主' && z[1] !== '述');
    const own = (w) => { const i = w.lastIndexOf('の'); return i > 0 && i < w.length - 1 ? [w.slice(0, i), w.slice(i + 1)] : null; };
    if (e.c === 'N' && !L.length) { const a = own(x), b = own(v); if (a) o.push([a[1] + '|の', a[0], v]); else if (b) o.push([b[1] + '|の', b[0], x]); else o.push(['|述', x, v]); }
    else { const k = L.find((z) => z[1] === 'より') || (L.length === 1 ? L[0] : null); if (k) o.push([[v, k[1], e.c, ...L.filter((z) => z !== k).map((z) => z.join('/'))].join('|'), x, k[0]]); else if (!L.length) o.push([v + '||' + e.c, x, '']); }
  }
  Object.defineProperty(e, 'rl', { value: o, configurable: true }); return o;
}
export function fact(R, a, b) {
  const [v, r, c, ...k] = R.split('|'); if (r === 'の') return { f: [[a + 'の' + v, '主'], [b, '述']], c: 'N' }; if (r === '述') return { f: [[a, '主'], [b, '述']], c: 'N' };
  return { f: [[a, '主'], ...(r ? [[b, r]] : []), ...k.map((z) => z.split('/')), [v, '述']], c };
}
export class Rules {
  constructor(mind) { this.m = mind; this.L = []; this.news = []; this.on = true; }
  key(h, body) { return h + ' ← ' + body.map(([r, d]) => (d < 0 ? '逆' : '') + r).join(' ＋ '); }
  score(r) { let a = 0, b = 0; for (const k in r.t) { const x = r.t[k]; if (x === 1) a++; else b += x === 0 ? 1 : UNK; } r.hit = a; r.miss = b; r.conf = a / (a + b + 1); return r.conf; }
  ok(r) { return r.hit >= NEED && r.conf >= USE; }
  near(x, max = 12) { const q = this.m, cue = ['主', 'の', 'の先', '述', 'より', 'を', 'に', '対', 'と', 'で'].map((r) => [x, r]); return q.all(cue, (e) => q.real(e) && rels(e).some((z) => z[1] === x || z[2] === x), max, 0); }
  hop(x, [R, d], max = 6) {
    if (!x) return []; const q = this.m, r = R.split('|')[1], cue = [[x, r === 'の' ? (d > 0 ? 'の' : 'の先') : d > 0 ? '主' : r]], i = d > 0 ? 1 : 2;
    return q.all(cue, (e) => q.real(e) && rels(e).some((z) => z[0] === R && z[i] === x), max, 0).map((e) => ({ y: rels(e).find((z) => z[0] === R && z[i] === x)[3 - i], e }));
  }
  // x から型の道をたどって行き着く先
  follow(x, body, skip = null) {
    let F = [{ y: x, from: [], seen: [x] }];
    for (const h of body) { const N = []; for (const s of F.slice(0, 6)) for (const { y, e } of this.hop(s.y, h)) if (e !== skip && !s.seen.includes(y)) N.push({ y, from: [...s.from, e], seen: [...s.seen, y] }); F = N; }
    const u = new Map(); for (const s of F) if (!u.has(s.y)) u.set(s.y, s); return [...u.values()];
  }
  add(h, body, ex) { const k = this.key(h, body); let r = this.L.find((z) => z.k === k); if (!r) { r = { k, h, body, t: {}, hit: 0, miss: 0, conf: 0 }; this.L.push(r); } if (ex) r.t[ex] = 1; this.score(r); return r; }
  // 1つの事実を伏せて、別の道をさがす
  find(e) {
    const z = rels(e)[0]; if (!z) return; const [R, a, b] = z, q = this.m; if (!b) return;
    this.add(R, [[R, -1]]);                                                    // いちばん単純な問い「逆も成り立つ？」
    for (const s of q.rng.shuffle(this.near(a)).slice(0, 5)) {
      if (s === e) continue; for (const [S, c, d] of rels(s)) {
        const dir = c === a ? 1 : -1, y = c === a ? d : c; if (!y || y === a) continue; if (y === b) { this.add(R, [[S, dir]], a + '>' + b); continue; }
        for (const u of this.near(y, 8)) if (u !== e && u !== s) for (const [U, c2, d2] of rels(u)) { const k = c2 === y && d2 === b ? 1 : d2 === y && c2 === b ? -1 : 0; if (k) this.add(R, [[S, dir], [U, k]], a + '>' + b); }
      }
    }
  }
  many(R) { let n = 0, s = new Set(); for (const e of this.m.mem.eps) if (this.m.real(e)) for (const z of rels(e)) if (z[0] === R) { n++; s.add(z[1]); } return s.size ? n / s.size : 1; }
  // 型を1か所で試す。まだ聞いていないことに行き着いたら、それが思いつきになる
  test(r, a) {
    const q = this.m, kn = this.hop(a, [r.h, 1], 12), one = this.many(r.h) < 1.15, was = this.ok(r), out = [];
    for (const s of this.follow(a, r.body)) { if (s.y === a) continue; const k = a + '>' + s.y; if (kn.some((z) => z.y === s.y)) r.t[k] = 1; else if (one && kn.length) r.t[k] = 0; else { if (!one) r.t[k] = UNK; out.push(s); } }
    this.score(r); if (!was && this.ok(r) && !r.told) { r.told = 1; this.news.push(r); } return out;
  }
  // 1回の考え：型をさがす／試す
  step(e) {
    if (!this.on) return null; const q = this.m; if (q.rng.next() < 0.4) { this.find(e || q.rng.pick(q.mem.eps)); this.trim(); return null; }
    if (!this.L.length) return null; let b = null, bv = -9; for (const r of this.L) { const v = r.conf + 1 / Math.sqrt(1 + Object.keys(r.t).length) + 0.5 * q.rng.next(); if (v > bv) { bv = v; b = r; } }
    const [S, d] = b.body[0], C = q.mem.eps.filter((z) => q.real(z) && rels(z).some((w) => w[0] === S)); if (!C.length) return null;
    const a = rels(q.rng.pick(C)).find((w) => w[0] === S)[d > 0 ? 1 : 2]; if (!a) return null; const P = this.test(b, a); if (!this.ok(b) || !P.length) return null; const s = q.rng.pick(P);
    return { p: fact(b.h, a, s.y), conf: Math.min(0.95, b.conf), from: s.from, rule: b.k };
  }
  trim() { if (this.L.length > 80) { this.L.sort((a, b) => (b.conf + 1 / (1 + Object.keys(b.t).length)) - (a.conf + 1 / (1 + Object.keys(a.t).length))); this.L.length = 60; } }
  // 質問されたとき：当たる型で答えをさがす。b が空なら「何・誰」、あれば「はい／いいえ」
  solve(R, a, b) {
    for (const r of this.L.filter((z) => z.h === R && this.ok(z)).sort((x, y) => y.conf - x.conf)) { const s = this.follow(a, r.body).find((z) => z.y !== a && (!b || z.y === b)); if (s) return { p: fact(R, a, s.y), conf: Math.min(0.95, r.conf), from: s.from, rule: r.k }; }
    return null;
  }
  oneway(R) { const r = this.L.find((z) => z.k === this.key(R, [[R, -1]])); return !!r && Object.keys(r.t).length >= 5 && r.conf < 0.1; }   // 逆は成り立たない、と経験から分かっている
  text(r) {
    const V = ['A', 'B', 'C'], n = r.body.length, L = r.body.map(([R, d], i) => d > 0 ? fact(R, V[i], V[i + 1]) : fact(R, V[i + 1], V[i])); return L.map((p) => this.m.say('伝える', p)).join('') + 'それなら、' + this.m.say('伝える', fact(r.h, 'A', V[n]));
  }
  save() { return this.L.filter((r) => r.hit >= 1 || r.body.length === 1).map(({ k, h, body, t, told }) => ({ k, h, body, t, told })); }
  load(L) { this.L = L || []; for (const r of this.L) this.score(r); }
}
