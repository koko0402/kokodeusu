// 考えの流れ：概念の皮質 ⇄ 考えの舞台。brain/core/thinker.py の回路を JS に移したもの。
// 違い：概念どうしの結合は「集団と集団の間で1つの強さ」にまとめた（20×20本の平均にあたる）。実時間で動かすため。
import { LIF, Rng } from './lif.js';
export const K = 20, KG = 10;
export class Stream {
  constructor(cap = 420, seed = 0) {
    this.cap = cap; this.m = 0; this.rng = new Rng(seed + 11);
    this.C = new LIF(cap * K, { noise: 2.5, aInc: 0.3, tauA: 300 }, this.rng);
    this.G = new LIF(cap * KG, { noise: 2.5, aInc: 0.35, tauA: 300, a2Inc: 0.1, tauA2: 30000 }, this.rng);
    this.W = new Float32Array(cap * cap);              // 連想の結合（ヘッブ則で育つ）
    this.res = new Float32Array(cap * KG).fill(1);     // 舞台のシナプスに残っている伝達物質
    for (const k of ['cc', 'cg', 'x', 'bias', 'hot', 'rate', 'curC', 'curG', 'cap1']) this[k] = new Float32Array(cap);
    this.ic = this.ig = 0; this.loop = true; this.t = 0;
  }
  // 1ミリ秒。learn のときは「覚えるモード」：連想の結合を通る信号と舞台を止める
  step(learn = false) {
    const { m, W, cap, cc, cg, curC, curG, C, G, res } = this, di = Math.exp(-1 / 5);
    cc.fill(0); cg.fill(0);
    for (let s = 0; s < C.ns; s++) cc[(C.spk[s] / K) | 0]++;
    for (let s = 0; s < G.ns; s++) { const j = G.spk[s]; cg[(j / KG) | 0] += res[j]; res[j] *= 0.98; }
    for (let j = 0; j < m * KG; j++) res[j] += (1 - res[j]) / 800;
    for (let j = 0; j < m; j++) { curC[j] = cc[j] + (this.loop && !learn ? 4 * cg[j] : 0); curG[j] = 12 * cg[j] + 1.5 * cc[j]; }
    if (!learn) for (let a = 0; a < m; a++) if (cc[a] > 0) { const r = a * cap, n = cc[a]; for (let b = 0; b < m; b++) curC[b] += W[r + b] * n; }
    for (let j = 0; j < m; j++) { if (curC[j]) for (let q = j * K, e = q + K; q < e; q++) C.i[q] += curC[j]; if (!learn && curG[j]) for (let q = j * KG, e = q + KG; q < e; q++) G.i[q] += curG[j]; }
    this.ic = this.ic * di + 0.3 * C.ns; this.ig = this.ig * di + 0.6 * G.ns;
    C.step(this.bias, K, this.ic, m * K);
    if (learn) G.ns = 0; else G.step(null, 1, this.ig, m * KG);
    if (learn) this.hebb();
    for (let s = 0; s < G.ns; s++) this.hot[(G.spk[s] / KG) | 0]++;
    this.t++;
  }
  hebb(lr = this.lr || 0.024) {
    const { m, x, cc, C, W, cap } = this, d = Math.exp(-1 / 60);
    cc.fill(0); for (let s = 0; s < C.ns; s++) cc[(C.spk[s] / K) | 0]++;
    const on = []; for (let j = 0; j < m; j++) { x[j] *= d; if (x[j] > 1e-3) on.push(j); }
    for (let b = 0; b < m; b++) if (cc[b] > 0) {
      const f = cc[b] / K;
      for (const a of on) if (a !== b) { W[a * cap + b] = Math.min(2.5, W[a * cap + b] + lr * x[a] * f); W[b * cap + a] = Math.min(2.5, W[b * cap + a] + lr * x[a] * f); }
      let tot = 0; for (let a = 0; a < m; a++) tot += W[a * cap + b];      // 受け取る結合の合計に上限（恒常性）
      if (tot > 15) for (let a = 0; a < m; a++) W[a * cap + b] *= 15 / tot;
    }
    for (let b = 0; b < m; b++) x[b] += cc[b] / K;
  }
  // 出来事の語を順に聞いて、連想を育てる
  hear(ids, lr) {
    this.lr = lr; const keep = this.bias; this.bias = new Float32Array(this.cap); this.x.fill(0); this.C.ns = 0;
    const save = [this.C.v.slice(), this.C.i.slice(), this.C.a.slice()]; this.C.v.fill(0); this.C.i.fill(0);
    for (const w of ids) { this.bias[w] = 30; for (let t = 0; t < 80; t++) this.step(true); this.bias[w] = 0; for (let t = 0; t < 20; t++) this.step(true); }
    this.C.v.set(save[0]); this.C.i.set(save[1]); this.C.a.set(save[2]); this.C.ns = 0; this.bias = keep; this.x.fill(0);
  }
  // ms ミリ秒流して、舞台で 40Hz 以上で燃えている概念を返す
  run(ms) {
    this.hot.fill(0); for (let t = 0; t < ms; t++) this.step();
    const on = []; for (let j = 0; j < this.m; j++) { this.rate[j] = this.hot[j] / KG / ms * 1000; if (this.rate[j] >= 40) on.push(j); }
    return on;
  }
  add() { if (this.m >= this.cap) return -1; return this.m++; }
}
