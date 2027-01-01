// 口の並べ方：例文を聞いて、「どんな気持ちのとき、次にどのつなぎの語を言うか」を覚える細胞。
// brain/core/grammar.py と同じ考え方。違いは、場面（伝える・たずねる・仮説 など）が複数の印で入ること。
import { LIF, Rng } from './lif.js';
const ENDS = new Set(['。', '？']);
export class Grammar {
  constructor(seed = 0, n = 4000) { this.n = n; this.rng = new Rng(seed + 31); this.inW = new Map(); this.out = []; this.ix = new Map(); this.w = []; this.cells = new LIF(n, { noise: 0.3 }, this.rng); this.cache = new Map(); this.seed = seed; }
  mask(k) { if (!this.inW.has(k)) { const r = new Rng(this.seed * 131 + [...k].reduce((a, c) => (a * 31 + c.codePointAt(0)) >>> 0, 7)), m = new Float32Array(this.n); for (let i = 0; i < this.n; i++) if (r.next() < 0.13) m[i] = 1; this.inW.set(k, m); } return this.inW.get(k); }
  // 印が2つ以上重なった細胞だけが燃える（1つ9mV、しきい値15mV）
  fire(feats) {
    const k = feats.join(' '); if (this.cache.has(k)) return this.cache.get(k);
    const d = new Float32Array(this.n); for (const f of feats) { const m = this.mask(f); for (let i = 0; i < this.n; i++) d[i] += 9 * m[i]; }
    this.cells.reset(); const c = new Uint8Array(this.n); for (let t = 0; t < 30; t++) { const s = this.cells.step(d); for (let q = 0; q < s; q++) c[this.cells.spk[q]]++; }
    const on = []; for (let i = 0; i < this.n; i++) if (c[i] >= 2) on.push(i); this.cache.set(k, on); return on;
  }
  feats(prev, left, ctx) { return ['前:' + prev, '場:' + ctx.join('+'), ...ctx.map((c) => '印:' + c), '残:' + [...left].sort().join(''), ...left.map((r) => '役:' + r), '次:' + prev + ':' + ctx[0]]; }
  // 例文：[['シロ','主'],['は'],['犬','述'],['です'],['。']]。語は捨てて、役の順番と、つなぎの語だけを覚える
  learn(seq, ctx, lr = 0.3) {
    const left = seq.filter((x) => x[1]).map((x) => x[1]); let prev = '始';
    for (const x of seq) {
      const sym = x[1] ? '<' + x[1] + '>' : x[0], on = this.fire(this.feats(prev, left, ctx));
      if (!this.ix.has(sym)) { this.ix.set(sym, this.out.length); this.out.push(sym); this.w.push(new Float32Array(this.n)); }
      const push = this.out.map((_, j) => this.score(on, j)), k = this.ix.get(sym);
      for (let j = 0; j < this.out.length; j++) { const err = (j === k ? 1 : 0) - push[j]; if (Math.abs(err) > 0.02) for (const i of on) this.w[j][i] += lr * err; }   // 手本との差で直す
      if (x[1]) left.splice(left.indexOf(x[1]), 1); prev = sym;
    }
  }
  score(on, j) { let s = 0; const w = this.w[j]; for (const i of on) s += w[i]; return on.length ? s / on.length : 0; }
  // 言いたいこと（役→語）と場面から文を並べる
  say(want, ctx, max = 24) {
    const left = Object.keys(want), out = []; let prev = '始';
    for (let n = 0; n < max; n++) {
      const on = this.fire(this.feats(prev, left, ctx)); let b = -1, bv = -9;
      for (let j = 0; j < this.out.length; j++) {
        const s = this.out[j], r = s[0] === '<' ? s.slice(1, -1) : null;
        if (r && !left.includes(r)) continue; if (ENDS.has(s) && left.length) continue;
        const v = this.score(on, j); if (v > bv) { bv = v; b = j; }
      }
      if (b < 0) break; const s = this.out[b];
      if (s[0] === '<') { const r = s.slice(1, -1); out.push(want[r]); left.splice(left.indexOf(r), 1); } else out.push(s);
      prev = s; if (ENDS.has(s)) break;
    }
    return out;
  }
}
