// 口を開くかどうか：いまの様子から「話す・聞く・黙る」の細胞が競い合う。結果のあと、相手の反応でだけ結合が変わる。
// brain/core/will.py（Izhikevich 2007 の考え方：発火の跡 × あとから届くドーパミン）を小さくしたもの。
import { LIF, Rng } from './lif.js';
export const ACTS = ['話す', '聞く', '黙る'], FE = ['予想がある', '思い出した', '聞きたい', 'さみしい', '眠い', '相手がいる', '返事がない', '夜おそい', 'いつも'];
const PA = 20;
export class Will {
  constructor(seed = 0) { this.rng = new Rng(seed + 71); this.w = FE.map((f) => [0.5, 0.5, 0.5]); this.v = FE.map(() => 0); this.act = new LIF(3 * PA, { noise: 1.5 }, this.rng); this.dull = 0; this.plastic = true;
    // 生まれつきの傾き（人が決めた）：言いたいことがあれば話す側、聞きたければ聞く側、眠ければ黙る側
    const s = (f, a, x) => { this.w[FE.indexOf(f)][a] = x; }; s('予想がある', 0, 0.9); s('思い出した', 0, 0.75); s('聞きたい', 1, 0.95); s('さみしい', 0, 0.75); s('さみしい', 1, 0.7); s('眠い', 2, 0.9); s('返事がない', 2, 0.8); s('夜おそい', 2, 0.7); s('いつも', 2, 0.9); }
  choose(st, can = [true, true, true], ms = 80) {
    const on = FE.map((f, i) => st[f] || 0), d = new Float32Array(3); let n = 0; on.forEach((x) => { n += x; });
    for (let a = 0; a < 3; a++) { for (let i = 0; i < on.length; i++) d[a] += on[i] * this.w[i][a]; d[a] = can[a] ? 10 + 16 * d[a] / (n || 1) - (a === 2 ? this.dull : 0) : 0; }
    this.act.reset(); const inh = [0, 0, 0], c = [0, 0, 0], dr = new Float32Array(3);
    for (let t = 0; t < ms; t++) {
      for (let a = 0; a < 3; a++) dr[a] = d[a] - inh[a]; const s = this.act.step(dr, PA), k = [0, 0, 0];
      for (let q = 0; q < s; q++) k[(this.act.spk[q] / PA) | 0]++; const tot = k[0] + k[1] + k[2];
      for (let a = 0; a < 3; a++) { inh[a] = inh[a] * 0.9 + 0.35 * (tot - k[a]); c[a] += k[a]; }
    }
    const a = c.indexOf(Math.max(...c)); this.dull = a === 2 ? Math.min(6, this.dull + 0.25) : 0;
    this.count = c; return { a, trace: on };
  }
  // r：うれしい＋1 〜 いや−1。予想との差だけが結合を変える
  feel(ch, r, lr = 0.12) {
    if (!this.plastic) return 0; let n = 0, v = 0; ch.trace.forEach((x, i) => { n += x; v += x * this.v[i]; }); v /= n || 1; const d = r - v;
    ch.trace.forEach((x, i) => { this.v[i] += 0.15 * d * x; this.w[i][ch.a] = Math.min(1.4, Math.max(0, this.w[i][ch.a] + lr * d * x)); }); return d;
  }
}
