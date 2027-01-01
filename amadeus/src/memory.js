// 海馬：出来事を1回で覚える。brain/core/events.py の考え方（語＋役の結びつきの細胞 → 出来事の細胞）を、
// 会話で語が増えつづけても動くように書き直したもの。結合は「ある所だけ」持つ（計算結果は全部持つのと同じ）。
import { LIF, Rng } from './lif.js';
import { rels } from './rules.js';
const NP = 3000, KE = 12;                               // 結びつきの細胞の数、出来事1つに割り当てる細胞の数
const hash = (s) => { let h = 2166136261; for (const c of s) { h ^= c.codePointAt(0); h = Math.imul(h, 16777619) >>> 0; } return h; };
export const key = (p) => p.f.map((x) => x.join('/')).sort().join('|') + (p.neg ? '|否' : '');
export class Hippo {
  constructor(seed = 0) {
    this.rng = new Rng(seed + 5); this.seed = seed; this.eps = []; this.inv = Array.from({ length: NP }, () => []);
    this.cc = new Map(); this.pair = new LIF(NP, { noise: 0.3 }, this.rng); this.byKey = new Map(); this.next = 1; this.id = new Map();
  }
  mask(name, p) { const r = new Rng(hash(name) ^ (this.seed * 7919)), o = []; for (let i = 0; i < NP; i++) if (r.next() < p) o.push(i); return o; }
  // 「語＋役」で燃える結びつきの細胞：語（11mV）と役（11mV）が重なった所だけがしきい値15mVを超える
  cells(w, r) {
    const k = w + '/' + r; if (this.cc.has(k)) return this.cc.get(k);
    const d = new Float32Array(NP); for (const i of this.mask('語' + w, 0.12)) d[i] += 11; for (const i of this.mask('役' + r, 0.25)) d[i] += 11;
    this.pair.reset(); const n = new Uint8Array(NP); for (let t = 0; t < 40; t++) { const s = this.pair.step(d); for (let q = 0; q < s; q++) n[this.pair.spk[q]]++; }
    const o = []; for (let i = 0; i < NP; i++) if (n[i] >= 2) o.push(i);
    this.cc.set(k, o); return o;
  }
  store(p, src, t, extra = {}) {
    const k = key(p); let e = this.byKey.get(k);
    if (e && extra.day !== undefined && e.day !== extra.day && e.src !== 'hyp') e = null;   // 同じ言葉でも、別の日の出来事は別の記憶
    if (e) { e.s = Math.min(1.5, e.s + 0.4); e.n++; if (src !== 'hyp' && e.src === 'hyp') { e.src = src; e.conf = 1; } e.t = t; Object.assign(e, extra); return e; }
    e = { id: this.next++, f: p.f.map((x) => [...x]), c: p.c, src, t, s: 1, n: 1, tired: 0, sal: 0, nx: [], pv: [], conf: 1, ...extra };
    for (const q of ['past', 'neg', 'want', 'prog']) if (p[q]) e[q] = 1;
    this.index(e); return e;
  }
  index(e) {
    const own = rels(e).filter((z) => /\|の$/.test(z[0])).flatMap((z) => [[z[1], 'の'], [z[2], 'の先']]);   // 「ケンの父はタロウ」は、ケンからもタロウからも思い出せる
    e.cells = [...new Set([...e.f, ...own].flatMap(([w, r]) => this.cells(w, r)))];
    for (const c of e.cells) this.inv[c].push(e); this.eps.push(e); this.id.set(e.id, e); this.byKey.set(key(e), e);
  }
  drop(e) {
    for (const c of e.cells) this.inv[c] = this.inv[c].filter((x) => x !== e);
    this.eps = this.eps.filter((x) => x !== e); this.id.delete(e.id); if (this.byKey.get(key(e)) === e) this.byKey.delete(key(e));
    for (const x of this.eps) { x.nx = x.nx.filter((q) => q !== e.id); x.pv = x.pv.filter((q) => q !== e.id); }
  }
  link(a, b) { if (a !== b) { if (!a.nx.includes(b.id)) a.nx.push(b.id); if (!b.pv.includes(a.id)) b.pv.push(a.id); } }
  // 手がかり [[語,役],...] から出来事を1つ思い出す。結びつきの細胞の発火が、出来事の細胞の競争に勝たせる
  recall(cue, { ok = () => true, need = 0, bias = null, ms = 40, noise = 1.2 } = {}) {
    const total = new Set(); for (const [w, r] of cue) for (const c of this.cells(w, r)) total.add(c);
    if (!total.size) return null;
    const on = [...total], pair = new LIF(on.length, { noise: 0.3 }, this.rng), d = new Float32Array(on.length).fill(22);   // 入力のない細胞は雑音（0.3mV）だけでは燃えないので、計算を省く
    const cand = new Map(); for (const c of total) for (const e of this.inv[c]) cand.set(e, (cand.get(e) || 0) + 1);
    const L = [...cand.keys()].filter((e) => cand.get(e) / total.size >= need && ok(e)); if (!L.length) return null;
    const at = new Map(L.map((e, i) => [e, i])), I = new Float32Array(L.length), dr = new Float32Array(L.length), cnt = new Float32Array(L.length);
    const ev = new LIF(L.length * KE, { noise, aInc: 0 }, this.rng); let inh = 0;
    const out = on.map((c) => this.inv[c].map((e) => at.get(e)).filter((i) => i !== undefined));
    const norm = L.map((e) => e.s ** 0.3 / Math.sqrt(e.cells.length));
    const off = L.map((e) => bias ? bias(e) - 6 * e.tired : 0);   // 飽きは、自然に浮かぶときだけ効く。わざわざ探すときは効かない
    for (let t = 0; t < ms; t++) {
      const s = pair.step(d); for (let i = 0; i < I.length; i++) I[i] *= 0.8;
      for (let q = 0; q < s; q++) for (const i of out[pair.spk[q]]) I[i] += norm[i];
      let mx = 1e-9; for (const x of I) if (x > mx) mx = x;
      for (let i = 0; i < L.length; i++) dr[i] = 26 * I[i] / mx + off[i];
      inh = inh * 0.8 + 0.12 * ev.step(dr, KE, inh);
      for (let q = 0; q < ev.ns; q++) cnt[(ev.spk[q] / KE) | 0]++;
    }
    let b = -1; for (let i = 0; i < L.length; i++) if (cnt[i] > 0 && (b < 0 || cnt[i] > cnt[b])) b = i;
    this.spikes = (this.spikes || 0) + cnt.reduce((a, x) => a + x, 0);
    return b < 0 ? null : { e: L[b], match: cand.get(L[b]) / total.size };
  }
  // 手がかりなしで自然に浮かぶ（ゆらぎ＋気になる度合い−飽き）
  drift(bias) {
    const L = this.eps.filter((e) => e.s > 0.1); if (!L.length) return null;
    let b = null, bv = -1e9; for (const e of L) { const v = bias(e) - 6 * e.tired + 4 * this.rng.normal(); if (v > bv) { bv = v; b = e; } } return b;
  }
  rest(k) { for (const e of this.eps) { e.tired *= k; e.sal *= 0.5 + k / 2; } }
}
