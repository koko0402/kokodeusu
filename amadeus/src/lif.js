// LIF（漏れ積分発火）ニューロンの集団。式は brain/engine/lif.py と同じ、1ミリ秒刻み。
export class Rng {
  constructor(seed = 0) { this.s = (seed * 2654435761 + 1013904223) >>> 0 || 1; }
  next() { let x = this.s; x ^= x << 13; x >>>= 0; x ^= x >>> 17; x ^= x << 5; this.s = x >>> 0; return this.s / 4294967296; }
  int(n) { return Math.floor(this.next() * n); }
  normal() { return Math.sqrt(-2 * Math.log(1 - this.next())) * Math.cos(6.283185307 * this.next()); }
  pick(a) { return a[this.int(a.length)]; }
  shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = this.int(i + 1);[a[i], a[j]] = [a[j], a[i]]; } return a; }
}
const TN = 65536, GAUSS = new Float32Array(TN);
{ const r = new Rng(77); for (let i = 0; i < TN; i++) GAUSS[i] = r.normal(); }

export class LIF {
  constructor(n, p = {}, rng = new Rng(1)) {
    Object.assign(this, { tauM: 10, tauS: 5, vth: 15, tref: 2, tauA: 300, aInc: 0, noise: 0, tauA2: 30000, a2Inc: 0 }, p);
    this.rng = rng; this.grow(n);
  }
  grow(n) {
    for (const k of ['v', 'i', 'a', 'a2', 'ref']) { const o = this[k]; this[k] = new Float32Array(n); if (o) this[k].set(o.subarray(0, Math.min(n, o.length))); }
    this.spk = new Int32Array(n); this.ns = 0; this.n = n;
  }
  reset() { for (const k of ['v', 'i', 'a', 'a2', 'ref']) this[k].fill(0); this.ns = 0; }
  // drive(j)：外からの電流 [mV]。発火した細胞の番号を spk に入れて、数を返す
  step(drive, per = 1, inh = 0, n = this.n) {
    const { v, i, a, a2, ref, spk } = this, ds = Math.exp(-1 / this.tauS), da = Math.exp(-1 / this.tauA), da2 = Math.exp(-1 / this.tauA2), k = 1 / this.tauM;
    let g = (this.rng.next() * TN) | 0, ns = 0; const nz = this.noise;
    for (let j = 0; j < n; j++) {
      g = (g + 1) & (TN - 1);
      if (ref[j] <= 0) {
        v[j] += (-v[j] + i[j] + (drive ? drive[per === 1 ? j : (j / per) | 0] : 0) - a[j] - a2[j] - inh) * k + GAUSS[g] * nz;
        if (v[j] >= this.vth) { v[j] = 0; ref[j] = this.tref; a[j] += this.aInc; a2[j] += this.a2Inc; spk[ns++] = j; }
      }
      ref[j] -= 1; a[j] *= da; a2[j] *= da2; i[j] *= ds;
    }
    this.ns = ns; return ns;
  }
}
