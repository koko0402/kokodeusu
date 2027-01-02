// 作りものの世界：なかまと性質のつながりを乱数で決める（常識では当てられない）
import { Rng } from '../src/lif.js';
export const KINDS = ['モク', 'ラピ', 'ドゥン', 'セロ', 'ニッカ', 'ボルグ'], V = [['食べる', 'を'], ['集まる', 'に'], ['動く', 'で'], ['好き', '対'], ['飲む', 'を'], ['使う', 'を'], ['隠れる', 'に'], ['嫌い', '対']];
const SY = 'アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワ';
const THING = ['石', '葉', '砂', '氷', '煙'];   // 種類が少ないので、ばらばらの性質でも偶然そろうことがある
export class World {
  constructor(seed) {
    const r = this.r = new Rng(seed + 900); this.shared = new Set(r.shuffle([...V]).slice(0, 4).map((v) => v[0])); this.ents = []; const used = new Set();
    for (const k of KINDS) { const base = {}; for (const [v] of V) base[v] = r.pick(THING); for (let i = 0; i < 5; i++) { let n; do { n = r.pick([...SY]) + r.pick([...SY]) + r.pick([...SY]); } while (used.has(n)); used.add(n); const a = {}; for (const [v] of V) a[v] = this.shared.has(v) ? base[v] : r.pick(THING); this.ents.push({ n, k, a }); } }
    this.seen = []; this.hid = []; for (const e of this.ents) for (const [v, ro] of V) (r.next() < 0.6 ? this.seen : this.hid).push({ e, v, ro });
  }
  fact({ e, v, ro }) { return { f: [[e.n, '主'], [e.a[v], ro], [v, '述']], c: v === '好き' || v === '嫌い' ? 'N' : 'V' }; }
  kind(e, k = e.k) { return { f: [[e.n, '主'], [k, '述']], c: 'N' }; }
  check(p) { const g = (r) => p.f.find((x) => x[1] === r)?.[0], e = this.ents.find((x) => x.n === g('主')), v = g('述'); const d = V.find((x) => x[0] === v); return e && d ? { ok: e.a[v] === g(d[1]), shared: this.shared.has(v), e, v } : null; }
}
