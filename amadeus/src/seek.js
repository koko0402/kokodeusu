// 考えが行きづまったときの回路。
//   1) もしも：起きたことのつながりを、別の相手や、その先の先に当てはめて思い描く。事実としては覚えない
//   2) 材料さがし：分かればいちばん多くのことを思いつけそうな空欄を見つけ、聞きたくなる
// 人が決めたこと：行きづまりの測り方、当てはめてよい相手の決め方（同じなかま）、見込みの数え方。
const g = (p, r) => p.f.find((x) => x[1] === r)?.[0];
const STATE = /^(わたし|あなた)$/;
const side = (p) => p.f.filter((x) => x[1] !== '主').map((x) => x.join('/')).sort().join('|') + (p.neg ? '否' : '');
export class Seek {
  constructor(mind) { this.m = mind; this.dry = 0; this.seen = new Map(); this.on = true; this.pick = true; this.kin = true; this.stat = { dream: 0, gap: 0 }; this.vary = {}; }
  // 新しいことを思いつかない考えが続くほど 1 に近づく
  feel(fresh) { this.dry += 0.08 * ((fresh ? 0 : 1) - this.dry); }
  same(x, y) { if (x === y) return true; const a = this.m.cats(x).map((z) => z.c); return a.length > 0 && this.m.cats(y).some((z) => a.includes(z.c)); }
  // 主語のない経験（「雨に濡れると体が冷える」）は、人のこととして扱う。x が人か：なかまをたどると人間に着く、または、話の中で人のすることをしていた
  person(x) {
    const q = this.m; if (!x) return false; if (STATE.test(x)) return true; if (this.pcN !== q.mem.eps.length) { this.pc = new Map(); this.pcN = q.mem.eps.length; } if (this.pc.has(x)) return this.pc.get(x);
    let L = [x], r = false; for (let i = 0; i < 4 && !r && L.length; i++) { r = L.includes('人間'); L = L.flatMap((y) => q.cats(y).map((z) => z.c)); }
    if (!r) r = q.mem.eps.some((e) => e.src === 'heard' && e.day !== undefined && e.c === 'V' && g(e, '主') === x && !q.cats(x).length && q.mem.eps.some((z) => z.src === 'child' && !g(z, '主') && g(z, '述') === g(e, '述')));
    this.pc.set(x, r); return r;
  }
  // その出来事を当てはめてよい相手：人と、なかまが同じことをすると知っているもの
  agents(a) {
    const q = this.m, v = g(a, '述'), S = new Set(); for (const e of q.mem.eps) { const x = g(e, '主'); if (!q.real(e) || !x || x.includes('の')) continue; if (STATE.test(x)) continue; if (this.person(x)) S.add(x); else if (a.c !== 'N' && e.c === a.c && g(e, '述') === v && !e.neg === !a.neg && e.f.length === a.f.length + 1) { S.add(x); for (const { c } of q.cats(x)) for (const o of q.members(c, x)) S.add(o.x); } }
    return [...S];
  }
  // p が起きたら次に何が起きるか。同じ相手の経験、誰にでもある経験、なかまの経験の順に頼る
  after(p) {
    const q = this.m, x = g(p, '主'), k = side(p), L = q.all(p.f.filter((z) => z[1] !== '主'), (e) => q.real(e) && e.nx.length > 0 && e.c === p.c && side(e) === k, 10, 0.3);
    const V = []; for (const e of L) { const y = g(e, '主'), c = y === x ? 1 : !y || STATE.test(y) ? (this.person(x) || !x ? 0.85 : 0.6) : !this.kin ? 0.7 : this.same(x, y) ? 0.7 : 0; if (c) for (const i of e.nx) { const n = q.mem.id.get(i); if (n && q.real(n)) V.push({ e, n, y, c }); } }
    if (!V.length) return null; const top = Math.max(...V.map((v) => v.c)), v = q.rng.pick(V.filter((z) => z.c === top)), f = v.n.f.map(([w, r]) => [w === v.y && x ? x : w, r]); if (this.person(x) && !f.some((z) => z[1] === '主')) f.unshift([x, '主']);
    return { p: { f, c: v.n.c, neg: v.n.neg }, conf: v.c, from: [v.e, v.n] };
  }
  dream(e) {
    const q = this.m; let a = e && e.nx.length && q.real(e) && g(e, '主') !== 'わたし' ? e : null; if (!a || q.rng.next() < 0.5) { const C = q.mem.eps.filter((z) => q.real(z) && z.nx.length && g(z, '主') !== 'わたし'); if (!C.length) return null; a = q.rng.pick(C); }
    const y = g(a, '主'); let x = y;
    if (!y || STATE.test(y)) { const A = this.agents(a); x = q.rng.next() < 0.3 || !A.length ? 'あなた' : q.rng.pick(A); }
    else { const mates = this.kin ? q.cats(y).flatMap(({ c }) => q.members(c, y).map((z) => z.x)) : q.mem.eps.filter((z) => g(z, '述') !== '' && q.cats(g(z, '主') || '').length).map((z) => g(z, '主')); if (mates.length && q.rng.next() < 0.85) x = q.rng.pick(mates); }
    const p = { f: [...(x ? [[x, '主']] : []), ...a.f.filter((z) => z[1] !== '主')], c: a.c, neg: a.neg }; let s = p, conf = 1; const from = [], path = new Set([side(p)]), deep = 1 + q.rng.int(3); let steps = 0;
    for (let i = 0; i < deep; i++) { const n = this.after(s); if (!n || path.has(side(n.p))) break; path.add(side(n.p)); s = n.p; conf *= n.conf; from.push(...n.from); steps++; if (x && g(s, '主') !== x) break; }
    if (!steps) return null; const k = (x || '') + '｜' + side(p) + '｜' + (g(s, '主') || '') + side(s);
    if (this.seen.has(k) || steps === 1 && q.mem.eps.some((z) => q.real(z) && g(z, '主') === x && side(z) === side(p) && z.nx.some((i) => { const n = q.mem.id.get(i); return n && side(n) === side(s); }))) return null;
    this.seen.set(k, 1); if (this.seen.size > 1500) this.seen.delete(this.seen.keys().next().value); this.stat.dream++;
    return { k, a: p, p: s, conf, from: [...new Set(from)].slice(0, 6), steps, x };
  }
  text(d) { const x = g(d.a, '主'), q = this.m, a = q.render(d.a.f, ['もし', d.a.c, ...(d.a.neg ? ['否'] : [])]).replace(/。$/, '、'), b = { ...d.p, f: d.p.f.filter((z) => !(z[1] === '主' && z[0] === x)) }; return a + q.say('仮説', b.f.length ? b : d.p); }
  // いま知っていることを1回だけ見渡して、なかまの顔ぶれと、誰のどの性質を知っているかを並べる
  survey() {
    const q = this.m, kinds = new Map(), has = new Map(); for (const e of q.mem.eps) {
      const x = g(e, '主'); if (!x || !q.real(e) || e.day !== undefined || STATE.test(x) || x.includes('の')) continue;
      if (q.isa(e)) { const c = g(e, '述'); if (!kinds.has(c)) kinds.set(c, new Set()); kinds.get(c).add(x); continue; }
      const fr = q.frame(e); if (!has.has(fr)) has.set(fr, new Map()); const M = has.get(fr); if (!M.has(x)) M.set(x, new Set()); M.get(x).add(q.rest(e));
    }
    return { kinds, has, sh: new Map(), un: new Map(), im: new Map() };
  }
  // 同じ見渡しの中では、同じことを2度推論しない
  sure(x, fr, s) { const k = x + '|' + fr; if (!s.im.has(k)) s.im.set(k, (this.m.imagine(x, fr)?.conf ?? 0) >= 0.5); return s.im.get(k); }
  // ふだんの考えの中では、見渡しを少しのあいだ使い回す（聞く直前には必ず見渡し直す）
  glance() { const q = this.m, k = q.mem.eps.filter((e) => q.real(e)).length; if (!this.view || this.viewK !== k || ++this.viewN > 30) { this.view = this.survey(); this.viewK = k; this.viewN = 0; } return this.view; }
  // その性質が、なかまなら同じになる見込み。知っている例を全部見比べ、偶然そろう割合と比べて決める
  shared(fr, s) {
    if (s.sh.has(fr)) return s.sh.get(fr); const H = s.has.get(fr) || new Map(), all = [...H.values()].map((v) => [...v][0]), n = new Map(); for (const v of all) n.set(v, (n.get(v) || 0) + 1);
    const luck = Math.min(0.8, Math.max(0.1, [...n.values()].reduce((a, k) => a + k * (k - 1), 0) / (all.length * (all.length - 1) || 1))); let L = 0;
    for (const [c, M] of s.kinds) { if (H.has(c)) L += 1; const V = [...M].filter((x) => H.has(x)).map((x) => H.get(x)); for (let i = 1; i < V.length; i++) L += [...V[i]].some((v) => V[0].has(v)) ? Math.log(0.9 / luck) : Math.log(0.1 / (1 - luck)); }
    L -= 1.4 * (this.vary[fr] || 0); const p = 1 / (1 + Math.exp(-Math.max(-5, Math.min(5, L)))); s.sh.set(fr, p); return p;
  }
  // 「なかまで似る性質だ」と分かるだけで、ほかのなかまについても思いつけるようになる数
  unlock(fr, s) {
    if (s.un.has(fr)) return s.un.get(fr); const q = this.m, H = s.has.get(fr) || new Map(), old = q.inh[fr] ?? 0.5, up = old + 0.25 * (1 - old), by = new Map(); let sum = 0;
    for (const [c, M] of s.kinds) { if (![...M].some((x) => H.has(x))) continue; let k = 0; for (const x of M) { if (H.has(x) || this.sure(x, fr, s)) continue; q.inh[fr] = up; const b = q.imagine(x, fr); q.inh[fr] = old; if (b && b.conf >= 0.5) k++; } by.set(c, k); sum += k; }
    if (q.inh[fr] === old && !(fr in q.inh)) delete q.inh[fr]; const r = { by, sum }; s.un.set(fr, r); return r;
  }
  // その性質が、そのなかまにも当てはまりそうか。なかまの誰かにあれば 1、なければ、となりのなかまのうち持っている割合
  fits(c, fr, s) {
    const H = s.has.get(fr) || new Map(), M = s.kinds.get(c) || new Set(), any = (k) => H.has(k) || [...(s.kinds.get(k) || [])].some((x) => H.has(x)); if ([...M].some((x) => H.has(x))) return 1;
    const ups = this.m.cats(c).map((z) => z.c), near = [...s.kinds.keys()].filter((k) => k !== c && !ups.includes(k) && !M.has(k) && (!ups.length || ups.some((u) => s.kinds.get(u)?.has(k)))), r = near.filter(any).length / (near.length + 1); return r >= 0.5 ? r : 0;
  }
  // 分かったら、いくつ新しく思いつけそうか：似る見込み ×（直接埋まる数 ＋ ほかのなかまで埋まる数）
  value(x, fr, s = this.survey()) {
    const q = this.m, H = s.has.get(fr) || new Map(), p = this.shared(fr, s), blank = (M, no) => [...M].filter((m) => m !== no && !H.has(m) && !this.sure(m, fr, s)).length, M = s.kinds.get(x);
    if (M) { const broad = [...M].some((m) => s.kinds.has(m)), u = this.unlock(fr, s); return this.fits(x, fr, s) * p * (blank(M) * (broad ? 0.6 * [...M].filter((m) => H.has(m)).length / M.size : 1) + (broad ? 0 : 0.7 * (u.sum - (u.by.get(x) || 0)))); }
    // 1人について聞く：なかまに例がなければ、その答えが最初の例になる
    let n = 0; for (const { c } of q.cats(x)) { const K = s.kinds.get(c); if (!K) continue; const ex = [...K].filter((m) => H.has(m)).length, i = q.inh[fr] ?? 0.5; if (i * (ex ? 1.25 : 0.85) >= 0.5) n = Math.max(n, this.fits(c, fr, s) * blank(K, x)); } return 0.3 + 0.9 * p * n;
  }
  weigh(v) { return 0.6 + 0.6 * Math.tanh(v / 4); }
  // 聞く直前に、見込みを今の知識で数え直す（前の答えで、もう分かるようになったことは聞かない）
  refresh() { const q = this.m, L = q.ask.filter((o) => o.kind === '聞く' && o.fr !== '何:'); if (!L.length) { q.ask.sort((a, b) => b.w - a.w); return; } const s = this.survey(); for (const o of L) { const h = q.imagine(o.x, o.fr); o.v = h && h.conf >= 0.5 ? 0 : this.value(o.x, o.fr, s); o.w = this.weigh(o.v); } q.ask = q.ask.filter((o) => !(o.v < 0.3)); q.ask.sort((a, b) => b.w - a.w || (b.v ?? 0) - (a.v ?? 0)); }
  // 「それぞれ違う」と教わったら、その性質はなかまで似ないと覚える
  varies(fr) { this.m.inh[fr] = (this.m.inh[fr] ?? 0.5) * 0.6; this.vary[fr] = (this.vary[fr] || 0) + 1; }
  gap(e) {
    const q = this.m, x = e && g(e, '主'); if (!x || STATE.test(x) || x.includes('の')) return null; const C = q.cats(x); if (!C.length) return null; const c = q.rng.pick(C).c, s = this.glance();
    const F = [...s.has.keys()].filter((f) => !/^(ある|いる):/.test(f) && f !== '何:' && f.split(',').length === 1 && !f.endsWith(':より') && this.fits(c, f, s) > 0); if (!F.length) return null; const fr = q.rng.pick(F);
    const t = q.mine(x) && q.rng.next() < 0.5 ? x : c; if (q.askedOf.has(t + '|' + fr) || q.facts(t, fr).length) return null; if (this.sure(t, fr, s)) return null;
    const v = this.value(t, fr, s); return v >= 0.3 ? { x: t, fr, v } : null;
  }
  // 聞いたことを、なかまへ広げて考える：「ラピは石を飲む」なら、ラピのなかまで、まだ知らないのは誰か
  spread(e) {
    const q = this.m, x = g(e, '主'); if (!this.on || !q.real(e) || e.day !== undefined || !x || STATE.test(x)) return null; const fr = q.frame(e); if (/^(ある|いる):/.test(fr) || e.c === 'N' && e.f.length === 2) return null;
    let M = q.members(x, ''); if (!M.length) { const C = q.cats(x); if (!C.length) return null; M = q.members(q.rng.pick(C).c, x); }
    for (const { x: y } of q.rng.shuffle([...M])) if (!y.includes('の') && !q.facts(y, fr).length && !q.mem.eps.some((z) => z.src === 'hyp' && g(z, '主') === y && q.frame(z) === fr)) return { x: y, fr };
    return null;
  }
  // 1回の考えの中で、行きづまりの度合いに応じて働く
  step(e, T) {
    if (!this.on) return; const q = this.m;
    if (q.rng.next() < 0.5 * this.dry) { const z = this.gap(e); if (z) { const k = z.x + '|' + z.fr, w = this.weigh(z.v); if (!q.ask.some((o) => o.k === k)) { q.ask.push({ kind: '聞く', k, x: z.x, fr: z.fr, w, v: z.v, t: q.now }); this.stat.gap++; q.ask.sort((a, b) => b.w - a.w); q.ask.length = Math.min(q.ask.length, 30); } } }
    if (T.kind !== '思い出す' || q.rng.next() > 0.8 * this.dry) return;
    const d = this.dream(e); if (!d) return; T.kind = 'もしもを考える'; T.dream = d; T.p = d.p; T.from = d.from; T.conf = d.conf;
    // 口に出したくなるのは、聞いた話に出てきた相手や出来事につながる想像だけ。1つ話したら、しばらくは黙って想像する
    const W = new Set(q.mem.eps.filter((z) => z.src === 'heard').flatMap((z) => z.f.map((w) => w[0])).filter((w) => !STATE.test(w))), mine = W.has(d.x) || d.a.f.some(([w, r]) => r !== '主' && W.has(w));
    if (mine && q.now - (this.told || -1e15) > 600000) { q.want = q.want.filter((z) => z.act !== '想像'); q.desire('想像', d.from[0], 0.45 + 0.25 * Math.abs(q.feelOf(d.p)), d.from, d); }
    // 起きるかどうか自信のない想像は、確かめたくなる（答えは新しい材料になる）
    if (d.x && !STATE.test(d.x) && g(d.p, '主') === d.x && d.conf < 0.9 && d.p.c === 'V' && !d.p.neg && !this.person(d.x)) { const k = '確|' + d.x + side(d.p), p = { f: d.p.f, c: d.p.c, neg: d.p.neg }; if (!q.askedOf.has(k) && !q.ask.some((o) => o.k === k) && !q.facts(d.x, q.frame(p)).length) q.ask.push({ kind: 'ほんと', k, x: d.x, p2: p, w: 0.42 + (mine ? 0.15 : 0), t: q.now }); }
  }
  save() { return { dry: +this.dry.toFixed(3), seen: [...this.seen.keys()].slice(-400), stat: this.stat, vary: this.vary }; }
  load(s) { if (!s) return; this.dry = s.dry; this.seen = new Map(s.seen.map((k) => [k, 1])); this.stat = s.stat; this.vary = s.vary || {}; }
}
