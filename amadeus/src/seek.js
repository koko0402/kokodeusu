// 考えが行きづまったときの回路。
//   1) もしも：起きたことのつながりを、別の相手や、その先の先に当てはめて思い描く。事実としては覚えない
//   2) 材料さがし：分かればいちばん多くのことを思いつけそうな空欄を見つけ、聞きたくなる
// 人が決めたこと：行きづまりの測り方、当てはめてよい相手の決め方（同じなかま）、見込みの数え方。
const g = (p, r) => p.f.find((x) => x[1] === r)?.[0];
const STATE = /^(わたし|あなた)$/;
const side = (p) => p.f.filter((x) => x[1] !== '主').map((x) => x.join('/')).sort().join('|') + (p.neg ? '否' : '');
export class Seek {
  constructor(mind) { this.m = mind; this.dry = 0; this.seen = new Map(); this.on = true; this.pick = true; this.kin = true; this.stat = { dream: 0, gap: 0 }; }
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
  // 分かったら、いくつ新しく思いつけそうか
  value(x, fr) { const q = this.m, M = q.members(x, ''), inh = q.inh[fr] ?? 0.5; let n = 0; for (const m of M) if (!q.facts(m.x, fr).length) { const h = q.imagine(m.x, fr); if (!h || h.conf < 0.5) n++; } return M.length ? n * inh * (M.some((m) => q.members(m.x, '').length) ? 0.6 : 1) : 0; }   // なかまの中にまた別のなかまがいる広いくくりは、割り引く
  weigh(v) { return 0.6 + 0.6 * Math.tanh(v / 2); }
  // 聞く直前に、見込みを今の知識で数え直す（前の答えで、もう分かるようになったことは聞かない）
  refresh() { const q = this.m; for (const o of q.ask) if (o.kind === '聞く' && o.fr !== '何:') { if (o.own === undefined) o.own = !q.members(o.x, '').length; const h = q.imagine(o.x, o.fr); o.v = h && h.conf >= 0.5 ? 0 : (o.own ? 0.5 : this.value(o.x, o.fr)) * (o.far ?? 1); o.w = this.weigh(o.v); } q.ask = q.ask.filter((o) => o.v !== 0); q.ask.sort((a, b) => b.w - a.w); }
  // 「それぞれ違う」と教わったら、その性質はなかまで似ないと覚える
  varies(fr) { this.m.inh[fr] = (this.m.inh[fr] ?? 0.5) * 0.6; }
  gap(e) {
    const q = this.m, x = e && g(e, '主'); if (!x || STATE.test(x) || x.includes('の')) return null; const C = q.cats(x); if (!C.length) return null; const c = q.rng.pick(C).c, M = q.members(c, '');
    const F = new Map(); const see = (z, k = 1) => { for (const f of q.facts(z)) if (f.c !== 'N' || f.f.length > 2) F.set(q.frame(f), Math.max(k, F.get(q.frame(f)) || 0)); }; for (const m of q.rng.shuffle([...M]).slice(0, 5)) see(m.x); for (const { c: up } of q.cats(c)) { see(up); for (const s of q.members(up, c).slice(0, 4)) see(s.x, 0.4); }   // となりのなかまの性質は、当てはまるかどうか怪しいので割り引く
    const fr = q.rng.pick([...F.keys()].filter((f) => !/^(ある|いる):/.test(f) && f.split(',').length === 1 && !f.endsWith(':より'))); if (!fr) return null;
    const own = q.mine(x) && q.rng.next() < 0.5, t = own ? x : c; if (q.askedOf.has(t + '|' + fr) || q.facts(t, fr).length) return null; const h = q.imagine(t, fr); if (h && h.conf >= 0.5) return null;
    const k = F.get(fr), v = (own ? 0.5 : this.value(c, fr)) * k; return v > 0 ? { x: t, fr, v, own, k } : null;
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
    if (q.rng.next() < 0.5 * this.dry) { const z = this.gap(e); if (z) { const k = z.x + '|' + z.fr, w = this.weigh(z.v); if (!q.ask.some((o) => o.k === k)) { q.ask.push({ kind: '聞く', k, x: z.x, fr: z.fr, w, v: z.v, own: z.own, far: z.k, t: q.now }); this.stat.gap++; q.ask.sort((a, b) => b.w - a.w); q.ask.length = Math.min(q.ask.length, 30); } } }
    if (T.kind !== '思い出す' || q.rng.next() > 0.8 * this.dry) return;
    const d = this.dream(e); if (!d) return; T.kind = 'もしもを考える'; T.dream = d; T.p = d.p; T.from = d.from; T.conf = d.conf;
    // 口に出したくなるのは、聞いた話に出てきた相手や出来事につながる想像だけ。1つ話したら、しばらくは黙って想像する
    const W = new Set(q.mem.eps.filter((z) => z.src === 'heard').flatMap((z) => z.f.map((w) => w[0])).filter((w) => !STATE.test(w))), mine = W.has(d.x) || d.a.f.some(([w, r]) => r !== '主' && W.has(w));
    if (mine && q.now - (this.told || -1e15) > 600000) { q.want = q.want.filter((z) => z.act !== '想像'); q.desire('想像', d.from[0], 0.45 + 0.25 * Math.abs(q.feelOf(d.p)), d.from, d); }
    // 起きるかどうか自信のない想像は、確かめたくなる（答えは新しい材料になる）
    if (d.x && !STATE.test(d.x) && g(d.p, '主') === d.x && d.conf < 0.9 && d.p.c === 'V' && !d.p.neg && !this.person(d.x)) { const k = '確|' + d.x + side(d.p), p = { f: d.p.f, c: d.p.c, neg: d.p.neg }; if (!q.askedOf.has(k) && !q.ask.some((o) => o.k === k) && !q.facts(d.x, q.frame(p)).length) q.ask.push({ kind: 'ほんと', k, x: d.x, p2: p, w: 0.42 + (mine ? 0.15 : 0), t: q.now }); }
  }
  save() { return { dry: +this.dry.toFixed(3), seen: [...this.seen.keys()].slice(-400), stat: this.stat }; }
  load(s) { if (!s) return; this.dry = s.dry; this.seen = new Map(s.seen.map((k) => [k, 1])); this.stat = s.stat; }
}
