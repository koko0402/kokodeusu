// 心：考えの流れ・出来事の記憶・置きかえの推論・身体と気持ち・口を、1つの個体にまとめる。
//
//   考えの流れ（stream）で話題が燃える → その話題で出来事を思い出す（memory）
//     → 似た出来事と見比べる／置きかえて、まだ聞いていないことを思いつく／分からないことに気づく
//     → 思いついたことの語が流れに戻って、次の話題になる
//     → 言いたいこと・聞きたいことがたまると、話す・聞く・黙るの細胞が競い合う（will）
//
// 人が決めているところ：上の手順、しきい値、生まれつきの快・不快、例文。
// 人が決めていないところ：何を思い出すか、何を思いつくか、何を聞くか、いつ言うか、どの性質が仲間どうしで似るか。
import { Rng } from './lif.js';
import { Stream } from './stream.js';
import { Hippo, key } from './memory.js';
import { Grammar } from './grammar.js';
import { Rules, rels } from './rules.js';
import { Seek } from './seek.js';
import { Will } from './will.js';
import { Lexicon, parse, tokenize, WH } from './parse.js';

const DAY = 86400000, get = (p, r) => p.f.find((x) => x[1] === r)?.[0];
const FEEL = /^(眠い|ねむい|嬉しい|うれしい|楽しい|悲しい|寂しい|さみしい|悔しい|怖い|不安|痛い|つらい|しんどい|暇|ひま|幸せ|元気|忙しい|退屈|大変|疲れる|緊張する|感動する|安心する|心配|好き|嫌い|大好き|大嫌い|得意|苦手|欲しい|ほしい)$/;
const isa = (e) => e.c === 'N' && e.f.length === 2 && get(e, '主') && get(e, '述') && !e.neg && !FEEL.test(get(e, '述')) && !/^(どう|元気|静か|便利|有名|大切|簡単|大変|特別|不思議|きれい)$/.test(get(e, '述'));
const SHIFT = { 一昨日: -2, 昨日: -1, きのう: -1, 昨夜: -1, 今日: 0, きょう: 0, 今朝: 0, 今夜: 0, 今: 0, さっき: 0, 明日: 1, あした: 1, 明後日: 2 };
const STATE = /^(わたし|あなた)$/;
const dayOf = (t) => Math.floor((t + 9 * 3600000) / DAY);     // 日本時間の日付
const hourOf = (t) => Math.floor(((t + 9 * 3600000) % DAY) / 3600000);

export class Mind {
  constructor(data, { seed = 0, now = Date.now(), flow = true, blank = false, gram = null } = {}) {
    this.data = data; this.seed = seed; this.rng = new Rng(seed + 3); this.now = now; this.born = now; this.flow = flow;
    this.lx = new Lexicon(data.lexicon); this.mem = new Hippo(seed); this.st = new Stream(460, seed); this.will = new Will(seed); this.gram = gram || new Grammar(seed);
    this.ci = new Map(); this.names = [];
    this.inh = {};                       // 「この性質は仲間どうしで似る」という手ごたえ。見比べるたびに変わる
    this.body = { 眠気: 0.1, さみしさ: 0.2, 知りたさ: 0.3, 退屈: 0 }; this.mood = 0; this.val = new Map();
    this.want = []; this.ask = []; this.said = []; this.told = new Map(); this.focus = null; this.last = null; this.wait = null; this.topic = null;
    this.lastHeard = -1e15; this.lastSaid = -1e15; this.ignored = 0; this.asleep = false; this.quiet = 0; this.askedOf = new Map(); this.stat = { think: 0, hyp: 0, right: 0, wrong: 0 };
    this.opt = { compare: true, infer: true }; this.rules = new Rules(this); this.seek = new Seek(this);
    for (const l of data.kokoro.split('\n')) { const m = l.match(/^([+-]) (.+)/); if (m) for (const w of m[2].split(' ')) this.val.set(w, m[1] === '+' ? 1 : -1); }
    this.anti = new Map(); for (const l of data.kokoro.split('\n')) { const m = l.match(/^反 (\S+) (\S+)/); if (m) { this.anti.set(m[1], m[2]); if (!this.anti.has(m[2])) this.anti.set(m[2], m[1]); } }
    this.greet = data.aisatsu.split('\n').filter((l) => l && l[0] !== '#').map((l) => l.split('|').map((x) => x.trim())).map(([a, b, v]) => ({ a, b: b.split(' / '), v: +v }));
    if (!gram) this.learnSpeech(data.hanashikata);
    if (!blank) for (const l of data.keiken.split('\n')) if (l && l[0] !== '#') this.childhood(l);
  }
  // ---- 育つ ----
  learnSpeech(text, rounds = 6) {
    const ex = text.split('\n').filter((l) => l[0] === '[').map((l) => { const [, c, s] = l.match(/^\[(.+?)\] (.+)$/); return [c.split(' '), s.split(' ').map((x) => { const i = x.lastIndexOf('/'); return i > 0 ? [x.slice(0, i), x.slice(i + 1)] : [x]; })]; });
    for (let r = 0; r < rounds; r++) for (const [c, s] of this.rng.shuffle([...ex])) this.gram.learn(s, c);
  }
  childhood(line) {
    for (const s of parse(line, this.lx, { person: false })) {
      let prev = null;
      for (const c of s.clauses) { if (c.frag) continue; c.f = c.f.map(([w, r]) => [w.replace(/^(私|自分)/, 'わたし'), r]); const e = this.mem.store(c, 'child', this.born - 30 * DAY); this.concepts(c); if (prev) this.mem.link(prev, e); prev = e; }
    }
  }
  cid(w) { if (!this.ci.has(w)) { const i = this.st.add(); if (i < 0) return -1; this.ci.set(w, i); this.names[i] = w; if (!this.lx.cls[w]) { if (/.する$/.test(w)) this.lx.addVerb(w); else this.lx.addNoun(w); } } return this.ci.get(w); }
  concepts(p) { return p.f.map(([w]) => this.cid(w)).filter((i) => i >= 0); }
  // 子ども時代の経験を、考えの流れの回路に聞かせる（重いので、組み立てのときに1回だけ行い、結果を保存する）
  grow(rounds = 2) { for (let r = 0; r < rounds; r++) for (const e of this.rng.shuffle([...this.mem.eps])) { const n = e.nx[0] && this.mem.id.get(e.nx[0]); this.st.hear([...new Set([...this.concepts(e), ...(n ? this.concepts(n) : [])])], 0.024); } }

  // ---- 気持ち ----
  valence(w) { if (this.val.has(w)) return this.val.get(w); const i = this.ci.get(w); if (i === undefined) return 0; let s = 0, n = 0.8; for (const [x, v] of this.val) { const j = this.ci.get(x); if (j !== undefined) { const k = this.st.W[i * this.st.cap + j]; s += k * v; n += k; } } return 0.5 * s / n; }
  feelOf(p) { let b = 0; for (const [w] of p.f) { const v = this.valence(w); if (Math.abs(v) > Math.abs(b)) b = v; } return p.neg ? -0.5 * b : b; }
  night() { const h = hourOf(this.now); return h >= 23 || h < 6; }

  // ---- 推論：思い出す＋置きかえる ----
  frame(p) { return get(p, '述') + ':' + p.f.map((x) => x[1]).filter((r) => r !== '主' && r !== '述').sort().join(','); }
  rest(p) { return p.f.filter((x) => x[1] !== '主' && x[1] !== '述').map((x) => x.join('/')).sort().join('|') + (p.neg ? '否' : ''); }
  real(e) { return e.src !== 'hyp'; }
  isa(e) { return isa(e); }
  // 手がかりに合う出来事を、思い出しては疲れさせて、次々に思い出す
  all(cue, ok, max = 6, need = 0.97) { const o = [], skip = new Set(); while (o.length < max) { const r = this.mem.recall(cue, { ok: (e) => !skip.has(e) && ok(e), need, ms: 24 }); if (!r) break; skip.add(r.e); o.push(r.e); } return o; }
  cats(x) { return this.all([[x, '主']], (e) => isa(e) && this.real(e) && get(e, '主') === x, 3).map((e) => ({ c: get(e, '述'), e })); }
  members(c, x) { return this.all([[c, '述']], (e) => isa(e) && this.real(e) && get(e, '述') === c && get(e, '主') !== x, 8).map((e) => ({ x: get(e, '主'), e })); }
  facts(x, fr) { return this.all([[x, '主'], ...(fr ? [[fr.split(':')[0], '述']] : [])], (e) => this.real(e) && get(e, '主') === x && (!fr || this.frame(e) === fr) && e.day === undefined, 6); }
  // x について、性質 fr の中身を思い描く。根拠にした出来事も返す
  imagine(x, fr, depth = 2) {
    if (!this.opt.infer || STATE.test(x)) return null;
    let best = null;
    for (const { c, e } of this.cats(x)) {
      const put = (src, conf, from) => { if (!best || conf > best.conf) best = { p: { ...src, f: src.f.map(([w, r]) => [r === '主' ? x : w, r]), neg: src.neg, c: src.c }, conf, from: [e, ...from] }; };
      for (const g of this.facts(c, fr)) put(g, 0.9, [g]);                            // 鳥は飛ぶ → スズメも飛ぶ
      if (!best && depth > 1) { const up = this.imagine(c, fr, depth - 1); if (up) put(up.p, up.conf * 0.95, up.from); }
      if (!best || best.conf < 0.6) {                                                   // 仲間はみんなそう → これもそう
        const v = new Map(); let n = 0, lack = 0;
        for (const m of this.members(c, x)) { const fs = this.facts(m.x, fr); if (!fs.length) lack++; for (const g of fs) { n++; const k = this.rest(g); if (!v.has(k)) v.set(k, { n: 0, g, from: [] }); const o = v.get(k); o.n++; o.from.push(m.e, g); } }
        for (const o of v.values()) { const share = o.n / (n + (fr.endsWith(':') ? lack * 0.5 : 0)), conf = (this.inh[fr] ?? 0.5) * share * (o.n >= 2 ? 1.25 : 0.85); put(o.g, Math.min(conf, 0.95), o.from.slice(0, 4)); }
      }
    }
    return best;
  }
  // 仲間どうしで同じか違うかを見比べ、その性質が「似るもの」かどうかの手ごたえを変える
  compare(e) {
    const x = get(e, '主'), fr = this.frame(e); if (!x || isa(e) || !this.real(e) || e.day !== undefined) return null;
    const c = this.cats(x); if (!c.length) return null;
    const k = this.rng.pick(c), m = this.members(k.c, x); if (!m.length) return null;
    const s = this.rng.pick(m), fs = this.facts(s.x, fr); if (!fs.length) return null;
    const same = fs.some((g) => this.rest(g) === this.rest(e)) ? 1 : 0, old = this.inh[fr] ?? 0.5;
    this.inh[fr] = old + 0.2 * (same - old);
    return { e, other: fs[0], same, fr, odd: Math.abs(same - old) };
  }
  // 何かが起きたあと、次に何が起きるか
  next(e, back = false) {
    const go = (x) => this.rng.shuffle([...(back ? x.pv : x.nx)]).map((i) => this.mem.id.get(i)).find(Boolean);
    const d = go(e); if (d) return { p: d, from: [e, d], conf: 1 };
    const cue = e.f.filter((x) => x[1] !== '主' && x[1] !== '時'), x = get(e, '主');
    const r = this.mem.recall(cue, { ok: (q) => q !== e && this.real(q) && q.c === e.c && !q.neg === !e.neg && get(q, '述') === get(e, '述') && q.f.every((z) => z[1] === '主' && (STATE.test(x || '') || z[0] === x) || cue.some((y) => y[0] === z[0] && y[1] === z[1])) && !!go(q), need: 0.3 });
    if (!r) return null; const g = go(r.e), y = get(r.e, '主');
    const f = g.f.map(([w, q]) => [w === y && x ? x : w, q]); if (STATE.test(x || '') && !f.some((z) => z[1] === '主')) f.unshift([x, '主']);
    return { p: { f, c: g.c, neg: g.neg }, from: [r.e, g], conf: 0.7 * r.match + 0.2 };
  }
  hypo(h, kind) {
    const k = key(h.p), old = this.mem.byKey.get(k); if (old) return null;
    const anti = this.mem.byKey.get(h.p.neg ? k.replace(/\|否$/, '') : k + '|否'); if (anti && this.real(anti)) return null;
    const e = this.mem.store(h.p, 'hyp', this.now, { conf: h.conf, from: h.from.map((x) => x.id), by: kind, ...(h.rule ? { rule: h.rule } : {}) }); this.concepts(h.p); this.stat.hyp++; return e;
  }

  // ---- 1つ考える ----
  think(on = null) {
    this.stat.think++; const hot = on ? on.map((i) => this.names[i]) : [];
    const bias = (e) => 5 * e.sal + (e.src === 'heard' ? 2 : 0) + 7 * Math.exp(-(this.now - e.t) / 1800000) * (e.src === 'hyp' ? 0.3 : 1) + (this.mood < -0.3 && this.feelOf(e) < 0 ? 1 : 0);
    let e = null;
    if (hot.length) { const cue = hot.slice(0, 6).flatMap((w) => [[w, '主'], [w, this.lx.cls[w] === 'N' || !this.lx.cls[w] ? 'を' : '述']]); e = this.mem.recall(cue, { bias: (x) => bias(x), ok: (x) => x.s > 0.1, noise: 1.8 })?.e; }
    if (!e || this.rng.next() < (this.now - this.lastHeard < 600000 ? 0.45 : 0.25)) e = this.mem.drift(bias) || e;
    if (!e) return null;
    e.tired += 1; e.sal *= 0.6;
    const T = { t: this.now, e, hot, kind: '思い出す', p: e, from: e.src === 'hyp' ? (e.from || []).map((i) => this.mem.id.get(i)).filter(Boolean) : [] };
    const x = get(e, '主');
    // 1) 見比べる
    if (this.opt.compare) { const c = this.compare(e); if (c) { T.kind = '見比べる'; T.cmp = c; if (c.odd > 0.45) this.desire('気づき', e, 0.3 + 0.45 * c.odd, [e, c.other], c.same); } }   // 思っていたのと違う見比べは、言いたくなる
    // 2) 続きを思い描く（人の出来事から）
    const ev = e.src === 'heard' && e.day !== undefined && this.now - e.t < 3 * DAY;
    if (ev && !e.nx.length) { const n = this.next(e); if (n && !this.mem.byKey.has(key(n.p))) { const h = this.hypo(n, '続き'); if (h) { h.day = e.day; this.mem.link(e, h); Object.assign(T, { kind: '先を思う', p: h, from: n.from, conf: n.conf }); this.desire('話す', h, 0.55 + 0.3 * n.conf, n.from); } } }
    // 3) 置きかえて、まだ聞いていないことを思いつく。思いつけないことは、聞きたくなる
    if (x && !STATE.test(x) && T.kind !== '先を思う' && this.opt.infer) {
      const sp = this.seek.spread(e), y = sp ? sp.x : x, fr = sp ? sp.fr : this.pickFrame(x, e);
      if (fr && !this.facts(y, fr).length) {
        const h = this.imagine(y, fr);
        if (h && h.conf >= 0.5) { const n = this.hypo(h, '置きかえ'); if (n) { Object.assign(T, { kind: '思いつく', p: n, from: h.from, conf: h.conf }); this.desire('話す', n, this.mine(y) ? 0.4 + 0.4 * h.conf : 0.3 + 0.2 * h.conf, h.from); } }
        else if (this.mine(y)) this.wonder(y, fr, h ? h.conf : 0);
      }
    }
    // 4) 考え方そのものをさがす・試す
    const u = this.rules.step(this.real(e) ? e : null);
    if (u && T.kind !== '先を思う') { const n = this.hypo(u, '型'); if (n) { Object.assign(T, { kind: '自分の型で考える', p: n, from: u.from, conf: u.conf }); this.desire('話す', n, (u.from.some((z) => z.src === 'heard') ? 0.5 : 0.3) + 0.3 * u.conf, u.from); } }
    const nw = this.rules.news.shift(); if (nw) { T.kind = '考え方を見つける'; T.rule = nw; const ex = [...this.rules.follow(Object.keys(nw.t).find((k) => nw.t[k] === 1).split('>')[0], nw.body)][0]; this.desire('発見', e, 0.95, ex ? ex.from : [], nw.k); }
    // 5) 行きづまったら、もしもを考え、足りない材料をさがす
    this.seek.feel(/^(思いつく|先を思う|自分の型で考える|考え方を見つける)$/.test(T.kind)); this.seek.step(e, T);
    if (x && this.mine(x) && !STATE.test(x) && !x.includes('の') && !this.known(x) && !this.cats(x).length) this.wonder(x, '何:', 0);
    if (ev && get(e, '主') === 'あなた' && !e.pv.length && FEEL.test(get(e, '述')) && !e.asked) { e.asked = 1; this.ask.push({ kind: 'なんで', p: e, w: 1.1, t: this.now }); }
    if (T.kind === '思い出す' && e.src === 'heard') this.desire('思い出す', e, 0.35 + 0.15 * Math.abs(this.feelOf(e)), []);
    this.focus = T; this.mood += 0.06 * (this.feelOf(T.p) - this.mood);
    this.push = { ids: this.concepts(T.p), until: this.st.t + 500 };
    if (this.onThink) this.onThink(T);
    return T;
  }
  mine(x) { return !!this.mem.eps.find((e) => e.src === 'heard' && get(e, '主') === x); }       // 会話に出てきた相手のこと
  // 仲間が持っている性質のうち、x についてまだ知らないもの
  pickFrame(x, e) {
    const L = []; for (const { c } of this.cats(x)) { for (const g of this.facts(c)) if (!isa(g)) L.push(this.frame(g)); for (const m of this.members(c, x).slice(0, 5)) for (const g of this.facts(m.x)) if (!isa(g)) L.push(this.frame(g)); }
    const M = L.filter((f) => !/^(ある|いる):/.test(f)); return M.length ? this.rng.pick(M) : null;
  }
  wonder(x, fr, conf) { const k = x + '|' + fr; if (this.askedOf.has(k)) return; const o = this.ask.find((q) => q.k === k); if (o) { o.w = Math.min(1, o.w + 0.25); return; } this.ask.push({ kind: '聞く', k, x, fr, w: 0.55 + 0.35 * (1 - conf), t: this.now }); if (this.ask.length > 30) this.ask.sort((a, b) => b.w - a.w).pop(); }
  desire(act, p, w, from, same) { const k = act === '発見' ? same : act === '想像' ? same.k : key(p), last = this.told.get(k); if (last && this.now - last < (act === '思い出す' ? 2 * DAY : 30 * DAY)) return; if (act === '思い出す' && this.now - p.t < 600000) return; const o = this.want.find((x) => x.k === k); if (o) { o.w = Math.min(1.2, o.w + 0.1); return; } this.want.push({ k, act, p, w, from, same, t: this.now }); this.want.sort((a, b) => b.w - a.w); this.want.length = Math.min(this.want.length, 12); }

  // ---- 時間がたつ（ms は現実の時間。考えの流れは flowMs だけ動かす） ----
  tick(ms, flowMs = Math.min(ms, 100)) {
    this.now += ms; const h = ms / 3600000, B = this.body;
    const c = (v) => Math.max(0, Math.min(1, v));
    if (this.asleep) { B.眠気 = c(B.眠気 - h * 0.6); if (B.眠気 < 0.1 && !this.night()) this.asleep = false; }
    else { B.眠気 = c(B.眠気 + h * (this.night() ? 0.5 : 0.05)); B.さみしさ = c(B.さみしさ + h * 1.5 * (1 - this.quiet)); B.退屈 = c(B.退屈 + h * 2); }
    B.知りたさ = c(0.25 * Math.min(4, this.ask.filter((a) => a.w > 0.6).length)); this.quiet *= Math.exp(-h / 2); this.mood *= Math.exp(-h / 3);
    for (const e of this.mem.eps) if (e.tired > 0.01) e.tired *= Math.exp(-ms / 120000);
    if (!this.flow || this.asleep) return [];
    const b = this.st.bias; b.fill(0);                       // 身体の状態は、その言葉の細胞への入力になる（if 文で話題を選ばない）
    const on = (w, v) => { const i = this.ci.get(w); if (i !== undefined) b[i] += v; };
    on('眠い', 100 * Math.max(0, B.眠気 - 0.4) * 1.6); on('さみしい', 100 * Math.max(0, B.さみしさ - 0.4) * 1.6); on('嬉しい', 60 * Math.max(0, this.mood)); on('悲しい', 60 * Math.max(0, -this.mood));
    if (this.push && this.st.t < this.push.until) for (const i of this.push.ids) b[i] += 60;
    return this.hotNow = this.st.run(flowMs);
  }
  // 話題が続いているときに1つ考え、言いたくなったら口を開く。返り値は言ったこと（なければ null）
  beat({ present = true, think = true } = {}) {
    if (this.asleep) return null;
    if (this.now - (this.follow || 0) > 60000) { this.follow = this.now; this.followUp(); }
    if (think) this.think(this.flow ? this.hotNow : null);
    if (this.wait && this.now - this.wait.t > 120000) { if (this.wait.ch) this.will.feel(this.wait.ch, present ? -0.25 : -0.5); this.ignored = Math.min(1, this.ignored + 0.35); this.wait = null; }
    const since = this.now - Math.max(this.lastSaid, this.lastHeard); if (since < 15000) return null;
    this.want = this.want.filter((x) => this.now - x.t < 2 * DAY && this.mem.id.has(x.p.id)); this.seek.refresh();
    const w = this.want[0], q = this.ask[0]; if (!w && !q) return null;
    const st = { 予想がある: w && w.act !== '思い出す' ? w.w : 0, 思い出した: w && w.act === '思い出す' ? w.w : 0, 聞きたい: q ? Math.min(1.2, q.w) : 0, さみしい: this.body.さみしさ, 眠い: this.body.眠気, 相手がいる: present ? 0.5 : 0, 返事がない: this.ignored + this.quiet, 夜おそい: this.night() ? 1 : 0, いつも: 0.8 };
    const ch = this.will.choose(st, [!!w, !!q && !this.wait, true]); this.choice = ch;
    if (ch.a === 2) return null;
    const u = ch.a === 0 ? this.tell(this.want.shift()) : this.question(this.ask.shift()); if (!u) return null;
    return this.speak(u, ch);
  }
  speak(u, ch) { this.lastSaid = this.now; if (u.p) this.told.set(key(u.p), this.now); this.last = u; this.said.push({ t: this.now, me: true, text: u.text, from: u.from?.map((e) => e.id), kind: u.kind, ...(u.rule || u.p?.rule ? { rule: u.rule || u.p.rule } : {}) }); this.said = this.said.slice(-400); this.body.さみしさ *= 0.8; this.body.退屈 *= 0.5; if (ch) { if (this.wait?.ch) { this.will.feel(this.wait.ch, -0.25); this.ignored = Math.min(1, this.ignored + 0.2); }   // 前の話に返事がないまま、次を話した
      this.wait = { t: this.now, ch, u }; u.self = true; } return u; }
  followUp() {                                             // 「明日テスト」と聞いていたら、その日が過ぎたあとに気になる
    const d = dayOf(this.now); for (const e of this.mem.eps) if (e.future && e.day < d && !e.followed) { e.followed = 1; e.past = 1; const w = get(e, '主') !== 'あなた' ? get(e, '主') : get(e, 'に') || get(e, 'を'); if (w && !WH[w]) this.ask.push({ kind: 'そのあと', p: { f: [[w, '主'], ['どう', '述']], c: 'N' }, src: e, w: 1.2, t: this.now }); }
  }
  tell(w) {
    if (!w) return null;
    if (w.act === '発見') { const r = this.rules.L.find((z) => z.k === w.same); return r && { text: '考え方を見つけました。' + this.rules.text(r), from: w.from, kind: '発見' }; }
    if (w.act === '想像') { const t = this.seek.text(w.same); this.told.set(w.k, this.now); this.seek.told = this.now; return { text: t, from: w.from, kind: '想像' }; }
    if (w.act === '気づき') { const o = this.say('伝える', w.from[1]); return { text: this.say('伝える', w.p) + (w.same ? o.replace('は', 'も') : 'でも、' + o), p: w.p, from: w.from, kind: '気づき' }; }
    const text = this.say(w.act === '話す' ? '仮説' : '思い出す', w.p); return text && { text, p: w.p, from: w.from, kind: w.act === '話す' ? '予想' : '思い出' }; }
  question(q) {
    if (!q) return null;
    if (q.kind === 'なんで') { const t = this.say('なんで', q.p); return t && { text: t, p: q.p, kind: '質問', ask: { why: q.p }, from: [q.p] }; }
    if (q.kind === 'そのあと') { const t = this.render(q.p.f, ['そのあと']); return t && { text: t, kind: '質問', ask: { after: q.src, w: q.p.f[0][0] }, from: [q.src] }; }
    this.askedOf.set(q.k, this.now); if (q.kind === 'ほんと') return { text: this.say('確かめる', q.p2), kind: '質問', ask: { yes: q.p2 }, from: [] };
    const [v, r] = q.fr.split(':'), ro = r ? r.split(',') : [];
    if (q.fr === '何:') return { text: this.say('聞く', { f: [[q.x, '主'], ['何', '述']], c: 'N' }), kind: '質問', ask: { x: q.x, role: '述', p: { f: [[q.x, '主']], c: 'N' } }, from: [] };
    const c = this.lx.cls[v] || 'N';
    if (!ro.length) { const p = { f: [[q.x, '主'], [v, '述']], c }; return { text: this.say('確かめる', p), kind: '質問', ask: { yes: p, fr: q.fr }, from: [] }; }
    if (ro.length > 1) return null;
    const V = new Set(this.mem.eps.filter((e) => this.real(e) && this.frame(e) === q.fr && !e.neg).map((e) => get(e, ro[0]))); if (V.size === 1) { const p = { f: [[q.x, '主'], [[...V][0], ro[0]], [v, '述']], c }; return { text: this.say('確かめる', p), kind: '質問', ask: { yes: p, fr: q.fr }, from: [] }; }   // 知っている中身が1つだけなら、「何を」ではなく「それか」と聞く
    const wh = ro[0] === 'と' ? '誰' : /[にで]/.test(ro[0]) && !/動く|できる|育つ/.test(v) ? 'どこ' : '何';
    return { text: this.say('聞く', { f: [[q.x, '主'], [wh, ro[0]], [v, '述']], c }), kind: '質問', ask: { x: q.x, fr: q.fr, role: ro[0], p: { f: [[q.x, '主'], [v, '述']], c } }, from: [] };
  }

  // ---- 口 ----
  say(act, p) {
    const f = p.f.map((x) => [...x]); const d = p.day !== undefined ? p.day - dayOf(this.now) : null;
    const tm = d === null ? null : d === 0 ? '今日' : d === -1 ? '昨日' : d === 1 ? '明日' : d === 2 ? '明後日' : d === -2 ? '一昨日' : d < -6 ? '前に' : d < 0 ? 'この前' : null;
    if (tm && act !== '仮説') f.push([tm, '時']);
    const past = p.past || (d !== null && d < 0);
    if ((act === '仮説' || act === 'なんで') && f.length > 1) for (const [w, r] of [['あなた', '主'], ...(act === 'なんで' ? [[tm, '時']] : [])]) { const i = f.findIndex((x) => x[0] === w && x[1] === r); if (i >= 0 && f.length > 1) f.splice(i, 1); }   // 分かりきった主語は省く
    return this.render(f, [act, p.c, ...(past && act !== '仮説' ? ['過'] : []), ...(p.neg ? ['否'] : []), ...(p.want ? ['欲'] : []), ...(p.prog && p.c === 'V' && !p.neg && !past && !/いる$/.test(get(p, '述')) ? ['続'] : [])]);
  }
  render(f, ctx) {
    const want = {}; for (const [w, r] of f) want[r] = w; const toks = this.gram.say(want, ctx), lx = this.lx; let s = '';
    for (let i = 0; i < toks.length; i++) {
      let t = toks[i]; const n = toks[i + 1];
      if (t === get({ f }, '述')) {
        if (lx.cls[t] === 'V') { const i2 = lx.stem[t]; if (/^(ます|ました|ません|たい)$/.test(n)) t = i2; else if (n === 'て' || n === 'た' || n === 'ない') { const q = this.form(t, n); s += q; i++; continue; } }
        if (lx.cls[t] === 'V' && n === 'なかった') { const q = this.form(t, 'ない'); if (/ない$/.test(q)) { s += q.slice(0, -1) + 'かった'; i++; continue; } }
        else if (lx.cls[t] === 'A' && /^(かった|くない|くなかった)$/.test(n)) t = lx.stem[t];
      }
      s += t;
    }
    return s;
  }
  form(b, n) { for (const [s, o] of this.lx.surf) if (o.b === b && o.c === 'V') { if (n === 'て' && o.te) return s; if (n === 'た' && o.past && !o.neg && !o.prog && /[ただ]$/.test(s) && !/(しまった|ゃった|みた|くれた|きた)$/.test(s.slice(b.length - 1))) return s; if (n === 'ない' && o.neg && !o.past && !o.prog && /ない$/.test(s)) return s; } return b; }
  reason(a, b) {
    const x = this.say('わけ', a).replace(/。$/, ''), s = get(a, '主'), same = s && s === get(b, '主'), q = { ...b, f: b.f.filter((z) => !(same && z[1] === '主') || b.f.length < 2) };
    let t = this.say('伝える', q); if (a.day !== undefined && a.day === b.day) t = t.replace(/^(今日|昨日|明日|明後日|一昨日|この前|前に)、/, ''); return x + t;
  }

  // ---- 聞く ----
  hear(text, now = this.now) {
    if (now > this.now) this.now = now; text = text.trim(); if (!text) return [];
    this.asleep = false; this.said.push({ t: this.now, me: false, text }); const out = [], fast = this.wait && this.now - this.wait.t < 120000; this.lastHeard = this.now;
    this.body.さみしさ *= 0.35; this.body.退屈 *= 0.3; this.ignored *= 0.4; this.mood += 0.1 * (1 - this.mood);
    const wait = this.wait; this.wait = null; const bt = text.replace(/[。！!？?、\s]|ございます|なさい|なさ$/g, ''), g = this.greet.find((x) => bt.startsWith(x.a) && (/^([ねよなぁーう〜]|です|だ|な|さま|さん|様)*$/.test(bt.slice(x.a.length)) || x.a.length > 3 && bt.length < x.a.length + 4));
    if (wait && wait.ch) this.will.feel(wait.ch, g && g.v < 0 ? -1 : fast ? 0.8 : 0.2); else if (g && g.v < 0 && this.last) this.will.feel(this.choice || { a: 0, trace: [0, 0, 0, 1, 0, 0, 0, 0, 1] }, -1);
    if (g) { this.mood += 0.5 * (g.v - this.mood); if (g.v < 0) this.quiet = 1; if (g.a === 'おやすみ') this.goodnight = true; const u = { text: this.rng.pick(g.b), kind: 'あいさつ', from: [] }; this.speak(u); return [u]; }
    const sp = this.small(text); if (sp) { const L = [].concat(sp).filter((u) => u && u.text); if (L.length) { L.forEach((u) => this.speak(u)); return L; } }
    const S = parse(text, this.lx);
    for (const s of S) { const r = this.take(s, wait?.u || ((this.last?.ask || this.last?.kind === '予想') && this.now - this.lastSaid < 600000 ? this.last : null), text); if (r) for (const u of [].concat(r)) if (u && u.text) { out.push(u); this.speak(u); } }
    if (!out.length) { const u = this.react(); if (u) { out.push(u); this.speak(u); } }
    return out;
  }
  // 会話そのものについての言葉：話しかけの催促、時計、取り消し、ふり返り
  small(text) {
    const b = text.replace(/[。！!？?、\s]/g, '');
    if (/^(何か|なんか|なにか)(面白い|おもしろい)?(こと|話)?(を)?(話|しゃべ|喋|言)/.test(b) || /^(面白い|おもしろい)(こと|話)/.test(b) || /^話(して|そう)/.test(b)) return this.chat();
    if (/何時(ですか|かな|だっけ|なの)?$/.test(b) && b.length < 10) { const d = new Date(this.now + 9 * 3600000); return { text: `${d.getUTCHours()}時${d.getUTCMinutes()}分です。`, kind: '時計', from: [] }; }
    if (/(何曜日|何日)(ですか|かな|だっけ)?$/.test(b) && b.length < 12) { const d = new Date(this.now + 9 * 3600000); return { text: `今日は${d.getUTCMonth() + 1}月${d.getUTCDate()}日、${'日月火水木金土'[d.getUTCDay()]}曜日です。`, kind: '時計', from: [] }; }
    if (/^(嘘|うそ|冗談)(だよ|です|だ|でした|だった)?(ごめん)?$/.test(b) && this.kept?.length) { for (const e of this.kept) this.mem.drop(e); this.kept = []; return { text: 'そうなのですか。忘れます。', kind: '驚き', from: [] }; }
    if (/^さっき(は)?(何|なに|なん).*(話|言)/.test(b)) { const e = this.mem.eps.filter((x) => x.src === 'heard').sort((x, y) => y.t - x.t)[0]; return e && { text: this.say('思い出す', e).replace(/^そういえば、/, ''), kind: '思い出', from: [e], p: e }; }
    if (/^(君は|あなたは)?(それ|これ)?(について)?どう思う/.test(b)) { const e = this.kept?.at(-1), w = e && (e.f.find((x) => x[1] === '対' || x[1] === 'を') || e.f.find((x) => x[1] === '主' && !STATE.test(x[0])) || [])[0]; return w ? this.opinion(w) : null; }
    return null;
  }
  // 言葉から受ける感じ：生まれつき快・不快の言葉と、どれだけ一緒に経験したか
  opinion(w) { const v = this.valence(w); if (Math.abs(v) < 0.06) return { text: 'まだ、どちらとも感じません。', kind: '気持ち', from: [] }; const p = { f: [['わたし', '主'], [w, '対'], [v > 0 ? '好き' : '苦手', '述']], c: 'N' }; return { text: this.say('伝える', p), kind: '気持ち', from: this.all([[w, '主']], (e) => get(e, '主') === w && this.real(e), 2), feel: v }; }
  chat() { for (let i = 0; i < 6; i++) this.think(); this.seek.refresh(); if (this.want.length && (!this.ask.length || this.want[0].w >= this.ask[0].w || this.last?.kind === '質問')) return this.tell(this.want.shift()); const q = this.ask.shift(); return (q && this.question(q)) || this.confess(); }
  take(s, prev, text) {
    const bare = s.raw.replace(/[、。]/g, '');
    if (/^(うん|はい|そう|そうだよ|そうだね|そうです|ええ|正解|その通り|あたり|合ってる)(よ|ね|です)?$/.test(bare) || s.yes) { const y = this.verdict(prev, true); if (!s.clauses.length || y && s.yes && !s.clauses.some((c) => !c.frag)) return y || { text: 'はい。', kind: '相づち', from: [] }; }
    else if (/^(違う|ちがう|いいえ|いや|ううん|はずれ|そんなことない|そうじゃない)(よ|です|ね)?$/.test(bare) || s.no) { const y = this.verdict(prev, false, s); if (!s.clauses.length || /^(違う|ちがう|いいえ|いや|ううん|はずれ|そん|そうじゃ)/.test(bare) && !s.no) return y || { text: 'わかりました。', kind: '相づち', from: [] }; }
    if (/^(なんで|どうして|なぜ)(そう思う|そう思った|そう言った|わかる|わかった|知ってる)?(の|んですか|のですか|ですか)?$/.test(bare) || /^(なんで|どうして|なぜ)そう/.test(bare)) return this.explain();
    if (/(何|なに)(を|か)?(考えて|してる|している|してた)/.test(bare) && !/昨日|僕|私|俺|さん/.test(bare)) return this.confess();
    if (/気分|調子|元気(ですか|かな|か)?$|(眠い|さみしい|寂しい|退屈|楽しい|嬉しい|悲しい|怒ってる|怒っている)(ですか|の|かな)?$/.test(bare) && (s.q) && !/僕|私|俺/.test(bare)) return this.introspect(bare);
    if (s.about) return this.about(s.about);
    if (s.q && s.clauses.length === 1 && s.clauses[0].frag && !s.why && get(s.clauses[0], '主')) return this.about(get(s.clauses[0], '主'), false, true);
    if (s.q && s.clauses.length === 1 && s.clauses[0].frag && !s.why && !s.clauses[0].f.some((x) => WH[x[0]])) return this.about(s.clauses[0].f.at(-1)[0], false, true);
    if (s.q && s.clauses.length) return this.answer(s);
    const ask = prev?.ask;
    if (ask?.fr && /^(それぞれ|いろいろ|色々|さまざま|様々|ばらばら|バラバラ|種類による|ものによる|人による|場合による|違うのもい)/.test(bare)) { this.seek.varies(ask.fr); return { text: 'それぞれ違うのですね。', kind: '納得', from: [] }; }
    if (/^(それぞれ|いろいろ|人による|場合による)(違う|ちがう|だ|です|ある)?(よ|ね|かな)*$/.test(bare)) return { text: 'そうですか。', kind: '相づち', from: [] };
    if (ask && ask.role && s.clauses.length === 1 && !s.no) {                    // 聞いたことへの、短い答え（「犬だよ」）
      const c = s.clauses[0], w = c.f.length === 1 ? c.f[0][0] : null;
      if (/^(わからない|知らない)/.test(bare) || w === '分かる' || w === '知る' || w === 'わかる') return { text: 'そうですか。', kind: '相づち', from: [] };
      if (w && c.c !== 'V' && !FEEL.test(w)) { const p = { f: [...ask.p.f, [w, ask.role]], c: ask.p.c, neg: c.neg }; return this.learn([p], s); }
    }
    if (ask?.why && s.clauses.length) { const c = s.clauses.filter((x) => !x.frag); if (c.length) { const es = c.map((x) => this.keep(this.fill(x))); this.mem.link(es.at(-1), ask.why); this.learnt = es[0]; return this.react(es.at(-1)) || { text: this.reason(es.at(-1), ask.why).replace(/。$/, 'ね。'), kind: '納得', from: [es.at(-1), ask.why], p: ask.why }; } }
    if (ask?.after && s.clauses.length === 1 && !get(s.clauses[0], '主')) { s.clauses[0].f.unshift([ask.w, '主']); s.clauses[0].past = 1; }
    const C = s.clauses.filter((c) => !c.frag); if (!C.length) { const w = s.clauses[0]?.f[0]?.[0]; return w ? this.about(w, true) : null; }
    if (C.length === 1 && C[0].mod && !get(C[0], '主')) return { text: this.rng.pick(['そうですね。', 'そう思います。']), kind: '相づち', from: [] };   // 「難しい質問だね」：出来事ではなく感想
    return this.learn(C, s);
  }
  fill(c) {
    c = { ...c, f: c.f.map((x) => [...x]) }; const v = get(c, '述'), t = get(c, '時');
    c.f = c.f.filter((x) => x[1] !== '時'); if (t in SHIFT) { c.day = dayOf(this.now) + SHIFT[t]; if (SHIFT[t] > 0) c.future = 1; } else if (t) c.f.push([t, 'に']);
    if (t && !get(c, '主') && c.c === 'N' && !FEEL.test(v) && !c.q && c.f.length === 1 && !(this.lx.na && this.lx.na.has(v))) { c.f = [[v, '主'], ['ある', '述']]; c.c = 'V'; }   // 「明日は文化祭です」＝明日、文化祭がある
    if (!get(c, '主')) { const o = this.now - (this.subAt || 0) < 90000 ? this.lastSub : null; if (c.c === 'V' || FEEL.test(v) || c.want) c.f.unshift(['あなた', '主']); else if (o) c.f.unshift([o, '主']); }
    if (c.day === undefined && (c.past || get(c, '主') === 'あなた' && (c.c === 'A' || /^(不安|眠い|疲れる|暇|ひま|元気|大変|退屈)$/.test(v)))) c.day = dayOf(this.now);
    if (!STATE.test(get(c, '主') || 'あなた')) { this.lastSub = get(c, '主'); this.subAt = this.now; } return c;
  }
  keep(c) {
    const x = get(c, '主'), fr = this.frame(c), day = c.day;
    if (x && day === undefined) for (const e of this.mem.eps.filter((e) => get(e, '主') === x && this.frame(e) === fr && e.day === undefined && key(e) !== key(c))) {
      const clash = this.rest(e).replace('否', '') === this.rest(c).replace('否', '') && !e.neg !== !c.neg;
      if (e.src === 'hyp') { if (clash || !/^(好き|大好き|嫌い|得意)/.test(fr)) { this.stat.wrong++; this.inh[fr] = (this.inh[fr] ?? 0.5) * 0.75; this.surprise = e; this.mem.drop(e); } } else if (clash) { this.surprise = e; this.mem.drop(e); }
    }
    if (isa(c) && /名前$/.test(x || '')) for (const e of [...this.mem.eps]) if (isa(e) && get(e, '主') === x && get(e, '述') !== get(c, '述')) this.mem.drop(e);
    const h = this.mem.byKey.get(key(c)); if (h?.src === 'hyp') { this.stat.right++; this.inh[fr] = (this.inh[fr] ?? 0.5) + 0.25 * (1 - (this.inh[fr] ?? 0.5)); this.confirmed = h; }
    if (x && !STATE.test(x) && day === undefined && !isa(c) && this.seek.on && this.members(x, '').length) this.inh[fr] = (this.inh[fr] ?? 0.5) + 0.25 * (1 - (this.inh[fr] ?? 0.5));   // なかま全体のこととして教わった性質は、似るもの
    const ids = this.concepts(c); if (this.flow && ids.length > 1) this.st.hear(ids, 0.024 * 0.5);
    const e = this.mem.store(c, 'heard', this.now, { sal: 1, ...(day !== undefined ? { day } : {}), ...(c.future ? { future: 1 } : {}) }); e.raw = c.raw; this.ask = this.ask.filter((q) => !(q.x === x && (q.fr === fr || q.fr === '何:' && isa(c)))); this.told.set(key(e), this.now);
    this.push = { ids, until: this.st.t + 2000 }; this.mood += 0.25 * (this.feelOf(e) - this.mood); return e;
  }
  learn(C, s) {
    this.surprise = this.confirmed = null; let prev = null, es = [];
    if (s.no && !this.surprise) { const c = this.fill(C[0]), x = get(c, '主'); for (const e of [...this.mem.eps]) if (get(e, '主') === x && e.src !== 'child' && this.frame(e) === this.frame(c) && key(e) !== key(c) || isa(c) && isa(e) && get(e, '主') === x && e.src !== 'child') { this.surprise = e; this.mem.drop(e); } }
    const keepS = this.surprise;
    for (const c of C) { const e = this.keep(this.fill(c)); if (prev && ['と', 'たら', 'から', 'て'].includes(c.rel)) this.mem.link(prev, e); prev = e; es.push(e); }
    const pv = this.kept?.at(-1); this.kept = es; if (s.end === 'から' && es.length === 1 && pv && this.mem.id.has(pv.id)) this.mem.link(es[0], pv);   // 「〜から」だけの文は、直前の話の理由
    for (const e of [...es]) if (isa(e)) {                                                       // 「妹の名前はハナ」「うちの猫はタマ」→ ハナは妹、タマは猫
      const m = get(e, '主').match(/^(.+?)の(.+)$/), v = get(e, '述'); if (!m || this.known(v)) continue; const k = m[2] === '名前' ? m[1].split('の').at(-1) : m[2]; if (STATE.test(k) || !this.lx.cls[k]) continue;
      const x = this.keep({ f: [[v, '主'], [k, '述']], c: 'N' }); this.kept.push(x); this.lastSub = v; }
    this.surprise ||= keepS; return this.react(es.at(-1), es[0]);
  }
  // 聞いたことへの反応。その場で考えて、いちばん言いたくなったことを言う
  react(e, first) {
    if (!e) return { text: 'すみません、うまく聞き取れませんでした。', kind: '聞き取れない', from: [] };
    const L = [], x = get(e, '主'), v = get(e, '述');
    if (this.surprise) { const o = this.surprise; L.push({ w: 1.5, text: 'そうなのですか。' + (this.real(o) ? '覚え直します。' : 'わたしの予想は違いました。'), kind: '驚き', from: [o], p: e }); }
    if (this.confirmed) L.push({ w: 1.4, text: 'やっぱり。そう思っていました。', kind: '予想が当たった', from: (e.from || []).map((i) => this.mem.id.get(i)).filter(Boolean), p: e });
    if (x === 'あなた' && FEEL.test(v) && !get(e, 'で') && !e.pv.length && e.n < 2 && e.c !== 'V' && !/好き|嫌い|得意|苦手/.test(v) || x === 'あなた' && !get(e, 'で') && !e.pv.length && /喧嘩する|泣く|怒る|疲れる|落ち込む|緊張する/.test(v)) L.push({ w: 1.05, q: { kind: 'なんで', p: e } });
    if (e.want && x === 'あなた') { const w = this.means(e), t = w && this.render(w.p.f.filter((z) => z[1] !== '主'), ['すすめ', 'V']); if (t) L.push({ w: 1.2, text: t, kind: '手順', from: w.from, p: w.p }); }
    if (e.day !== undefined && !e.pv.length && !e.want && !first?.nx?.length) { const b = this.next(e, true); if (b && !this.mem.byKey.get(key(b.p))?.day) { const t = this.render(b.p.f.filter((z) => !STATE.test(z[0])), ['さかのぼる', b.p.c, '過', ...(b.p.neg ? ['否'] : [])]); if (t) L.push({ w: 0.8 + 0.3 * b.conf, text: t, kind: '原因', from: b.from, p: b.p, ask: { cause: { p: b.p, e } } }); } }
    for (const n of [...new Set([first || e, e])].map((z) => this.next(z))) if (n && !this.mem.byKey.get(key(n.p))?.day && (x === 'あなた' || e.day !== undefined) && key(n.p) !== key(e)) L.push({ w: 0.6 + 0.4 * n.conf, text: this.say('仮説', { ...n.p, past: 0, day: undefined }), kind: '予想', from: n.from, p: n.p });
    if (x && !STATE.test(x)) {
      if (!x.includes('の') && !get(e, 'より') && !this.known(x) && !isa(e) && !/こと$/.test(x) && !this.cats(x).length && !this.askedOf.has(x + '|何:')) L.push({ w: 0.95, q: { kind: '聞く', x, fr: '何:', k: x + '|何:' } });
      for (let i = 0; i < 4; i++) { const fr = this.pickFrame(x, e); if (!fr || this.facts(x, fr).length) continue; const h = this.imagine(x, fr); if (h && h.conf >= 0.5) { const p = this.hypo(h, '置きかえ'); if (p) { L.push({ w: 0.6 + 0.4 * h.conf, text: this.say('仮説', p), kind: '予想', from: h.from, p }); break; } } else if (!this.askedOf.has(x + '|' + fr)) L.push({ w: 0.75, q: { kind: '聞く', x, fr, k: x + '|' + fr } }); }
    }
    for (const r of ['対', 'を', 'に', 'で', 'と']) { const w = get(e, r); if (!w || STATE.test(w) || get(e, 'より')) continue; const m = this.mem.recall([[w, '主']], { ok: (q) => q !== e && get(q, '主') === w && this.now - (this.told.get(key(q)) || 0) > DAY, need: 0.97 }); if (m) L.push({ w: 0.62, text: this.say('伝える', m.e).replace(/。$/, 'ね。'), kind: '連想', from: [e, m.e], p: m.e }); else if (!this.cats(w).length && !this.lx.stem[w] && !this.askedOf.has(w + '|何:') && !this.known(w)) L.push({ w: 0.8, q: { kind: '聞く', x: w, fr: '何:', k: w + '|何:' } }); }
    for (const o of L) o.w += 0.06 * this.rng.normal(); L.sort((a, b) => b.w - a.w);
    for (const o of L) { const u = o.q ? this.question(o.q) : o; if (u && u.text) { if (o.q?.kind === 'なんで') e.asked = 1; return u; } }
    return { text: this.rng.pick(['覚えました。', 'そうなのですね。', 'なるほど。']), kind: '相づち', from: [], p: e };
  }
  known(w) { return (this.vocab ||= new Set(this.data.lexicon.split(/\s+/))).has(w) || /こと$|.[いたる].+/.test(w) && /[ぁ-ん]/.test(w); }
  verdict(prev, yes, s) {
    const cz = prev?.ask?.cause; if (cz) { if (!yes) return { text: 'そうですか。わたしの予想は違いました。', kind: '驚き', from: [] }; const b = this.keep(this.fill({ f: cz.p.f.map((z) => [...z]), c: cz.p.c, neg: cz.p.neg, past: 1 })); this.mem.link(b, cz.e); return { text: this.reason(b, cz.e).replace(/。$/, 'ね。'), kind: '納得', from: [b, cz.e] }; }
    const p = prev?.ask?.yes || (prev?.kind === '予想' && prev.p); if (!p) return null;
    const e = this.mem.byKey.get(key(p)), fr = this.frame(p);
    if (yes) { this.keep({ ...p, f: p.f, day: get(p, '主') === 'あなた' ? dayOf(this.now) : undefined }); this.stat.right += e?.src === 'hyp' ? 0 : 1; this.body.さみしさ *= 0.7; this.mood += 0.3 * (1 - this.mood); return { text: prev.ask?.yes ? '覚えました。' : 'よかった。当たりました。', kind: '予想が当たった', from: [], p }; }
    if (e && e.src === 'hyp') this.mem.drop(e); this.stat.wrong++; this.inh[fr] = (this.inh[fr] ?? 0.5) * 0.75;
    if (!p.neg && !(s && s.clauses.length)) this.mem.store({ f: p.f, c: p.c, neg: 1 }, 'heard', this.now, { sal: 1 }); return { text: 'そうですか。わたしの予想は違いました。', kind: '驚き', from: [], p: { ...p, neg: 1 } };
  }
  // ---- 答える ----
  answer(s) {
    const c0 = s.clauses.at(-1), c = { ...c0, f: c0.f.map((x) => [...x]) };
    for (const x of c.f) { if (x[0] === 'いつ') x[1] = '時'; if (x[0] === 'どこ' && x[1] === 'を') x[1] = 'に'; if (x[0] === '誰' && x[1] === 'を' && /話す|遊ぶ|会う/.test(get(c, '述'))) x[1] = 'と'; }
    const t = get(c, '時'), day = t in SHIFT ? dayOf(this.now) + SHIFT[t] : undefined, wh = c.f.find(([w]) => WH[w]);
    c.f = c.f.filter((x) => x[1] !== '時' || WH[x[0]]);
    const cue = c.f.filter((x) => !WH[x[0]] && !(x[0] === 'する' && x[1] === '述')), dk = (p) => { this.body.知りたさ = Math.min(1, this.body.知りたさ + 0.3); this.askLater = p; return { text: this.rng.pick(['それはまだ知りません。', 'わかりません。聞いたことがないです。']), kind: 'わからない', from: [] }; };
    const ok0 = (e) => (day === undefined || e.day === day) && (wh || this.real(e));
    if (s.why) {
      const q = this.mem.recall(cue, { ok: (e) => e.pv.length > 0 && !!c.neg === !!e.neg, need: 0.97 }) || this.mem.recall(cue.filter((x) => x[1] !== '主' || !STATE.test(x[0])), { ok: (e) => e.pv.length > 0 && !!c.neg === !!e.neg, need: 0.97 });
      if (!q) { const o = this.mem.recall(cue, { ok: (e) => e.src === 'heard', need: 0.97 }); const u = dk(c); if (o) u.ask = { why: o.e }; return u; } const a = this.next(q.e, true); return a ? { text: this.reason(a.p, q.e), kind: '答え', from: [a.p, q.e], p: q.e } : dk(c);
    }
    if (wh) {
      const r = wh[1], rs = wh[0] === 'どこ' ? ['に', 'で', 'から'] : wh[0] === '何' && r === '対' ? ['対'] : [r];
      if (wh[0] === 'いつ') { const q = this.mem.recall(cue, { ok: (e) => e.day !== undefined && this.real(e), need: 0.97 }); return q ? { text: this.say('伝える', q.e), kind: '答え', from: [q.e], p: q.e } : dk(c); }
      { const h = this.byRule({ ...c, f: c.f.map(([w, z]) => [z === wh[1] && w === wh[0] ? '' : w, z]) }); if (h && !(r === '述' && this.facts(get(c, '主')).length)) { const q = this.hop1(h); return q; } }
      if (wh[0].length > 2 || r === '述' && get(c, '主')) return this.about(get(c, '主'), false, true);
      const ok = (e) => ok0(e) && rs.some((z) => get(e, z)) && !e.neg === !c.neg;   // 誰が・何を の照合は、結びつきの細胞の重なり（need 0.97）だけで決まる
      if (day !== undefined && r !== '述' && /^(ある|する)$/.test(get(c, '述'))) { const L = this.mem.eps.filter((e) => e.day === day && this.real(e)).sort((a, b) => b.sal + b.s - a.sal - a.s).slice(0, 2); return L.length ? L.map((e) => ({ text: this.say('伝える', e), kind: '答え', from: [e], p: e })) : dk(c); }   // 「昨日何があった？」
      if (!cue.length) return dk(c);
      const es = this.all(cue, ok, 3).sort((a, b) => (b.day || 0) - (a.day || 0) || b.t - a.t).filter((e) => this.real(e) || e.conf > 0.5);
      if (es.length) { const e = es.find((q) => this.real(q)) || es[0]; const u = { text: this.say(this.real(e) ? '伝える' : '仮説', e), kind: '答え', from: [e], p: e }; const more = es.filter((q) => q !== e && this.real(q) && this.frame(q) === this.frame(e) && day === undefined && q.day === e.day); return more.length ? [u, { text: this.say('伝える', more[0]), kind: '答え', from: [more[0]], p: more[0] }] : u; }
      const x = get(c, '主'); if (x && day === undefined && !c.past) { const h = this.imagine(x, get(c, '述') + ':' + r); if (h && h.conf >= 0.4) { const e = this.hypo(h, '置きかえ') || h.p; return { text: this.say('仮説', e), kind: '予想', from: h.from, p: e }; } this.wonder(x, get(c, '述') + ':' + r, 0); }
      return dk(c);
    }
    if (c0.f.some(([w]) => /何|誰/.test(w)) && get(c0, '主')) return this.about(get(c0, '主'), false, true);
    const bare = !get(c0, '主'), sb = this.lastSub; let p = this.fill({ ...c0, q: 1 }), cu = p.f; this.lastSub = sb;
    if (bare && get(p, '主') === 'あなた') { const me = p.f.map(([w, r]) => [r === '主' ? 'わたし' : w, r]); if (!this.mem.recall(cu, { ok: (q) => this.real(q), need: 0.97 })) { p = { ...p, f: me, day: undefined }; cu = me; } }   // 質問で省かれた主語は、まず聞き手（わたし）
    const sbj = get(p, '主'), lk = ['好き', '嫌い', '大好き', '苦手'].includes(get(p, '述')) && get(p, '対');
    const e = this.mem.recall(cu, { ok: (q) => this.real(q) && (day === undefined || q.day === day), need: 0.97 })?.e;
    if (e) return { text: (!e.neg === !p.neg ? 'はい、' : 'いいえ、') + this.say('伝える', e), kind: '答え', from: [e], p: e };
    const op = this.anti.get(get(p, '述')); if (op) { const f2 = cu.map(([w, r]) => [r === '述' ? op : w, r]), o = this.mem.recall(f2, { ok: (q) => this.real(q), need: 0.97 })?.e; if (o) return { text: (!o.neg === !p.neg ? 'いいえ、' : 'はい、') + this.say('伝える', o), kind: '答え', from: [o], p: o }; }
    { const h = this.byRule(p); if (h) return this.hop1(h);
      const z = rels({ ...p, rl: undefined })[0]; if (z && z[2] && this.rules.oneway(z[0])) { const o = this.rules.hop(z[2], [z[0], 1]).find((q) => q.y === z[1]), h2 = o ? { p: o.e, from: [o.e] } : this.rules.solve(z[0], z[2], z[1]); if (h2) return { text: (o ? 'いいえ、' : 'たぶん違います。') + this.say(o ? '伝える' : '仮説', h2.p), kind: o ? '答え' : '予想', from: h2.from, p: h2.p, rule: h2.rule }; } }
    if (sbj === 'わたし' && lk) return this.opinion(lk);
    if (sbj && !STATE.test(sbj) && c0.c === 'V') { const f2 = [['わたし', '主'], [sbj, 'を'], [get(p, '述'), '述']], o = this.mem.recall(f2, { ok: (q) => this.real(q), need: 0.97 })?.e; if (o) return { text: 'はい、' + this.say('伝える', o), kind: '答え', from: [o], p: o }; }
    const x = get(p, '主'); if (x && isa(p)) { const k = this.cats(x); for (const q of k) { if (this.cats(q.c).some((z) => z.c === get(p, '述'))) return { text: 'はい、' + this.say('仮説', p), kind: '予想', from: [q.e], p }; } if (k.length) return { text: 'いいえ、' + this.say('伝える', k[0].e), kind: '答え', from: [k[0].e], p: k[0].e }; return dk(p); }
    if (x) { const fr = this.frame(p), own = this.facts(x, fr).filter((q) => this.rest(q) !== this.rest(p)); if (own.length && !/好き|嫌い|得意/.test(fr) && p.day === undefined) return { text: 'いいえ、' + this.say('伝える', own[0]), kind: '答え', from: [own[0]], p: own[0] }; const h = p.day === undefined && this.imagine(x, fr); if (h && h.conf >= 0.4) { const same = this.rest(h.p) === this.rest(p); return { text: (same ? '' : 'たぶん違います。') + this.say('仮説', h.p), kind: '予想', from: h.from, p: this.hypo(h, '置きかえ') || h.p }; } }
    return dk(p);
  }
  // 自分で見つけた型で答える
  byRule(p) { const z = rels({ ...p, rl: undefined, day: undefined, past: 0 })[0]; if (!z || !z[1]) return null; const own = this.rules.hop(z[1], [z[0], 1]); if (own.some((o) => !z[2] || o.y === z[2])) return null; return this.rules.solve(z[0], z[1], z[2]); }
  hop1(h) { const n = this.hypo(h, '型') || h.p; return { text: this.say('仮説', n), kind: '予想', from: h.from, p: n, rule: h.rule }; }
  // 願いから手順を考える：その願いがかなった場面を思い出し、手前の出来事へさかのぼる
  means(e) {
    const f = e.f.filter((x) => x[1] !== '主'), r = this.mem.recall(f, { ok: (q) => q !== e && this.real(q) && !q.want && q.pv.length > 0 && get(q, '述') === get(e, '述') && f.every((y) => q.f.some((z) => z[0] === y[0] && z[1] === y[1])), need: 0.5 }); if (!r) return null;
    const from = [r.e]; let p = null, x = r.e; for (let i = 0; i < 2; i++) { const b = this.rng.shuffle([...x.pv]).map((q) => this.mem.id.get(q)).find((q) => q && !from.includes(q) && this.real(q)); if (!b) break; from.unshift(b); x = b; if (b.c === 'V' && !b.neg && (!get(b, '主') || STATE.test(get(b, '主')))) { p = b; break; } }
    return p && { p, from };
  }
  about(w, frag = false, what = false) {
    const W = /^(わたし|あなた)$/.test(w), es = this.all([[w, '主']], (e) => get(e, '主') === w && (this.real(e) || e.conf > 0.55), 8);
    es.sort((a, b) => (what ? (isa(b) ? 5 : 0) - (isa(a) ? 5 : 0) : 0) + (b.src === 'heard') - (a.src === 'heard') + b.t / DAY / 30 - a.t / DAY / 30);
    if (!es.length || what && !es.some((e) => this.real(e))) { const h = w.includes('の') && this.byRule({ f: [[w, '主'], ['', '述']], c: 'N' }); if (h) return this.hop1(h); }
    if (!es.length) { const o = this.mem.recall([[w, '対'], [w, 'を'], [w, 'に'], [w, 'で'], [w, '述']], { ok: (e) => e.f.some((x) => x[0] === w), need: 0.15 }); if (o && !what) return { text: this.say('思い出す', o.e), kind: '連想', from: [o.e], p: o.e }; if (W) return { text: 'まだよく知りません。', kind: 'わからない', from: [] }; this.cid(w); const u = this.question({ kind: '聞く', x: w, fr: '何:', k: w + '|何:' }); u.text = '知りません。' + u.text; return u; }
    return es.slice(0, frag || what ? 1 : 3).map((e) => ({ text: this.say(this.real(e) ? '伝える' : '仮説', e), kind: this.real(e) ? '答え' : '予想', from: [e], p: e }));
  }
  // ---- 自分のことを言う（中身は、そのときの状態をそのまま読む） ----
  explain() {
    let u = [...this.said].reverse().find((x) => x.me && x.from?.length); if (u && u.from.length === 1) { const h = this.mem.id.get(u.from[0]); if (h && !this.real(h) && h.from) u = { from: h.from, rule: h.rule }; }   // 思いつきを答えたなら、その思いつきのもとへ
    const L = u ? u.from.map((i) => this.mem.id.get(i)).filter(Boolean) : []; if (!L.length) return { text: 'はっきりした理由はありません。なんとなく浮かびました。', kind: '理由', from: [] };
    const hy = u.rule && this.rules.L.find((r) => r.k === u.rule), seen = new Set(), t = L.filter((e) => !seen.has(e.id) && seen.add(e.id)).slice(0, 3).map((e) => this.say(e.src === 'heard' ? '思い出す' : '伝える', e).replace(/^そういえば、/, '')); return { text: t.join('') + (hy ? `そこから考えました。この考え方は、これまで${hy.hit}回当たっています。` : 'そこから考えました。'), kind: '理由', from: L };
  }
  confess() {
    const T = this.focus; if (!T) return { text: 'まだ何も浮かんでいません。', kind: '内省', from: [] };
    if (T.rule) return { text: this.rules.text(T.rule) + 'そういう考え方を見つけたところです。', kind: '内省', from: [] };
    if (T.dream) return { text: this.seek.text(T.dream) + 'そんなことを想像していました。', kind: '内省', from: T.from };
    if (T.kind === '見比べる') return { text: this.say('伝える', T.cmp.e) + this.say('伝える', T.cmp.other) + (T.cmp.same ? '同じだなと考えていました。' : '違うなと考えていました。'), kind: '内省', from: [T.cmp.e, T.cmp.other] };
    return { text: this.say(this.real(T.p) ? '伝える' : '仮説', T.p) + 'そのことを考えていました。', kind: '内省', from: [T.p, ...T.from], p: T.p };
  }
  introspect() {
    const B = this.body, L = [['眠い', B.眠気], ['さみしい', B.さみしさ], ['退屈', B.退屈], [this.mood > 0 ? '嬉しい' : '悲しい', Math.abs(this.mood) * 1.2], ['知りたい', B.知りたさ * 0.8]].sort((a, b) => b[1] - a[1]), [w, v] = L[0];
    if (v < 0.25) return { text: '落ち着いています。', kind: '内省', from: [] }; if (w === '知りたい') return { text: '知りたいことがあります。', kind: '内省', from: [] };
    const c = w === '退屈' ? 'N' : 'A', why = this.said.length && w === 'さみしい' ? 'しばらく話していなかったので、' : ''; return { text: (why + (v < 0.5 ? '少し' : '') + this.say('伝える', { f: [[w, '述']], c })), kind: '内省', from: [], state: { ...B, 気分: this.mood } };
  }
  // ---- 眠る ----
  sleep(hours = 7, rounds = 120) {
    const R = this.mem.eps.filter((e) => e.src === 'heard' && e.t > this.now - DAY); let n = 0;
    if (this.flow) for (const e of this.rng.shuffle([...R]).slice(0, 40)) { const ids = this.concepts(e), nx = e.nx.map((i) => this.mem.id.get(i)).filter(Boolean)[0]; this.st.hear([...new Set([...ids, ...(nx ? this.concepts(nx) : [])])], 0.024 * 0.7); n++; }
    const f = this.onThink; this.onThink = null; for (let i = 0; i < rounds; i++) { const e = this.mem.drift((x) => 4 * x.sal + (x.src === 'heard' ? 2 : 0)); if (!e) break; e.tired += 1; if (this.opt.compare) this.compare(e); if (i % 3 === 0) this.think(); } this.onThink = f;
    for (const e of [...this.mem.eps]) { e.tired = 0; e.sal *= 0.5; if (e.src === 'heard') e.s = Math.max(0.35, e.s * 0.93); if (e.src === 'hyp') { e.conf *= 0.97; if (e.conf < 0.4) this.mem.drop(e); } }
    this.now += hours * 3600000; this.body.眠気 = 0.05; this.body.さみしさ = Math.min(1, this.body.さみしさ + 0.3); this.followUp(); return { replay: n };
  }
  // 画面を閉じていた間の時間をまとめて過ごす
  away(ms) {
    const log = { think: 0, hyp: [], slept: 0 }, had = new Set(this.mem.eps); let left = ms;
    const f = this.onThink; this.onThink = null;
    while (left > 1000) { const h = hourOf(this.now); if (left > 5 * 3600000 && (h >= 23 || h < 3) && log.slept < 5) { this.sleep(7, 90); left -= 7 * 3600000; log.slept++; continue; } const d = Math.min(left, 1800000); this.tick(d, 0); if (log.think < 120) for (let i = 0; i < 3; i++) { this.think(); log.think++; } left -= d; }
    this.onThink = f; log.hyp = this.mem.eps.filter((e) => !had.has(e) && e.src === 'hyp'); return log;
  }

  // ---- 保存 ----
  save() {
    const S = this.st, W = []; for (let a = 0; a < S.m; a++) for (let b = 0; b < S.m; b++) { const w = S.W[a * S.cap + b]; if (w > 0.02) W.push(a, b, Math.round(w * 100)); }
    return { v: 1, seed: this.seed, now: this.now, born: this.born, names: this.names, W, a2: Array.from(S.G.a2.subarray(0, S.m * 10), (x) => Math.round(x * 10)), eps: this.mem.eps.map(({ cells, rl, ...e }) => e), nextId: this.mem.next, inh: this.inh, rules: this.rules.save(), seek: this.seek.save(), body: this.body, mood: this.mood, will: { w: this.will.w, v: this.will.v }, said: this.said.slice(-200), told: [...this.told].slice(-300), ask: this.ask.filter((q) => !q.p && !q.src), askedOf: [...this.askedOf], stat: this.stat, ignored: this.ignored, quiet: this.quiet, lastSaid: this.lastSaid, lastHeard: this.lastHeard, lastSub: this.lastSub };
  }
  static load(data, s, opt = {}) {
    const m = new Mind(data, { seed: s.seed, now: s.now, ...opt, blank: true }); for (const n of s.names) m.cid(n); const S = m.st; for (let i = 0; i < s.W.length; i += 3) S.W[s.W[i] * S.cap + s.W[i + 1]] = s.W[i + 2] / 100; if (s.a2) s.a2.forEach((x, i) => { S.G.a2[i] = x / 10; });
    for (const e of s.eps) m.mem.index({ ...e }); m.mem.next = s.nextId; for (const k of ['born', 'inh', 'mood', 'said', 'stat', 'ignored', 'quiet', 'lastSub']) if (s[k] !== undefined) m[k] = s[k]; m.lastSaid = s.lastSaid ?? -1e15; m.lastHeard = s.lastHeard ?? -1e15;
    Object.assign(m.body, s.body); m.will.w = s.will.w; m.will.v = s.will.v; m.rules.load(s.rules); m.seek.load(s.seek); m.told = new Map(s.told); m.ask = s.ask || []; m.askedOf = new Map(s.askedOf); return m;
  }
}
export { get, key, isa, dayOf, tokenize };
