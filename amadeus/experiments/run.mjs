// 検証をまとめて実行する：node experiments/run.mjs A1 100 20
import fs from 'fs'; import { Mind, key, get } from '../src/mind.js'; import { data } from '../src/node.js'; import { World, V, KINDS } from './world.mjs'; import { Rng } from '../src/lif.js'; import { Grammar } from '../src/grammar.js'; import { Hippo } from '../src/memory.js'; import { rels, fact } from '../src/rules.js';
const [, , T, s0 = '0', n = '3', tag = ''] = process.argv, seeds = Array.from({ length: +n }, (_, i) => +s0 + i), NOW = Date.parse('2027-01-04T10:00:00+09:00'), DAY = 86400000;
const blank = (seed) => new Mind(data, { seed, now: NOW, flow: false, blank: true });
const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN, pct = (x) => (100 * x).toFixed(1) + '%';
const sign = (a, b) => { let w = 0, l = 0; a.forEach((x, i) => { if (x > b[i]) w++; else if (x < b[i]) l++; }); let p = 0; const N = w + l; for (let k = w; k <= N; k++) { let c = 1; for (let i = 0; i < k; i++) c = c * (N - i) / (i + 1); p += c / 2 ** N; } return { 勝: w, 負: l, p: N ? +p.toPrecision(3) : 1 }; };
function teach(m, W, { mix = false } = {}) { const ks = mix ? new Rng(m.seed + 5).shuffle(W.ents.map((e) => e.k)) : null; W.ents.forEach((e, i) => { const p = W.kind(e, ks ? ks[i] : e.k); m.mem.store(p, 'heard', NOW); m.concepts(p); }); for (const s of W.seen) { const p = W.fact(s); m.mem.store(p, 'heard', NOW); m.concepts(p); } }
const E = {
  A1(seed) {
    const out = {}; for (const [name, o] of [['考える', {}], ['見比べなし', { cmp: false }], ['なかま入れ替え', { mix: true }]]) {
      const W = new World(seed), m = blank(seed); m.opt.compare = o.cmp !== false; teach(m, W, o); const pre = m.mem.eps.length;
      for (let i = 0; i < 400; i++) { m.now += 3000; m.tick(3000, 0); m.think(); }
      const H = m.mem.eps.filter((e) => e.src === 'hyp').map((e) => W.check(e)).filter(Boolean), sh = W.hid.filter((h) => W.shared.has(h.v)).length;
      out[name] = { 思いつき: H.length, 適合率: mean(H.map((h) => +h.ok)) || 0, 埋めた: H.filter((h) => h.ok && h.shared).length / sh };
      if (!o.mix && o.cmp !== false) { const I = (s) => mean(V.filter((v) => W.shared.has(v[0]) === s).map((v) => m.inh[v[0] + ':' + v[1]] ?? 0.5)); out.手ごたえ = { なかまで同じ: I(true), ばらばら: I(false) }; }
    } return out;
  },
  A2(seed) {
    const W = new World(seed), m = blank(seed); teach(m, W); for (let i = 0; i < 300; i++) { m.tick(3000, 0); m.think(); } let hit = 0, tot = 0; const log = [];
    for (let i = 0; i < 400 && tot < 12; i++) { m.tick(3000, 0); m.think(); m.ask.sort((a, b) => b.w - a.w); if (i % 5) continue; const q = m.ask.shift(); if (!q || !q.fr) continue; const u = m.question(q); const e = W.ents.find((x) => x.n === q.x), v = q.fr.split(':')[0]; if (!e || !V.some((x) => x[0] === v)) continue; tot++; if (!W.shared.has(v)) hit++; log.push(u?.text); m.keep({ ...W.fact({ e, v, ro: V.find((x) => x[0] === v)[1] }) }); }
    const rnd = W.hid.filter((h) => !W.shared.has(h.v)).length / W.hid.length; return { 聞く価値: tot ? hit / tot : 0, 質問数: tot, でたらめ: rnd, 例: log.slice(0, 3) };
  },
  A3(seed) {
    const run = (bind) => {
      const r = new Rng(seed + 40), m = new Mind(data, { seed, now: NOW, flow: false }); if (!bind) { const c = m.mem.cells.bind(m.mem); m.mem.cells = (w) => c(w, '主'); }
      const P = ['ケン', 'ミナ', 'サトル', 'ユイ', 'ハルカ', 'リョウ', 'マコト', 'アヤ'], Q = [['本', '買う', 'を', '何'], ['映画', '見る', 'を', '何'], ['ピザ', '食べる', 'を', '何'], ['歌', '歌う', 'を', '何'], ['図書館', '行く', 'に', 'どこ'], ['駅', '行く', 'に', 'どこ'], ['川', '行く', 'に', 'どこ'], ['ギター', '弾く', 'を', '何'], ['手紙', '書く', 'を', '何'], ['写真', '撮る', 'を', '何'], ['うどん', '食べる', 'を', '何'], ['靴', '買う', 'を', '何'], ['漫画', '読む', 'を', '何'], ['水族館', '行く', 'に', 'どこ'], ['カメラ', '借りる', 'を', '何']];
      const THINGS = ['本', '傘', '自転車', 'カメラ', 'ペン', 'ゲーム', '服', '靴'], ta = (v) => m.form(v, 'た'), asks = [], used = new Set();
      for (let d = 0; d < 5; d++) { for (let i = 0; i < 8; i++) { if (i % 2) { let a, b, t; do { a = r.pick(P); b = r.pick(P); t = r.pick(THINGS); } while (a === b || used.has(a + b) || used.has('T' + t + a)); let t2; do { t2 = r.pick(THINGS); } while (t2 === t); used.add(a + b); used.add(b + a); m.now += 300000; m.hear(`${a}が${b}に${t}を貸したよ`); m.now += 300000; m.hear(`今日、${b}は${a}に${t2}を貸しました`); asks.push([a, [t, '貸す', 'を', '何', b]]); asks.push([b, [t2, '貸す', 'を', '何', a]]); continue; } let who, x, k; do { who = r.pick(P); x = r.pick(Q); k = who + x[1]; } while (used.has(k)); used.add(k); const st = [`${who}が${x[0]}${x[2]}${ta(x[1])}よ`, `今日、${who}は${x[0]}${x[2]}${m.lx.stem[x[1]]}ました`, `${who}は${x[0]}${x[2]}${ta(x[1])}んだ`][r.int(3)]; m.now += 600000; m.hear(st); asks.push([who, x]); } m.sleep(14, 60); }
      let ok = 0; const bad = []; for (const [who, x] of asks) { m.now += 60000; const u = m.hear(`${who}は${x[4] ? x[4] + 'に' : ''}${x[3]}${x[2]}${ta(x[1])}？`); const hit = u[0] && u[0].kind === '答え' && u[0].text.includes(who + 'は') && u[0].text.includes(x[0]); ok += hit; if (!hit) bad.push([who + x[0] + x[1], u.map((z) => z.text).join('')]); }
      let dk = 0, nd = 0; for (const who of P) for (const x of Q) { if (used.has(who + x[1]) || nd >= 20) continue; used.add(who + x[1]); nd++; const u = m.hear(`${who}は${x[3]}${x[2]}${ta(x[1])}？`); dk += u.every((z) => z.kind === 'わからない'); }
      return { 正答: ok / asks.length, 知らないと言う: nd ? dk / nd : 1, 外れ: bad.slice(0, 3) };
    }; return { 結びつけあり: run(true), 結びつけなし: run(false) };
  },
  A4(seed) {
    const run = (kind, plastic) => {
      const m = new Mind(data, { seed, now: NOW, flow: false }); m.will.plastic = plastic; const day = [], F = ['タマは猫だよ', '昨日、公園でクレープを食べました', 'ポチは犬だよ', '今日テストがありました', 'ココは鳥だよ', '僕は音楽が好き', '昨日、友達と映画を見ました', 'レオはうさぎだよ', '今日、試合に負けました'];
      for (let d = 0; d < 3; d++) { m.now = NOW + d * DAY; let n = 0; for (let i = 0; i < 3; i++) { m.hear(F[d * 3 + i]); m.now += 20000; } m.quiet = 0; for (let i = 0; i < 720; i++) { m.tick(20000, 0); const u = m.beat({ think: i % 2 === 0 }); if (u) { n++; m.tick(8000, 0); m.hear(kind === '喜ぶ' ? 'ありがとう' : '静かにして'); m.quiet = 0; } } day.push(n); m.sleep(10, 40); } return day;
    }; return { 喜ぶ: run('喜ぶ', true), 嫌がる: run('嫌がる', true), 学ばない喜ぶ: run('喜ぶ', false), 学ばない嫌がる: run('嫌がる', false) };
  },
  A5(seed) {
    const m = grown(seed), S = m.st, snap = [S.W.slice()]; const rel = (w) => { const i = m.ci.get(w), a = []; for (let j = 0; j < S.m; j++) a.push([S.W[i * S.cap + j], j]); return new Set([i, ...a.sort((x, y) => y[0] - x[0]).slice(0, 5).map((x) => x[1])]); };
    const run = (b) => { const k = grown(seed); Object.assign(k.body, { 眠気: 0.1, さみしさ: 0.1 }, b); const c = { 眠い: 0, さみしい: 0 }, R = { 眠い: rel('眠い'), さみしい: rel('さみしい') }; let n = 0; for (let t = 0; t < 600; t++) { const on = k.tick(1, 100); if (t < 20) continue; n += on.length; for (const w in R) c[w] += on.filter((i) => R[w].has(i)).length; } return { 眠い: c.眠い / (n || 1), さみしい: c.さみしい / (n || 1) }; };
    return { ふつう: run({}), 眠いとき: run({ 眠気: 1 }), さみしいとき: run({ さみしさ: 1 }) };
  },
  A6(seed) {
    const m = grown(seed), S = m.st; m.body.眠気 = 0.1; m.body.さみしさ = 0.1; const H = [], t0 = performance.now(); let lit = 0; const all = new Set();
    for (let t = 0; t < 6000; t++) { const on = m.tick(1, 100); H.push(new Set(on)); if (on.length) lit++; on.forEach((i) => all.add(i)); if (t % 25 === 24) m.think(on); }
    const r = new Rng(seed + 9), top = [], isT = (a, b) => { if (!top[a]) { const q = []; for (let j = 0; j < S.m; j++) q.push([S.W[a * S.cap + j], j]); top[a] = new Set(q.sort((x, y) => y[0] - x[0]).slice(0, 8).map((x) => x[1])); } return top[a].has(b); };
    let hit = 0, rnd = 0, n = 0; for (let t = 6; t < H.length; t++) { const p = H[t - 1]; if (!p.size) continue; for (const c of H[t]) { let seen = false; for (let k = 1; k <= 5; k++) if (H[t - k].has(c)) seen = true; if (seen) continue; n++; hit += [...p].some((a) => isT(a, c)); let q; do { q = H[r.int(H.length)]; } while (!q.size); rnd += [...q].some((a) => isT(a, c)); } }
    return { 燃えていた: lit / H.length, 概念: all.size, 直前の話題とつながる: hit / n, 無作為な時刻: rnd / n, 一度に: mean(H.map((h) => h.size)), 実時間比: 600 / ((performance.now() - t0) / 1000) };
  },
  A7(seed) {
    const r = new Rng(seed + 60), ex = data.hanashikata.split('\n').filter((l) => l[0] === '['); const ix = r.shuffle(ex.map((_, i) => i)), test = ix.slice(0, Math.round(ex.length * 0.2)).map((i) => ex[i]), tr = ex.filter((l) => !test.includes(l));
    const run = (mixed) => { const m = { rng: new Rng(seed), gram: new Grammar(seed) }; Mind.prototype.learnSpeech.call(m, mixed ? tr.map((l) => { const [a, b] = [l.slice(0, l.indexOf(']') + 2), l.slice(l.indexOf(']') + 2).split(' ')]; return a + r.shuffle(b).join(' '); }).join('\n') : tr.join('\n')); let ok = 0; const bad = []; for (const l of test) { const c = l.slice(1, l.indexOf(']')).split(' '), t = l.slice(l.indexOf(']') + 2).split(' ').map((x) => { const i = x.lastIndexOf('/'); return i > 0 ? [x.slice(0, i), x.slice(i + 1)] : [x]; }); const w = {}; for (const x of t) if (x[1]) w[x[1]] = x[0]; const s = m.gram.say(w, c).join(''), g = t.map((x) => x[0]).join(''); if (s === g) ok++; else bad.push([g, s]); } return [ok / test.length, bad]; };
    const a = run(false), b = run(true); return { 手本どおり: a[0], 混ぜて学ぶ: b[0], 外れ: a[1].slice(0, 6) };
  },
};
Object.assign(E, {
  B1(seed) {
    const r = new Rng(seed + 300), SY = [...'アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワ'], used = new Set(), nm = () => { let n; do { n = r.pick(SY) + r.pick(SY) + r.pick(SY); } while (used.has(n)); used.add(n); return n; };
    const P = Array.from({ length: 24 }, nm), F = {}, laws = [], der = new Set(), rel = () => nm() + '|の', fn = (R) => { F[R] = P.map((a) => { let b; do { b = r.pick(P); } while (b === a); return [a, b]; }); return R; }, to = (R, a) => F[R].filter((z) => z[0] === a).map((z) => z[1]), fr = (R, b) => F[R].filter((z) => z[1] === b).map((z) => z[0]);
    const mk = { 対称() { const R = rel(), q = r.shuffle([...P]); F[R] = []; for (let i = 0; i < 24; i += 2) F[R].push([q[i], q[i + 1]], [q[i + 1], q[i]]); laws.push([R, [[[R, -1]]]]); }, 逆() { const A = fn(rel()), B = rel(); F[B] = F[A].map(([a, b]) => [b, a]); laws.push([B, [[[A, -1]]]]); }, 合成() { const A = fn(rel()), B = fn(rel()), C = rel(); F[C] = F[A].flatMap(([a, y]) => to(B, y).filter((z) => z !== a).map((z) => [a, z])); laws.push([C, [[[A, 1], [B, 1]]]]); }, 推移() { const R = rel(), q = r.shuffle([...P]); F[R] = []; for (let c = 0; c < 4; c++) for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) F[R].push([q[c * 6 + i], q[c * 6 + j]]); laws.push([R, [[[R, 1], [R, 1]]]]); }, 逆合成() { const A = fn(rel()), B = fn(rel()), C = rel(); F[C] = F[A].flatMap(([y, a]) => to(B, y).filter((z) => z !== a).map((z) => [a, z])); laws.push([C, [[[A, -1], [B, 1]]]]); } };
    const kinds = r.shuffle(Object.keys(mk)).slice(0, 3); kinds.forEach((k) => mk[k]()); for (let i = 0; i < 3; i++) fn(rel()); for (const R in F) { const s = new Set(); F[R] = F[R].filter((z) => !s.has(z.join()) && s.add(z.join())); }
    const run = (on, mix) => {
      const m = blank(seed); m.rules.on = on; const T = {}, K = {}, q = new Rng(seed + 77); for (const R in F) { const L = mix ? q.shuffle(F[R].map((z) => z[1])) : null; T[R] = new Set(); K[R] = new Set(); F[R].forEach(([a, b], i) => { const z = [a, mix ? L[i] : b]; if (z[0] === z[1]) return; T[R].add(z.join('>')); if (q.next() < 0.65) { K[R].add(z.join('>')); m.mem.store(fact(R, ...z), 'heard', NOW); } }); }
      for (const e of q.shuffle([...m.mem.eps])) m.concepts(e); for (let i = 0; i < 600; i++) { m.tick(3000, 0); m.think(); }
      const H = m.mem.eps.filter((e) => e.src === 'hyp').map((e) => rels(e)[0]).filter((z) => z && F[z[0]]), ok = H.filter((z) => T[z[0]].has(z[1] + '>' + z[2]));
      // 聞いた事実だけから法則で導ける空欄
      const can = new Set(); if (!mix) for (const [h, [b]] of laws) { const go = (x, [R, d]) => [...K[R]].map((k) => k.split('>')).filter((z) => z[d > 0 ? 0 : 1] === x).map((z) => z[d > 0 ? 1 : 0]); for (const a of P) { let Y = [a]; for (const hp of b) Y = Y.flatMap((y) => go(y, hp)); for (const y of Y) if (y !== a && T[h].has(a + '>' + y) && !K[h].has(a + '>' + y)) can.add(h + a + '>' + y); } }
      const U = m.rules.L.filter((z) => m.rules.ok(z)), found = laws.filter(([h, [b]]) => U.some((z) => z.k === m.rules.key(h, b))).length / laws.length;
      if (process.env.DBG && on && !mix) for (const [h, [b]] of laws) { const z = m.rules.L.find((w) => w.k === m.rules.key(h, b)); console.log(z ? [z.hit, z.miss, z.conf.toFixed(2), Object.keys(z.t).length] : 'なし', m.rules.key(h, b), 'この結論の型', m.rules.L.filter((w) => w.h === h).length, '全', m.rules.L.length, '使用', U.map((w) => w.k + w.conf.toFixed(2)).join(' / ')); }
      return { 見つけた法則: found, 使い始めた型: U.length, 思いつき: H.length, 正しさ: H.length ? ok.length / H.length : 0, 埋めた: can.size ? H.filter((z) => can.has(z[0] + z[1] + '>' + z[2])).length / can.size : 0 };
    }; return { 法則: kinds, 型をさがす: run(true), さがさない: run(false), でたらめな世界: run(true, true) };
  },
  B2(seed) {
    const r = new Rng(seed + 500), SY = [...'カキクケコサシスセタチツテトナニヌネノマミムメモラリルレロ'], used = new Set(), nm = () => { let n; do { n = r.pick(SY) + r.pick(SY) + r.pick(SY); } while (used.has(n)); used.add(n); return n; }, R1 = nm(), R2 = nm(), R3 = nm(), six = Array.from({ length: 5 }, () => [nm(), nm(), nm()]), lone = [nm(), nm(), nm(), nm(), nm()];
    const run = (on) => { const m = new Mind(data, { seed, now: NOW, flow: false }); m.rules.on = on; six.forEach(([a, b, c], i) => { const L = [`${a}の${R1}は${b}だよ`, `${b}の${R2}は${c}です`]; if (i < 4) L.push(r.next() < 0.5 ? `${a}の${R3}は${c}だよ` : `${c}は${a}の${R3}だよ`); for (const s of L) { m.now += 20000; m.hear(s); } }); for (const x of lone) { m.now += 20000; m.hear(`${x}は犬だよ`); } for (let i = 0; i < 200; i++) { m.tick(3000, 0); m.think(); }
      const q = (x) => { m.now += 20000; return m.hear(`${x}の${R3}は誰？`).map((u) => u.text).join(''); }, a = q(six[4][0]); return { 正答: +(a.includes(six[4][2])), 知らない: mean(lone.map((x) => +/知りません|わかりません/.test(q(x)))), 答え: a }; };
    return { 型をさがす: run(true), さがさない: run(false) };
  },
});
Object.assign(E, {
  C1(seed) {
    const sd = (p) => p.f.filter((x) => x[1] !== '主').map((x) => x.join('/')).sort().join('|') + (p.neg ? '否' : ''), run = (on) => { const m = new Mind(data, { seed, now: NOW, flow: false }); m.seek.on = on; for (let i = 0; i < 300; i++) { m.tick(2600, 0); m.think(); }
      const had = new Set(m.mem.eps.map(key)), W = [0, 0, 0, 0, 0, 0, 0], U = new Set(), D = new Set(); for (let i = 0; i < 700; i++) { m.tick(2600, 0); const T = m.think(); if (!T) continue; let k = null, d = null; if (T.dream) { k = T.dream.k; d = sd(T.dream.a) + '→' + sd(T.dream.p); } else if (T.p.src === 'hyp' && !had.has(key(T.p))) { k = key(T.p); d = sd(T.p); } if (k && !U.has(k)) { U.add(k); D.add(d); W[i / 100 | 0]++; } }
      return { 新しい考え: U.size, 主語を除いた種類: D.size, 最初の200回: W[0] + W[1], 最後の200回: W[5] + W[6], 質問の候補: m.ask.length, 推移: W.join(',') }; };
    return { もしもあり: run(true), もしもなし: run(false) };
  },
  C2(seed) {
    const r = new Rng(seed + 700), SY = [...'カキクケコサシスセタチツテトナニヌネノマミムメモラリルレロ'], used = new Set(), nm = () => { let n; do { n = r.pick(SY) + r.pick(SY) + r.pick(SY); } while (used.has(n)); used.add(n); return n; }, VB = ['食べる', '飲む', '使う', '集める', '探す', '運ぶ', '押す', '洗う', '切る', '投げる'];
    const K = Array.from({ length: 4 }, () => { const o = {}; VB.forEach((_, i) => { do { o[i] = r.int(10); } while (o[i] === i); }); return { n: nm(), to: o, xs: Array.from({ length: 5 }, nm) }; }), TH = VB.map(nm), ev = (x, i) => ({ f: [[x, '主'], [TH[i], 'を'], [VB[i], '述']], c: 'V' }), told = []; for (const k of K) for (const x of k.xs) for (let i = 0; i < 10; i++) if (r.next() < 0.35) told.push([x, i, k.to[i]]);
    const run = (kin) => { const m = blank(seed); m.seek.kin = kin; for (const k of K) for (const x of k.xs) m.mem.store({ f: [[x, '主'], [k.n, '述']], c: 'N' }, 'heard', NOW); for (const [x, a, b] of told) { const p = m.mem.store(ev(x, a), 'heard', NOW), q = m.mem.store(ev(x, b), 'heard', NOW); m.mem.link(p, q); } for (const e of m.mem.eps) m.concepts(e);
      let n = 0, ok = 0; for (let i = 0; i < 500; i++) { m.tick(2600, 0); const d = m.think()?.dream; if (!d) continue; const k = K.find((z) => z.xs.includes(d.x)), no = (p) => VB.indexOf(get(p, '述')); let s = no(d.a); for (let j = 0; j < d.steps; j++) s = k.to[s]; n++; ok += s === no(d.p) && get(d.p, '主') === d.x; } return { 想像: n, 正しさ: n ? ok / n : 0 }; };
    return { なかまを見る: run(true), なかまを見ない: run(false) };
  },
  C3(seed, p = 0.25) {
    const run = (mode) => { const W = new World(seed), r = new Rng(seed + 61), m = blank(seed); W.seen = W.ents.flatMap((e) => V.map(([v, ro]) => ({ e, v, ro }))).filter(() => r.next() < p); teach(m, W); m.seek.on = mode !== '前の版'; const cnt = () => m.mem.eps.filter((e) => e.src === 'hyp' && W.check(e)?.ok).length, go = (n) => { for (let i = 0; i < n; i++) { m.tick(2600, 0); m.think(); } };
      go(500); const a = cnt(), Q = []; let asked = 0; for (let t = 0; t < 60 && asked < 8; t++) { go(5); m.ask = m.ask.filter((q) => q.fr && !q.fr.startsWith('何') && q.kind === '聞く'); if (!m.ask.length || t < 5) continue; m.seek.refresh(); if (!m.ask.length) continue; const K = m.ask.filter((z) => KINDS.includes(z.x)), q = m.ask.splice(mode === 'でたらめに聞く' ? r.int(m.ask.length) : mode === '仲間からでたらめ' && K.length ? m.ask.indexOf(r.pick(K)) : 0, 1)[0], v = q.fr.split(':')[0], ro = q.fr.split(':')[1]; m.question(q); const e = W.ents.find((z) => z.n === q.x); asked++; Q.push(`${e ? '個' : '仲間'}${W.shared.has(v) ? '似' : '別'}`); if (e) m.keep(W.fact({ e, v, ro })); else if (!W.shared.has(v)) m.seek.varies(q.fr); else m.keep({ ...W.fact({ e: { ...W.ents.find((z) => z.k === q.x), n: q.x }, v, ro }) }); }
      go(200); const H = m.mem.eps.filter((e) => e.src === 'hyp').map((e) => W.check(e)).filter(Boolean); return { 増えた正しい思いつき: cnt() - a, 質問数: asked, 正しさ: H.filter((h) => h.ok).length / (H.length || 1), 問い: Q }; };
    return { 見込みで選ぶ: run('見込み'), でたらめに聞く: run('でたらめに聞く'), 仲間からでたらめ: run('仲間からでたらめ') };
  },
  C3b(seed) { return E.C3(seed, 0.1); },
});
const G = new Map(); function grown(seed) { if (!G.has(seed)) { const m = new Mind(data, { seed, now: NOW }); m.grow(2); G.set(seed, JSON.stringify(m.save())); } return Mind.load(data, JSON.parse(G.get(seed))); }
if (process.env.ONE) { console.log(JSON.stringify({ 個体: +s0, ...E[T](+s0) })); process.exit(0); }
const R = [];
if (+n > 3) {                                            // 個体ごとに別のプロセスで並列に計算する
  const { execFile } = await import('child_process'), q = [...seeds], me = new URL(import.meta.url).pathname;
  const go = async () => { while (q.length) { const s = q.shift(); R.push(JSON.parse(await new Promise((ok, ng) => execFile(process.execPath, [me, T, s], { env: { ...process.env, ONE: 1 }, maxBuffer: 1e8 }, (e, o) => e ? ng(e) : ok(o))))); } };
  await Promise.all(Array.from({ length: +(process.env.JOBS || 3) }, go)); R.sort((a, b) => a.個体 - b.個体);
} else for (const s of seeds) { const t = performance.now(), r = E[T](s); R.push({ 個体: s, ...r }); if (+n <= 3) console.log(JSON.stringify(r), Math.round(performance.now() - t) + 'ms'); }
const flat = (o, p = '') => Object.entries(o).flatMap(([k, v]) => typeof v === 'number' ? [[p + k, v]] : v && typeof v === 'object' && !Array.isArray(v) ? flat(v, p + k + '.') : Array.isArray(v) && typeof v[0] === 'number' ? [[p + k + '.最終日', v.at(-1)]] : []);
const col = {}; for (const r of R) for (const [k, v] of flat(r)) (col[k] ||= []).push(v); const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const sum = Object.fromEntries(Object.entries(col).filter(([k]) => k !== '個体').map(([k, v]) => [k, { 平均: +mean(v).toFixed(3), 中央値: +med(v).toFixed(3), 最小: +Math.min(...v).toFixed(3), 最大: +Math.max(...v).toFixed(3) }]));
const cmp = { A1: ['考える.適合率', '見比べなし.適合率'], A2: ['聞く価値', 'でたらめ'], A3: ['結びつけあり.正答', '結びつけなし.正答'], A4: ['喜ぶ.最終日', '嫌がる.最終日'], A6: ['直前の話題とつながる', '無作為な時刻'], A7: ['手本どおり', '混ぜて学ぶ'], B1: ['型をさがす.埋めた', 'さがさない.埋めた'], B2: ['型をさがす.正答', 'さがさない.正答'], C1: ['もしもあり.新しい考え', 'もしもなし.新しい考え'], C2: ['なかまを見る.正しさ', 'なかまを見ない.正しさ'], C3: ['見込みで選ぶ.増えた正しい思いつき', 'でたらめに聞く.増えた正しい思いつき'], C3b: ['見込みで選ぶ.増えた正しい思いつき', 'でたらめに聞く.増えた正しい思いつき'] }[T];
const res = { 試験: T, 個体: seeds, まとめ: sum, 符号検定: cmp ? { 比べたもの: cmp, ...sign(col[cmp[0]], col[cmp[1]]) } : T === 'A5' ? { 眠い: sign(col['眠いとき.眠い'], col['ふつう.眠い']), さみしい: sign(col['さみしいとき.さみしい'], col['ふつう.さみしい']) } : null, 生: R };
if (+s0 >= 100) fs.writeFileSync(new URL(`../results/${T}${tag}.json`, import.meta.url), JSON.stringify(res, null, 1)); console.log(T, JSON.stringify(sum, null, 0).replace(/},/g, '},\n  '), JSON.stringify(res.符号検定));
