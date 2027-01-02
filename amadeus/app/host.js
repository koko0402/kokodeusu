// 脳を動かしつづける係。画面とは別のスレッド（Worker）で動き、画面とは手紙だけでやりとりする。
import { Mind, get } from '../src/mind.js';
export function host(post) {
  let m = null, data = null, born = null, last = 0, tThink = 0, tBeat = 0, tSave = 0, tView = 0, queue = [], spikes = 0;
  const line = (e) => m.say(m.real(e) ? '伝える' : '仮説', e);
  const thought = (T) => ({
    t: m.now, kind: T.kind, text: T.dream ? m.seek.text(T.dream) : T.rule ? m.rules.text(T.rule) : T.cmp ? line(T.cmp.e) + line(T.cmp.other) : line(T.p), conf: T.conf, same: T.cmp?.same,
    from: (T.cmp || T.rule ? [] : T.from || []).slice(0, 4).map(line), ids: m.concepts(T.p),
  });
  const wire = () => { m.onThink = (T) => post({ type: 'think', v: thought(T) }); };
  const names = () => { const S = m.st, E = []; for (let a = 0; a < S.m; a++) { const r = []; for (let b = 0; b < S.m; b++) { const w = S.W[a * S.cap + b]; if (b !== a && w > 0.15) r.push([b, w]); } r.sort((x, y) => y[1] - x[1]); for (const [b, w] of r.slice(0, 4)) E.push([a, b, +w.toFixed(2)]); } post({ type: 'net', names: m.names, edges: E }); };
  const mems = () => post({ type: 'mem', list: m.mem.eps.filter((e) => e.src !== 'child').sort((a, b) => b.t - a.t).slice(0, 300).map((e) => ({ id: e.id, text: line(e), t: e.t, guess: !m.real(e), conf: e.conf, n: e.n })), child: m.mem.eps.filter((e) => e.src === 'child').length, learned: Object.entries(m.inh).filter(([k]) => !/^(ある|いる):/.test(k)).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k.split(':')[0], +v.toFixed(2)]), stat: m.stat, rules: m.rules.L.filter((r) => m.rules.ok(r)).sort((a, b) => b.conf - a.conf).slice(0, 12).map((r) => ({ text: m.rules.text(r), hit: r.hit, miss: Object.values(r.t).filter((x) => x === 0).length })) });
  const say = (u) => post({ type: 'say', v: { t: m.now, text: u.text, kind: u.kind, self: !!u.self, from: (u.from || []).filter(Boolean).slice(0, 4).map(line) } });
  const save = () => post({ type: 'save', v: JSON.stringify(m.save()) });
  const start = (s, now) => {
    m = Mind.load(data, s, { gram: m && m.seed === s.seed ? m.gram : null }); wire(); const gap = now - m.now; let log = null;
    if (s.fresh) { m.now = m.born = now; for (const e of m.mem.eps) e.t = now - 30 * 86400000; }
    else if (gap > 600000) { const c = Math.min(gap, 3 * 86400000); m.now = now - c; log = m.away(c); m.now = now; }
    else m.now = now;
    post({ type: 'ready', said: m.said, away: log && { ms: gap, think: log.think, slept: log.slept, hyp: log.hyp.slice(-5).map(line) } });
    names(); mems(); last = now;
  };
  const loop = () => {
    if (!m) return; const now = Date.now(), dt = Math.max(0, now - last); last = now;
    if (dt > 600000) { const r = m.away(dt); m.now = now; post({ type: 'away', v: { ms: dt, think: r.think, slept: r.slept, hyp: r.hyp.slice(-5).map(line) } }); return; }
    let on = m.tick(dt, Math.min(dt, 120)); m.now = now; spikes = spikes * 0.8 + 0.2 * (m.st.rate || 0);
    if (queue.length) { const x = queue.shift(); const k = m.names.length; for (const u of m.hear(x, now)) say(u); if (m.names.length !== k) names(); mems(); tThink = now + 1500; tBeat = now + 4000; save(); }
    else if (now > tThink && !m.asleep) { tThink = now + 2600; m.think(on.length ? on : m.hotNow); if (m.stat.think % 6 === 0) mems(); }
    if (now > tBeat) { tBeat = now + 5000; const u = m.beat({ present: here, think: false }); if (u) { say(u); mems(); save(); } }
    if (now > tView) { tView = now + 150; post({ type: 'view', on: m.asleep ? [] : on, body: { ...m.body, 気分: m.mood }, asleep: m.asleep, rate: spikes, want: m.want.length, ask: m.ask.length, n: m.names.length }); }
    if (now > tSave) { tSave = now + 20000; save(); names(); }
  };
  let here = true;
  return (d) => {
    if (d.type === 'init') { data = d.data; born = d.born; let s = null; try { s = d.saved && JSON.parse(d.saved); if (s && s.v !== 1) s = null; } catch { s = null; } try { start(s || { ...JSON.parse(born), fresh: 1 }, Date.now()); } catch (e) { start({ ...JSON.parse(born), fresh: 1 }, Date.now()); post({ type: 'note', text: '保存した記憶を読めなかったので、はじめの状態から始めます。' }); } setInterval(loop, 100); }
    if (!m) return;
    if (d.type === 'hear') queue.push(d.text);
    if (d.type === 'here') here = d.v;
    if (d.type === 'forget') { const e = m.mem.id.get(d.id); if (e) m.mem.drop(e); mems(); save(); }
    if (d.type === 'sleep') { const r = m.sleep(0.01, 60); m.asleep = false; post({ type: 'slept', n: r.replay }); mems(); save(); }
    if (d.type === 'export') post({ type: 'export', v: JSON.stringify(m.save()) });
    if (d.type === 'import') { try { const s = JSON.parse(d.v); if (s.v !== 1) throw 0; start(s, Date.now()); save(); post({ type: 'note', text: '記憶を読み込みました。' }); } catch { post({ type: 'note', text: '読み込めませんでした。書き出した文字がすべて貼られているか確かめてください。' }); } }
    if (d.type === 'reset') { start({ ...JSON.parse(born), fresh: 1 }, Date.now()); save(); }
  };
}
