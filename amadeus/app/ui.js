{
const $ = (i) => document.getElementById(i), el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x !== undefined) e.textContent = x; return e; };
const KEY = 'jinkonou.v1', store = { get() { try { return localStorage.getItem(KEY); } catch { return null; } }, set(v) { try { localStorage.setItem(KEY, v); return true; } catch { return false; } } };
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
// ---- 脳を別スレッドで起こす（だめなら同じスレッドで動かす）
let send = () => {}, alive = false; const src = $('brainjs').textContent;
const init = { type: 'init', data: BORN.data, born: BORN.born, saved: store.get() };
const inline = () => { if (alive) return; alive = true; const on = new Function(src + '\nreturn M.host.host;')()((d) => setTimeout(() => got(d), 0)); send = on; on(init); };
try {
  const w = new Worker(URL.createObjectURL(new Blob([src + '\nconst on = M.host.host((d) => postMessage(d)); onmessage = (e) => on(e.data);'], { type: 'text/javascript' })));
  w.onmessage = (e) => { alive = true; got(e.data); }; w.onerror = () => { if (!alive) inline(); }; send = (d) => w.postMessage(d); w.postMessage(init);
  setTimeout(() => { if (!alive) { w.terminate(); inline(); } }, 12000);
} catch { inline(); }
// ---- 手紙を受けとる
let net = { names: [], edges: [] }, pos = BORN.pos.slice(), hot = new Map(), think = [], told = 0, voice = false;
const clock = (t) => { const d = new Date(t), n = new Date(), h = `${d.getHours()}:${String(d.getMinutes()).padStart(2, '0')}`; return d.toDateString() === n.toDateString() ? h : `${d.getMonth() + 1}月${d.getDate()}日 ${h}`; };
const span = (ms) => ms > 86400000 ? Math.round(ms / 86400000) + '日' : ms > 3600000 ? Math.round(ms / 3600000) + '時間' : Math.round(ms / 60000) + '分';
const near = () => { const p = $('p0'); return p.scrollHeight - p.scrollTop - p.clientHeight < 120; };
const add = (e) => { const n = near(); $('log').append(e); while ($('log').children.length > 300) $('log').firstChild.remove(); if (n) $('p0').scrollTop = 1e9; };
const note = (x) => add(el('p', 'note', x));
const bubble = (v, me) => { const b = el('div', 'm ' + (me ? 'me' : 'ai')); b.append(el('p', '', v.text)); if (!me && v.self) b.append(el('small', '', '自分から ' + clock(v.t))); if (!me && v.from && v.from.length && !/^(答え|理由|内省)$/.test(v.kind)) { const d = el('details'); d.append(el('summary', '', '思いついたもと')); for (const x of v.from) d.append(el('p', '', x)); b.append(d); } add(b); };
const awayNote = (a) => { note(`${span(a.ms)}ぶりです。そのあいだに${a.think}回考え${a.slept ? `、${a.slept}回眠り` : ''}ました。`); if (a.hyp.length) note('思いついたこと：' + a.hyp.slice(-3).join('')); };
const LABEL = { 思い出す: '思い出しています', 見比べる: '見比べています', 先を思う: '先のことを思い描いています', 思いつく: '思いつきました', 自分の型で考える: '自分で見つけた考え方を使いました', 考え方を見つける: '新しい考え方を見つけました', もしもを考える: 'もしもを考えています' };
function got(d) {
  if (d.type === 'ready') { $('log').textContent = ''; if (!d.said.length) note('生まれたばかりで、あなたのことはまだ何も知りません。話しかけると覚えていきます。'); for (const s of d.said.slice(-60)) bubble({ ...s, from: [] }, !s.me); if (d.away) awayNote(d.away); $('p0').scrollTop = 1e9; }
  else if (d.type === 'net') { net = d; place(); } else if (d.type === 'view') view(d);
  else if (d.type === 'say') { bubble(d.v, false); if (voice) speak(d.v.text); }
  else if (d.type === 'think') { const v = d.v; think.unshift(v); think.length = Math.min(think.length, 80); $('kind').textContent = LABEL[v.kind] || v.kind; $('thought').textContent = v.text; $('why').textContent = v.cmp || v.same !== undefined ? (v.same ? '同じです' : '違います') : v.from.length ? 'もと：' + v.from.join('') : ''; for (const i of v.ids) hot.set(i, 1); if (!$('p1').hidden) thoughts(); }
  else if (d.type === 'mem') { mem = d; if (!$('p2').hidden) memory(); const n = d.list.find((x) => /^わたしの名前は/.test(x.text)); $('name').textContent = n ? n.text.replace(/^わたしの名前は|です。$/g, '') : '名前はまだありません'; }
  else if (d.type === 'save') { if (!store.set(d.v) && !told) { told = 1; note('このブラウザでは記憶を保存できません。閉じる前に「記憶」から書き出してください。'); } }
  else if (d.type === 'export') { $('box').value = d.v; $('box').select(); navigator.clipboard?.writeText(d.v).then(() => { $('exp').textContent = 'コピーしました'; }, () => {}); setTimeout(() => { $('exp').textContent = '書き出す'; }, 2500); }
  else if (d.type === 'away') awayNote(d.v); else if (d.type === 'note') { note(d.text); tab(0); } else if (d.type === 'slept') { note('ひと眠りして、今日のことを整理しました。'); tab(0); }
}
// ---- 身体
const BODY = ['眠気', 'さみしさ', '知りたさ', '退屈']; $('body').innerHTML = [...BODY, '気分'].map((b) => `<div><dt>${b}</dt><dd><i></i></dd></div>`).join(''); const bars = [...$('body').querySelectorAll('i')];
function view(d) { BODY.forEach((b, i) => { bars[i].style.width = 100 * d.body[b] + '%'; }); bars[4].style.width = 50 + 50 * d.body.気分 + '%'; $('live').textContent = d.asleep ? '眠っています' : '起きています'; for (const i of d.on) hot.set(i, 1); }
// ---- 図：燃えている言葉
const cv = $('net'), cx = cv.getContext('2d'); let W = 0, H = 0, D = 1;
new ResizeObserver(() => { D = Math.min(2, devicePixelRatio || 1); W = cv.clientWidth; H = cv.clientHeight; cv.width = W * D; cv.height = H * D; draw(); }).observe(cv);
function place() { for (let i = pos.length; i < net.names.length; i++) { const q = net.edges.filter((e) => (e[0] === i && pos[e[1]]) || (e[1] === i && pos[e[0]])).map((e) => pos[e[0] === i ? e[1] : e[0]]), a = i * 2.4; pos[i] = q.length ? [q.reduce((s, p) => s + p[0], 0) / q.length + 0.1 * Math.cos(a), q.reduce((s, p) => s + p[1], 0) / q.length + 0.1 * Math.sin(a)] : [0.9 * Math.cos(a), 0.9 * Math.sin(a)]; } }
function draw() {
  if (!W || !H) return; const X = (i) => W / 2 + pos[i][0] * (W / 2 - 46), Y = (i) => H / 2 + pos[i][1] * (H / 2 - 22), n = Math.min(net.names.length, pos.length);
  cx.setTransform(D, 0, 0, D, 0, 0); cx.clearRect(0, 0, W, H); cx.lineWidth = 1; cx.strokeStyle = 'rgba(255,255,255,.13)'; cx.beginPath(); for (const [a, b] of net.edges) if (a < n && b < n) { cx.moveTo(X(a), Y(a)); cx.lineTo(X(b), Y(b)); } cx.stroke();
  cx.lineWidth = 2; for (const [a, b] of net.edges) { const h = Math.min(1, (hot.get(a) || 0) + 0.5 * (hot.get(b) || 0)); if (h > 0.15 && a < n && b < n && hot.has(a)) { cx.strokeStyle = `rgba(255,216,74,${0.55 * h})`; cx.beginPath(); cx.moveTo(X(a), Y(a)); cx.lineTo(X(b), Y(b)); cx.stroke(); } }
  cx.fillStyle = 'rgba(255,255,255,.5)'; for (let i = 0; i < n; i++) if (!hot.has(i)) { cx.beginPath(); cx.arc(X(i), Y(i), 2.2, 0, 7); cx.fill(); }
  const box = []; cx.textAlign = 'center'; cx.lineJoin = 'round'; const top = [...hot].filter((x) => x[0] < n).sort((a, b) => b[1] - a[1]), blue = getComputedStyle($('brain')).backgroundColor;
  for (const [i, h] of top) { cx.fillStyle = `rgba(255,216,74,${0.25 + 0.75 * h})`; cx.beginPath(); cx.arc(X(i), Y(i), 2.5 + 4 * h, 0, 7); cx.fill(); }
  for (const [i, h] of top) { if (h < 0.3) continue; const z = h > 0.75 ? 17 : 14; cx.font = `600 ${z}px "Hiragino Sans","Noto Sans JP",sans-serif`; const w = cx.measureText(net.names[i]).width / 2 + 3, x = Math.max(w + 4, Math.min(W - w - 4, X(i))), y = Y(i) > 30 ? Y(i) - 13 : Y(i) + 24; if (box.some((b) => Math.abs(b[0] - x) < b[2] + w && Math.abs(b[1] - y) < 21)) continue; box.push([x, y, w]); cx.strokeStyle = blue; cx.lineWidth = 5; cx.strokeText(net.names[i], x, y); cx.fillStyle = `rgba(255,255,255,${0.35 + 0.65 * h})`; cx.fillText(net.names[i], x, y); }
}
setInterval(() => { if (document.hidden) return; for (const [i, h] of hot) { const k = h - 0.05; if (k <= 0) hot.delete(i); else hot.set(i, k); } draw(); }, still ? 500 : 80);
// ---- 考えごと・記憶
function thoughts() { $('thoughts').replaceChildren(...think.map((v) => { const d = el('div', 't'); d.append(el('p', '', v.text)); d.append(el('small', '', `${clock(v.t)}　${LABEL[v.kind] || v.kind}${v.same !== undefined ? (v.same ? '：同じ' : '：違う') : ''}${v.conf ? `（確かさ ${Math.round(v.conf * 100)}%）` : ''}`)); if (v.from.length) d.append(el('small', '', 'もと：' + v.from.join(''))); return d; })); }
let mem = null;
function memory() {
  if (!mem) return; const L = (g, h, empty) => { const q = mem.list.filter((x) => x.guess === g), u = el('ul', 'l'); u.append(...q.slice(0, 80).map((x) => { const li = el('li'), a = el('div'); a.append(el('span', '', x.text), el('small', '', clock(x.t) + (g ? `　確かさ ${Math.round(x.conf * 100)}%` : ''))); const b = el('button', '', '忘れさせる'); b.setAttribute('aria-label', x.text + 'を忘れさせる'); b.onclick = () => send({ type: 'forget', id: x.id }); li.append(a, b); return li; })); return [el('h2', '', `${h}（${q.length}）`), q.length ? u : el('p', '', empty)]; };
  const B = [el('h2', '', 'なかまどうしで似る、と感じていること'), el('p', '', '見比べるたびに変わる手ごたえです。高いほど「なかまがそうなら、これもそうだろう」と考えます。'), ...mem.learned.slice(0, 12).map(([k, v]) => { const r = el('div', 'bar'), s = el('span'), i = el('i'); i.style.width = 100 * v + '%'; s.append(i); r.append(el('span', '', k), s, el('span', '', Math.round(v * 100) + '%')); return r; })];
  $('mem').replaceChildren(el('h2', '', '自分で見つけた考え方'), ...((mem.rules || []).length ? mem.rules.map((r) => { const d = el('div', 't'); d.append(el('p', '', r.text), el('small', '', `当たり ${r.hit}回　はずれ ${r.miss}回`)); return d; }) : [el('p', '', 'まだありません。同じ関係の例をいくつか教えると、見つけやすくなります。')]), ...L(false, 'あなたから聞いたこと', 'まだありません。'), ...L(true, '自分で思いついたこと', 'まだありません。'), ...B, el('p', '', `このほかに、子ども時代の経験が${mem.child}個あります。`));
}
// ---- 操作
const tab = (k) => { for (let i = 0; i < 4; i++) { $('t' + i).setAttribute('aria-selected', i === k); $('p' + i).hidden = i !== k; } if (k === 1) thoughts(); if (k === 2) memory(); $('try').hidden = k > 0; if (k === 0) $('p0').scrollTop = 1e9; }; for (let i = 0; i < 4; i++) $('t' + i).onclick = () => tab(i);
let sent = 0; const say = (x) => { x = x.trim(); if (!x) return; tab(0); bubble({ text: x }, true); $('p0').scrollTop = 1e9; send({ type: 'hear', text: x }); if (++sent > 4) $('try').textContent = ''; };
$('f').onsubmit = (e) => { e.preventDefault(); say($('in').value); $('in').value = ''; };
$('try').append(...['僕は猫が好き', 'スズメは空を飛ぶ？', 'どうしてそう思うの？', '今何考えてるの？', '何か話して'].map((x) => { const b = el('button', 'b', x); b.type = 'button'; b.onclick = () => say(x); return b; }));
$('exp').onclick = () => send({ type: 'export' }); $('imp').onclick = () => send({ type: 'import', v: $('box').value });
let sure = 0; $('reset').onclick = () => { if (Date.now() - sure < 5000) { sure = 0; send({ type: 'reset' }); $('reset').textContent = 'はじめからにする'; tab(0); } else { sure = Date.now(); $('reset').textContent = '記憶がすべて消えます。もう一度押すと実行'; setTimeout(() => { $('reset').textContent = 'はじめからにする'; }, 5000); } };
$('nap').onclick = () => send({ type: 'sleep' });
const speak = (t) => { try { const u = new SpeechSynthesisUtterance(t); u.lang = 'ja-JP'; speechSynthesis.speak(u); } catch { /* 声のない環境 */ } }; $('voice').onclick = () => { voice = !voice; $('voice').setAttribute('aria-pressed', voice); $('voice').textContent = '声で読み上げる：' + (voice ? '入' : '切'); if (voice) speak('はい。'); };
document.addEventListener('visibilitychange', () => send({ type: 'here', v: !document.hidden }));
}
