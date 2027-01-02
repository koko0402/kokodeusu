// node --test test/
import test from 'node:test'; import assert from 'node:assert/strict';
import { Mind, get } from '../src/mind.js'; import { data } from '../src/node.js'; import { Lexicon, parse } from '../src/parse.js';
const T = Date.parse('2027-01-04T10:00:00+09:00'), DAY = 86400000, first = new Mind(data, { seed: 3, now: T, flow: false }), born = JSON.stringify(first.save());
const mk = () => Mind.load(data, JSON.parse(born), { flow: false, gram: first.gram });   // 文の形の学習は1回だけ
const talk = (m, ...L) => { let u; for (const s of L) { m.now += 20000; u = m.hear(s); } return u.map((x) => x.text).join(''); };
const lx = new Lexicon(data.lexicon), P = (s) => parse(s, lx)[0].clauses.map((c) => c.f.map((x) => x.join('/')).join(' '));
test('耳：語と役に分ける', () => {
  assert.deepEqual(P('昨日、友達と公園でクレープを食べました'), ['昨日/時 友達/と 公園/で クレープ/を 食べる/述']);
  assert.deepEqual(P('ハナは絵を描くのが好き'), ['ハナ/主 絵を描くこと/対 好き/述']);
  assert.deepEqual(P('僕は猫が好き'), ['あなた/主 猫/対 好き/述']);
  assert.equal(P('ロボットの大会で負けて悔しかった').length, 2);
});
test('聞いたことを覚えて答える', () => { const m = mk(); assert.match(talk(m, '昨日、友達とカレーを食べました', '昨日何を食べたか覚えてる？'), /カレーを食べました/); });
test('誰が誰にを取り違えない', () => { const m = mk(); assert.match(talk(m, 'ケンがユイに本を貸したよ', 'ユイがケンに傘を貸したよ', 'ケンはユイに何を貸した？'), /^今日、ケンはユイに本を貸しました/); });
test('知らないことは知らないと言う', () => assert.match(talk(mk(), '昨日何を買ったか覚えてる？'), /知りません|わかりません/));
test('聞いていないことを思いつき、わけを言える', () => { const m = mk(); assert.match(talk(m, 'スズメは空を飛ぶ？'), /飛ぶかもしれません/); assert.match(talk(m, 'どうしてそう思うの？'), /スズメは鳥です。鳥は空を飛びます/); });
test('訂正すると覚え直す', () => assert.equal(talk(mk(), 'タマは猫だよ', '違うよ、タマは犬だよ', 'タマは何？'), 'タマは犬です。'));
test('好きの反対から、いいえと答える', () => assert.match(talk(mk(), 'ハナは魚が嫌い', 'ハナは魚が好き？'), /^いいえ/));
test('名前をつけられる', () => assert.match(talk(mk(), '君の名前はアマネだよ', '君の名前は？'), /アマネ/));
test('前の日に聞いた予定を、終わったあとに自分から気にする', () => { const m = mk(); talk(m, '明日は文化祭です'); m.sleep(40, 20); assert.ok(m.ask.some((q) => q.kind === 'そのあと')); m.quiet = 0; let t = ''; for (let i = 0; i < 400 && !/文化祭/.test(t); i++) { m.tick(20000, 0); t = m.beat()?.text || ''; } assert.match(t, /文化祭はどうでしたか/); });
test('保存して読み直しても同じことを覚えている', () => { const m = mk(); talk(m, 'クレープは甘いよ', '君の名前はアマネだよ'); const k = Mind.load(data, JSON.parse(JSON.stringify(m.save())), { flow: false }); assert.match(talk(k, '君の名前は？'), /アマネ/); assert.equal(k.mem.eps.length, m.mem.eps.length); });
test('静かにしてと言われると、話しかけにくくなる', () => { const m = mk(); const w0 = m.will.w[8][0]; m.choice = { a: 0, trace: [0, 1, 0, 0, 0, 0.5, 0, 0, 0.8] }; m.last = { text: '' }; m.hear('静かにして'); assert.ok(m.will.w[8][0] < w0); });
test('閉じていた時間も、考えと眠りが進む', () => { const m = mk(); talk(m, 'タマは猫だよ'); const r = m.away(DAY); assert.ok(r.slept >= 1 && r.think > 0 && r.hyp.length > 0); });
test('めちゃくちゃな入力でも止まらない', () => { const m = mk(); for (const s of ['？？？', 'ああああああああ', '<script>alert(1)</script>', '😀😀', 'a'.repeat(500), '。', 'のはがをに', '1234567890', 'です', 'なんで', 'うん', '違う']) assert.ok(Array.isArray(m.hear(s))); });
test('同じ言葉でも、別の日の出来事は別に覚える', () => { const m = mk(); talk(m, '明日テストがある'); assert.ok(m.mem.eps.some((e) => e.src === 'heard' && e.future && get(e, '主') === 'テスト')); assert.ok(m.mem.eps.some((e) => e.src === 'child' && e.day === undefined && get(e, '主') === 'テスト')); });
const steps = (m, n) => { for (let i = 0; i < n; i++) { m.tick(3000, 0); m.think(); } };
const teach4 = (m) => talk(m, ...[['タキ', 'ムロ', 'セト'], ['ヨネ', 'カジ', 'ホリ'], ['ナギ', 'ソマ', 'クレ'], ['リツ', 'モカ', 'ハヤ']].flatMap(([a, b, c]) => [`${a}のミトリは${b}だよ`, `${b}のカナリは${c}だよ`, `${a}のソラノは${c}だよ`]), 'ユズのミトリはトワだよ', 'トワのカナリはシキだよ');
test('教わった新しい関係から、考え方を自分で見つけて使う', () => { const m = mk(); teach4(m); steps(m, 200); assert.match(talk(m, 'ユズのソラノは誰？'), /シキかもしれません/); assert.match(talk(m, 'どうしてそう思うの？'), /トワ.*回当たっています/); });
test('見つけた考え方は、保存して読み直しても残る', () => { const m = mk(); teach4(m); steps(m, 200); const k = Mind.load(data, JSON.parse(JSON.stringify(m.save())), { flow: false }), on = (x) => x.rules.L.filter((r) => x.rules.ok(r)).map((r) => r.k).sort(); assert.ok(on(m).length > 0); assert.deepEqual(on(k), on(m)); });
test('考え方がさがせないと、同じ質問に知らないと答える', () => { const m = mk(); m.rules.on = false; m.rules.L = []; teach4(m); steps(m, 50); assert.match(talk(m, 'ユズのソラノは誰？'), /知りません/); });
test('くらべる文：逆向きには、はいと言わない', () => { const m = mk(); assert.match(talk(m, '象はねずみより大きいよ', 'ねずみは象より大きい？'), /^(いいえ|たぶん違います|わかりません)/); });
test('行きづまると、もしもを考え、聞きたいことができる', () => { const m = mk(); steps(m, 500); const d = m.seek.stat.dream; steps(m, 100); assert.ok(m.seek.dry > 0.5); assert.ok(m.seek.stat.dream - d >= 10); assert.ok(m.ask.some((q) => q.v > 0)); });
test('想像したことを、事実として答えない', () => { const m = mk(); steps(m, 400); assert.ok(!m.mem.eps.some((e) => e.by === '想像')); assert.match(talk(m, '兄は傘を忘れた？'), /知りません|わかりません/); });
test('「それぞれ違う」と教わると、なかまで似るとは考えなくなる', () => { const m = mk(); m.seek.varies('走る:'); const v = m.inh['走る:']; m.last = { ask: { yes: { f: [['動物', '主'], ['走る', '述']], c: 'V' }, fr: '走る:' } }; m.lastSaid = m.now; assert.match(talk(m, 'それぞれ違うよ'), /それぞれ違うのですね/); assert.ok(m.inh['走る:'] < v); });
test('もしもの文：活用が崩れない', () => { const m = mk(); assert.equal(m.seek.text({ a: { f: [['先生', '主'], ['夜', 'に'], ['眠る', '述']], c: 'V', neg: 1 }, p: { f: [['朝', '主'], ['眠い', '述']], c: 'A' } }), 'もし、先生が夜に眠らなかったら、朝は眠いかもしれません。'); });
