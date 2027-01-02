// 耳：日本語の文を「語＋役」の組に分ける。口：組と活用を文字に戻す。
// ここは脳ではなく、耳と口の道具（人が書いた規則）。意味や返事は決めない。
export const WH = { 何: 1, なに: 1, なん: 1, 誰: 1, だれ: 1, どこ: 1, いつ: 1, どれ: 1, 何色: 1, どんな: 1 };
const WHN = { なに: '何', なん: '何', だれ: '誰' };
const I = { う: 'い', く: 'き', ぐ: 'ぎ', す: 'し', つ: 'ち', ぬ: 'に', ぶ: 'び', む: 'み', る: 'り' };
const A = { う: 'わ', く: 'か', ぐ: 'が', す: 'さ', つ: 'た', ぬ: 'な', ぶ: 'ば', む: 'ま', る: 'ら' };
const E_ = { う: 'え', く: 'け', ぐ: 'げ', す: 'せ', つ: 'て', ぬ: 'ね', ぶ: 'べ', む: 'め', る: 'れ' };
const T = { う: 'った', く: 'いた', ぐ: 'いだ', す: 'した', つ: 'った', ぬ: 'んだ', ぶ: 'んだ', む: 'んだ', る: 'った' };

export class Lexicon {
  constructor(text) {
    this.surf = new Map();   // 表面の形 → 候補
    this.stem = {};          // 基本形 → 連用形（ます に続く形）
    this.cls = {};           // 基本形 → V / A / N / T
    this.first = new Map();
    let sec = '';
    for (const l of text.split('\n')) {
      if (!l.trim() || l[0] === '#') continue;
      if (l[0] === '[') { sec = l.slice(1, l.indexOf(']')); continue; }
      for (let w of l.trim().split(/\s+/)) {
        let s = sec; const d = w.at(-1);
        if (d === '1' || d === '5') { s = d; w = w.slice(0, -1); }
        if (s === '1' || s === '5') this.verb(w, s);
        else if (s === 'する') { this.noun(w); this.verb(w + 'する', 'す'); }
        else if (s === 'い') this.adj(w);
        else if (s === '時') { this.cls[w] = 'T'; this.put(w, { b: w, c: 'T' }); }
        else { this.noun(w); if (s === 'な') this.na = (this.na || new Set()).add(w); }
      }
    }
    this.verb('する', 'す'); this.verb('来る', 'く');
  }
  addVerb(w) { if (!this.cls[w]) { this.verb(w, 'す'); this.made = (this.made || new Set()).add(w); } }
  put(s, o) {
    if (!this.surf.has(s)) this.surf.set(s, o);
    const k = s[0]; if (!this.first.has(k)) this.first.set(k, 0);
    this.first.set(k, Math.max(this.first.get(k), s.length));
  }
  noun(w) { this.cls[w] ||= 'N'; this.put(w, { b: w, c: 'N' }); }
  verb(b, t) {
    const r = b.slice(0, -1), z = b.at(-1); let i, a, ta, e;
    if (t === '1') { i = a = r; ta = r + 'た'; e = r + 'れ'; }
    else if (t === 'す') { const n = b.slice(0, -2); i = a = n + 'し'; ta = n + 'した'; e = n + 'すれ'; }
    else if (t === 'く') { i = '来'; a = '来'; ta = '来た'; e = '来れ'; }
    else { i = r + I[z]; a = b === 'ある' ? null : r + A[z]; ta = /行く$/.test(b) ? r + 'った' : r + T[z]; e = r + E_[z]; }
    this.stem[b] = i; this.cls[b] = 'V';
    const te = ta.slice(0, -1) + (ta.at(-1) === 'だ' ? 'で' : 'て');
    const p = (s, o = {}) => this.put(s, { b, c: 'V', ...o });
    p(b); p(ta, { past: 1 }); p(i + 'ます'); p(i + 'ました', { past: 1 }); p(i + 'ません', { neg: 1 });
    p(i + 'ませんでした', { neg: 1, past: 1 });
    if (a !== null) { p(a + 'ない', { neg: 1 }); p(a + 'なかった', { neg: 1, past: 1 }); }
    else { p('ない', { neg: 1 }); p('なかった', { neg: 1, past: 1 }); }
    p(te, { te: 1 });
    for (const [x, o] of [['いる', {}], ['る', {}], ['います', {}], ['ます', {}], ['いた', { past: 1 }], ['た', { past: 1 }], ['いました', { past: 1 }],
      ['ない', { neg: 1 }], ['いない', { neg: 1 }]]) p(te + x, { ...o, prog: 1 });
    p(te + 'しまった', { past: 1 }); p(ta.slice(0, -2) + (ta.at(-1) === 'だ' ? ta.at(-2) + 'じゃった' : ta.at(-2) + 'ちゃった'), { past: 1 });
    p(te + 'みた', { past: 1 }); p(te + 'くれた', { past: 1 }); p(te + 'きた', { past: 1 });
    p(i + 'たい', { want: 1 }); p(i + 'たかった', { want: 1, past: 1 }); p(i + 'たくない', { want: 1, neg: 1 });
    p(ta + 'ら', { cond: 1 }); p(e + 'ば', { cond: 1 });
  }
  adj(b) {
    const r = /^(いい|かっこいい|気持ちいい)$/.test(b) ? b.slice(0, -2) + 'よ' : b.slice(0, -1);
    this.cls[b] = 'A'; this.stem[b] = r;
    const p = (s, o = {}) => this.put(s, { b, c: 'A', ...o });
    p(b); p(r + 'かった', { past: 1 }); p(r + 'くない', { neg: 1 }); p(r + 'くなかった', { neg: 1, past: 1 }); p(r + 'くて', { te: 1 });
    p(r + 'くなった', { past: 1 }); p(r + 'くなりました', { past: 1 }); p(r + 'くなる');
    p(r + 'かったら', { cond: 1 }); p(r + 'ければ', { cond: 1 });
  }
  addNoun(w) { if (!this.cls[w]) this.noun(w); }
}

const PART = ['について', 'より', 'から', 'まで', 'には', 'では', 'とは', 'って', 'は', 'が', 'を', 'に', 'へ', 'で', 'と', 'も', 'の', 'や'];
const COP = [['じゃなかった', { neg: 1, past: 1 }], ['ではありませんでした', { neg: 1, past: 1 }], ['じゃありませんでした', { neg: 1, past: 1 }], ['ではありません', { neg: 1 }], ['じゃありません', { neg: 1 }], ['ではない', { neg: 1 }], ['じゃない', { neg: 1 }],
  ['でした', { past: 1 }], ['だった', { past: 1 }], ['でしょう', {}], ['だろう', {}], ['です', {}], ['だ', {}], ['なのです', {}], ['なんです', {}], ['んです', {}], ['のです', {}], ['んだ', {}], ['なんだ', {}], ['な', {}]];
const TAIL = ['かもしれない', 'と思う', 'と思います', 'かなあ', 'かな', 'よね', 'けど', 'けれど', 'のに', 'ので', 'から', 'し', 'か', 'よ', 'ね', 'の', 'な', 'さ', 'わ', 'ぞ', 'なあ', 'ん', 'と'];
const kind = (c) => /[一-龠々〆ヶ0-9０-９]/.test(c) ? 'K' : /[ァ-ヴー]/.test(c) ? 'C' : /[A-Za-zＡ-Ｚａ-ｚ]/.test(c) ? 'L' : /[ぁ-ん]/.test(c) ? 'H' : 'X';

// 最も安い切り方をさがす（知っている語は安い、知らない文字の並びは高い）
export function tokenize(s, lx) {
  const n = s.length, best = Array(n + 1).fill(null); best[0] = { c: 0, t: [] };
  const go = (i, j, cost, tok) => { const c = best[i].c + cost; if (!best[j] || c < best[j].c - 1e-9) best[j] = { c, t: [...best[i].t, tok] }; };
  for (let i = 0; i < n; i++) {
    if (!best[i]) continue;
    const prev = best[i].t.at(-1), sub = s.slice(i);
    const mx = lx.first.get(s[i]) || 0;
    for (let L = Math.min(mx, n - i); L > 0; L--) {
      const o = lx.surf.get(s.substr(i, L));
      if (o) go(i, i + L, 1 + (L === 1 && kind(s[i]) === 'H' ? 2 : 0) + (prev && (prev.k === 'u' || prev.k === 'w' && (prev.c === 'N')) && o.c !== 'T' ? 0.6 : 0), { k: 'w', s: s.substr(i, L), ...o });
    }
    for (const w in WH) if (sub.startsWith(w)) go(i, i + w.length, 1, { k: 'wh', s: w, b: WHN[w] || w, c: 'N' });
    for (const w of ['なんで', 'どうして', 'なぜ']) if (sub.startsWith(w)) go(i, i + w.length, 0.8, { k: 'why', s: w });
    if (prev && (prev.k === 'w' || prev.k === 'u' || prev.k === 'wh')) {
      const noun = prev.c === 'N' || prev.c === 'T';
      if (noun || (prev.k === 'w' && prev.c === 'V')) for (const p of PART) if (sub.startsWith(p)) go(i, i + p.length, noun ? 0.5 : 1.2, { k: 'p', s: p });
      if (prev.k === 'w' && (prev.c === 'V' || prev.c === 'A') && !prev.te) for (const p of ['のが', 'のは', 'のを', 'のも', 'ことが', 'ことは', 'ことを']) if (sub.startsWith(p)) go(i, i + p.length, 0.5, { k: 'nom', s: p.at(-1) });
      for (const [p, o] of COP) if (sub.startsWith(p)) go(i, i + p.length, p === 'な' ? 0.9 : 0.5, { k: 'cop', s: p, ...o });
    }
    if (prev) for (const p of TAIL) if (sub.startsWith(p) && (prev.k === 'cop' || prev.k === 'tail' || (prev.k === 'w' && prev.c !== 'T') || p === 'か' || p === 'かな' || p === 'よね' || p === 'ね' || p === 'よ')) go(i, i + p.length, 0.55, { k: 'tail', s: p });
    // 知らない語：同じ種類の文字の並び
    const k = kind(s[i]);
    if (k !== 'X') {
      let j = i; while (j < n && (kind(s[j]) === k || (k !== 'H' && s[j] === 'ー'))) { j++; if (k === 'H') go(i, j, 1.5 + 1.3 * (j - i), { k: 'u', s: s.slice(i, j), b: s.slice(i, j), c: 'N' }); else if (!(j < n && kind(s[j]) === k)) go(i, j, 2.2, { k: 'u', s: s.slice(i, j), b: s.slice(i, j), c: 'N' }); }
      if (k === 'K') for (let L = 1; L < 3; L++) { // 漢字＋送りがなの名詞（焼き鳥・お好み焼き など）
        const m = sub.match(/^[一-龠々]+[いきしちりみえけせめれび]{1,2}[一-龠々]+/); if (m) go(i, i + m[0].length, 2.4, { k: 'u', s: m[0], b: m[0], c: 'N' });
      }
      const ai = sub.match(/^[一-龠々]{1,2}(しい|い)(?![ぁ-ん])/); if (ai) go(i, i + ai[0].length, 2, { k: 'w', s: ai[0], b: ai[0], c: 'A', newA: 1 });
    } else go(i, i + 1, 3, { k: 'x', s: s[i] });
  }
  return best[n] ? best[n].t : [];
}

const SELF = { 私: 'あなた', 僕: 'あなた', 俺: 'あなた', わたし: 'あなた', 自分: 'あなた', ぼく: 'あなた', おれ: 'あなた', あなた: 'わたし', 君: 'わたし', きみ: 'わたし', アマデウス: 'わたし' };
// 文 → 節のならび。person=true なら、話し手の「私」を「あなた」に置きかえる（聞き手の目で見る）
export function parse(text, lx, { person = true } = {}) {
  const out = [];
  for (let raw of text.split(/(?<=[。！？!?\n])/)) {
    let q = /[？?]/.test(raw);
    raw = raw.replace(/[。！!？?\n\s「」『』…〜～]/g, '');
    if (!raw) continue;
    const ab = raw.match(/^(.+?)のこと(を)?(覚えて|知って|わか|分か).*$/); if (ab && !/[はがを]/.test(ab[1])) { out.push({ clauses: [], q: true, why: false, raw, about: person && SELF[ab[1]] || ab[1] }); continue; }
    raw = raw.replace(/って言ってた|って知ってる$|知ってる$|(か|こと|の|のを)?覚えて(い)?(る|ますか|ます)?$/, (m) => { q = true; return /か/.test(m[0]) ? 'か' : ''; });
    let about = raw.match(/^(.+?)(について|のこと)(を)?(教えて|話して|どう思う|どう思いますか|教えてください).*$/) || raw.match(/^(.+?)(って)(何|なに|どう|どんな|誰)/);
    const sent = { clauses: [], q, why: false, raw };
    if (about && !/[はがを]/.test(about[1])) { sent.about = person && SELF[about[1]] || about[1]; sent.q = true; out.push(sent); continue; }
    let cur = { f: [] }, pend = null, rel = null;
    const close = (r) => { if (cur.f.length) { cur.rel = rel; sent.clauses.push(cur); } cur = { f: [] }; pend = null; rel = r; };
    const has = (r) => cur.f.some((x) => x[1] === r);
    const put = (w, r) => { if (!has(r)) cur.f.push([w, r]); };
    const pred = (t) => {
      let w = t.b;
      if (t.c === 'N' && person && SELF[w]) w = SELF[w];
      put(w, '述'); cur.c = t.c === 'V' ? 'V' : t.c === 'A' ? 'A' : 'N';
      for (const k of ['past', 'neg', 'want', 'prog']) if (t[k]) cur[k] = 1;
    };
    const word = (t) => { let w = t.b; if (person && SELF[w]) w = SELF[w]; return w; };
    const no = raw.match(/^(違う|ちがう|いいえ|いや|ううん)(よ|って|んだ)?[、,]?(?=.)/);
    if (no) { sent.no = true; raw = raw.slice(no[0].length); }
    const yes = raw.match(/^(うん|はい|そう|ええ)(だよ|です|だね|ですね)?[、,](?=.)/);
    if (yes) { sent.yes = true; raw = raw.slice(yes[0].length); }
    for (const part of raw.split(/[、,]/)) {
      const toks = tokenize(part, lx);
      for (let i = 0; i < toks.length; i++) {
        const t = toks[i], nx = toks[i + 1];
        if (t.k === 'why') { sent.why = true; sent.q = true; continue; }
        if (t.k === 'wh') sent.q = true;
        if (t.k === 'w' || t.k === 'u' || t.k === 'wh') {
          if (t.c === 'T') { put(t.b, '時'); if (nx && nx.k === 'p') i++; continue; }
          const noun = nx && nx.c === 'N' && (nx.k === 'u' || nx.k === 'w') && !(lx.na && lx.na.has(nx.b));
          if (t.c === 'V' && !t.te && !t.cond && !/ます|ました|ません|です/.test(t.s) && (nx && nx.k === 'nom' || noun)) {   // 「絵を描くのが好き」「昨日見た映画」：節をまるごと1つの名詞として聞く
            const top = cur.f.filter((x) => x[1] === '時' || x[1] === '主' && !cur.ga), inn = cur.f.filter((x) => !top.includes(x)); cur.f = top; cur.ga = 0;
            const w = inn.map(([a, r]) => a + (r === '主' ? 'が' : r === '対' ? 'が' : r)).join('') + (noun ? t.s + nx.b : t.b + 'こと');
            if (noun) { nx.b = w; nx.k = 'u'; nx.rel = 1; } else { i++; if (nx.s === 'を') put(w, 'を'); else put(w, has('主') && nx.s !== 'は' ? '対' : '主'); } continue;
          }
          if (t.c === 'V' || t.c === 'A') {
            if (t.c === 'A' && nx && (nx.k === 'u' || nx.k === 'w' && nx.c === 'N')) { nx.b = t.s + nx.b; nx.c = 'N'; nx.k = 'u'; nx.mod = 1; continue; }   // 「赤い花」は1つの語として聞く
            if (has('述') && !pend) close('て');
            pred(t);
            if (t.te) { if (nx) close('て'); } else if (t.cond) close('たら');
            continue;
          }
          let w = word(t);
          if (pend) { w = pend + w; pend = null; }
          if (nx && nx.k === 'p') {
            const p = nx.s; i++;
            if (p === 'の') { pend = w + 'の'; continue; }
            if (p === 'について') { sent.about = w; sent.q = true; continue; }
            if (p === 'とは' || p === 'って') { put(w, '主'); continue; }
            if (p === 'が') cur.ga = 1;
            if (p === 'は' || p === 'が' || p === 'も') put(w, has('主') && p !== 'は' ? '対' : '主');
            else if (p === 'や') put(w, 'と');
            else put(w, { へ: 'に', には: 'に', では: 'で', まで: 'に' }[p] || p);
            continue;
          }
          if (nx && nx.k === 'w' && nx.b === 'する' && t.k !== 'wh') { nx.b = w + 'する'; lx.addVerb(nx.b); continue; }   // 知らない語＋する → 新しい動詞
          const a = nx && (nx.k === 'u' || nx.k === 'w' || nx.k === 'wh') && nx.c === 'N' && !(lx.na && lx.na.has(nx.b));
          if (a) { nx.b = w + nx.b; nx.c = 'N'; continue; }                // 複合語
          const bare = nx && (nx.k === 'w' && (nx.c === 'V' || nx.c === 'A') || nx.k === 'w' && lx.na && lx.na.has(nx.b));
          if (bare) { put(w, nx.c === 'V' && !has('を') && !/^(いる|ある|なる|降る|すく|鳴る|咲く|渇く|痛む|終わる|始まる|晴れる)$/.test(nx.b) ? 'を' : has('主') ? '対' : '主'); continue; }   // 助詞なし
          if (has('述')) close('て');
          put(w, '述'); cur.c = 'N'; if (t.mod) cur.mod = 1;
          continue;
        }
        if (t.k === 'cop') { for (const k of ['past', 'neg']) if (t[k]) cur[k] = 1; continue; }
        if (t.k === 'p' && t.s === 'と') { close('と'); continue; }
        if (t.k === 'p' && t.s === 'から') { close('から'); continue; }
        if (t.k === 'tail') {
          if (t.s === 'から' || t.s === 'ので') close('から'); else if (t.s === 'と') close('と');
          else if (t.s === 'けど' || t.s === 'のに' || t.s === 'けれど' || t.s === 'し') close('けど');
          else if (/^(か|かな|かなあ)$/.test(t.s) && i >= toks.length - 2) sent.q = true;
          else if (t.s === 'の' && i === toks.length - 1 && q) sent.q = true;
        }
      }
    }
    const last = rel; close(null); sent.end = last;
    for (let i = sent.clauses.length - 2; i >= 0; i--) {                   // 「負けて悔しかった」：時は後ろの節にそろう
      const a = sent.clauses[i], b = sent.clauses[i + 1]; if (b.rel === 'て' && b.past) a.past = 1;
    }
    const t0 = sent.clauses[0]?.f.find((x) => x[1] === '時'); if (t0) for (const c of sent.clauses.slice(1)) if (['て', 'から'].includes(c.rel) && !c.f.some((x) => x[1] === '時') && (c.past || t0[0] === '今日')) c.f.push([...t0]);
    for (const c of sent.clauses) {
      const g = (r) => c.f.find((x) => x[1] === r);
      const pr = g('述');
      if (pr && /^(好き|嫌い|大好き|大嫌い|得意|苦手|上手|下手|欲しい|ほしい|怖い)$/.test(pr[0]) || c.want) {   // 「猫が好き」の猫は主語ではない
        const s = g('主');
        if (s && !g('対') && !new RegExp('(' + s[0] + '|私|僕|俺|あなた|君)は').test(raw)) s[1] = '対';
      }
      if (!pr) c.frag = true;
    }
    out.push(sent);
  }
  return out;
}

// 口：語と活用 → 丁寧な形の語幹。文末（ます・です など）は文法の回路が選ぶ
export const stemOf = (w, lx) => lx.cls[w] === 'V' ? lx.stem[w] : w;
export const clsOf = (w, lx) => lx.cls[w] === 'V' ? 'V' : lx.cls[w] === 'A' ? 'A' : 'N';
export function join(toks, lx) {           // 「悔しい＋でした」→「悔しかったです」などの音のつながりだけ直す
  let s = '';
  for (let i = 0; i < toks.length; i++) {
    let t = toks[i], n = toks[i + 1];
    if (lx.cls[t] === 'V') t = lx.stem[t];
    else if (lx.cls[t] === 'A' && n && (n === 'かった' || n === 'くない' || n === 'くなかった')) t = lx.stem[t];
    s += t;
  }
  return s;
}
