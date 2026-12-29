"""文法の細胞：固有の語を持たず、「つなぎの語の順番」だけを、たくさんの文からゆっくり覚える。

    ひとつ前に言ったつなぎの語 ─(でたらめな配線 9mV)─┐
                                                       ├→ 文法の細胞 ─(ゆっくり強まる)→ 次のつなぎの語
    まだ言っていない役（つなぎの語）─(9mV)─────────────┘

    次のつなぎの語 f ─(8mV)─┐
                              ├→ 語の細胞 ─ いちばん強い語を言う（側抑制）
    言いたいことの「語＋f」 ─(8mV)─┘

・文法の細胞は「ひとつ前のつなぎの語」と「まだ言っていない役のどれか（なければ『もう残っていない』）」の
  両方がそろうと発火する。
  語（ノヴァ・本）からの入力はない。だから「ノヴァの次はが」ではなく「始まりで、が・に・をが残っていれば次はが」
  を覚える。聞いた文1つでは少ししか強まらない（学ぶ速さ0.2）ので、同じ形の文を何度か聞いて初めて使える。
・言いたいこと（誰が・誰に・何を・どうした）は「語＋つなぎの語」の組で渡す。出来事の記憶の結びつき
  （events.py）と同じ表し方。どの語が何の役かは、助詞の形だけで表していて、意味の役（動作主など）は入れていない。
・「た」「。」のように前に中身の語がつかないつなぎの語は、そのまま言う。
"""
from __future__ import annotations

import numpy as np

from ..engine.lif import LIF, LIFParams

START = "<始>"
ENDS = ("。", "！", "？", "!", "?")
STEP_MS = 30


class GrammarSpeaker:
    def __init__(self, func, seed=0, n_gram=3000, lr=0.2):
        rng = self.rng = np.random.default_rng(seed + 202)
        self.func = [START] + [f for f in func if f != START]
        self.fi = {f: i for i, f in enumerate(self.func)}
        nf = len(self.func)
        self.n, self.lr = n_gram, lr
        self.prev2g = ((rng.random((nf, n_gram)) < 0.1) * rng.uniform(0.85, 1.15, (nf, n_gram))).astype(np.float32)
        self.role2g = (rng.random((nf + 1, n_gram)) < 0.15).astype(np.float32)   # 最後の行は「もう役が残っていない」
        self.g2f = np.zeros((n_gram, nf), np.float32)
        self.role_like = np.zeros(nf, np.float32)       # 中身の語のあとに来たことがある（役になる）つなぎの語
        self.g = LIF(n_gram, LIFParams(noise=0.3), rng=rng)
        self.f = LIF(nf * 8, LIFParams(noise=0.3), rng=rng)

    @staticmethod
    def parse(toks, func):
        """文を、つなぎの語の列と「語＋つなぎの語」の組に分ける（聞いた文から覚えるため）。"""
        seq, pairs, prev = [], [], None
        for w in toks:
            if w in func:
                seq.append(w)
                if prev is not None:
                    pairs.append((prev, w))
                prev = None
            else:
                prev = w
        return seq, pairs

    def _gram(self, prev, left):
        d = 9.0 * self.prev2g[self.fi[prev]]
        for f in (left or [None]):
            d = d + 9.0 * self.role2g[self.fi[f] if f is not None else -1]
        self.g.reset()
        n = np.zeros(self.n, np.float32)
        for _ in range(STEP_MS):
            n += self.g.step(d)
        return n >= 2

    def learn(self, toks):
        seq, pairs = self.parse(toks, set(self.func))
        for _, f in pairs:
            if f in self.fi:
                self.role_like[self.fi[f]] = 1.0
        left = [f for _, f in pairs]
        prev = START
        for f in seq:
            if f not in self.fi:
                continue
            on = self._gram(prev, left)
            col = self.g2f[on, self.fi[f]]
            self.g2f[on, self.fi[f]] = col + self.lr * (1.0 - col)       # 少しずつ1に近づく
            if f in left:
                left.remove(f)
            prev = f

    def say(self, message, max_len=20):
        """message = [(語, つなぎの語), ...]（言いたいこと）。語の列を返す。"""
        want = {f: w for w, f in message}
        left, out, prev, tired = [f for _, f in message], [], START, np.zeros(len(self.func), np.float32)
        for _ in range(max_len):
            on = self._gram(prev, left)
            push = on.astype(np.float32) @ self.g2f
            if push.max() < 0.3:
                break
            # 言いたいことの中に、そのつなぎの語の役があれば後押しが加わる（8mV＋8mV）
            # 役になるつなぎの語は、言いたいことの中にその役がなければ出ない（語がないので押し上げが届かない）
            plan = np.array([8.0 if f in left else (-30.0 if self.role_like[i] else 0.0) for i, f in enumerate(self.func)], np.float32)
            drive = np.repeat(16.0 * push / push.max() + plan - tired, 8)
            self.f.reset()
            cnt = np.zeros(self.f.n)
            for _ in range(STEP_MS):
                cnt += self.f.step(drive)
            c = cnt.reshape(-1, 8).sum(1)
            if c.max() <= 0:
                break
            k = int(np.argmax(c))
            f = self.func[k]
            if f == START:
                break
            if f in left:
                out += [want[f], f]
                left.remove(f)
            else:
                out.append(f)
            tired *= 0.7
            tired[k] += 12.0
            prev = f
            if f in ENDS:
                break
        return out
