"""語順の記憶：聞いた文を1回で覚え、出来事の細胞から順に言い直す（海馬の「再生」に近い考え）。

    出来事の細胞 ──(でたらめな配線)──┐
                                        ├→ 順番の細胞 ──(1回で強まる)──→ 語の細胞（次に言う語）
    いま言った語の細胞 ─(でたらめな配線)─┘

・順番の細胞は「いまの語」（8mV）と「いまの出来事」（届いた本数×2.6mV）の両方がそろったときだけ
  しきい値15mVを超える。出来事の細胞から3本以上届く細胞は2割ほどしかないので、出来事ごとに別の細胞になる。だから同じ「に」でも、出来事ごとに別の細胞が発火する。
・聞くとき：語 t を聞いて発火した順番の細胞と、次に聞いた語 t+1 の細胞のあいだを1回で強める
  （前の語の発火の名残が残っているうちに次の語が来る、というしくみを、名残の有無だけで計算している）。
・言うとき：文の始まりの印から始め、発火した順番の細胞が次の語の細胞を押し上げる。
  いちばん多く発火した語を言い、その語を次の「いまの語」にする。言ったばかりの語は疲れて出にくい。
・どの出来事を言うかは、events.py の出来事の記憶が手がかりから呼び出した出来事の細胞で決まる。

並べ方の決まり（主語が先、など）は入れていない。発火は LIF の1ミリ秒刻みの計算。
"""
from __future__ import annotations

import numpy as np

from ..engine.lif import LIF, LIFParams

START = "<始>"
ENDS = ("。", "！", "？", "!", "?")
CELLS = 8
STEP_MS = 30


class SeqReplay:
    def __init__(self, vocab: list[str], n_event: int, seed=0, n_seq=8000, p_event=0.06, w_event=2.6, func=()):
        rng = self.rng = np.random.default_rng(seed + 101)
        self.names = [START] + [w for w in vocab if w != START]
        self.idx = {w: i for i, w in enumerate(self.names)}
        nv = len(self.names)
        self.n_seq, self.n_event, self.w_event = n_seq, n_event, w_event
        self.t2s = ((rng.random((nv, n_seq)) < 0.1) * rng.uniform(0.85, 1.15, (nv, n_seq))).astype(np.float32)
        self.e2s = (rng.random((n_event, n_seq)) < p_event).astype(np.float32)   # 出来事の細胞1個から届く確率は6%
        self.s2t = np.zeros((n_seq, nv), np.float32)          # 順番の細胞 → 次の語（聞いて強まる）
        self.seq = LIF(n_seq, LIFParams(noise=0.3), rng=rng)
        self.func = set(func)                                  # つなぎの語（飛ばすときだけ使う）
        self.tok = LIF(nv * CELLS, LIFParams(noise=0.3, a_inc=0.0), rng=rng)

    def _seq_fire(self, w, ev):
        """いまの語 w と出来事の細胞の組 ev（添字）から、順番の細胞をしばらく動かし、発火回数を返す。"""
        d = 8.0 * self.t2s[self.idx[w]]
        if len(ev):                                          # 出来事の細胞から3本以上届いた細胞だけが、語と合わせて超える
            d = d + self.w_event * self.e2s[ev].sum(0)
        self.seq.reset()
        n = np.zeros(self.n_seq, np.float32)
        for _ in range(STEP_MS):
            n += self.seq.step(d)
        return n

    def learn(self, toks, ev):
        """文 toks を、出来事の細胞の組 ev のもとで1回聞いて覚える。"""
        seq = [START] + [w for w in toks if w in self.idx]
        for a, b in zip(seq, seq[1:]):
            n = self._seq_fire(a, ev)
            self.s2t[n >= 2, self.idx[b]] = np.minimum(self.s2t[n >= 2, self.idx[b]] + 1.0, 1.0)

    def say(self, ev, max_len=30, rec=None, swap=None, skip=(), inner=True):
        """出来事の細胞の組 ev から、文の始まりの印をきっかけに語を順に言う。

        頭の中でたどる語（cur）と、口に出す語を分けられる:
          swap={覚えた語: 言いたい語}  頭の中では覚えた語のまま順にたどり、口ではその場所に別の語を言う
          skip={語}                  頭の中ではたどるが、その語と直後のつなぎの語は口に出さない
          inner=False                入れ替えた語を頭の中の語にもする（比べ役。覚えていない並びに入るので崩れやすい）
        """
        swap = swap or {}
        out, cur, said, drop = [], START, [], False
        tired = np.zeros(len(self.names), np.float32)
        for _ in range(max_len):
            n = self._seq_fire(cur, ev)
            push = (n >= 2).astype(np.float32) @ self.s2t          # 次の語ごとの押し上げ
            if push.max() <= 0:
                break
            drive = np.repeat(24.0 * push / push.max() - tired, CELLS)
            self.tok.reset()
            cnt = np.zeros(self.tok.n)
            for _ in range(STEP_MS):
                cnt += self.tok.step(drive)
            c = cnt.reshape(-1, CELLS).sum(1)
            if rec is not None:
                rec.append((n, c))
            if c.max() <= 0:
                break
            k = int(np.argmax(c))
            w = self.names[k]
            prev = cur
            if w == START:
                break
            out.append(w)
            tired *= 0.85
            tired[k] += 14.0
            cur = w
            # 口に出す語
            was, drop = drop, False
            if was and w in self.func:                      # 飛ばした語についていたつなぎの語も言わない
                if not inner:
                    cur = prev
            elif w in skip:
                drop = True
                if not inner:                                # 比べ役：頭の中でも飛ばす（前の語から続きを探し直す）
                    cur = prev
            else:
                v = swap.get(w, w)
                said.append(v)
                if not inner and v in self.idx:
                    cur = v
            if w in ENDS:
                break
        return said if (swap or skip or not inner) else out
