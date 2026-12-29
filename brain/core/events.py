"""出来事の記憶：「誰が・何を・どうした」を1回聞いただけで覚え、「誰が？」に答える発火の回路。

    語の細胞 ──遅れて届く──→ 結びつきの細胞 ⇄（1回で強まるシナプス）⇄ 出来事の細胞
    つなぎの語 ─すぐ届く──→        │
                                   └→ 語の細胞（思い出した語を読み出す）

・結びつきの細胞は、中身の語（犬）と、その直後のつなぎの語（が）が重なったときだけ
  しきい値を超える。語が先・つなぎが後の順でないと重ならない（語順）。
・いちど発火すると、ゆっくりした電流で文の終わりまで発火し続ける（保持）。
・文の終わりに、出来事の細胞のうち少数だけが発火し、保持されていた結びつきと
  1回で強く結ばれる（海馬のように、出来事ごとに別の細胞の組を割り当てる）。
・「誰が猫を追いかけた？」と聞くと、（猫を）（追いかけた）から出来事の細胞が呼び出され、
  その出来事につながる結びつきのうち、いま聞いている「が」と重なるものだけが発火する。

「が」は主語、「を」は目的語、という決まりは入れていない。発火はすべて LIF の1ミリ秒刻みの計算。
"""
from __future__ import annotations

import numpy as np

from ..engine.lif import LIF, LIFParams
from ..engine.projection import Projection

CELLS = 8            # 語1つを受け持つ細胞の数
WORD_MS = 60         # 1語を聞く時間


class EventMemory:
    def __init__(self, content: list[str], func: list[str], seed=0, n_pair=2400, n_event=1200,
                 k_event=24, binding=True, order=True, stdp=True):
        """binding=False: つなぎの語を無視する（言葉の集まりとして覚える, 第3版と同じ見方）。
        order=False: 語とつなぎの語の順を区別しない（隣どうしなら前後どちらでも結ぶ）。"""
        self.rng = rng = np.random.default_rng(seed)
        self.content = {w: i for i, w in enumerate(content)}
        self.func = {w: i for i, w in enumerate(func)}
        self.names = content
        self.binding, self.order_on, self.stdp = binding, order, stdp
        nc, nf = len(content), len(func)
        self.np_, self.ne, self.k_event = n_pair, n_event, k_event
        # 生まれつきのでたらめなつながり。語1つは結びつきの細胞の15%、つなぎの語は30%に届く
        self.c2p = (rng.random((nc, n_pair)) < 0.15) * rng.uniform(0.85, 1.15, (nc, n_pair))
        self.f2p = (rng.random((nf, n_pair)) < 0.30) * rng.uniform(0.85, 1.15, (nf, n_pair))
        self.word = LIF(nc * CELLS, LIFParams(noise=0.3), rng=rng)
        self.pair = LIF(n_pair, LIFParams(noise=0.3), rng=rng)
        self.event = LIF(n_event, LIFParams(noise=0.3), rng=rng)
        self.p2e = Projection(n_pair, n_event, plastic=True, rule="stdp", lr=0.02, w_max=0.12, tau_trace=20)
        self.e2p = Projection(n_event, n_pair, plastic=True, rule="hebb", lr=0.02, w_max=0.12, tau_trace=20)
        self.p2w = Projection(n_pair, nc * CELLS, plastic=True, rule="hebb", lr=0.01, w_max=0.1, tau_trace=20)
        self.tired = np.zeros(n_event)        # 使われた出来事の細胞は、次の出来事では選ばれにくい

    def _pairs(self, toks):
        """聞いた順に (遅れて届く語, すぐ届く語) を並べる。どちらも、ある時刻に届く入力というだけ。"""
        seq = []
        for t, w in enumerate(toks):
            prev = toks[t - 1] if t else None
            nxt = toks[t + 1] if t + 1 < len(toks) else None
            if w in self.func:
                c = prev if prev in self.content else None
                seq.append((c, w))
                if not self.order_on and nxt in self.content:
                    seq.append((nxt, w))
        if not self.binding:
            seq = [(w, None) for w in toks if w in self.content]
        return seq

    def _drive(self, c, f):
        """結びつきの細胞への電流 [mV]。片方だけ（約11）ではしきい値15に届かず、両方で超える。"""
        d = np.zeros(self.np_)
        if c is not None:
            d += 11.0 * self.c2p[self.content[c]]
        if f is not None:
            d += 11.0 * self.f2p[self.func[f]]
        if not self.binding and c is not None:
            d *= 2.0
        return d

    def _read(self, toks, learn_words):
        """文を聞き、発火した結びつきを保持の電流として残す。"""
        hold = np.zeros(self.np_)
        self.pair.reset()
        for c, f in self._pairs(toks):
            d = self._drive(c, f)
            self.word.reset()
            wd = np.zeros(self.word.n)
            if c is not None:
                k = self.content[c] * CELLS
                wd[k:k + CELLS] = 25.0
            for x in (self.p2w.x, self.p2w.y):
                x[:] = 0
            n = np.zeros(self.np_)
            for _ in range(WORD_MS):
                sp = self.pair.step(d)
                sw = self.word.step(wd)
                if learn_words and self.stdp:
                    self.p2w.learn(sp, sw)
                n += sp
            hold = np.maximum(hold, np.where(n >= 2, 22.0, 0.0))
            self.pair.reset()
        return hold

    def listen(self, toks: list[str]) -> None:
        """出来事を1回聞いて覚える。"""
        hold = self._read(toks, True)
        # 文の終わり：もともとの興奮しやすさ（でたらめ）と疲れで、少数の出来事の細胞が選ばれる
        x = self.rng.random(self.ne) - self.tired
        chosen = np.argpartition(-x, self.k_event)[:self.k_event]
        self.tired *= 0.98
        self.tired[chosen] += 0.6
        self.last = chosen                    # この出来事に割り当てた細胞（語順の記憶 replay.py も使う）
        de = np.zeros(self.ne)
        de[chosen] = 24.0
        self.pair.reset()
        self.event.reset()
        for p in (self.p2e, self.e2p):
            p.x[:] = 0
            p.y[:] = 0
        for _ in range(100):
            sp = self.pair.step(hold)
            se = self.event.step(de)
            if self.stdp:
                self.p2e.learn(sp, se)
                self.e2p.learn(se, sp)

    def fade(self, f: float) -> None:
        """夜のあいだに、出来事の細胞と結びつきのつながりを f 倍に弱める（語そのものの記憶 p2w は残す）。"""
        self.p2e.w *= f
        self.e2p.w *= f

    def familiar(self, toks: list[str]) -> float:
        """文を聞いて、出来事の細胞がどれだけ強く呼び出されるか（聞いたことがある感じ）。"""
        hold = self._read(toks, False)
        self.pair.reset()
        de = np.zeros(self.ne)
        for _ in range(80):
            sp = self.pair.step(hold)
            de = 0.8 * de + self.p2e.propagate(sp)
        return float(np.sort(de)[-self.k_event:].sum())

    def recall(self, toks: list[str]):
        """手がかりの文から出来事の細胞を呼び出す。(出来事の細胞への電流, 手がかりに使った結びつきの細胞)"""
        hold = self._read(toks, False)
        self.pair.reset()
        self.event.reset()
        self.word.reset()
        de = np.zeros(self.ne)
        # 手がかり → 出来事の細胞（全体抑制で、いちばん合う組だけが残る）
        for _ in range(80):
            sp = self.pair.step(hold)
            de = 0.8 * de + self.p2e.propagate(sp)
            top = np.partition(de, -self.k_event)[-self.k_event]
            self.event.step(np.where(de >= max(top, 1e-6), 24.0 * de / (de.max() + 1e-9), 0.0))
        top = np.partition(de, -self.k_event)[-self.k_event]
        return np.where(de >= max(top, 1e-6), 24.0 * de / (de.max() + 1e-9), 0.0), hold > 0

    def readout(self, ed, cue, open_func: str | None, steps=120) -> np.ndarray:
        """呼び出した出来事の細胞から、つなぎの語 open_func と重なる結びつきだけを発火させ、語の細胞の発火を数える。"""
        gate = np.zeros(self.np_) if open_func is None or not self.binding else \
            11.0 * self.f2p[self.func[open_func]]
        self.pair.reset()
        self.word.reset()
        fb = np.zeros(self.np_)
        score = np.zeros(self.word.n)
        for _ in range(steps):
            se = self.event.step(ed)
            fb = 0.8 * fb + self.e2p.propagate(se)
            back = np.where(cue, 0.0, fb)         # 手がかりとして使い終わった細胞は疲れている
            level = np.partition(back, -100)[-100]   # 全体抑制：上位100個ほどが動ける強さにそろえる
            back = (11.0 if self.binding else 22.0) * np.minimum(back / (level + 1e-9), 1.0)
            sp = self.pair.step(gate + back)
            self.word.receive(4.0 * self.p2w.propagate(sp))
            score += self.word.step()
        return score.reshape(-1, CELLS).sum(1)

    def ask(self, toks: list[str], open_func: str | None) -> tuple[str | None, np.ndarray]:
        """手がかりの文（分かっている部分）と、答えにつく語（「誰が」なら「が」）から思い出す。"""
        ed, cue = self.recall(toks)
        s = self.readout(ed, cue, open_func)
        for w in toks:                             # 聞いたばかりの語は疲れている（オウム返しをしない）
            if w in self.content:
                s[self.content[w]] = 0
        return (self.names[int(np.argmax(s))] if s.max() > 0 else None), s

    def tell(self, toks: list[str], funcs=None) -> dict:
        """手がかりから出来事を呼び出し、つなぎの語を1つずつ開いて、それぞれの役の語を読み出す。
        手がかりの語も読み出す（文として言い直すため）。{つなぎの語: (語, 発火数)}"""
        ed, _ = self.recall(toks)
        none = np.zeros(self.np_, bool)
        out = {}
        for f in (funcs or self.func):
            s = self.readout(ed, none, f)
            if s.max() > 0:
                out[f] = (self.names[int(np.argmax(s))], float(s.max()))
        return out
