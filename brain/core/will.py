"""話す・聞く・黙るを、相手の反応から覚える回路。いつ話すかの決まりやしきい値は書いていない。

    いまの様子の細胞 ─(でたらめな結合)→ 混ぜる細胞 ─(R-STDPで変わる結合)→ 「話す」「聞く」「黙る」の細胞（たがいに抑えあう）
    相手の反応（うれしい＋／いや−）−(いつもの予想)＝ドーパミン → 直前に燃えた結合だけが変わる

参考にしたもの（式と考え方だけを読み、コードは自分で書いた）
  Izhikevich 2007（Brian2 の例 frompapers/Izhikevich_2007, CeCILL 2.1）：STDP の跡（1秒で消える）× あとから来るドーパミン
  Warlaumont & Finnegan 2016（BabbleNN, MIT）：反応で発声を育てる。他の個体の反応をそのまま流す対照（yoked）

人が決めているところ：行動が3つあること、様子の細胞の種類、相手の反応が快か不快か。
"""
from __future__ import annotations

import numpy as np

from ..engine.lif import LIF, LIFParams

ACTS = ["話す", "聞く", "黙る"]


class Will:
    def __init__(self, features, seed=0, n_mix=600, per_in=10, per_act=20, lr=0.006, bore=0.8):
        self.rng = r = np.random.default_rng(seed + 4242)
        self.f = {k: i for i, k in enumerate(features)}
        nf = len(features)
        self.per_in, self.per_act, self.lr, self.bore = per_in, per_act, lr, bore
        self.dull = 0.0                                # 黙り続けた疲れ（退屈）。「黙る」の細胞が燃えにくくなる
        # 混ぜる細胞は、様子3つのでたらめな組。3つそろうとよく燃える
        self.w_in = np.zeros((nf * per_in, n_mix), np.float32)
        for j in range(n_mix):
            for f in r.choice(nf, 3, replace=False):
                self.w_in[f * per_in: (f + 1) * per_in, j] = r.uniform(0.8, 1.2, per_in)
        self.inp = LIF(nf * per_in, LIFParams(noise=0.5), rng=r)
        self.mix = LIF(n_mix, LIFParams(noise=0.5), rng=r)
        self.act = LIF(3 * per_act, LIFParams(noise=1.2), rng=r)
        self.w = r.uniform(0.4, 0.6, (n_mix, 3 * per_act)).astype(np.float32)
        self.v = np.zeros(n_mix, np.float32)           # いつもの反応の予想
        self.c = np.zeros_like(self.w)                 # STDP の跡
        self.group = np.repeat(np.arange(3), per_act)

    def choose(self, state, ms=80):
        """様子（名前の集まり）→ 行動。発火の数がいちばん多い細胞の組が勝つ。"""
        d = np.zeros(self.inp.n, np.float32)
        for k in state:
            i = self.f[k] * self.per_in
            d[i:i + self.per_in] = 24.0
        for x in (self.inp, self.mix, self.act):
            x.reset()
        inh = np.zeros(3, np.float32)
        base = np.where(self.group == 2, 3.0 - self.dull, 3.0)
        M, A = np.zeros((ms, self.mix.n), bool), np.zeros((ms, self.act.n), bool)
        for t in range(ms):
            si = self.inp.step(d)
            self.mix.receive(self.w_in[si].sum(0) * 1.6)
            sm = self.mix.step()
            k = max(M[max(0, t - 20):t].sum() / 20, 4.0)          # 混ぜる細胞の活動の合計で割る（抑制の細胞の役）
            self.act.receive(self.w[sm].sum(0) * 9.0 / k)
            sa = self.act.step(base - inh[self.group])
            n = np.bincount(self.group[sa], minlength=3)
            inh = inh * 0.9 + 0.35 * (n.sum() - n)                # 他の組が燃えると抑えられる
            M[t], A[t] = sm, sa
        count = np.bincount(self.group, A.sum(0), 3)
        a = int(np.argmax(count + 1e-3 * self.rng.random(3)))
        self.rate = M.sum(0).astype(np.float32) / ms * 10
        self._trace(M, A & (self.group == a))
        self.count = count
        self.dull = self.dull + self.bore if a == 2 else 0.0
        return ACTS[a]

    def _trace(self, M, A):
        """勝った行動の細胞と、その直前に燃えた混ぜる細胞の組に、STDP の跡を残す。
        弱める側を強める側と同じにすると、規則正しく燃え続けるこの回路では差し引きが負になり、逆向きに覚えた（下見で確認）。
        BabbleNN は強める側だけを使う。ここでは弱める側を0.3倍にした。"""
        x, y = np.zeros(self.mix.n, np.float32), np.zeros(self.act.n, np.float32)
        c = np.zeros_like(self.c)
        for m, a in zip(M, A):
            x *= 0.95
            y *= 0.95
            if a.any():
                c[:, a] += x[:, None]
            if m.any():
                c[m] -= 0.3 * y[None, :]
            x += m
            y += a
        self.c = c

    def feel(self, reward, delay_ms=500):
        """相手の反応が少し遅れて届く。跡は1秒で消えていくので、直前のことだけが変わる。"""
        n = self.rate.sum() + 1e-6
        dopa = reward - float(self.v @ self.rate) / n
        self.v += 0.2 * dopa * self.rate
        self.w += self.lr * dopa * np.exp(-delay_ms / 1000.0) * self.c
        np.clip(self.w, 0.0, 1.0, self.w)
        return dopa
