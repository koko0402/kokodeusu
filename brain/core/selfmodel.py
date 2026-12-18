"""自己モデルの最小版（仮説 H6）：「自分は今、何を考えているか」を当てる回路。

注意スキーマ理論（Webb & Graziano 2015）の考え方を、いちばん小さく作ったもの。
脳は自分の注意の状態を、細かいところを省いた「簡単なモデル」で持っていて、
それが「自分は今これに気づいている」という感じの正体だ、という説。

  見張り B（ボトルネック）
    舞台 G の活動を、固定のでたらめな結合で、概念の数（118）より少ない
    40 個のニューロンにまとめて受け取る。舞台そのものは見えず、ぼやけた要約だけが届く。
  自己申告 S
    概念ごとに 4 個の小さな集団。「今これを考えている」と答える場所。
    互いに抑制し合うので、1つ（か少数）だけが答える。
  学び方（内言と同じ順番：まず声に出し、それを聞いて覚える）
    独り言で口に出したことばが自分の耳に入ると、そのことばの S 集団が駆動される。
    そのとき B で起きているパターンと S をヘッブ則で結びつける。
    →「この感じのときは、自分は『猫』のことを考えている」を経験から覚える。
  覚えたあとは、耳からの手がかりなしで、B だけから S が答える。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.core.thinker import Thinker
from brain.engine.lif import LIF, LIFParams
from brain.engine.projection import Projection


@dataclass
class SelfConfig:
    nb: int = 40            # 見張りのニューロン数（概念数より少ない）
    ks: int = 4             # 自己申告で概念1つに使うニューロン数
    p_in: float = 0.15      # 舞台 → 見張り の結合確率
    w_in: float = 6.0       # 舞台 → 見張り の結合の強さ
    noise_b: float = 1.0
    g_inh_b: float = 0.0    # 見張りの中の抑制（強いほど、少数だけが発火する）
    noise_s: float = 1.0
    g_inh_s: float = 0.8    # 自己申告どうしの抑制
    teach_mv: float = 30.0  # 自分の声が S を駆動する強さ
    lr: float = 0.1
    w_norm: float = 12.0    # S ニューロン1個が受け取る結合の大きさの上限
    tau_trace: float = 30.0
    tau_base: float = 2000.0  # 見張りの「ふだんの発火」を平均する時間 [ms]
    tau_inh: float = 5.0
    source: str = "stage"   # 見張りが見るもの："stage"（舞台）か "cortex"（皮質）
    seed: int = 0


class SelfModel:
    def __init__(self, th: Thinker, cfg: SelfConfig | None = None) -> None:
        self.th = th
        self.cfg = c = cfg or SelfConfig()
        rng = np.random.default_rng(1000 + c.seed)
        n_src = th.ng if c.source == "stage" else th.nc
        w = (rng.random((n_src, c.nb)) < c.p_in).astype(np.float32) * c.w_in
        if c.source == "cortex":
            w *= th.cfg.kg / th.cfg.k  # 皮質は集団が2倍なので、届く量をそろえる
        self.inp = Projection(n_src, c.nb, w=w)
        self.B = LIF(c.nb, LIFParams(noise=c.noise_b), rng=rng)
        self.ns = th.m * c.ks
        self.of_s = np.repeat(np.arange(th.m), c.ks)
        self.S = LIF(self.ns, LIFParams(noise=c.noise_s), rng=rng)
        # 見張り → 自己申告 の結合。共分散則で学ぶので負の値もとる
        # （「この見張りニューロンがふだんより静かなら、その概念ではない」も覚える）。
        self.w_bs = np.zeros((c.nb, self.ns), dtype=np.float32)
        self.x_b = np.zeros(c.nb, dtype=np.float32)      # 見張りの直前の発火の余韻
        self.base_b = np.zeros(c.nb, dtype=np.float32)   # 見張りのふだんの発火の量
        self._dx = np.float32(np.exp(-1.0 / c.tau_trace))
        self.inh_s = 0.0
        self.inh_b = 0.0
        self._di = float(np.exp(-1.0 / c.tau_inh))
        self.connected = True   # 見張りの入力（切ると「考えてはいるが、何を考えているか分からない」）
        self.teacher: int | None = None
        self.learn = False

    def step(self, sc: np.ndarray, sg: np.ndarray) -> np.ndarray:
        c = self.cfg
        src = sg if c.source == "stage" else sc
        if self.connected:
            self.B.receive(self.inp.propagate(src))
        sb = self.B.spikes
        idx = np.flatnonzero(sb)
        if idx.size:
            self.S.receive(self.w_bs[idx].sum(axis=0))
        ext = 0.0
        if self.teacher is not None:
            ext = np.where(self.of_s == self.teacher, c.teach_mv, 0.0).astype(np.float32)
        self.inh_s = self.inh_s * self._di + c.g_inh_s * self.S.spikes.sum()
        self.inh_b = self.inh_b * self._di + c.g_inh_b * sb.sum()
        nb = self.B.step(0.0, self.inh_b)
        ns = self.S.step(ext, self.inh_s)
        self.x_b = self.x_b * self._dx + nb
        self.base_b += (self.x_b - self.base_b) / c.tau_base
        if self.learn and self.teacher is not None and ns.any():
            # 自分の声が聞こえている間だけ学ぶ（声が「第3の因子」になる）。
            #   聞こえたことばの S が発火した → 見張りの「ふだんとの差」の向きに強める
            #   別のことばの S が発火した     → 間違えて答えたので、同じ向きに弱める
            # 単純なヘッブ則だと、見張りが全体によく発火しているときの平均の形を覚えて
            # しまい、どの概念にも同じように答える（最初の版で確認：当たり9%）。
            qi = np.flatnonzero(ns)
            sign = np.where(self.of_s[qi] == self.teacher, 1.0, -1.0).astype(np.float32)
            self.w_bs[:, qi] += c.lr * (self.x_b - self.base_b)[:, None] * sign[None, :]
            # 恒常性：S ニューロン1個が受け取る結合は、合計0・大きさ一定にそろえる。
            # こうしないと「見張り全体がよく発火している」だけで答える概念が出てしまう。
            col = self.w_bs[:, qi]
            col -= col.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(col, axis=0, keepdims=True)
            col *= np.minimum(1.0, c.w_norm / np.maximum(norm, 1e-6))
            self.w_bs[:, qi] = col
        return ns
