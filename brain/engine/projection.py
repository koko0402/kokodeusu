"""ニューロン集団どうしをつなぐ結合（シナプスの束）。

計算は「発火したニューロンの行だけ足す」方式（イベント駆動）。
脳の中で同時に発火しているのはごく一部なので、全部を掛け算するより速い。

学習則は2つを用意する。
  ・ヘッブ則（対称）: 前と後が近い時間に発火したら強める。
    「一緒に経験したものは結びつく」連想の学習に使う。
  ・STDP（非対称）: 前→後の順なら強め、後→前なら弱める。順番の学習に使う。
どちらも「1つの後ニューロンが受け取る結合の合計」に上限を設ける（恒常性）。
上限がないと、よく使う結合だけが育ち続けて回路が暴走する
（snn-sim の対照実験で確認ずみ）。
"""

from __future__ import annotations

import numpy as np


class Projection:
    def __init__(self, n_pre: int, n_post: int, w: np.ndarray | None = None,
                 plastic: bool = False, rule: str = "hebb",
                 lr: float = 0.01, w_max: float = 1.0, col_cap: float | None = None,
                 tau_trace: float = 50.0, dt: float = 1.0,
                 mask: np.ndarray | None = None) -> None:
        self.w = (np.zeros((n_pre, n_post), dtype=np.float32) if w is None
                  else w.astype(np.float32))
        self.plastic = plastic
        self.rule = rule
        self.lr = lr
        self.w_max = w_max
        self.col_cap = col_cap
        self.mask = mask  # 学習してよい結合（True の所だけ変わる）
        self.x = np.zeros(n_pre, dtype=np.float32)   # 前の発火の余韻
        self.y = np.zeros(n_post, dtype=np.float32)  # 後の発火の余韻
        self._d = np.float32(np.exp(-dt / tau_trace))
        self.learning = True
        # 仮説 H29：強める量を「目標の強さまでの残り」に比例させる（柔らかい上限）。None で使わない。
        # 何度も再生された記憶でも目標の強さで止まり、昔からの記憶より強くなりすぎない
        self.soft_bound: float | None = None

    def propagate(self, pre: np.ndarray) -> np.ndarray | float:
        idx = np.flatnonzero(pre)
        if idx.size == 0:
            return 0.0
        return self.w[idx].sum(axis=0)

    def learn(self, pre: np.ndarray, post: np.ndarray) -> None:
        if not (self.plastic and self.learning):
            return
        self.x *= self._d
        self.y *= self._d
        pi = np.flatnonzero(pre)
        qi = np.flatnonzero(post)
        cols: list[np.ndarray] = []
        # 余韻がほぼ消えたニューロンは計算から外す（速くするため）
        if qi.size:
            xs = np.flatnonzero(self.x > 1e-3)
            if xs.size:
                # 後が発火した瞬間、少し前に発火していた前との結合を強める
                dw = self.lr * self.x[xs][:, None] * np.ones((1, qi.size), dtype=np.float32)
                if self.mask is not None:
                    dw *= self.mask[np.ix_(xs, qi)]
                sb = getattr(self, "soft_bound", None)
                if sb is not None:
                    dw *= np.clip(1.0 - self.w[np.ix_(xs, qi)] / sb, 0.0, 1.0)
                self.w[np.ix_(xs, qi)] += dw
                cols.append(qi)
        if pi.size:
            ys = np.flatnonzero(self.y > 1e-3)
            if ys.size:
                sign = 1.0 if self.rule == "hebb" else -0.5  # stdp：後→前の順は弱める
                dw = sign * self.lr * np.ones((pi.size, 1), dtype=np.float32) * self.y[ys][None, :]
                if self.mask is not None:
                    dw *= self.mask[np.ix_(pi, ys)]
                sb = getattr(self, "soft_bound", None)
                if sb is not None and sign > 0:
                    dw *= np.clip(1.0 - self.w[np.ix_(pi, ys)] / sb, 0.0, 1.0)
                self.w[np.ix_(pi, ys)] += dw
                cols.append(ys)
        self.x[pi] += 1.0
        self.y[qi] += 1.0
        if cols:
            cc = np.unique(np.concatenate(cols))
            sub = np.clip(self.w[:, cc], 0.0, self.w_max)
            if self.col_cap is not None:
                tot = sub.sum(axis=0)
                over = tot > self.col_cap
                if over.any():
                    sub[:, over] *= self.col_cap / tot[over]
            self.w[:, cc] = sub
