"""機嫌：聞いた言葉で気分が動き、気分が言葉選びに効く回路。

生まれつき持っているのは、快・不快の反応が出る少数の言葉（SEEDS）だけ。
ほかの言葉は、快い言葉・不快な言葉と同じ発言の中で何度も一緒に出てくるうちに、
同じ気持ちと結びつく（条件づけ。共分散則：いつもの出やすさを引いて学ぶ）。

機嫌 m（−1〜1）は、聞いた言葉の快・不快が少しずつたまり、ゆっくり元に戻る。
言葉選びへの効き方は、神経修飾物質が細胞の「反応の大きさ」を変えるしくみをまねる。
    ・話す野の出口の細胞：機嫌と同じ向きの言葉ほど発火しやすくなる
    ・返事の候補を選ぶとき：機嫌と同じ向きの返事ほど選ばれやすくなる
"""
from __future__ import annotations

import numpy as np

SEEDS = {1: "嬉しい 楽しい 幸せ 美味しい 素敵 好き 最高 面白い 可愛い 安心".split(),
         -1: "悲しい 辛い 痛い 怖い 嫌い 最悪 寂しい 苦手 不安 疲れ".split()}


class Mood:
    def __init__(self, words: list[str], keep=0.75, gain=1.0):
        self.index = {w: i for i, w in enumerate(words)}
        self.v = np.zeros(len(words), np.float32)
        self.keep, self.gain = keep, gain      # 機嫌の残り方（1発言ごと）、言葉選びへの効きの強さ
        self.m = 0.0
        self.seed_ids = {s: [self.index[w] for w in ws if w in self.index] for s, ws in SEEDS.items()}

    def condition(self, utts, n_func=120, rounds=2, shrink=20.0) -> None:
        """発言を聞きながら、言葉に快・不快を結びつける。"""
        born = np.zeros_like(self.v)
        for s, ids in self.seed_ids.items():
            born[ids] = s
        flat = np.concatenate(utts)
        own = np.repeat(np.arange(len(utts)), [len(u) for u in utts])
        n = np.bincount(flat, minlength=len(self.v)).astype(np.float64)
        v = born.copy()
        for r in range(rounds):
            size = np.bincount(own, weights=(v[flat] != 0), minlength=len(utts))
            tot = np.bincount(own, weights=v[flat], minlength=len(utts))
            # 自分自身の分は除いて、まわりの言葉の快・不快だけを受け取る
            felt = (tot[own] - v[flat]) / np.sqrt(np.maximum(size[own] - (v[flat] != 0), 1))
            felt -= felt.mean()                     # いつもの気分を引く
            got = np.bincount(flat, weights=felt, minlength=len(self.v)) / (n + shrink)
            got[:n_func] = 0                        # つなぎの語には気持ちを結びつけない
            sd = got[n > 50].std() + 1e-9
            v = np.tanh(got / (2 * sd)).astype(np.float32)
            for s, ids in self.seed_ids.items():
                v[ids] = s
            v[:4] = 0
        self.v = v.astype(np.float32)

    def feel(self, ids) -> float:
        """文の快・不快。気持ちのついた言葉の合計を、その数の平方根で割る。"""
        x = self.v[np.asarray(ids, np.int64)]
        x = x[np.abs(x) > 0.15]
        return float(np.clip(x.sum() / np.sqrt(len(x)), -1.5, 1.5)) if len(x) else 0.0

    def hear(self, ids) -> float:
        self.m = float(np.clip(self.keep * self.m + (1 - self.keep) * 2.0 * self.feel(ids), -1, 1))
        return self.m

    def cell_gain(self) -> np.ndarray | None:
        """話す野の出口の細胞ごとの、発火しやすさの倍率。"""
        if self.gain == 0 or self.m == 0:
            return None
        return np.exp(self.gain * self.m * self.v)

    def pull(self, ids) -> float:
        """返事の候補が、いまの機嫌とどれだけ同じ向きか。"""
        return self.gain * self.m * self.feel(ids)
