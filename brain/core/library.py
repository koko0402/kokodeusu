"""図書館：本（助詞・接続語つきの文の集まり）を置いておき、各個体が自分で読みに行く。

読むかどうか・どの本を読むかは、その個体の中の状態だけで決まる（mode="free"）。

  本への興味 = 知らなさ × 今の関心 ÷ 読み飽き
    知らなさ  本に出てくる中身の言葉が、自分の連想でどれだけなじみが薄いか（平均）
    今の関心  最近の会話に出た概念から、本の言葉がどれだけ連想されるか（平均）
    読み飽き  その本をもう読んだ文の数が多いほど興味が下がる
  読みたさ = 最近の「予想外だった度合い」（好奇心の高まり）× いちばん興味のある本への興味
  読みたさがしきい値を超えるほど、読みに行く確率が上がる（シグモイド）。
  読みに行くときは、興味の高い本ほど選ばれやすい。1回に3文ずつ、続きから読む。

比較のための mode
  "same"  全員が同じ時に同じ本の同じ文を読む（本の選び方の自由をなくす）
  None    図書館なし
"""

from __future__ import annotations

import numpy as np


class Library:
    def __init__(self, books: dict[str, list[list[str]]], mode: str = "free",
                 every: int = 10, per_visit: int = 3, theta: float = 0.15, temp: float = 0.04,
                 same_rate: float = 0.5, seed: int = 0) -> None:
        self.books = books
        self.titles = list(books)
        self.mode = mode
        self.every, self.per_visit = every, per_visit
        self.theta, self.temp, self.same_rate = theta, temp, same_rate
        self.rng = np.random.default_rng(seed)
        self.pos: dict[tuple[str, str], int] = {}
        self.log: list[tuple[int, str, str]] = []      # (ターン, 個体, 題名)
        self._same_k = 0

    def _content(self, ag, title: str) -> list[int]:
        idx = ag.th.index
        return sorted({idx[w] for s in self.books[title] for w in s if w in idx})

    def interest(self, ag) -> np.ndarray:
        A = ag.th.concept_assoc()
        np.fill_diagonal(A, 0.0)
        fam = A.max(axis=1)
        fam_n = fam / fam.max() if fam.max() > 0 else fam
        amax = A.max() if A.max() > 0 else 1.0
        recent = sorted(set(ag.recent))
        out = []
        for title in self.titles:
            ids = self._content(ag, title)
            nov = float(np.mean(1.0 - fam_n[ids]))
            rel = float(A[np.ix_(recent, ids)].max(axis=0).mean() / amax) if recent else 0.0
            tired = 1.0 + 0.1 * ag.reading.get(title, 0)
            out.append(nov * (0.3 + rel) / tired)
        return np.array(out)

    def read(self, ag, title: str, i: int) -> None:
        sents = self.books[title]
        k = self.pos.get((ag.name, title), 0)
        for j in range(self.per_visit):
            s = sents[(k + j) % len(sents)]
            content = [w for w in s if w in ag.th.index]
            if content:
                ag.th.experience(content)
            ag.learn_text(s) if hasattr(ag, "learn_text") else ag.lang.learn(s)
        self.pos[(ag.name, title)] = k + self.per_visit
        ag.reading[title] = ag.reading.get(title, 0) + self.per_visit
        self.log.append((i, ag.name, title))

    def visit(self, agents, i: int) -> None:
        if self.mode is None or i % self.every != 0:
            return
        if self.mode == "same":
            if self.rng.random() < self.same_rate:
                title = self.titles[self._same_k % len(self.titles)]
                self._same_k += 1
                for ag in agents:
                    self.read(ag, title, i)
            return
        for ag in agents:
            itr = self.interest(ag)
            drive = float(np.mean(ag.surprise_log[-10:])) if ag.surprise_log else 1.0
            want = drive * float(itr.max())
            p = 1.0 / (1.0 + np.exp(-(want - self.theta) / self.temp))
            if self.rng.random() < p:
                w = np.exp((itr - itr.max()) / max(self.temp, 1e-6))
                title = self.titles[int(self.rng.choice(len(self.titles), p=w / w.sum()))]
                self.read(ag, title, i)
