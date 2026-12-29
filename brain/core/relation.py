"""文と文のつながりを感じる細胞（相手の文の終わり方 × 返事の始まり方）。

意味の場は「どんな言葉が出てくるか」で返事を感じるので、話題の言葉が合っていれば、
問いに答えていない返事でも高く感じてしまう。会話がかみ合うかどうかは、
「〜ですか？」のあとに「はい」「〜です」で始まる、「〜でした」のあとに「いいですね」「それは〜」で始まる、
のような文と文の関係でも決まる。

作り
- 終わり方の細胞: 相手の文の最後の3語に反応する（後ろから1番目・2番目・3番目で別の細胞）。
- 始まり方の細胞: 返事の最初の3語に反応する（前から1番目・2番目・3番目で別の細胞）。
- よく出る K 語（多くは助詞・語尾・あいさつ）はそれぞれ専用の細胞を持ち、それ以外の中身の語は
  位置ごとに1つの「中身の語」細胞にまとまる。どの語が専用の細胞を持つかは出た回数だけで決まる。
- 終わり方の細胞 → 始まり方の細胞へのシナプス M。本当に続いた2つの文ではシナプスが強まり、
  同じときに思い返したほかの返事とは弱まる（意味の場と同じ、比べて学ぶヘッブ則）。
問いの種類や答え方の規則は書いていない。どの終わり方にどの始まり方が続くかは会話から学ぶ。
"""
from __future__ import annotations

import numpy as np

class Relation:
    def __init__(self, V: int, K: int = 600, n_pos: int = 3, seed: int = 0):
        self.V, self.K, self.n_pos = V, K, n_pos
        self.n = n_pos * (K + 1)
        rng = np.random.default_rng(seed)
        self.M = (rng.standard_normal((self.n, self.n)) * 0.001).astype(np.float32)

    def _cells(self, w, pos):
        w = np.asarray(w, np.int64)
        return pos * (self.K + 1) + np.where(w < self.K, w, self.K)

    def end(self, sent):
        s = np.asarray(sent, np.int64)[-self.n_pos:][::-1]
        return self._cells(s, np.arange(len(s)))

    def start(self, sent):
        s = np.asarray(sent, np.int64)[: self.n_pos]
        return self._cells(s, np.arange(len(s)))

    def _mat(self, cells_list):
        X = np.zeros((len(cells_list), self.n), np.float32)
        for i, c in enumerate(cells_list):
            if len(c):
                X[i, c] = 1.0 / np.sqrt(len(c))
        return X

    def score(self, heard, sents) -> np.ndarray:
        """相手の文に、各返事の始まり方がどれだけ続きやすいか。"""
        a = self._mat([self.end(heard)])[0]
        B = self._mat([self.start(s) for s in sents])
        return B @ (a @ self.M)

    def learn(self, heards, replies, lr=0.5, temp=1.0) -> float:
        A = self._mat([self.end(h) for h in heards])
        B = self._mat([self.start(r) for r in replies])
        Z = (A @ self.M) @ B.T / temp
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        D = np.eye(len(A), dtype=np.float32) - P           # 本当に続いた組は強め、ほかの返事とは弱める
        self.M += (lr / len(A)) * (A.T @ (D @ B))
        return float(-np.log(np.diag(P) + 1e-9).mean())

    def state(self):
        return {"M": self.M.astype(np.float16), "K": self.K, "n_pos": self.n_pos}

    @classmethod
    def load(cls, V, z):
        r = cls(V, int(z["K"]), int(z["n_pos"]))
        r.M[:] = z["M"]
        return r
