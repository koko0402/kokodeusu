"""言語野：言葉の並び方（助詞・接続語を含む）を覚え、考えを文にして口に出す。

考えの舞台に上がるのは「猫」「魚」「食べる」のような中身の言葉（概念）だけ。
「は」「を」「だから」のような言葉は概念ではなく、文の中での並び方として覚える。
脳でいうと、意味（側頭葉の概念）と文法（ブローカ野などの順序処理）を分けて扱う考え方に近い。

覚え方
  順番の結合 T[a, b]：言葉 a のすぐ後に b が来た経験があるほど強くなる。
  逆の順番（b の後に a）は少し弱める。STDP（前→後なら強め、後→前なら弱める）を
  言葉の単位で時間平均したものと同じ形にしてある。
  聞いた文・読んだ文・自分が言った文のすべてから覚える。

話し方（realize）
  1. 中身の言葉を、順番の結合でいちばん自然につながる順に並べる
     （4語までなので全部の並べ方を試す。同じなら舞台で燃え始めた順）。
  2. 隣り合う2語 a, b の間に、T[a, f] × T[f, b] がいちばん大きい助詞 f を入れる。
     ただし十分に強いときだけ（覚えていなければ単語を並べるだけになる）。
  3. 相手のひと言の言葉 h と自分の最初の言葉 x の間に、T[h, c] × T[c, x] が
     いちばん大きい接続語 c を文の頭に置く（十分に強いときだけ）。
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

CONNECTIVES = ("そして", "だから", "でも", "それに", "だけど")
SLOT = "X"


def split_clauses(tokens: list[str]) -> tuple[list[list[str]], list[str]]:
    """接続語のところで文を区切る。返り値は（節のリスト, 節と節の間の接続語のリスト）。"""
    clauses, conns, cur = [], [], []
    for w in tokens:
        if w in CONNECTIVES:
            if cur:
                clauses.append(cur)
                conns.append(w)
            cur = []
        else:
            cur.append(w)
    if cur:
        clauses.append(cur)
    return clauses, conns[: max(len(clauses) - 1, 0)]


class LanguageArea:
    def __init__(self, concepts: list[str], lr: float = 0.15, depress: float = 0.05,
                 theta: float = 0.02, capacity: int = 256) -> None:
        self.concepts = set(concepts)
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []
        self.T = np.zeros((capacity, capacity), dtype=np.float32)
        self.lr, self.depress, self.theta = lr, depress, theta
        for w in concepts:
            self._id(w)
        self.n_learned = 0
        # 文の型（H13）：中身の言葉を空き（X）にした節の形と、その強さ。
        # 「猫 は 魚 が 好き」→「X は X が X」。型は聞いた文・読んだ文から数えるだけで、
        # どんな型があるかは前もって入れていない。
        self.frames: dict[tuple[str, ...], float] = {}
        self.use_frames = False
        self.last_frames: list[tuple[str, ...]] = []   # 直前に話したときに使った型

    def _id(self, w: str) -> int:
        if w not in self.vocab:
            if len(self.words) >= self.T.shape[0]:
                n = self.T.shape[0] * 2
                T = np.zeros((n, n), dtype=np.float32)
                T[: self.T.shape[0], : self.T.shape[0]] = self.T
                self.T = T
            self.vocab[w] = len(self.words)
            self.words.append(w)
        return self.vocab[w]

    def is_function(self, w: str) -> bool:
        return w not in self.concepts

    def function_ids(self) -> list[int]:
        return [i for i, w in enumerate(self.words) if w not in self.concepts and w not in CONNECTIVES]

    def connective_ids(self) -> list[int]:
        return [self.vocab[c] for c in CONNECTIVES if c in self.vocab]

    # ---- 覚える --------------------------------------------------------------
    def learn(self, tokens: list[str], gain: float = 1.0) -> None:
        ids = [self._id(w) for w in tokens]
        for a, b in zip(ids, ids[1:]):
            self.T[a, b] += gain * self.lr * (1.0 - self.T[a, b])
            self.T[b, a] -= gain * self.depress * self.T[b, a]
        if len(ids) > 1:
            self.n_learned += 1
        if "？" in tokens:
            return
        for cl in split_clauses(tokens)[0]:
            fr = self.frame_of(cl)
            if fr is not None:
                self.frames[fr] = self.frames.get(fr, 0.0) + gain

    def frame_of(self, clause: list[str]) -> tuple[str, ...] | None:
        """節の型。中身の言葉が2つ以上あり、助詞などが1つ以上あるときだけ型として数える。"""
        fr = tuple(SLOT if w in self.concepts else w for w in clause)
        n_slot = fr.count(SLOT)
        if n_slot < 2 or n_slot == len(fr):
            return None
        return fr

    def reinforce(self, tokens: list[str], delta: float, k: float = 0.5) -> None:
        """伝わった（delta>0）なら、その言い方の並びと型を強め、伝わらなかったら弱める（H12）。"""
        ids = [self.vocab[w] for w in tokens if w in self.vocab]
        for a, b in zip(ids, ids[1:]):
            if delta > 0:
                self.T[a, b] += k * delta * (1.0 - self.T[a, b])
            else:
                self.T[a, b] *= max(0.0, 1.0 + k * delta)
        for fr in self.last_frames:
            if fr in self.frames:
                self.frames[fr] = max(0.0, self.frames[fr] * (1.0 + k * delta))

    def fluency(self, tokens: list[str], th: float = 0.1) -> float:
        """聞いた文の並びのうち、自分も知っている並び（T がしきい値以上）の割合。"""
        ids = [self.vocab.get(w) for w in tokens]
        pairs = [(a, b) for a, b in zip(ids, ids[1:]) if a is not None and b is not None]
        if not pairs:
            return 0.0
        return float(np.mean([self.T[a, b] >= th for a, b in pairs]))

    # ---- 話す ----------------------------------------------------------------
    def _link(self, a: int, b: int, fids: list[int]) -> tuple[float, int | None]:
        """a と b のつながりの強さと、間に入れる助詞（なければ None）。"""
        direct = float(self.T[a, b])
        if fids:
            via = self.T[a, fids] * self.T[fids, b]
            k = int(np.argmax(via))
            if via[k] > self.theta:
                # 間に入る助詞を知っていれば使う。単語だけの会話を何度聞いても、
                # 一度覚えた「猫 は」「は 魚」の結合は弱まらないので、文法は消えない。
                # 並べ方を決めるときも、助詞でつながる並びを優先する（直接のつながりは2割で数える）。
                # これがないと、単語だけの決まり文句を何度も聞くうちに、その並びが勝ってしまった。
                return float(via[k]) + 0.2 * direct, fids[k]
        return 0.2 * direct, None

    def realize_frame(self, content: list[str]) -> list[str] | None:
        """覚えた型に中身の言葉を当てはめて節にする（H13）。合う型がなければ None。

        型ごとに、言葉の当てはめ方をすべて試し、
          型のなじみ（0.3 × log(1 + 強さ)）＋ 並びの自然さ（隣り合う2語の T の平均）
        がいちばん大きいものを選ぶ。言葉が型より1つ多いときは、1つ落として当てはめる。
        """
        best, best_s = None, -1.0
        n = len(content)
        cands = sorted(self.frames.items(), key=lambda kv: -kv[1])[:40]
        for fr, cnt in cands:
            k = fr.count(SLOT)
            if k not in (n, n - 1) or cnt <= 0:
                continue
            for perm in permutations(content, k):
                it = iter(perm)
                seq = [next(it) if w == SLOT else w for w in fr]
                ids = [self.vocab[w] for w in seq]
                # 自然さは、中身の言葉とその隣の言葉の並びだけで測る。型の中の
                # 「に は」のような助詞どうしの並びまで数えると、どんな言葉でも
                # よく知っている型（X に は X が ある）に当てはめてしまった（試運転で確認）。
                slot = [self.T[a, b] for (a, b), (wa, wb) in zip(zip(ids, ids[1:]), zip(seq, seq[1:]))
                        if wa in self.concepts or wb in self.concepts]
                fit = float(np.mean(slot)) if slot else 0.0
                if fit < 0.08:
                    continue
                sc = 0.1 * np.log1p(cnt) + fit - (0.1 if k < n else 0.0)
                if sc > best_s:
                    best, best_s = (seq, fr), sc
        if best is None:
            return None
        self.last_frames.append(best[1])
        return best[0]

    def realize(self, content: list[str], context: list[str] | None = None) -> list[str]:
        if not content:
            return []
        if self.use_frames:
            out = self.realize_frame(content)
            if out is not None:
                return out
        fids = self.function_ids()
        ids = [self.vocab[w] for w in content]
        best, best_s = ids, -1.0
        for perm in permutations(ids):
            s = sum(self._link(a, b, fids)[0] for a, b in zip(perm, perm[1:]))
            if s > best_s + 1e-9:
                best, best_s = list(perm), s
        out: list[str] = []
        cids = self.connective_ids()
        if context and cids:
            hs = [self.vocab[w] for w in context if w in self.vocab]
            if hs:
                sc = (self.T[np.ix_(hs, cids)] * self.T[cids, best[0]][None, :]).max(axis=0)
                k = int(np.argmax(sc))
                if sc[k] > self.theta:
                    out.append(self.words[cids[k]])
        for j, a in enumerate(best):
            out.append(self.words[a])
            if j + 1 < len(best):
                _, f = self._link(a, best[j + 1], fids)
                if f is not None:
                    out.append(self.words[f])
        return out


def load_library(path) -> dict[str, list[list[str]]]:
    """data/library/*.txt を読み、{題名: [文（言葉の列）, ...]} を返す。"""
    from pathlib import Path

    books: dict[str, list[list[str]]] = {}
    for p in sorted(Path(path).glob("*.txt")):
        lines = p.read_text(encoding="utf-8").splitlines()
        title = p.stem
        sents = []
        for l in lines:
            if l.startswith("#"):
                title = l.lstrip("# ").strip() or title
            elif l.strip():
                sents.append(l.split())
        books[title] = sents
    return books
