"""話す野に「言いかけの記憶」を足す（第5版の話す野）。

第3版・第4版の話す野は、次の語を「直前の2語」と「言いたい中身」「聞いた言葉」から決めていた。
2語より前に自分が何を言ったかは見えないので、「どんな ゲーム を 飼っ」のように
少し前の語と噛み合わない語を選んでしまう。

ここでは3つ目の混ぜる層を足し、次の入力を受けさせる。
- 直前の3語（1つ前・2つ前・3つ前）
- 言いかけの記憶：3語より前に言った中身の語。言ってからの語数に応じて少しずつ薄れる
  （膜電位がゆっくり漏れる細胞の、なごり＝トレース）
- 最後に言った中身の語（何語前でも保持する。いま話している「もの」）
- まだ言っていない中身
言いかけの記憶と中身を同じ細胞が受けるので、「ゲームの話をしている途中で、まだ言っていない中身」
の組み合わせに反応する細胞ができる（混合選択性）。学び方は出口のデルタ則だけで、前と同じ。

long=False にすると、3つ目の層は直前の2語と中身だけを受ける（細胞の数を増やしただけの比較用）。
"""
from __future__ import annotations

import numpy as np

from .mimic import BOS, EOS, UNK, Mixer, Readout, Speaker, Vocab, bag

DECAY = 0.8          # 言いかけの記憶が1語ごとに薄れる割合


def said_inputs(said, V: int, n_func: int, gist_ids, gist_w, long=True):
    """3つ目の混ぜる層への入力（細胞の番号と強さ）。said は先頭に BOS 2つを含む言いかけの列。"""
    said = np.asarray(said, np.int64)
    p1, p2 = said[-1], said[-2]
    p3 = said[-3] if len(said) >= 3 else BOS
    ids = [p1, V + p2]
    val = [1.0, 0.6]
    if long:
        ids.append(2 * V + p3)
        val.append(0.5)
        old = said[2:-3] if len(said) > 5 else said[:0]          # 3語より前に言った語
        if len(old):
            age = np.arange(len(old), 0, -1)
            keep = old >= n_func                                   # 中身の語だけ覚えておく
            for w, a in zip(old[keep], age[keep]):
                ids.append(3 * V + w)
                val.append(0.8 * DECAY ** (a - 1))
        body = said[2:]
        c = body[body >= n_func]
        if len(c):
            ids.append(4 * V + c[-1])
            val.append(0.8)
    ids = np.concatenate([np.asarray(ids, np.int64), 5 * V + np.asarray(gist_ids, np.int64)])
    val = np.concatenate([np.asarray(val, np.float32), 0.5 * np.asarray(gist_w, np.float32)])
    return ids, val


class LongSpeaker(Speaker):
    """第3版の話す野（混ぜる層2つ）に、言いかけの記憶を受ける混ぜる層を1つ足したもの。"""

    def __init__(self, base: Speaker, n_c=3000, k_c=120, m=40, seed=101, long=True):
        self.voc, self.V = base.voc, base.V
        self.mix_a, self.mix_b = base.mix_a, base.mix_b          # 第3版と同じつながり
        self.mix_c = Mixer(6 * self.V, n_c, m, k_c, np.random.default_rng(seed))
        self.long = long
        self.n_h = self.mix_a.n_h + self.mix_b.n_h + n_c
        self.read = Readout(self.n_h, self.V)

    def hs(self, said, gist_ids, gist_w, heard):
        i, r = self.h(said[-1], said[-2], gist_ids, gist_w, heard)
        ci, cv = said_inputs(said, self.V, self.voc.n_func, gist_ids, gist_w, self.long)
        c, rc = self.mix_c.code(ci, cv)
        return np.concatenate([i, self.mix_a.n_h + self.mix_b.n_h + c]), np.concatenate([r, rc])

    def save(self, path):
        np.savez(path, W=self.read.W.astype(np.float16), b=self.read.b, long=self.long,
                 n_c=self.mix_c.n_h, k_c=self.mix_c.k)

    @classmethod
    def load(cls, base: Speaker, path, seed=101):
        z = np.load(path)
        sp = cls(base, n_c=int(z["n_c"]), k_c=int(z["k_c"]), seed=seed, long=bool(z["long"]))
        sp.read.W[:] = z["W"]
        sp.read.b[:] = z["b"]
        return sp


def seq_cells(cells, seq):
    """言いかけの文 seq（先頭に BOS 2つ）を聞いて、各位置で次の語の手前に発火している
    語順の細胞・結びつきの細胞を返す（第4版の FlowCells。STDP で育ったもの。ここでは学ばない）。

    返すのは位置 t = 2..len(seq)-1 ごとの (細胞の番号, 強さ)。番号は 0..語順の細胞数 が語順、その後ろが結びつき。
    - 語順の細胞: 直前の2語の並び（2つ前→1つ前）に反応する1個
    - 結びつきの細胞: 「中身の語→つなぎの語」を保持したまま次の中身の語を聞いて発火したもの。
      最後の中身の語のぶんを強く、その前のぶんを弱く残す（何語前でも消えない）
    """
    seq = np.asarray(seq, np.int64)
    body = seq[1:]                                    # FlowCells が聞く形（BOS 1つ＋語）
    n_o, nf = cells.order.n, cells.n_func
    ok = (body[:-1] != UNK) & (body[1:] != UNK)
    pair = np.full(len(body), -1, np.int64)
    j = np.where(ok)[0]
    if len(j):
        pair[j + 1] = cells.order.run(body[j], body[j + 1])
    feats, held, last, prev = [], [], np.zeros(0, np.int64), np.zeros(0, np.int64)
    for q in range(len(body)):
        w = body[q]
        if q > 0:
            if w >= nf:
                if held:
                    prev, last = last, cells.bind.run(np.array(held), np.full(len(held), w))
                    last = last[last >= 0]
            elif body[q - 1] >= nf and w > EOS and pair[q] >= 0:
                held = (held + [pair[q]])[-3:]
        if q == 0:
            continue
        ids = [n_o + last, n_o + prev]
        val = [np.full(len(last), 0.6, np.float32), np.full(len(prev), 0.3, np.float32)]
        if pair[q] >= 0:
            ids.insert(0, np.array([pair[q]]))
            val.insert(0, np.ones(1, np.float32))
        feats.append((np.concatenate(ids).astype(np.int64), np.concatenate(val)))
    return [(np.zeros(0, np.int64), np.zeros(0, np.float32))] + feats


class SeqSpeaker(Speaker):
    """第3版の話す野（混ぜる層2つ）の出口に、第4版の語順の細胞・結びつきの細胞を直接つないだもの。

    語順の細胞は「2つ前→1つ前」の並びにだけ反応する（STDP で育った一致検出器）ので、
    出口が学ぶのは「この並びのあとに来る語」になる＝3語の流れ。結びつきの細胞は少し前の
    「ゲーム を」のような組を何語前でも持っているので、それより前の流れも出口に届く。
    """

    def __init__(self, base: Speaker, cells, bind=True, n_c=0, k_c=120, m=40, seed=101):
        self.voc, self.V = base.voc, base.V
        self.mix_a, self.mix_b = base.mix_a, base.mix_b
        self.cells, self.use_bind = cells, bind
        # n_c > 0 なら、直前の2語と中身を受ける混ぜる層を1つ足す（細胞を増やすだけ。LongSpeaker の long=False と同じ）
        self.mix_c = Mixer(6 * self.V, n_c, m, k_c, np.random.default_rng(seed)) if n_c else None
        self.long = False
        self.n_base = self.mix_a.n_h + self.mix_b.n_h + n_c
        self.n_h = self.n_base + cells.order.n + cells.bind.n
        self.read = Readout(self.n_h, self.V)

    def extra(self, seq):
        f = seq_cells(self.cells, seq)
        if not self.use_bind:
            f = [(i[i < self.cells.order.n], v[i < self.cells.order.n]) for i, v in f]
        return f

    def hs(self, said, gist_ids, gist_w, heard):
        i, r = self.h(said[-1], said[-2], gist_ids, gist_w, heard)
        if self.mix_c is not None:
            c, rc = self.mix_c.code(*said_inputs(said, self.V, self.voc.n_func, gist_ids, gist_w, False))
            i, r = np.concatenate([i, self.mix_a.n_h + self.mix_b.n_h + c]), np.concatenate([r, rc])
        ei, ev = self.extra(said)[-1]
        return np.concatenate([i, self.n_base + ei]), np.concatenate([r, ev])

    def save(self, path):
        used = np.where(np.abs(self.read.W).max(1) > 0)[0]
        np.savez(path, rows=used, W=self.read.W[used].astype(np.float16), b=self.read.b, bind=self.use_bind,
                 n_c=self.mix_c.n_h if self.mix_c is not None else 0)

    @classmethod
    def load(cls, base: Speaker, cells, path):
        z = np.load(path)
        sp = cls(base, cells, bind=bool(z["bind"]), n_c=int(z["n_c"]))
        sp.read.W[z["rows"]] = z["W"]
        sp.read.b[:] = z["b"]
        return sp


__all__ = ["LongSpeaker", "SeqSpeaker", "said_inputs", "seq_cells", "Vocab", "bag"]
