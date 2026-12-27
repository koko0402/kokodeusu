"""第3版・1段目：手本の会話を真似して、重みだけで日常会話を覚える脳。

人が書いた返事の型・枠・質問文・仲間分けはひとつもない。
あるのは次の3つの回路と、実際の人どうしの雑談を読んで重みを変える学習だけ。

    予想野（Predictor）   いま聞いた言葉と直前の自分の言葉から
                          「次にどんな言葉が来るか」を予想する。
                          相手が何を言いたいかは、ここが似た流れを自分でまとめて表す。
    記憶（Episodes）      読んだ会話の場面を、そのときの予想野の発火の形と一緒にしまう。
                          似た発火が起きると、そのとき人が返した言葉の中身を思い出す。
    話す野（Speaker）     言いたい中身（予想や思い出した中身）と、いま言った直前の
                          2語から、次の1語を選ぶ。1語ずつつなげて文にする。

どの回路も同じ作りをしている。
    入力の細胞 → ランダムにつながった「混ぜる層」（LIF の発火率＋全体抑制で
    一部だけ発火）→ 出口の細胞。出口への重みだけを、手本とのずれ（デルタ則）で変える。
出口の細胞どうしは互いに抑え合い（割り算の正規化）、合計が1になる。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PAD, UNK, BOS, EOS = 0, 1, 2, 3


def lif_rate(i: np.ndarray, th: float = 15.0, tau: float = 10.0, t_ref: float = 2.0) -> np.ndarray:
    """LIF ニューロンの入力電流→発火率 [Hz]（f-I 曲線, 解析解）。"""
    out = np.zeros_like(i)
    on = i > th
    out[on] = 1000.0 / (t_ref + tau * np.log(i[on] / (i[on] - th)))
    return out


class Mixer:
    """混ぜる層。入力の細胞1つが、混ぜる層の m 個の細胞へランダムにつながる。

    全体抑制で上位 k 個だけが発火し、発火率は LIF の f-I 曲線で決まる。
    2つ以上の入力を同時に受けた細胞ほど勝ちやすいので、組み合わせ（文脈×直前の語など）
    に反応する細胞が自然にできる（混合選択性, Rigotti 2013）。
    """

    def __init__(self, n_in: int, n_h: int, m: int, k: int, rng: np.random.Generator):
        self.n_in, self.n_h, self.m, self.k = n_in, n_h, m, k
        self.post = rng.integers(0, n_h, size=(n_in, m)).astype(np.int32)
        self.w = rng.lognormal(0.0, 0.5, size=(n_in, m)).astype(np.float32)

    def code(self, ids: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """発火した細胞の番号と発火率（0〜1 に直したもの）。"""
        if len(ids) == 0:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        cur = np.bincount(self.post[ids].ravel(),
                          weights=(self.w[ids] * vals[:, None]).ravel(), minlength=self.n_h)
        top = np.argpartition(cur, -self.k - 1)[-self.k - 1:]
        th = cur[top].min()                       # 全体抑制の強さ＝k+1 番目の電流
        top = top[cur[top] > th]
        if len(top) == 0:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        drive = 15.0 + 30.0 * (cur[top] - th) / (cur[top].max() - th + 1e-9)
        r = lif_rate(drive.astype(np.float32)) / 200.0
        return top.astype(np.int32), r.astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Readout:
    """混ぜる層 → 出口の細胞。デルタ則（手本 − 自分の出力）× 入力の発火率で重みを変える。

    混ぜる層は4%ほどしか発火しないので、発火した細胞の行だけ計算する。
    torch があれば行列の掛け算だけ借りて速くする（中身は同じデルタ則）。
    """

    def __init__(self, n_h: int, n_out: int):
        self.W = np.zeros((n_h, n_out), np.float32)
        self.b = np.zeros(n_out, np.float32)
        try:
            import torch
            torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
            self._t = torch
            self._W = torch.from_numpy(self.W)
            self._b = torch.from_numpy(self.b)
        except Exception:      # torch がなければ numpy だけで同じことをする
            self._t = None

    def out1(self, idx: np.ndarray, val: np.ndarray) -> np.ndarray:
        return softmax(val @ self.W[idx] + self.b)

    def learn(self, batch: list[tuple[np.ndarray, np.ndarray]], target: np.ndarray, lr: float) -> float:
        """batch: 各例の (発火した細胞, 発火率)。target: 各例の手本（合計1）。"""
        B = len(batch)
        if self._t is None:
            loss = 0.0
            for (i, v), t in zip(batch, target):
                p = self.out1(i, v)
                err = t - p
                self.W[i] += (lr / B) * np.outer(v, err)
                self.b += (lr / B) * 0.1 * err
                loss -= float((t * np.log(p + 1e-9)).sum())
            return loss / B
        T = self._t
        rows = np.concatenate([np.full(len(i), b) for b, (i, v) in enumerate(batch)])
        cols = np.concatenate([i for i, v in batch])
        vals = np.concatenate([v for i, v in batch])
        with T.sparse.check_sparse_tensor_invariants(False):
            Hs = T.sparse_coo_tensor(T.from_numpy(np.stack([rows, cols]).astype(np.int64)),
                                     T.from_numpy(vals.astype(np.float32)), (B, self.W.shape[0])).coalesce()
            p = T.softmax(Hs.to_sparse_csr() @ self._W + self._b, dim=1)
            tg = T.from_numpy(target.astype(np.float32))
            err = tg - p
            self._W.add_(Hs.t().coalesce().to_sparse_csr() @ err, alpha=lr / B)
        self._b.add_(err.sum(0), alpha=lr * 0.1 / B)
        return float(-(tg * T.log(p + 1e-9)).sum(1).mean())


@dataclass
class Vocab:
    words: list[str]
    n_func: int = 120            # よく出る上位の語（助詞・です等）。中身の予想からは外す
    index: dict = field(default_factory=dict)

    def __post_init__(self):
        self.index = {w: i for i, w in enumerate(self.words)}

    @property
    def n(self) -> int:
        return len(self.words)

    def content(self, ids: np.ndarray) -> np.ndarray:
        """中身の語（よく出る上位 n_func 語と記号を除いたもの）だけ取り出す。頻度だけで決める。"""
        ids = np.asarray(ids)
        return np.unique(ids[ids >= self.n_func])


def bag(ids: np.ndarray, n: int, w: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    ids = ids[ids > EOS]
    if len(ids) == 0:
        return ids, np.zeros(0, np.float32)
    return ids, np.full(len(ids), w / np.sqrt(len(ids)), np.float32)


class Predictor:
    """予想野：聞いた言葉＋直前の自分の言葉＋その前の相手の言葉 → 次に来そうな中身の語。"""

    def __init__(self, voc: Vocab, rng, n_h=6000, m=48, k=240):
        self.voc = voc
        self.V = voc.n
        self.mix = Mixer(3 * self.V, n_h, m, k, rng)
        self.read = Readout(n_h, self.V)

    def inputs(self, heard, mine, before) -> tuple[np.ndarray, np.ndarray]:
        parts = []
        for g, (u, w) in enumerate(((heard, 1.0), (mine, 0.55), (before, 0.35))):
            if u is None:
                continue
            i, v = bag(u, self.V, w)
            parts.append((i + g * self.V, v))
        if not parts:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    def code(self, heard, mine=None, before=None):
        return self.mix.code(*self.inputs(heard, mine, before))

    def predict(self, heard, mine=None, before=None) -> np.ndarray:
        a, r = self.code(heard, mine, before)
        p = self.read.out1(a, r)
        p[: self.voc.n_func] = 0
        return p / (p.sum() + 1e-12)


class Episodes:
    """記憶：場面ごとの予想野の発火の形（どの細胞が発火したか）と、そのとき人が返した発言。

    思い出すときは、いまの発火の形と重なりが大きい場面から順に取り出す
    （海馬のパターン補完のように、手がかりの一部から全体を呼び出す）。
    育ったあとに新しく覚えた場面は別の棚に足していく（索引を作り直さない）。
    """

    def __init__(self, n_h: int):
        self.n_h = n_h
        self.cells: list[np.ndarray] = []
        self.reply: list[int] = []
        self._n_indexed = 0

    def store(self, active: np.ndarray, reply_id: int) -> None:
        self.cells.append(active.astype(np.int32))
        self.reply.append(reply_id)

    def build(self) -> None:
        n = len(self.cells)
        lens = np.array([len(c) for c in self.cells])
        flat = np.concatenate(self.cells) if n else np.zeros(0, np.int32)
        owner = np.repeat(np.arange(n, dtype=np.int32), lens)
        order = np.argsort(flat, kind="stable")
        self._flat_owner = owner[order]
        self._start = np.searchsorted(flat[order], np.arange(self.n_h + 1))
        self._len = lens
        self._n_indexed = n

    def recall(self, active: np.ndarray, top: int = 20, exclude: set | None = None):
        if self._n_indexed == 0 and self.cells:
            self.build()
        if len(self.cells) == 0 or len(active) == 0:
            return []
        segs = [self._flat_owner[self._start[c]:self._start[c + 1]] for c in active]
        hits = np.bincount(np.concatenate(segs), minlength=self._n_indexed).astype(np.float32)
        sim = hits / np.sqrt(self._len * len(active) + 1e-9)
        extra = self.cells[self._n_indexed:]
        if extra:
            act = set(active.tolist())
            es = np.array([len(act.intersection(c.tolist())) / np.sqrt(len(c) * len(active) + 1e-9)
                           for c in extra], np.float32)
            sim = np.concatenate([sim, es])
        m = min(len(sim), top * 3)
        best = np.argpartition(sim, -m)[-m:]
        best = best[np.argsort(-sim[best])]
        out, seen = [], set()
        for e in best:
            rid = int(self.reply[e])
            if rid in seen or (exclude and rid in exclude):
                continue
            seen.add(rid)
            out.append((rid, float(sim[e])))
            if len(out) >= top:
                break
        return out


class Speaker:
    """話す野：言いたい中身＋聞いた言葉＋直前の2語 → 次の1語。

    混ぜる層を2つ持つ。ひとつは直前の2語だけを受ける（語のつながり）、
    もうひとつは全部を受ける（中身と語順の組み合わせ）。
    """

    def __init__(self, voc: Vocab, rng, n_a=2000, k_a=80, n_b=5000, k_b=200, m=40):
        self.voc = voc
        V = voc.n
        self.V = V
        self.mix_a = Mixer(2 * V, n_a, m, k_a, rng)
        self.mix_b = Mixer(4 * V, n_b, m, k_b, rng)
        self.n_h = n_a + n_b
        self.read = Readout(self.n_h, V)

    def _inputs(self, p1, p2, gist_ids, gist_w, heard):
        ia = np.array([p1, self.V + p2], np.int64)
        va = np.array([1.0, 0.6], np.float32)
        hi, hv = bag(heard, self.V, 0.5)
        ib = np.concatenate([ia, 2 * self.V + gist_ids, 3 * self.V + hi])
        vb = np.concatenate([va, gist_w, hv]).astype(np.float32)
        return (ia, va), (ib, vb)

    def h(self, p1, p2, gist_ids, gist_w, heard) -> tuple[np.ndarray, np.ndarray]:
        (ia, va), (ib, vb) = self._inputs(p1, p2, gist_ids, gist_w, heard)
        a, ra = self.mix_a.code(ia, va)
        b, rb = self.mix_b.code(ib, vb)
        return np.concatenate([a, self.mix_a.n_h + b]), np.concatenate([ra, rb])

    def hs(self, said, gist_ids, gist_w, heard):
        """ここまで言った語の列（先頭に BOS 2つ）から次の語の手前の発火を作る。この話す野は直前の2語だけを使う。"""
        return self.h(said[-1], said[-2], gist_ids, gist_w, heard)

    def steps(self, sent: np.ndarray, gist_ids, gist_w, heard):
        """1文を読んで、各語の手前の発火（入力）と次の語（手本）を並べる。"""
        seq = np.concatenate([[BOS, BOS], np.asarray(sent, np.int64), [EOS]])
        H = [self.hs(seq[:t], gist_ids, gist_w, heard) for t in range(2, len(seq))]
        return H, seq[2:]

    def logprob(self, sent, gist_ids, gist_w, heard) -> float:
        H, y = self.steps(sent, gist_ids, gist_w, heard)
        return float(np.mean([np.log(self.read.out1(i, v)[t] + 1e-9) for (i, v), t in zip(H, y)]))

    def say(self, gist_ids, gist_w, heard, rng, temp=0.7, max_len=30, ban=(),
            gain=None) -> list[int]:
        """1語ずつ言う。言い終えた中身は入力から外れ（使い終わった考えは消える）、
        一度言った語の細胞は疲れて、すぐには同じ語を選びにくくなる（発火順応）。
        gain: 機嫌による、出口の細胞ごとの発火しやすさの倍率（mood.py）。"""
        out = [BOS, BOS]
        gi = np.asarray(gist_ids, np.int64)
        gw = np.asarray(gist_w, np.float32).copy()
        tired = np.ones(self.V, np.float32)
        for _ in range(max_len):
            p = self.read.out1(*self.hs(out, gi, gw, heard))
            p[UNK] = 0
            p[BOS] = 0
            p *= tired
            if gain is not None:
                p *= gain
            for b in ban:
                p[b] *= 0.2
            p = p ** (1.0 / temp)
            p /= p.sum()
            w = int(rng.choice(len(p), p=p))
            if w == EOS:
                break
            out.append(w)
            tired[w] *= 0.05 if w >= self.voc.n_func else 0.6
            gw[gi == w] = 0.0
        return out[2:]


class Listener:
    """耳：自分や相手の文を聞いて、各語が前後の語と自然につながるかを感じる。

    話す野とは別の細胞・別のつながりで、ある語の「前の2語と後ろの1語」からその語を当てる。
    話す野は前から1語ずつ選ぶので、「猫 飼っ まし た」の「まし」が後ろの「た」と
    合わないことに気づけない。耳は前後の両方を聞くので気づける。
    どれだけ不自然かは「その語のふだんの出やすさ」で割って測る（珍しい語というだけでは減点しない）。
    """

    def __init__(self, voc: Vocab, rng, n_h=3500, k=140, m=40):
        self.voc = voc
        self.V = voc.n
        self.mix = Mixer(3 * self.V, n_h, m, k, rng)
        self.read = Readout(n_h, self.V)
        self.log_freq = np.full(self.V, -np.log(self.V), np.float32)

    def h(self, p1, p2, n1):
        return self.mix.code(np.array([p1, self.V + p2, 2 * self.V + n1], np.int64),
                             np.array([1.0, 0.6, 1.0], np.float32))

    def steps(self, sent):
        seq = np.concatenate([[BOS, BOS], np.asarray(sent, np.int64), [EOS]])
        H = [self.h(seq[t - 1], seq[t - 2], seq[t + 1]) for t in range(2, len(seq) - 1)]
        return H, seq[2:len(seq) - 1]

    def hear(self, sent) -> np.ndarray:
        """各語の自然さ（前後から見た確からしさ ÷ ふだんの出やすさ, 対数）。"""
        H, y = self.steps(sent)
        return np.array([np.log(self.read.out1(i, v)[t] + 1e-9) - self.log_freq[t]
                         for (i, v), t in zip(H, y)])

    def judge(self, sent) -> float:
        """文全体の自然さ。いちばん不自然な所を重く見る（崩れは1か所で起きるため）。"""
        lp = self.hear(sent)
        if len(lp) == 0:
            return -10.0
        return float(0.5 * lp.mean() + 0.5 * lp.min())


def gist_from(p: np.ndarray, n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """予想の上位 n 語を「言いたい中身」にする（強さは予想の大きさに比例）。"""
    top = np.argsort(-p)[:n]
    w = p[top] / (p[top].max() + 1e-12)
    keep = w > 0.15
    top, w = top[keep], w[keep]
    return top.astype(np.int64), (w / np.sqrt(max(1, len(w)))).astype(np.float32)


class MimicBrain:
    """1段目の脳。予想野・記憶・話す野をつないで返事をする。

    返事の選び方も人が決めた型ではなく、脳の中の量だけで決める。
        候補 = 話す野が新しく組み立てた文 ＋ 記憶から思い出した、人が言った文
        点数 = 予想野の予想とどれだけ合うか ＋ 話す野にとって言いやすいか
    """

    def __init__(self, voc: Vocab, seed: int = 0):
        rng = np.random.default_rng(seed)       # 混ぜる層のつながり方はこの番号で決まる
        self.seed = seed
        self.voc = voc
        self.pred = Predictor(voc, rng)
        self.mem = Episodes(self.pred.mix.n_h)
        self.speak = Speaker(voc, rng)
        self.utts: list[np.ndarray] = []      # 記憶にある発言（人が言ったもの）
        self.prior: np.ndarray | None = None  # 予想野のいつもの出力（慣れ）
        self.ear: Listener | None = None      # 自分の文を聞いて確かめる耳（あとから育てる）
        self.ear_floor = -6.0                 # 人の文の自然さの下位1/4（長さ別）。これより下は言い直す
        self.ear_bins = np.array([0, 3, 6, 9, 13, 20, 999])
        self.ear_floors = np.full(6, -6.0)
        self.w_ear = 1.0
        self.retries = 2

    # ---- 返事 -------------------------------------------------------------
    def candidates(self, heard, mine=None, before=None, rng=None, n_gen=6, n_rec=10, use_mem=True,
                   use_gen=True):
        rng = rng or np.random.default_rng()
        p = self.expect(heard, mine, before)
        a, _ = self.pred.code(heard, mine, before)
        gi, gw = gist_from(p)
        cands = []
        rec = self.mem.recall(a, top=n_rec) if use_mem and self.mem.cells else []
        if use_gen:
            gists = [(gi, gw)] * (n_gen // 2)
            for rid, _ in rec[: n_gen - len(gists)]:
                gists.append(bag(self.voc.content(self.utts[rid]), self.voc.n))
            for g_i, g_w in gists:
                s = self.speak.say(g_i, g_w, heard, rng)
                if s:
                    cands.append(("組み立て", np.array(s, np.int64)))
        hs = np.asarray(heard).tolist()
        for rid, _ in rec:
            if self.utts[rid].tolist() != hs:          # 聞いたままのオウム返しはしない
                cands.append(("思い出し", self.utts[rid]))
        return p, (gi, gw), cands

    # 点数の重み（手本の会話の一部で「人の本当の返事を選べるか」が最大になるよう決める）
    w_fit, w_ease, w_gain = 1.0, 0.3, 1.0
    prime = 0.3     # 聞いたばかりの言葉が頭に残り、次もその話が来ると予想する強さ

    def expect(self, heard, mine=None, before=None) -> np.ndarray:
        """次に来る中身の予想。予想野の出力に、聞いたばかりの言葉の名残（作業記憶）を混ぜる。"""
        p = self.pred.predict(heard, mine, before)
        c = self.voc.content(heard)
        if self.prime > 0 and len(c):
            q = np.zeros_like(p)
            q[c] = 1.0 / len(c)
            p = (1 - self.prime) * p + self.prime * q
        return p

    def fit(self, p, sent) -> float:
        """予想とどれだけ合うか。いつもよく出る語（慣れた予想）で割るので、
        「そうですね」のようにどこでも言える返事ほど点が低くなる（予想外れの逆＝情報量）。"""
        c = self.voc.content(sent)
        if len(c) == 0:
            return 0.0
        prior = self.prior if self.prior is not None else np.full(self.voc.n, 1.0 / self.voc.n)
        g = np.log((p[c] + 1e-5) / (prior[c] + 1e-5))
        return float(np.clip(g, -2, None).sum() / np.sqrt(len(c)))

    def score(self, p, gist, heard, sent, parts=False):
        f = self.fit(p, sent)
        ease = self.speak.logprob(sent, gist[0], gist[1], heard)
        plain = self.speak.logprob(sent, np.zeros(0, np.int64), np.zeros(0, np.float32), heard)
        gain = ease - plain          # 言いたい中身があるから言いやすくなった分
        s = self.w_fit * f + self.w_ease * ease + self.w_gain * gain
        return (s, f, ease, gain) if parts else s

    def reply(self, heard, mine=None, before=None, rng=None, use_ear=True, info=None, **kw):
        """返事を選ぶ。耳があれば、言う前に候補を自分で聞いて確かめる。

        組み立てた文が耳にとって不自然（人の文の下位1割より下）なら捨てて組み立て直す
        （言い直し）。何度やってもだめなら、思い出した人の文から選ぶ。
        """
        rng = rng or np.random.default_rng()
        ear = self.ear if use_ear else None
        p, gist, cands = self.candidates(heard, mine, before, rng, **kw)
        dropped = 0
        if ear is not None:
            kept = []
            for k, s in cands:
                j = ear.judge(s)
                if k == "組み立て" and j < self.floor_for(s):
                    dropped += 1
                    continue
                kept.append((k, s, j))
            for _ in range(self.retries):
                if any(k == "組み立て" for k, _, _ in kept) or kw.get("use_gen") is False:
                    break
                for _ in range(3):
                    s = np.array(self.speak.say(gist[0], gist[1], heard, rng), np.int64)
                    if len(s) == 0:
                        continue
                    j = ear.judge(s)
                    if j >= self.floor_for(s):
                        kept.append(("言い直し", s, j))
                    else:
                        dropped += 1
            cands3 = kept
        else:
            cands3 = [(k, s, 0.0) for k, s in cands]
        if info is not None:
            info["捨てた"] = dropped
        if not cands3:
            return [], "なし", 0.0
        sc = [self.score(p, gist, heard, s) + (self.w_ear * (j - self.floor_for(s)) if ear is not None else 0.0)
              for _, s, j in cands3]
        k = int(np.argmax(sc))
        return list(cands3[k][1]), cands3[k][0], sc[k]

    def floor_for(self, sent) -> float:
        """同じくらいの長さの人の文と比べた目安（長い文ほど不自然な所が1つは混じりやすいため）。"""
        i = int(np.searchsorted(self.ear_bins, len(sent), side="left")) - 1
        return float(self.ear_floors[min(max(i, 0), len(self.ear_floors) - 1)])

    def load_ear(self, path) -> None:
        z = np.load(path)
        ear = Listener(self.voc, np.random.default_rng(int(z["seed"])))
        ear.read.W[:] = z["W"]
        ear.read.b[:] = z["b"]
        ear.log_freq[:] = z["log_freq"]
        self.ear = ear
        self.ear_bins = z["bins"]
        self.ear_floors = z["floors"]

    def tokens(self, text: str) -> np.ndarray:
        return np.array([self.voc.index.get(w, UNK) for w in _tagger()(text)], np.int64)

    def text(self, ids) -> str:
        return "".join(self.voc.words[i] for i in ids if i > EOS)

    # ---- 保存 -------------------------------------------------------------
    def save(self, path) -> None:
        lens = np.array([len(c) for c in self.mem.cells])
        np.savez(path, seed=self.seed, words=np.array(self.voc.words), pW=self.pred.read.W.astype(np.float16),
                 pb=self.pred.read.b, sW=self.speak.read.W.astype(np.float16), sb=self.speak.read.b,
                 mem_cells=np.concatenate(self.mem.cells) if self.mem.cells else np.zeros(0, np.int32),
                 mem_lens=lens, mem_reply=np.array(self.mem.reply),
                 utt_flat=np.concatenate(self.utts).astype(np.int16) if self.utts else np.zeros(0, np.int16),
                 utt_lens=np.array([len(u) for u in self.utts]),
                 prior=self.prior if self.prior is not None else np.zeros(0, np.float32),
                 w=np.array([self.w_fit, self.w_ease, self.w_gain, self.prime]))

    @classmethod
    def load(cls, path) -> "MimicBrain":
        z = np.load(path)
        seed = int(z["seed"]) if "seed" in z else 0   # 育てたときと同じつながり方で作り直す
        b = cls(Vocab([str(w) for w in z["words"]]), seed)
        b.pred.read.W[:] = z["pW"]
        b.pred.read.b[:] = z["pb"]
        b.speak.read.W[:] = z["sW"]
        b.speak.read.b[:] = z["sb"]
        b.mem.cells = np.split(z["mem_cells"], np.cumsum(z["mem_lens"])[:-1]) if len(z["mem_lens"]) else []
        b.mem.reply = list(z["mem_reply"])
        b.utts = np.split(z["utt_flat"].astype(np.int64), np.cumsum(z["utt_lens"])[:-1])
        if "prior" in z and len(z["prior"]):
            b.prior = z["prior"]
        if "w" in z:
            b.w_fit, b.w_ease, b.w_gain, b.prime = (float(x) for x in z["w"])
        return b


_TG = None


def _tagger():
    global _TG
    if _TG is None:
        import fugashi
        tg = fugashi.Tagger()
        _TG = lambda s: [w.surface for w in tg(s)]  # noqa: E731
    return _TG
