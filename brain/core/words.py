"""言葉を、自分の体の感じ・していること・行き先と結びつける回路（2026-12-22、仮説H19・H20）。

  意味の細胞     空腹・疲れ・さみしさ・退屈（強さと、いちばん目立つもの） ／ 行きたい場所 ／ 今していること
  聞いた言葉     いま聞いたひと言。答え終わるまで作業記憶で鳴り続ける（語順は持たない）
  直前の自分の言葉
      ↓ でたらめな結合（学習しない）
  混ぜる層       「すいた？と聞かれた」かつ「空腹」のような組み合わせに反応する細胞が、偶然いくつもできる
                 （前頭前野の混合選択性。Rigotti ら 2013 の知見を手がかりにした）
      ↓ 学習する結合
  口の細胞（言葉ごと） ＋ 体への指示（誘われたら動く）

教師あり（H19）：先生が正しい返事を示し、「正しい発火 − 自分の発火」の分だけ結合を直す（デルタ則）。
教師なし（H20）：先生はいない。混ぜる層からの結合はもう変えない。変わるのは「言葉 ⇔ していること」の
  語彙の結合だけで、一緒に発火したら強まり（ヘッブ則）、同じ意味のほかの言葉・同じ言葉のほかの意味は弱まる。
  教わった言葉で言い表せないとき、まだ使っていない音の細胞がゆらぎで発火する。それが新しい言葉になる。

計算は M 体まとめて。ニューロンはすべて brain/engine の LIF。
"""

from __future__ import annotations

import numpy as np

from brain.core.body_drive import A, Q, NoisePool
from brain.engine.lif import LIF, LIFParams

END = "。"
TAUGHT = [END, "？", "おはよう", "ありがとう", "どういたしまして", "またね", "元気", "どうしたの",
          "おなか", "すいた", "つかれた", "さみしい", "ひま", "うん", "ううん", "いいよ",
          "何", "してるの", "どこ", "行くの", "ごはん", "食べてる", "食べよう", "ふとん", "寝てる", "寝よう",
          "みんな", "話してる", "話そう"]
MORA = ["ポ", "ミ", "ル", "ナ", "ト", "モ", "リ", "カ", "ニャ", "フ", "ピ", "ラ", "コ", "メ", "ヌ", "チ", "ユ", "ワ"]
N_NEW = 24       # まだ音の決まっていない言葉の細胞
KO = 10          # 言葉1つ（口）のニューロン数
SELF = "＊"      # 自分から話すときの合図
THETA = 0.4      # 欲求がこれより強いと「おなかすいた」などと言ってよい、と先生が決めた境


class Words:
    def __init__(self, M: int, seed: int = 0, n_h: int = 1200, p_in: float = 0.25, sd_in: float = 5.0) -> None:
        r = self.rng = np.random.default_rng(seed + 4000)
        self.M, self.n_h = M, n_h
        # 個体が偶然出せる音は個体に関係なく同じ並び（人の口の形が同じなのと同じ）。どれを使うかは決まっていない
        g = np.random.default_rng(7)
        new: list[str] = []
        while len(new) < N_NEW:
            w = "".join(g.choice(MORA, int(g.integers(2, 4))))
            if w not in new:
                new.append(w)
        self.vocab = TAUGHT + new
        self.ix = {w: i for i, w in enumerate(self.vocab)}
        self.V, self.n_t = len(self.vocab), len(TAUGHT)
        self.n_s = 3 * Q + A + A
        self.n_in = self.n_s + self.V + 1 + self.V
        # 混ぜる層への結合：1個が入力の4分の1をでたらめに受ける。強め・弱めが混ざる
        m = r.random((M, self.n_in, n_h)) < p_in
        self.w_in = (m * r.normal(3.0, sd_in, m.shape)).astype(np.float32)
        self.w_out = np.zeros((M, n_h, self.V + A), np.float32)
        self.h_mean = np.zeros((M, n_h), np.float32)            # 混ぜる層の各細胞の、ふだんの発火
        self.lex = np.zeros((M, self.V, A), np.float32)         # 言葉 ⇔ していること
        pool = NoisePool(r)
        self.H = LIF(M * n_h, LIFParams(noise=0.8), rng=pool)
        self.O = LIF(M * (self.V + A) * KO, LIFParams(noise=1.0), rng=pool)
        self.on = np.ones(M, bool)
        self.coin = False               # 新しい言葉の細胞が、ゆらぎで発火してよいか
        self.lr = 0.4
        self.h_base = 0.0
        self.g_inh, self.o_base, self.g_need = 0.25, 8.0, 1.4

    # ---- 体の状態 → 意味の細胞の発火率（0〜1） ----
    def sense(self, body) -> np.ndarray:
        """欲求は強さそのもの（THETA を境に急に強く発火）、行動と「していること」は体の回路の発火から。"""
        need = 1 / (1 + np.exp(-(body.level - THETA) / 0.05))
        act = np.clip(body.r_act / 45.0, 0, 1)
        do = np.zeros((self.M, A))
        i = np.flatnonzero(body.doing >= 0)
        do[i, body.doing[i]] = 1
        act = np.where(do.any(1, keepdims=True), 0.0, act)     # 着いたら「行きたい」は静まる
        # 1 - need は「足りている」ときに燃える細胞（満腹など）
        # いちばん目立つ欲求：体の回路の中で、欲求の細胞が抑え合った結果の発火率
        top = np.clip(body.r_need / 25.0, 0, 1)
        return np.concatenate([self.g_need * need, self.g_need * (1 - need), 1.4 * top, act, do], axis=1).astype(np.float32)

    def bag(self, texts: list[list[str]]) -> np.ndarray:
        """聞いたひと言 → 鳴り続ける言葉の細胞。最後の1つは「自分から話す」合図"""
        x = np.zeros((self.M, self.V + 1), np.float32)
        for i, t in enumerate(texts):
            for w in t:
                x[i, self.V if w == SELF else self.ix[w]] = 1
        return x

    def _word(self, s, heard, prev, ms: int = 110):
        """1語ぶん（110ms）動かす。戻り値は 混ぜる層の発火数、出力ごとの発火の強さ"""
        M = self.M
        x = np.concatenate([s, heard, prev], axis=1)
        drive = np.matmul(x[:, None, :], self.w_in)[:, 0] + self.h_base
        self.H.reset()
        self.O.reset()
        hs = np.zeros((M, self.n_h), np.float32)
        os = np.zeros((M, self.V + A), np.float32)
        cur = np.zeros((M, self.V + A), np.float32)
        # 語彙からの後押し：今していること（または行きたい場所）を表す、自分たちの言葉の細胞に電流が入る。
        # 教わった言葉は混ぜる層から出るので後押ししない（足すと、教わった受け答えを押しのけてしまう）
        m = np.maximum(s[:, 3 * Q:3 * Q + A], s[:, 3 * Q + A:])
        lex = np.zeros((M, self.V + A), np.float32)
        lex[:, self.n_t: self.V] = np.einsum("mva,ma->mv", self.lex[:, self.n_t:], m) * 10.0
        lex *= (prev.sum(1) == 0)[:, None]                      # 名前は、言い始めの1語として出る
        if self.coin:
            lex[:, self.n_t: self.V] += (prev.sum(1) == 0)[:, None] * (3.0 + 3.0 * self.rng.random((M, N_NEW)))
        # いつもの発火のぶんの電流は、抑制の細胞が打ち消す（ふだんと違うところだけが口に届く）
        usual = np.matmul(self.h_mean[:, None, :] / (ms - 30), self.w_out)[:, 0]
        inh = np.zeros((M, 1), np.float32)
        sup = np.zeros((M, 1), np.float32)                      # 教わった言葉が20Hzより強く発火すると、自分たちの言葉の細胞は抑えられる
        for t in range(ms):
            lex_t = lex.copy()
            lex_t[:, self.n_t: self.V] -= np.clip(3.0 * (sup - 4.0), 0, 30.0)
            h = self.H.step(drive.ravel(), np.repeat(inh, self.n_h, 1).ravel()).reshape(M, -1)
            inh = inh * 0.8 + h.sum(1, keepdims=True) * (self.g_inh * 1200 / self.n_h / 10)
            cur = cur * 0.95 + np.matmul(h[:, None, :].astype(np.float32), self.w_out)[:, 0] - usual
            o = self.O.step(np.repeat(np.clip(cur, -20, 45) + lex_t + self.o_base, KO, axis=1).ravel()).reshape(M, -1, KO).sum(2)
            sup = sup * 0.95 + o[:, 1: self.n_t].sum(1, keepdims=True)
            if t >= 30:
                hs += h
                os += o
        return hs, os / (KO * (ms - 30) / 1000.0)              # 口の細胞の発火率 [Hz]

    # ---- 話す ----
    def say(self, s: np.ndarray, heard: list[list[str]], target: list[list[str]] | None = None,
            act: np.ndarray | None = None, max_words: int = 4, learn: bool = False):
        """聞いたひと言と体の状態から、返事を1語ずつ出す。
        learn のときは target（先生の手本）と act（先生が手を引いて連れて行く行動。なければ-1）で直す。"""
        M = self.M
        bag = self.bag(heard)
        prev = np.zeros((M, self.V), np.float32)
        out: list[list[str]] = [[] for _ in range(M)]
        go = np.zeros((M, A), np.float32)
        live = np.array([bool(h) for h in heard])
        for k in range(max_words):
            hs, rate = self._word(s, bag, prev)
            if k == 0:
                go = np.clip(rate[:, self.V:] / 60.0, 0, 1) * live[:, None]
            words = rate[:, : self.V]
            best = words.argmax(1)
            sure = words.max(1) > 10                            # どの言葉も燃えなければ黙る
            if learn:
                t = np.zeros((M, self.V + A), np.float32)
                use = np.zeros(M, np.float32)
                for i in range(M):
                    if live[i] and k <= len(target[i]):
                        if target[i]:                       # 手本が空＝先生も黙る（どの言葉も発火しないのが正しい）
                            t[i, self.ix[target[i][k] if k < len(target[i]) else END]] = 1
                        use[i] = 1
                        if k == 0 and act is not None and act[i] >= 0:
                            t[i, self.V + act[i]] = 1
                err = t - np.clip(rate / 60.0, 0, 1)
                if k > 0:
                    err[:, self.V:] = 0
                # いつもの発火との差だけを使う（共分散則）。どんな問いでも燃える細胞に学習が引きずられない
                dh = hs - self.h_mean
                self.h_mean += 0.02 * use[:, None] * dh
                x = dh / (np.square(dh).sum(1, keepdims=True) + 1.0)
                self.w_out += self.lr * 40.0 * use[:, None, None] * x[:, :, None] * err[:, None, :]
                nxt = np.array([self.ix[target[i][k]] if live[i] and k < len(target[i]) else 0 for i in range(M)])
            else:
                nxt = np.where(sure, best, 0)
            for i in range(M):
                w = self.vocab[best[i]] if sure[i] else END
                if live[i] and (not out[i] or out[i][-1] != END):
                    out[i].append(w)
            prev = np.zeros((M, self.V), np.float32)
            prev[np.arange(M), nxt] = nxt > 0
            live = live & (nxt > 0)
            if not live.any():
                break
        return [[w for w in o if w != END] for o in out], go

    # ---- 教師なし：言葉と、していることを結ぶ ----
    def associate(self, i: int, word: str, meaning: int, lr: float = 0.25) -> None:
        """個体 i が、word を聞いた（言った）ときに meaning の細胞も燃えていた。"""
        v = self.ix[word]
        L = self.lex[i]
        L[v, meaning] += lr * (1.0 - L[v, meaning])
        o = np.arange(self.V) != v
        L[o, meaning] *= 1 - lr                                 # 同じ意味のほかの言葉
        k = np.arange(A) != meaning
        L[v, k] *= 1 - lr                                       # 同じ言葉のほかの意味

    def understand(self, i: int, words: list[str]) -> np.ndarray:
        """聞いた言葉が、していることの細胞をどれだけ燃やすか"""
        return self.lex[i, [self.ix[w] for w in words]].sum(0) if words else np.zeros(A, np.float32)
