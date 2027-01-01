"""言葉の順番の回路（言語野のごく小さなモデル、仮説 H25）。

考えの舞台が決めるのは「何を言うか」（言葉の集まり）で、並べ方は決めない。そこで、
文を聞いた経験から「この言葉の次には、この言葉（助詞）が来やすい」を STDP で学ぶ
別の LIF の集団を作り、言葉の集まりを文に並べる。

  ・1つの言葉（中身の言葉・助詞・「文の始まり」「文の終わり」）に K 個のニューロン
  ・文を聞くとき：言葉を1つずつ present_ms ずつ燃やす。前の言葉の余韻があるうちに
    次の言葉が燃えると、前→次の結合が強まる（STDP。逆向きは弱まる）
  ・話すとき：「文の始まり」から始めて、いまの言葉の集団を燃やし、学んだ結合で次の
    候補へ電流を流す。まだ言っていない「言いたい言葉」（舞台で燃えていた言葉）には
    intent_mv の電流を足し、もう言った中身の言葉は抑える。いちばん多く発火した言葉を
    次の言葉にする（集団どうしの抑制による勝者総取り）。
並べ方の規則（文法）は書いていない。どの助詞を選ぶかも、学んだ結合と言いたい言葉の
押し合いだけで決まる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.engine.lif import LIF, LIFParams
from brain.engine.projection import Projection

BOS, EOS = "<文の始まり>", "<文の終わり>"
# 機能語（助詞など）。何回使ってもよい言葉。それ以外の言葉は「言いたい言葉」としてだけ文に入る
FUNC = {"が", "を", "に", "で", "と", "は", "の", "も", "て", "から", "とき", "けど", "する", "こと", "だ"}


@dataclass
class LangConfig:
    k: int = 10
    present_ms: int = 25
    gap_ms: int = 15
    drive_mv: float = 40.0
    lr: float = 0.02
    tau_trace: float = 8.0
    col_cap: float = 6.0
    w_seq: float = 3.0         # 学んだ結合の電流の倍率
    listen_ms: int = 25        # 次の言葉の候補が燃えるのを待つ時間
    intent_mv: float = 12.0    # 言いたい言葉への電流
    used_mv: float = 30.0      # もう言った中身の言葉を抑える電流
    g_inh: float = 0.6         # 集団全体の抑制（勝者総取り）
    noise: float = 1.5
    seed: int = 0
    order2: bool = False       # H27：2語前の言葉を覚えておく集団（遅れの回路）からも次の言葉を学ぶ
    beta2: float = 1.0         # 話すとき、2語前からのつながりをどれだけ効かせるか
    classes: int = 0           # H27b：中身の言葉を、前後に来る助詞の似かたで自分で分ける種類の数（0 で使わない）
    backoff: float = 0.02      # 聞いたことのないつながりを、言葉の種類のつながりで補う割合


class LanguageArea:
    def __init__(self, sentences: list[list[str]], extra_words: list[str] = (), cfg: LangConfig | None = None):
        self.cfg = c = cfg or LangConfig()
        toks = {BOS, EOS} | {w for s in sentences for w in s} | set(extra_words)
        self.tokens = sorted(toks)
        self.index = {w: i for i, w in enumerate(self.tokens)}
        self.m = len(self.tokens)
        n = self.m * c.k
        self.of = np.repeat(np.arange(self.m), c.k)
        self.rng = np.random.default_rng(c.seed)
        self.L = LIF(n, LIFParams(noise=c.noise), rng=self.rng)
        same = self.of[:, None] == self.of[None, :]
        self.seq = Projection(n, n, plastic=True, rule="stdp", lr=c.lr, col_cap=c.col_cap,
                              tau_trace=c.tau_trace, mask=(~same).astype(np.float32))
        self.inh = 0.0
        self._di = np.float32(np.exp(-1.0 / 5.0))
        # H27：2語前の言葉を、同じ並びの別の集団 B で持ち続ける（ワーキングメモリの遅れの回路）。
        # 言葉 t が燃えている間、B では言葉 t-2 が燃える。B→言葉の結合をヘブ則で学ぶと、
        # 「2語前がこれなら、次はこれ」が結合に残る。
        if c.order2:
            self.B = LIF(n, LIFParams(noise=c.noise), rng=self.rng)
            self.seq2 = Projection(n, n, plastic=True, rule="hebb", lr=c.lr, col_cap=c.col_cap,
                                   tau_trace=c.tau_trace)
        self.function_words = set()
        self.eps = 1e-6       # どうしてもつながらないときのための、ごく小さな強さ
        self.backoff = c.backoff
        self.word_class: dict[str, int] = {}
        self._P = None

    # ---- 文を聞いて順番を学ぶ ---------------------------------------------------
    def _drive(self, i: int) -> np.ndarray:
        d = np.zeros(self.L.n, dtype=np.float32)
        d[self.of == i] = self.cfg.drive_mv
        return d

    def _step(self, drive, learn: bool = False, drive2=None) -> np.ndarray:
        c = self.cfg
        cur = c.w_seq * self.seq.propagate(self.L.spikes) if not learn else 0.0
        self.L.receive(cur)
        s = self.L.step(drive, self.inh)
        self.inh = self.inh * self._di + c.g_inh * s.sum()
        if learn:
            self.seq.learn(s, s)
            if c.order2 and drive2 is not None:
                b = self.B.step(drive2, 0.0)
                self.seq2.learn(b, s)
        return s

    def hear(self, sentence: list[str]) -> None:
        c = self.cfg
        self.L.reset()
        self.inh = 0.0
        self.seq.x[:] = 0
        self.seq.y[:] = 0
        seq = [BOS] + sentence + [EOS]
        if c.order2:
            self.B.reset()
            self.seq2.x[:] = 0
            self.seq2.y[:] = 0
        for t, w in enumerate(seq):
            d = self._drive(self.index[w])
            d2 = self._drive(self.index[seq[t - 2]]) if (c.order2 and t >= 2) else None
            for _ in range(c.present_ms):
                self._step(d, learn=True, drive2=d2)
            for _ in range(c.gap_ms):
                self._step(0.0, learn=True, drive2=0.0 if d2 is not None else None)

    def learn(self, sentences: list[list[str]], epochs: int = 3) -> None:
        self._P = None
        for _ in range(epochs):
            for i in self.rng.permutation(len(sentences)):
                self.hear(sentences[i])

    def token_weights(self, proj=None) -> np.ndarray:
        """言葉→言葉の結合の強さ（集団どうしの合計）。"""
        W = (proj or self.seq).w
        M = np.zeros((self.m, self.m), dtype=np.float32)
        np.add.at(M, (self.of[:, None].repeat(self.L.n, 1), self.of[None, :].repeat(self.L.n, 0)), W)
        return M

    def _classes(self, M: np.ndarray) -> np.ndarray:
        """言葉の種類。classes が 1 以下なら、機能語と、それ以外の2種類（H25）。
        それ以外は、機能語と文の始まり・終わりは1語ずつ、中身の言葉は、前後に来る機能語の分布が似ている言葉どうしを、競合学習（勝った種類の代表だけが
        その言葉に近づく、勝者総取りのヘブ学習）で classes 個に分ける。文で聞いたことのない言葉は、
        いちばん大きい種類に入れる。"""
        K = self.cfg.classes
        if K <= 1:   # H25 のまま：機能語で1つ、それ以外（中身の言葉と文の始まり・終わり）で1つ
            return np.array([0 if t in self.function_words else 1 for t in self.tokens])
        isf = np.array([t in self.function_words or t in (BOS, EOS) for t in self.tokens])
        fidx = np.flatnonzero(isf)
        cls = np.full(self.m, -1)
        cls[fidx] = np.arange(fidx.size)
        cont = np.flatnonzero(~isf)
        base = fidx.size
        right = M[np.ix_(cont, fidx)]
        left = M[np.ix_(fidx, cont)].T
        X = np.concatenate([right, left], axis=1)
        seen = X.sum(axis=1) > 0
        Xs = X[seen] / np.linalg.norm(X[seen], axis=1, keepdims=True)
        rng = np.random.default_rng(self.cfg.seed + 7)
        Wp = Xs[rng.choice(len(Xs), K, replace=False)].copy()
        for ep in range(50):
            eta = 0.3 * (1 - ep / 50) + 0.02
            for i in rng.permutation(len(Xs)):
                win = int(np.argmax(Wp @ Xs[i]))
                Wp[win] += eta * (Xs[i] - Wp[win])
                Wp[win] /= np.linalg.norm(Wp[win])
        lab = np.argmax(Xs @ Wp.T, axis=1)
        big = np.bincount(lab, minlength=K).argmax()
        out = np.full(cont.size, big)
        out[seen] = lab
        cls[cont] = base + out
        self.word_class = {self.tokens[cont[i]]: int(out[i]) for i in range(cont.size)}
        return cls

    # ---- 言いたい言葉を文に並べる（学んだ結合の強さで道を探す版） --------------------
    def _smooth(self, M: np.ndarray) -> np.ndarray:
        rs = M.sum(axis=1, keepdims=True)
        P = M / np.maximum(rs, 1e-9)
        # 文の中で聞いたことのない言葉は、聞いたことのある中身の言葉の平均の続き方をする（あと押しの近似）
        content = [i for i, w in enumerate(self.tokens) if w not in self.function_words and w not in (BOS, EOS)]
        seen = [i for i in content if rs[i, 0] > 0]
        if seen:
            avg = P[seen].mean(axis=0)
            for i in content:
                if rs[i, 0] <= 0:
                    P[i] = avg
        # 聞いたことのないつながりは、「言葉の種類」のつながりで補う。
        # 例：「は」のあとに「歌う」は聞いたことがなくても、「は」のあとには中身の言葉が来る。
        # 種類は、機能語（助詞など）は1語ずつ、中身の言葉は1つの種類（H25）か、
        # 前後の助詞の似かたで自分で分けた種類（H27b）。
        cls = self._classes(M)
        k = cls.max() + 1
        oh = np.zeros((self.m, k)); oh[np.arange(self.m), cls] = 1.0
        Mc = oh.T @ M @ oh                                   # 種類→種類の結合
        Pc = Mc / np.maximum(Mc.sum(axis=1, keepdims=True), 1e-9)
        uni = M.sum(axis=0) + 1e-3
        u = uni / (oh @ (oh.T @ uni))                        # 種類の中での言葉の出やすさ
        row_cls = P @ oh                                     # いまの言葉の次が、どの種類か（その言葉自身の経験）
        if self.cfg.classes > 1:
            # 次の種類の見込みは、その言葉自身の経験と、その言葉の種類の経験を半分ずつ混ぜる
            row_cls = 0.5 * row_cls + 0.5 * Pc[cls]
        back = row_cls @ oh.T * u[None, :]
        lam = self.backoff
        return (1 - lam) * P + lam * back

    def decode(self, words: list[str], beam: int = 20, max_extra: int = 6) -> list[str]:
        """言いたい言葉を全部1回ずつ通り、文の始まりから終わりまで、学んだ結合の強さの
        積がいちばん大きい並べ方を探す（ビーム探索）。中身の言葉は言いたいものだけ使い、
        助詞などの機能語は何回でも使ってよい。

        スパイクで1語ずつ勝者を決める say() は、ゆらぎで道をそれやすかった（E15 の予備実行）。
        ここでは、勝者総取りが平均としてとる「いちばん強い結合の先」を、結合の表から計算する。
        """
        if getattr(self, "_P", None) is None:
            self._P = self._smooth(self.token_weights().astype(np.float64))
            if self.cfg.order2:
                self._P2 = self._smooth(self.token_weights(self.seq2).astype(np.float64))
        P = self._P
        P2 = self._P2 if self.cfg.order2 else None
        b2 = self.cfg.beta2
        want = [w for w in dict.fromkeys(words) if w in self.index]
        W = {self.index[w] for w in want}
        F = [self.index[w] for w in self.function_words if w in self.index]
        eos, bos = self.index[EOS], self.index[BOS]
        eps = self.eps
        hin = {j: float(np.log(P[:, j].max() + eps)) for j in W}
        beams = [(0.0, [bos], frozenset())]
        done = []
        for _ in range(len(want) + max_extra + 1):
            nxt = []
            for lp, path, got in beams:
                cur = path[-1]
                cand = [j for j in W if j not in got] + F
                if got == W:
                    cand = cand + [eos]
                for j in cand:
                    if j == cur:
                        continue
                    p = P[cur, j] + (eps if j in W else 0.0)
                    if p <= 0:
                        continue
                    add = np.log(p)
                    if P2 is not None and len(path) >= 2:
                        add += b2 * np.log(P2[path[-2], j] + eps)
                    item = (lp + add, path + [j], got | ({j} & W))
                    (done if j == eos else nxt).append(item)
            if not nxt:
                break
            # まだ置いていない言いたい言葉の分だけ、その言葉に入るいちばん強いつながりで見積もって比べる
            # （置きにくい言葉を後回しにした道ばかり残って、文が終わらなくなるのを防ぐ）
            beams = sorted(nxt, key=lambda x: -(x[0] + sum(hin[j] for j in W - x[2])))[:beam]
        if not done:
            return want
        best = max(done, key=lambda x: x[0])
        return [self.tokens[j] for j in best[1][1:-1]]

    # ---- 言いたい言葉を文に並べる（スパイクの勝者総取りの版） --------------------------
    def say(self, words: list[str], max_len: int = 12) -> list[str]:
        c = self.cfg
        want = [w for w in words if w in self.index]
        left = set(want)
        used: set[str] = set()
        out: list[str] = []
        cur = self.index[BOS]
        self.L.reset()
        self.inh = 0.0
        for _ in range(max_len):
            bias = np.zeros(self.L.n, dtype=np.float32)
            for w in left:
                bias[self.of == self.index[w]] += c.intent_mv
            for w in used:
                bias[self.of == self.index[w]] -= c.used_mv
            bias[self.of == cur] -= c.used_mv     # 同じ言葉をくり返さない
            if left:
                bias[self.of == self.index[EOS]] -= c.used_mv   # 言いたいことが残っていれば終わらない
            d = self._drive(cur)
            for _ in range(c.present_ms):
                self._step(d)
            cnt = np.zeros(self.m)
            for _ in range(c.listen_ms):
                s = self._step(bias)
                if s.any():
                    cnt += np.bincount(self.of[s], minlength=self.m)
            cnt[cur] = 0
            if cnt.max() <= 0:
                break
            nxt = int(np.argmax(cnt))
            w = self.tokens[nxt]
            if w == EOS:
                break
            out.append(w)
            if w in left:
                left.discard(w)
                used.add(w)
            elif w not in self.function_words:
                used.add(w)
            cur = nxt
        return out


    # ---- H28：並べ方をスパイクの回路だけで決める版 ------------------------------------
    def speak(self, words: list[str], max_len: int = 14, intent_mv: float | None = None,
              used_mv: float = 200.0, w_gain: float = 100.0, listen_ms: int = 30, noise: float | None = None,
              other_mv: float = 200.0,
              rng_seed: int | None = None) -> list[str]:
        """言いたい言葉を、スパイクの勝者総取りだけで文に並べる（H28）。

          ・いまの言葉の集団（と、H27 なら2語前の言葉を覚えている集団 B）を燃やし、学んだ結合で
            次の候補の集団に電流を流す。結合は、前のニューロンごとに出ていく合計をそろえてある
            （シナプスの大きさのそろえ直し。よく聞いた言葉ほど強く押す、の偏りを消す）
          ・まだ言っていない言いたい言葉には intent_mv、もう言った中身の言葉と、いまの言葉には
            -used_mv の電流。言いたい言葉が残っている間は「文の終わり」にも -used_mv
          ・言いたい言葉でない中身の言葉には -other_mv（舞台で燃えていない言葉は口に出さない）
          ・listen_ms の間にいちばん多く発火した集団を次の言葉にする。どれも発火しなければ、もう少し待つ
        式で道を探す decode() と違い、先の見込みは計算しない（1語ずつ、その場の押し合いで決める）。
        """
        c = self.cfg
        intent_mv = c.intent_mv if intent_mv is None else intent_mv
        if not hasattr(self, "_Wn"):
            def norm(W):
                out = W.sum(axis=1, keepdims=True)
                return (W / np.maximum(out, 1e-9)).astype(np.float32)
            self._Wn = norm(self.seq.w)
            self._Wn2 = norm(self.seq2.w) if c.order2 else None
        old_noise = self.L.p.noise
        if noise is not None:
            self.L.p.noise = noise
        if rng_seed is not None:
            self.L.rng = np.random.default_rng(rng_seed)
        want = [w for w in dict.fromkeys(words) if w in self.index]
        left = set(want)
        used: set[str] = set()
        out: list[str] = []
        self.last_confidence = getattr(self, "last_confidence", [])
        cur, prev = self.index[BOS], None
        k = c.k
        other = np.zeros(self.L.n, dtype=np.float32)
        for i, t in enumerate(self.tokens):
            if t not in self.function_words and t not in (BOS, EOS) and t not in left:
                other[self.of == i] = -other_mv
        for _ in range(max_len):
            bias = other.copy()
            for w in left:
                bias[self.of == self.index[w]] += intent_mv
            for w in used:
                bias[self.of == self.index[w]] -= used_mv
            bias[self.of == cur] -= used_mv
            if left:
                bias[self.of == self.index[EOS]] -= used_mv
            else:
                bias[self.of == self.index[EOS]] += intent_mv   # 言いたいことを言い終えたら、終わりたい
            src = np.zeros(self.L.n, dtype=np.float32)
            src[self.of == cur] = 1.0
            syn = w_gain * (src @ self._Wn) / k
            if self._Wn2 is not None and prev is not None:
                src2 = np.zeros(self.L.n, dtype=np.float32)
                src2[self.of == prev] = 1.0
                syn = syn + c.beta2 * w_gain * (src2 @ self._Wn2) / k
            self.L.reset()
            self.inh = 0.0
            cnt = np.zeros(self.m)
            for t in range(listen_ms * 3):
                if t >= listen_ms and cnt.max() > 0:
                    break
                self.L.receive(syn)
                sp = self.L.step(bias, self.inh)
                self.inh = self.inh * self._di + c.g_inh * sp.sum()
                if sp.any():
                    cnt += np.bincount(self.of[sp], minlength=self.m)
                    cnt[cur] = 0
            if cnt.max() <= 0:
                break
            nxt = int(np.argmax(cnt))
            tot = cnt.sum()
            self.last_confidence.append(float(cnt[nxt] / tot) if tot > 0 else 0.0)
            w = self.tokens[nxt]
            if w == EOS:
                break
            out.append(w)
            if w in left:
                left.discard(w)
                used.add(w)
            elif w not in self.function_words:
                used.add(w)
            prev, cur = cur, nxt
        self.L.p.noise = old_noise
        self.last_left = list(left)
        return out

    def speak_best(self, words: list[str], tries: int = 8, noise: float = 1.0, **kw) -> list[str]:
        """心の中で何回か言ってみて（ゆらぎで少しずつ違う文になる）、いちばん迷わずに言えた文を選ぶ。
        迷いのなさは、それぞれの言葉を選んだとき、勝った集団の発火が全体の発火に占めた割合の平均
        （回路が自分で測れる量で、結合の表は見ていない）。言いたい言葉が残った文は選ばない。"""
        best, bs = None, -1.0
        for t in range(tries):
            self.last_confidence = []
            g = self.speak(words, noise=noise, rng_seed=1000 + t, **kw)
            conf = float(np.mean(self.last_confidence)) if self.last_confidence else 0.0
            if self.last_left:
                conf -= 1.0
            if conf > bs:
                best, bs = g, conf
        return best


def make_language(extra_words=(), seed: int = 0, path=None) -> LanguageArea:
    """data/sentences.txt の文を3周聞いて、言葉の順番を学んだ回路を作る（数十秒）。2語前の言葉を覚える集団（H27）も使う。"""
    from pathlib import Path
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "data" / "sentences.txt"
    sents = [l.split() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    la = LanguageArea(sents, extra_words=list(extra_words), cfg=LangConfig(seed=seed, order2=True))
    la.function_words = set(FUNC)
    la.learn(sents, 3)
    return la
