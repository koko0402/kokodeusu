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
        self.function_words = set()
        self.eps = 1e-6       # どうしてもつながらないときのための、ごく小さな強さ
        self.backoff = 0.02   # 聞いたことのないつながりを、言葉の種類のつながりで補う割合
        self._P = None

    # ---- 文を聞いて順番を学ぶ ---------------------------------------------------
    def _drive(self, i: int) -> np.ndarray:
        d = np.zeros(self.L.n, dtype=np.float32)
        d[self.of == i] = self.cfg.drive_mv
        return d

    def _step(self, drive, learn: bool = False) -> np.ndarray:
        c = self.cfg
        cur = c.w_seq * self.seq.propagate(self.L.spikes) if not learn else 0.0
        self.L.receive(cur)
        s = self.L.step(drive, self.inh)
        self.inh = self.inh * self._di + c.g_inh * s.sum()
        if learn:
            self.seq.learn(s, s)
        return s

    def hear(self, sentence: list[str]) -> None:
        c = self.cfg
        self.L.reset()
        self.inh = 0.0
        self.seq.x[:] = 0
        self.seq.y[:] = 0
        for w in [BOS] + sentence + [EOS]:
            d = self._drive(self.index[w])
            for _ in range(c.present_ms):
                self._step(d, learn=True)
            for _ in range(c.gap_ms):
                self._step(0.0, learn=True)

    def learn(self, sentences: list[list[str]], epochs: int = 3) -> None:
        self._P = None
        for _ in range(epochs):
            for i in self.rng.permutation(len(sentences)):
                self.hear(sentences[i])

    def token_weights(self) -> np.ndarray:
        """言葉→言葉の結合の強さ（集団どうしの合計）。"""
        W = self.seq.w
        M = np.zeros((self.m, self.m), dtype=np.float32)
        np.add.at(M, (self.of[:, None].repeat(self.L.n, 1), self.of[None, :].repeat(self.L.n, 0)), W)
        return M

    # ---- 言いたい言葉を文に並べる（学んだ結合の強さで道を探す版） --------------------
    def decode(self, words: list[str], beam: int = 20, max_extra: int = 6) -> list[str]:
        """言いたい言葉を全部1回ずつ通り、文の始まりから終わりまで、学んだ結合の強さの
        積がいちばん大きい並べ方を探す（ビーム探索）。中身の言葉は言いたいものだけ使い、
        助詞などの機能語は何回でも使ってよい。

        スパイクで1語ずつ勝者を決める say() は、ゆらぎで道をそれやすかった（E15 の予備実行）。
        ここでは、勝者総取りが平均としてとる「いちばん強い結合の先」を、結合の表から計算する。
        """
        if getattr(self, "_P", None) is None:
            M = self.token_weights().astype(np.float64)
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
            # 聞いたことのないつながりは、「言葉の種類」（機能語か中身の言葉か）のつながりで補う。
            # 例：「は」のあとに「歌う」は聞いたことがなくても、「は」のあとには中身の言葉が来る。
            isf = np.array([t in self.function_words for t in self.tokens])
            cls = np.stack([P[:, isf].sum(axis=1), P[:, ~isf].sum(axis=1)], axis=1)   # 次が機能語・中身の言葉の確率
            uni = M.sum(axis=0) + 1e-3
            u_f = np.where(isf, uni, 0.0); u_f /= u_f.sum()
            u_c = np.where(~isf, uni, 0.0); u_c /= u_c.sum()
            back = cls[:, :1] * u_f[None, :] + cls[:, 1:] * u_c[None, :]
            lam = self.backoff
            self._P = (1 - lam) * P + lam * back
        P = self._P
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
                    item = (lp + np.log(p), path + [j], got | ({j} & W))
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


def make_language(extra_words=(), seed: int = 0, path=None) -> LanguageArea:
    """data/sentences.txt の文を3周聞いて、言葉の順番を学んだ回路を作る（数十秒）。"""
    from pathlib import Path
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "data" / "sentences.txt"
    sents = [l.split() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    la = LanguageArea(sents, extra_words=list(extra_words), cfg=LangConfig(seed=seed))
    la.function_words = set(FUNC)
    la.learn(sents, 3)
    return la
