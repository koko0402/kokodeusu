"""会話野：日常会話を先生の手本から教わり（教師あり学習）、初めて聞く言い方にも返事をする回路。

2026-12-23 本人の依頼「流暢に喋れる程度までは教師あり学習で育てて」に向けた部品。
大きな言語モデル（Transformer など）は使っていない。ニューロンは brain/engine の LIF だけ。

しくみ（words.py の「混ぜる層」を、文を1語ずつ話せるように広げたもの）

  聞いたひと言    言葉の細胞が、返事を言い終わるまで鳴り続ける（作業記憶。語順は持たない）
  直前の自分の言葉 前のターンに自分が言ったこと（続きの会話の手がかり）
  言いかけの文    いま言ったばかりの1語・2語前の語・ここまでに言った言葉
      ↓ でたらめな結合（学習しない）
  混ぜる層        LIF 4000個。「『うん』と聞いた」かつ「さっき『眠れた？』と聞いた」のような
                  組み合わせに反応する細胞が偶然いくつもできる（前頭前野の混合選択性, Rigotti ら 2013）
      ↓ 学習する結合
  口の細胞        言葉ごとに1つ。いちばん強く発火した言葉を口に出し、それをまた「言いかけの文」に戻す

教わり方：先生が返事の手本を1語ずつ示す。口の細胞の「正しい発火 − 自分の発火」の分だけ、
  混ぜる層から口への結合を直す（デルタ則）。混ぜる層は「いつもの発火」との差だけを使う（共分散則）。
  手本の順番どおりに「言いかけの文」を入れて練習する（先生が一緒に言ってくれる状態）。
夜の復習：その日の手本をでたらめな順に思い返して、もう一度直す（直前の場面に引きずられないため）。

口の細胞は、入ってくる電流が一定なら LIF の発火率が式で決まる（f-I 曲線）ので、
毎ミリ秒の計算を省いてその式で発火率を出している。混ぜる層は1ミリ秒ずつ発火を計算する。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from brain.engine.lif import LIF, LIFParams

END = "<終>"          # 言い終わり（口の細胞の1つ。どの言葉より強く燃えたら話すのをやめる）
PUNCT = {"。", "？", "！", "、"}


# ---------------------------------------------------------------- 教材
@dataclass
class Scene:
    name: str
    ctxs: list[list[str]]                # 直前に自分が言ったこと（いくつか書けば、どれのあとでもよい。なければ空）
    inputs: list[list[str]]              # 相手のひと言（言い方違い）
    replies: list[list[str]]             # 先生の返事（2つ以上あれば、気分1・2・3ごとの言い方）
    test: list[list[str]] = field(default_factory=list)   # 学習に使わず残した言い方
    memory: dict[str, str] = field(default_factory=dict)  # 相手について覚えること（例 名前 → {名前}）

    @property
    def ctx(self) -> list[str]:
        return self.ctxs[0] if self.ctxs else []

    @property
    def reply(self) -> list[str]:
        return self.replies[0]

    def reply_for(self, mood: int) -> list[str]:
        return self.replies[mood % len(self.replies)]


def load_scenes(paths: str | list[str], hold_out: bool = True) -> list[Scene]:
    scenes: list[Scene] = []
    for path in [paths] if isinstance(paths, str) else paths:
        cur: Scene | None = None
        for line in open(path, encoding="utf-8"):
            line = line.rstrip("\n")
            if line.startswith("## "):
                cur = Scene(line[3:].strip(), [], [], [])
                scenes.append(cur)
            elif cur is None or not line.strip() or line.startswith("#"):
                continue
            elif line.startswith("@ "):
                cur.ctxs.append(line[2:].split())
            elif line.startswith("> "):
                cur.inputs.append(line[2:].split())
            elif line.startswith("< "):
                cur.replies.append(line[2:].split())
            elif line.startswith("! 覚える "):
                for kv in line[6:].split():
                    k, v = kv.split("=")
                    cur.memory[k] = v
    if hold_out:
        for s in scenes:
            if len(s.inputs) >= 3:
                s.test = [s.inputs.pop()]
    return scenes


def load_slots(path: str) -> dict[str, list[str]]:
    """言葉の仲間分け（{場所} → 公園, 図書館, ...）"""
    out: dict[str, list[str]] = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or "\t" not in line:
            continue
        k, v = line.rstrip("\n").split("\t")
        out["{" + k + "}"] = v.split()
    return out


def is_slot(w: str) -> bool:
    return len(w) > 2 and w[0] == "{" and w[-1] == "}"


# ---------------------------------------------------------------- 文字 ⇔ 言葉
class Lexicon:
    """知っている言葉の一覧。入力された文を、知っている言葉のいちばん長い一致で区切る。"""

    def __init__(self, words: list[str], extra: list[str] | None = None) -> None:
        """words：口の細胞になる言葉。extra：区切りには使うが、会話野には枠（{場所} など）として入る言葉"""
        self.words = [END] + sorted(set(words) - {END})
        self.ix = {w: i for i, w in enumerate(self.words)}
        self.known = set(self.words) | set(extra or [])
        self.maxlen = max(len(w) for w in self.known)

    def add(self, w: str) -> None:
        self.known.add(w)
        self.maxlen = max(self.maxlen, len(w))

    def __len__(self) -> int:
        return len(self.words)

    def tokenize(self, text: str) -> tuple[list[str], list[str]]:
        """戻り値：（知っている言葉の列, 知らなかった文字のかたまり）"""
        text = unicodedata.normalize("NFKC", text).replace("?", "？").replace("!", "！").replace(",", "、")
        text = re.sub(r"\s+", "", text)
        out, unknown, buf = [], [], ""
        i = 0
        while i < len(text):
            for L in range(min(self.maxlen, len(text) - i), 0, -1):
                w = text[i:i + L]
                if w in self.known and w != END and not (buf and _same_script(buf[-1], w)):
                    if buf:
                        unknown.append(buf)
                        buf = ""
                    out.append(w)
                    i += L
                    break
            else:
                buf += text[i]
                i += 1
        if buf:
            unknown.append(buf)
        return out, unknown


def _script(ch: str) -> str:
    if "\u30a0" <= ch <= "\u30ff":
        return "kata"
    if "\u4e00" <= ch <= "\u9fff":
        return "kanji"
    return "other"


def _same_script(prev: str, w: str) -> bool:
    """知らない言葉の途中にある1文字の言葉（カタカナの「ー」など）は、その言葉の一部とみなす"""
    return len(w) == 1 and _script(prev) != "other" and _script(prev) == _script(w)


def detok(words: list[str]) -> str:
    return "".join(w for w in words if w != END)


# ---------------------------------------------------------------- 会話野
class TalkArea:
    def __init__(self, lex: Lexicon, seed: int = 0, n_h: int = 4000, p_in: float = 0.25,
                 mixing: bool = True, use_ctx: bool = True, use_heard: bool = True) -> None:
        r = self.rng = np.random.default_rng(seed + 9100)
        self.lex = lex
        self.V = V = len(lex)
        self.n_h = n_h
        self.mixing, self.use_ctx, self.use_heard = mixing, use_ctx, use_heard
        # 入力の並び：聞いた言葉 / 直前の自分の言葉 / 1語前 / 2語前 / ここまでに言った言葉 / 言い始めの合図 / 気分（3つ）
        self.n_mood = 3
        self.n_in = 5 * V + 1 + self.n_mood
        self.gain = np.array([1.0, 0.8, 1.0, 0.6, 0.5], np.float32)
        if mixing:
            m = r.random((self.n_in, n_h)) < p_in
            self.w_in = (m * r.normal(3.0, 6.0, m.shape)).astype(np.float32)
            n_f = n_h
        else:
            n_f = self.n_in                                     # 比較用：混ぜる層なし（入力から口へ直接）
        self.n_f = n_f
        self.w_out = np.zeros((n_f, V), np.float32)
        self.b_out = np.zeros(V, np.float32)
        self.h_mean = np.zeros(n_f, np.float32)
        self.ms = 50
        self.h_base = 8.0                                       # 混ぜる層へのふだんの入力（しきい値の少し下）
        self.lr = 0.5
        self.tau_m, self.v_th, self.t_ref = 10.0, 15.0, 2.0

    # ---- 入力をつくる ----
    def encode(self, heard: list[list[str]], ctx: list[list[str]], prev1: np.ndarray,
               prev2: np.ndarray, said: np.ndarray, mood: np.ndarray | None = None) -> np.ndarray:
        """heard, ctx は文ごとの言葉の列。prev1/prev2 は語の番号（-1 はなし）、said は (B, V) の 0/1。"""
        B, V = len(heard), self.V
        x = np.zeros((B, self.n_in), np.float32)
        for b in range(B):
            if self.use_heard:
                for w in heard[b]:
                    if w in self.lex.ix:
                        x[b, self.lex.ix[w]] = self.gain[0]
            if self.use_ctx:
                for w in ctx[b]:
                    if w in self.lex.ix:
                        x[b, V + self.lex.ix[w]] = self.gain[1]
        rows = np.arange(B)
        k = prev1 >= 0
        x[rows[k], 2 * V + prev1[k]] = self.gain[2]
        k = prev2 >= 0
        x[rows[k], 3 * V + prev2[k]] = self.gain[3]
        x[:, 4 * V: 5 * V] = said * self.gain[4]
        x[:, 5 * V] = (prev1 < 0)                               # 言い始め
        if mood is not None:
            x[np.arange(B), 5 * V + 1 + mood] = 1.0
        return x

    # ---- 混ぜる層（LIF, 1ms刻み） ----
    def _mix(self, x: np.ndarray) -> np.ndarray:
        if not self.mixing:
            return x * 20.0
        B = x.shape[0]
        drive = (x @ self.w_in).ravel() + self.h_base
        H = LIF(B * self.n_h, LIFParams(tau_m=self.tau_m, v_th=self.v_th, t_ref=self.t_ref, noise=0.8), rng=self.rng)
        inh = np.zeros((B, 1), np.float32)
        cnt = np.zeros((B, self.n_h), np.float32)
        for t in range(self.ms):
            s = H.step(drive, np.repeat(inh, self.n_h, 1).ravel()).reshape(B, self.n_h)
            inh = inh * 0.8 + s.sum(1, keepdims=True) * (100.0 / self.n_h)   # 全体の抑制（発火しすぎを止める）
            if t >= 10:
                cnt += s
        return cnt

    # ---- 口の細胞：一定の電流に対する LIF の発火率 [Hz] ----
    def _rate(self, cur: np.ndarray) -> np.ndarray:
        I = np.clip(cur, 0, 400.0) + 10.0                      # 10 はふだんの静かな入力（しきい値15に届かない）
        out = np.zeros_like(I)
        k = I > self.v_th + 1e-3
        out[k] = 1000.0 / (self.t_ref + self.tau_m * np.log(I[k] / (I[k] - self.v_th)))
        return out

    def _out(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dh = h - self.h_mean
        cur = dh @ self.w_out + self.b_out
        return dh, self._rate(cur)

    # ---- 教わる（先生と一緒に1語ずつ言う） ----
    def teach(self, batch: list[tuple], lr: float | None = None) -> float:
        """batch は（聞いたひと言, 直前の自分の言葉, 手本の返事[, 気分]）。戻り値は、手本どおりの語を選べた割合。"""
        lr = self.lr if lr is None else lr
        heard = [b[0] for b in batch]
        ctx = [b[1] for b in batch]
        tgt = [[self.lex.ix[w] for w in b[2]] + [0] for b in batch]
        mood = np.array([b[3] if len(b) > 3 else 0 for b in batch])
        B, L = len(batch), max(len(t) for t in tgt)
        prev1 = np.full(B, -1)
        prev2 = np.full(B, -1)
        said = np.zeros((B, self.V), np.float32)
        hit = tot = 0
        for k in range(L):
            live = np.array([k < len(t) for t in tgt])
            x = self.encode(heard, ctx, prev1, prev2, said, mood)
            h = self._mix(x)
            dh, rate = self._out(h)
            want = np.array([t[k] if k < len(t) else 0 for t in tgt])
            T = np.zeros((B, self.V), np.float32)
            T[np.arange(B), want] = 1.0
            err = (T - np.clip(rate / 100.0, 0, 1)) * live[:, None]
            hit += int(((rate.argmax(1) == want) & live).sum())
            tot += int(live.sum())
            xn = dh / (np.square(dh).sum(1, keepdims=True) + 1.0)
            self.w_out += lr * 30.0 * (xn.T @ err) / max(1, live.sum()) * min(B, 8)
            self.b_out += lr * 0.5 * err.sum(0) / max(1, live.sum())
            self.h_mean += 0.01 * (h[live].mean(0) - self.h_mean) if live.any() else 0
            prev2 = prev1.copy()
            prev1 = np.where(live, want, -1)
            said[np.arange(B)[live], want[live]] = 1
        return hit / max(tot, 1)

    # ---- 話す ----
    def reply(self, heard: list[list[str]], ctx: list[list[str]] | None = None, max_words: int = 24,
              temp: float = 0.0, mood: np.ndarray | list[int] | None = None) -> list[list[str]]:
        B = len(heard)
        ctx = ctx or [[] for _ in range(B)]
        mood = np.zeros(B, int) if mood is None else np.asarray(mood)
        prev1 = np.full(B, -1)
        prev2 = np.full(B, -1)
        said = np.zeros((B, self.V), np.float32)
        out: list[list[str]] = [[] for _ in range(B)]
        live = np.ones(B, bool)
        for _ in range(max_words):
            x = self.encode(heard, ctx, prev1, prev2, said, mood)
            _, rate = self._out(self._mix(x))
            if temp > 0:
                p = np.exp((rate - rate.max(1, keepdims=True)) / temp)
                w = np.array([self.rng.choice(self.V, p=pi / pi.sum()) for pi in p])
            else:
                w = rate.argmax(1)
            quiet = rate.max(1) < 5.0                           # どの口の細胞も燃えない＝言葉が出てこない
            w = np.where(quiet, 0, w)
            for b in np.flatnonzero(live):
                if w[b] == 0:
                    live[b] = False
                else:
                    out[b].append(self.lex.words[w[b]])
            if not live.any():
                break
            prev2 = prev1.copy()
            prev1 = np.where(live, w, -1)
            said[np.arange(B)[live], w[live]] = 1
        return out
