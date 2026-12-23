"""「なんで？」の回路：わからないことを知りたがり、聞き、答えがなければ自分で考える（2026-12-23）。

本人の依頼「もっと『なんで？』って知的好奇心を持たせたい。それについてしっかり考えたり」に向けた部品。

出来事の細胞
  「雨が降る」「地面が濡れる」のような出来事ごとに LIF 8個のまとまりがある。

覚えるもの（シナプス）
  順番の記憶 O[a, b]  暮らしの中で a を見たすぐ後に b を見た経験。前→後は強め、後→前は少し弱める
                      （STDP を出来事の単位で時間平均した形。language.py の語順と同じ扱い）。
                      同じ原因から起きる2つの出来事（雨 → 傘 と 雨 → 濡れる）は、どちらが先かが
                      毎回ばらばらなので、前後の差は打ち消し合って残りにくい。
  理由の記憶 C[a, b]  「b なのは a だから」と知っていること。先生の答えを聞いたとき、
                      a のまとまり → b のまとまりの順で思い返して強める（これも前→後の STDP）。
                      自分の考えで「たぶん」と思ったものは弱めに入る。
  見慣れ F[b]         何回見たか（聞いたか）。

知りたさ（仮説H21）
  知りたさ[b] = max(見慣れ[b], 話の流れ[b]) × (1 − わかっている度[b]) × (1 − 飽き[b]) × 好奇心の強さ
  わかっている度[b] = 理由の記憶 C[:, b] の最大。何度も見るのに理由がわからない出来事ほど知りたい
  （Loewenstein 1994 の「情報の隙間」説：少し知っていて、全部はわからないときに知りたくなる）。
  知りたさが出来事のまとまりを電流で押し、LIF どうしが抑え合って勝ったものを「なんで？」と聞く。

答えのあと（仮説H23）
  答えでわかっている度が上がった（学びが進んだ）ら、ドーパミンのように好奇心の強さが上がる。
  「わからない」と返されると少し下がる（Oudeyer & Kaplan 2007, Gruber ら 2014 を手がかりにした）。
  新しく知った原因 a は「いまの話の流れ」に乗り、しばらく見慣れたものと同じくらい知りたくなる。
  だから「じゃあ、なんで a なの？」と続けて聞く（目に見えない原因は、こうして聞くしか知る方法がない）。

しっかり考える（仮説H22、夜のひとりの時間）
  1. わからない出来事 b を思い浮かべると、順番の記憶を逆にたどって「b の前によく見たもの」が燃える。
     b の結果だとわかっているもの、b より後に見ることが多いものは抑える。
     勝ったものを「b は a だから？」という仮説にする。
  2. 順番の差が十分に大きく、何度も見ているときだけ「たぶん a だから」と自分で信じる（弱めに覚える）。
     そうでなければ次の会話で「b は a だから？」と先生に確かめる。
  3. 聞かれたら、理由の記憶を逆にたどって「b なのは a だから。a なのは z だから。」とつなげて答える。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.engine.lif import LIF, LIFParams

K = 8   # 出来事1つのニューロン数


@dataclass
class World:
    events: list[str]                  # 出来事（スペース区切りの言葉）
    hidden: np.ndarray                 # 目に見えない出来事
    cause: dict[int, list[int]]        # 結果 → 原因の一覧
    effect: dict[int, list[int]]       # 原因 → 結果の一覧

    @property
    def n(self) -> int:
        return len(self.events)


def load_world(path: str) -> World:
    events: list[str] = []
    hidden: set[str] = set()
    edges: list[tuple[str, str]] = []

    def name(s: str) -> str:
        s = s.strip()
        if s.startswith("*"):
            s = s[1:].strip()
            hidden.add(s)
        if s not in events:
            events.append(s)
        return s

    for line in open(path, encoding="utf-8"):
        if "=>" not in line or line.lstrip().startswith("#"):
            continue
        a, b = line.split("=>")
        edges.append((name(a), name(b)))
    ix = {e: i for i, e in enumerate(events)}
    cause: dict[int, list[int]] = {}
    effect: dict[int, list[int]] = {}
    for a, b in edges:
        cause.setdefault(ix[b], []).append(ix[a])
        effect.setdefault(ix[a], []).append(ix[b])
    return World(events, np.array([e in hidden for e in events]), cause, effect)


def scene(world: World, rng: np.random.Generator, p_cause: float = 0.6, n_bg: int = 1) -> list[int]:
    """暮らしの中の1場面：原因から結果へ2〜3段の出来事が時間の順に起きる。目に見えないものは抜ける。
    同じ原因から起きる結果どうしは、どちらが先に目に入るかがばらばら。関係のない出来事も混ざる。"""
    roots = list(world.effect)
    a = int(rng.choice(roots))
    chain = [a]
    for _ in range(int(rng.integers(1, 3))):
        nxt = world.effect.get(chain[-1])
        if not nxt:
            break
        sib = list(nxt)
        rng.shuffle(sib)
        chain.append(sib[0])
        if len(sib) > 1 and rng.random() < 0.6:
            chain.append(sib[1])                             # 兄弟（同じ原因の別の結果）も見える
    seen = [e for k, e in enumerate(chain) if not world.hidden[e] and (k > 0 or rng.random() < p_cause)]
    # 兄弟どうしの順番を入れ替える
    if len(seen) >= 2 and rng.random() < 0.5:
        seen[-1], seen[-2] = seen[-2], seen[-1]
    vis = np.flatnonzero(~world.hidden)
    for _ in range(n_bg):
        seen.insert(int(rng.integers(0, len(seen) + 1)), int(rng.choice(vis)))
    return seen


class WhyMind:
    def __init__(self, world: World, seed: int = 0, curious: bool = True, think: bool = True,
                 ask_mode: str = "curious", follow: float = 0.7) -> None:
        self.w = world
        n = world.n
        self.rng = np.random.default_rng(seed + 5100)
        self.O = np.zeros((n, n), np.float32)
        self.C = np.zeros((n, n), np.float32)
        self.F = np.zeros(n, np.float32)
        self.bored = np.zeros(n, np.float32)
        self.root = np.zeros(n, bool)                # 「そういうもの」と教わった（これ以上の理由はない）
        self.belief_self = np.zeros((n, n), bool)    # 自分で考えて信じたもの
        self.hyp: dict[int, int] = {}                # 確かめたい仮説 b → a
        self.mulled = np.zeros(n, np.float32)        # 夜に考えたばかりの出来事
        self.topic = np.zeros(n, np.float32)         # いまの話の流れ（さっき話に出た出来事。すぐ消える）
        self.gain = 1.0                              # 好奇心の強さ（ドーパミンのような値）
        self.curious, self.think, self.ask_mode = curious, think, ask_mode
        self.follow = follow                         # 話の流れの強さ（0 なら「じゃあなんで？」と続けない）
        self.cells = LIF(n * K, LIFParams(noise=1.5, a_inc=0.0), rng=self.rng)
        self.log: list[dict] = []
        self.tau = 1.5                               # 順番の記憶の時間の幅（何個あとの出来事まで結ぶか）

    # ---- 新しい出来事を知る（会話で初めて聞いた理由など） ----
    def add_event(self, text: str, hidden: bool = False) -> int:
        w = self.w
        if text in w.events:
            return w.events.index(text)
        w.events.append(text)
        w.hidden = np.append(w.hidden, hidden)
        n = w.n
        for name in ("O", "C"):
            M = np.zeros((n, n), np.float32)
            M[:-1, :-1] = getattr(self, name)
            setattr(self, name, M)
        B = np.zeros((n, n), bool)
        B[:-1, :-1] = self.belief_self
        self.belief_self = B
        for name in ("F", "bored", "mulled", "topic"):
            setattr(self, name, np.append(getattr(self, name), np.float32(0)))
        self.root = np.append(self.root, False)
        self.cells = LIF(n * K, self.cells.p, rng=self.rng)
        return n - 1

    def state(self) -> dict:
        return dict(events=np.array(self.w.events), hidden=self.w.hidden, O=self.O, C=self.C, F=self.F,
                    bored=self.bored, root=self.root, belief_self=self.belief_self, gain=self.gain)

    def load_state(self, d) -> None:
        for e, h in zip(d["events"][len(self.w.events):], d["hidden"][len(self.w.events):]):
            self.add_event(str(e), bool(h))
        for k in ("O", "C", "F", "bored", "root", "belief_self"):
            setattr(self, k, d[k].copy())
        self.gain = float(d["gain"])

    # ---- 見る ----
    def observe(self, seq: list[int]) -> None:
        for i, a in enumerate(seq):
            self.F[a] += 1
            for j in range(i + 1, len(seq)):
                b = seq[j]
                if a == b:
                    continue
                d = np.exp(-(j - i - 1) / self.tau)
                self.O[a, b] += 0.10 * d * (1 - self.O[a, b])
                self.O[b, a] -= 0.06 * d * self.O[b, a]

    # ---- 理由を覚える（a → b の順に思い返して STDP） ----
    def learn_cause(self, a: int, b: int, strength: float = 1.0) -> None:
        self.C[a, b] += 0.8 * strength * (1 - self.C[a, b])
        self.C[b, a] *= 1 - 0.5 * strength
        self.F[a] += 1.0 * strength                  # 話に出てきた原因は見慣れる
        self.topic[a] = max(self.topic[a], strength)  # 話の流れに乗る →「じゃあ、なんで a なの？」

    def known(self) -> np.ndarray:
        """わかっている度：理由の記憶の強さ（そういうものだと教わったら1）"""
        return np.maximum(self.C.max(0), self.root.astype(np.float32))

    def curiosity(self) -> np.ndarray:
        f = np.maximum(self.F / (self.F + 3.0), self.follow * self.topic)
        return self.gain * f * (1 - self.known()) * (1 - self.bored)

    # ---- LIF どうしの抑え合いで1つ選ぶ ----
    def pick(self, drive: np.ndarray, ms: int = 60) -> tuple[int, float]:
        """drive（出来事ごとの押し 0〜1）でまとまりを燃やし、いちばん発火したまとまりを返す。"""
        n = self.w.n
        self.cells.reset()
        cnt = np.zeros(n)
        inh = 0.0
        I = np.repeat(np.clip(drive, 0, None) * 30.0, K)
        for t in range(ms):
            s = self.cells.step(I, inh).reshape(n, K).sum(1)
            inh = inh * 0.85 + s.sum() * 0.25
            if t >= 15:
                cnt += s
        return int(cnt.argmax()), float(cnt.max() / (K * (ms - 15) / 1000.0))

    # ---- 何を聞くか ----
    def choose_question(self) -> tuple[str, int, int] | None:
        """戻り値：（"why" か "check"、結果 b、仮説 a）。聞かないときは None。"""
        if self.ask_mode == "random":
            seen = np.flatnonzero((self.F > 0) & (self.known() < 0.5))
            if len(seen) == 0:
                return None
            return ("why", int(self.rng.choice(seen)), -1)
        q = self.curiosity()
        self.topic *= 0.5                            # 話の流れは1回ごとに薄れる
        if q.max() < 0.15:                            # 知りたさが弱いときは聞かない
            return None
        b, hz = self.pick(q)
        if hz < 20:
            return None
        if b in self.hyp:
            return ("check", b, self.hyp[b])
        return ("why", b, -1)

    # ---- 先生の答えを受け取る ----
    def hear_answer(self, kind: str, b: int, a: int, truth: list[int] | None) -> dict:
        before = self.known()[b]
        rec = {"kind": kind, "b": b, "a": a}
        if kind == "check":
            if truth and a in truth:
                self.learn_cause(a, b)
                rec["result"] = "yes"
            else:
                self.O[a, b] *= 0.3                    # 間違った思いつきは弱める
                if truth:
                    self.learn_cause(truth[0], b)
                rec["result"] = "no"
            self.hyp.pop(b, None)
        else:
            if truth:
                self.learn_cause(truth[0], b)
                rec["result"] = "told"
            else:
                self.root[b] = True                    # 「それはそういうもの」
                rec["result"] = "root"
        progress = self.known()[b] - before
        if progress > 0.1:
            self.gain += 0.15 * (1.5 - self.gain)      # 学びが進んだ → 好奇心が強まる
            self.bored[b] = 0
        else:
            self.bored[b] += 0.5 * (1 - self.bored[b])
            self.gain -= 0.10 * self.gain
        rec["progress"] = float(progress)
        return rec

    def hear_dunno(self, b: int) -> None:
        """先生が「わからない」と言った"""
        self.bored[b] += 0.5 * (1 - self.bored[b])
        self.gain -= 0.15 * self.gain

    # ---- しっかり考える（夜） ----
    def ponder(self, n_items: int = 6, self_trust: float = 0.3) -> list[tuple[int, int, bool]]:
        """わからない出来事の理由を、順番の記憶から考える。戻り値は（結果, 思いついた原因, 自分で信じたか）"""
        if not self.think:
            return []
        out = []
        self.mulled *= 0.7                               # 前の夜に考えたことは、日がたつとまた考えたくなる
        q = self.curiosity() / max(self.gain, 1e-6) * (1 - self.mulled)
        order = np.argsort(-q)[:n_items]
        for b in order:
            if q[b] <= 0.05:
                continue
            self.mulled[b] = 1.0                         # 今夜はもう考えた
            # 前に来やすかったもの − 後に来やすかったもの。自分が b の結果と知っているものは抑える
            push = self.O[:, b] - self.O[b, :]
            push = push - 2.0 * self.C[b, :]
            push[b] = 0
            push = np.clip(push, 0, None)
            if push.max() < 0.12:                    # 思い当たるものがない
                continue
            a, hz = self.pick(push / push.max())
            margin = float(push[a])
            sure = margin > self_trust and self.F[a] >= 4 and self.F[b] >= 4
            if sure:
                self.learn_cause(a, b, strength=0.4)  # たぶん a だから（弱めに信じる）
                self.belief_self[a, b] = True
            else:
                self.hyp[int(b)] = int(a)
            out.append((int(b), int(a), bool(sure)))
        return out

    # ---- 答える ----
    def explain(self, b: int, depth: int = 3, th: float = 0.3) -> list[int]:
        """理由の記憶を逆にたどる。戻り値は [b の原因, その原因, ...]（わからなければ空）"""
        chain, cur, seen = [], b, {b}
        for _ in range(depth):
            col = self.C[:, cur].copy()
            col[list(seen)] = 0
            if col.max() < th:
                break
            cur = int(col.argmax())
            chain.append(cur)
            seen.add(cur)
        return chain


def say_why(world: World, b: int) -> list[str]:
    return ["なんで"] + world.events[b].split() + ["の", "？"]


def say_check(world: World, b: int, a: int) -> list[str]:
    return world.events[b].split() + ["の", "は"] + world.events[a].split() + ["から", "？"]


def say_explain(world: World, b: int, chain: list[int]) -> list[str]:
    if not chain:
        return ["まだ", "わからない", "。", "なんで", "だろう", "？"]
    out = world.events[b].split() + ["の", "は"] + world.events[chain[0]].split() + ["から", "だよ", "。"]
    for x, y in zip(chain, chain[1:]):
        out += world.events[x].split() + ["の", "は"] + world.events[y].split() + ["から", "。"]
    return out
