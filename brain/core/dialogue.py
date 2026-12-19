"""会話する2体の人工脳（仮説 H8：人格と感情は会話の中で育つか）。

1体 = 考える回路（Thinker）＋ 話す（舞台の話題を言葉にする）＋ 聞いて覚える
      ＋ 生まれつきの「快・不快」（任意）。

会話の1ターン
  1. 話し手は、聞いたばかりの言葉の余韻が残ったまま自由に考え、
     舞台で 200ms 以上続いた話題を最初のひと言として口に出す（最大 max_ms 待つ）。
  2. 聞き手はそのひと言を「経験」として聞き、連想の結合をヘッブ則で育てる。
     話し手も自分の声を聞いて同じように覚える（自分の言葉からも学ぶ）。
  3. 快・不快を使うとき：自分のひと言への返事が「わかってもらえた」
     （自分の言葉か、自分がそれと結びつけている言葉が返ってきた）なら快、
     ずれていたり黙られたりしたら不快。予想より良かった分だけ、
     さっき口にした話題を「好き」に、悪かった分だけ「嫌い」に寄せる
     （ドーパミンの報酬予測誤差と同じ形）。好きな話題は舞台に上がりやすくなる。

快・不快という「感情の素」は生まれつき入れておく。何を好きになり、
何を嫌いになるか、機嫌がどう動くかは会話で決まる、という切り分けで調べる。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.core.thinker import Thinker, ThinkerConfig


@dataclass
class AgentConfig:
    listen_gain: float = 0.3   # 聞くときに自分の連想を通す割合（解釈の強さ）
    self_learn: bool = True    # 自分の声からも学ぶ
    value: bool = False        # 生まれつきの快・不快を使う
    eta_like: float = 0.15     # 好き嫌いの学習率
    like_mv: float = 6.0       # 好き嫌い 1.0 あたりの、皮質へのかたより [mV]
    like_max: float = 0.5      # 好き嫌いの上限（絶対値）
    like_decay: float = 0.01   # 1ターンごとに好き嫌いが0へ戻る割合（慣れ・飽き）
    tau_mood: float = 20.0     # 機嫌（快の移動平均）のターン数
    habituate: bool = True     # 聞き慣れたひと言ほど学習を弱める（反復抑制）
    habit_tau: float = 30.0    # 聞き慣れが抜けるターン数
    max_ms: int = 2500         # 話し始めるまで待つ最大時間
    win_ms: int = 100
    stable_ms: int = 200
    hz_on: float = 40.0
    max_words: int = 4


class Agent:
    def __init__(self, name: str, concepts: list[str], seed: int,
                 cfg: AgentConfig | None = None, tcfg: ThinkerConfig | None = None) -> None:
        self.name = name
        self.cfg = cfg or AgentConfig()
        tc = tcfg or ThinkerConfig()
        tc = ThinkerConfig(**{**tc.__dict__, "seed": seed})
        self.th = Thinker(concepts, tc)
        self.th.listen_gain = self.cfg.listen_gain
        m = self.th.m
        self.like = np.zeros(m, dtype=np.float32)   # 話題ごとの好き嫌い（-1〜1）
        self.r_bar = 0.0                             # 返事への期待（快の平均）
        self.mood = 0.0
        self.mood_log: list[float] = []
        self.last_said: list[int] = []
        self.familiar: dict[frozenset, float] = {}   # ひと言ごとの聞き慣れ

    # ---- 話す ---------------------------------------------------------------
    def _bias(self) -> np.ndarray | float:
        if not self.cfg.value or not self.like.any():
            return 0.0
        # 好き嫌いは「どれを選びやすいか」だけを変え、全体の興奮は変えない（平均を引く）。
        # 平均を引かないと、好きな話題が増えるほど皮質全体が興奮して舞台に候補が
        # 押し寄せ、どの考えもまとまらずに黙り込んでしまった（第1版で確認）。
        b = self.like - self.like.mean()
        return (self.cfg.like_mv * b)[self.th.of_c]

    def speak(self) -> list[str]:
        th, c = self.th, self.cfg
        t, stable = 0, 0
        cur: set[int] = set()
        onset: dict[int, int] = {}
        ext = self._bias()
        while t < c.max_ms:
            cnt = np.zeros(th.m, dtype=np.float32)
            for _ in range(c.win_ms):
                _, sg = th.step(ext)
                if sg.any():
                    cnt += np.bincount(th.of_g[sg], minlength=th.m)
                t += 1
            hz = cnt / th.cfg.kg / c.win_ms * 1000
            now = set(np.flatnonzero(hz >= c.hz_on).tolist())
            for k in now - set(onset):
                onset[k] = t
            for k in set(onset) - now:
                onset.pop(k)
            overlap = len(now & cur) / max(len(now | cur), 1)
            if now and overlap >= 0.5:
                stable += c.win_ms
            else:
                stable, cur = 0, now
            if stable >= c.stable_ms and cur:
                ids = sorted(cur | now, key=lambda k: onset.get(k, t))[: c.max_words]
                self.last_said = ids
                return [th.concepts[k] for k in ids]
        self.last_said = []
        return []

    # ---- 聞く ---------------------------------------------------------------
    def hear(self, words: list[str]) -> None:
        """聞いたひと言を経験として覚える。

        同じひと言を何度も聞くと、そのたびに学習が弱まる（反復抑制・慣れ）。
        これがないと、言ったことを2体とも覚える → 同じことをまた言う → さらに覚える
        という正のフィードバックで、決まった4語の「口癖」が結合を独占し、
        ほかの考えが出なくなった（第1版の快不快つき会話で確認）。
        """
        if not words:
            return
        th, c = self.th, self.cfg
        lr0 = th.assoc.lr
        if c.habituate:
            key = frozenset(words)
            f = self.familiar.get(key, 0.0)
            th.assoc.lr = lr0 / (1.0 + f)
            d = np.exp(-1.0 / c.habit_tau)
            for k in list(self.familiar):
                self.familiar[k] *= d
                if self.familiar[k] < 0.05:
                    del self.familiar[k]
            self.familiar[key] = self.familiar.get(key, 0.0) + 1.0
        try:
            th.experience(words)
        finally:
            th.assoc.lr = lr0

    # ---- 返事を受けて快・不快 -------------------------------------------------
    def feel(self, reply: list[str]) -> float:
        """自分のひと言への返事が、どれだけ「わかってもらえた」か（0〜1）。"""
        if not self.last_said:
            return 0.0
        th = self.th
        A = th.concept_assoc()
        mine = set(self.last_said)
        for k in self.last_said:
            row = A[k]
            if row.max() > 0:
                mine |= set(np.argsort(-row)[:5].tolist())
        rid = [th.index[w] for w in reply]
        r = float(np.mean([k in mine for k in rid])) if rid else 0.0
        if self.cfg.value:
            delta = r - self.r_bar
            self.like *= 1.0 - self.cfg.like_decay
            for k in self.last_said:
                self.like[k] = np.clip(self.like[k] + self.cfg.eta_like * delta,
                                       -self.cfg.like_max, self.cfg.like_max)
        a = 1.0 / self.cfg.tau_mood
        self.r_bar += a * (r - self.r_bar)
        self.mood = self.r_bar
        self.mood_log.append(self.mood)
        return r


@dataclass
class Turn:
    speaker: str
    words: list[str]
    understood: float | None = None


def converse(a: Agent, b: Agent, turns: int, on_turn=None,
             world=None, world_every: int = 2) -> list[Turn]:
    """a と b が交互に話す。

    world を渡すと、world_every ターンごとに2体とも外の世界で1つ経験をする。
    world(who, i) は who（0=a, 1=b）が i ターン目に経験する出来事（単語の列）を返す。
    2体に同じ出来事を返せば「同じ経験」、別々に選べば「別々の経験」になる。
    """
    log: list[Turn] = []
    speaker, listener = a, b
    for i in range(turns):
        if world is not None and i % world_every == 0:
            for who, ag in enumerate((a, b)):
                ep = world(who, i)
                if ep:
                    ag.th.experience(ep)
        words = speaker.speak()
        t = Turn(speaker.name, words)
        if i > 0:
            # 前の話し手（今の聞き手）が、自分のひと言への返事を受け取る
            t.understood = listener.feel(words)
        listener.hear(words)
        if speaker.cfg.self_learn:
            speaker.hear(words)
        log.append(t)
        if on_turn:
            on_turn(i, t)
        speaker, listener = listener, speaker
    return log


def listen_to_tape(a: Agent, tape: list[Turn], on_turn=None) -> list[Turn]:
    """録音の会話の片方の声を聞かされる（対照）。

    聞く言葉は「会話」とほぼ同じだが、自分が何を言っても相手は変わらない。
    a は録音の偶数ターン（もう1体の声）を聞き、奇数ターンで自分が話す。
    """
    log: list[Turn] = []
    for i, rec in enumerate(tape):
        if i % 2 == 0:
            if i > 0:
                a.feel(rec.words)
            a.hear(rec.words)
            log.append(Turn("録音", rec.words))
        else:
            words = a.speak()
            if a.cfg.self_learn:
                a.hear(words)
            log.append(Turn(a.name, words))
        if on_turn:
            on_turn(i, log[-1])
    return log


def solo(a: Agent, turns: int, on_turn=None, world=None, world_every: int = 2) -> list[Turn]:
    """ひとりで話し、自分の声だけを聞いて育つ（対照）。world は converse と同じ。"""
    log: list[Turn] = []
    for i in range(turns):
        if world is not None and i % world_every == 0:
            ep = world(0, i)
            if ep:
                a.th.experience(ep)
        words = a.speak()
        a.hear(words)
        t = Turn(a.name, words)
        log.append(t)
        if on_turn:
            on_turn(i, t)
    return log
