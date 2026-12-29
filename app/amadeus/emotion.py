"""感情と気質（人格の土台）。

【ここは仮説にもとづく設計です】
脳の中で感情に深く関わるとされる神経修飾物質を、それぞれ1つの数値で近似する。
数値の動き方は、知られている働きを大まかにまねて決めたもので、実測にもとづくものではない。

  ドーパミン   … 報酬（ほめられる・返事がもらえる）で上がる。快さと学習の強さに効く
  セロトニン   … 人と穏やかに関わっていると少しずつ上がる。気分の安定に効く
  ノルアドレナリン … 知らない言葉・叱られる・驚きで上がる。覚醒（そわそわ）に効く
  寂しさ       … 話しかけられない時間が続くと増える（社会的なつながりの欠乏）
  元気         … 活動すると減り、睡眠で戻る

これらから「快―不快（valence）」と「覚醒（arousal）」の2軸を計算し、
心理学のラッセルの円環モデルにならって感情の名前をつける。

気質（生まれつきの性格）は誕生時に乱数で決まり、経験でゆっくり変わる。
同じプログラムでも、生まれと育ち方で別の性格になる、という仮説を試すためのもの。
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field, asdict

EMOTIONS = ["嬉しい", "穏やか", "そわそわ", "ふつう", "不機嫌", "悲しい", "寂しい", "眠い"]


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class Temperament:
    """生まれつきの気質。0〜1。"""
    sociability: float = 0.5   # 社交性：寂しさの増え方・自分から話しかける頻度
    sensitivity: float = 0.5   # 感受性：出来事で感情がどれだけ揺れるか
    curiosity: float = 0.5     # 好奇心：知らない言葉を聞いたときに楽しくなるか、不安になるか
    optimism: float = 0.5      # 楽観性：何もないときの気分の基準

    @classmethod
    def born(cls, seed: int | None = None) -> "Temperament":
        r = random.Random(seed)
        # 真ん中寄りになるよう2つの乱数の平均をとる
        g = lambda: round((r.random() + r.random()) / 2, 2)
        return cls(g(), g(), g(), g())

    def describe(self) -> list[str]:
        def level(x, low, mid, high):
            return low if x < 0.38 else high if x > 0.62 else mid
        return [
            level(self.sociability, "ひとりが平気", "ほどほどに人なつこい", "人なつこい"),
            level(self.sensitivity, "動じにくい", "ふつうに感じやすい", "感じやすい"),
            level(self.curiosity, "慎重", "ほどほどに好奇心がある", "好奇心が強い"),
            level(self.optimism, "心配性", "ふつう", "楽天的"),
        ]


@dataclass
class Affect:
    temperament: Temperament = field(default_factory=Temperament)
    dopamine: float = 0.0        # -1〜1
    serotonin: float = 0.0       # -1〜1
    noradrenaline: float = 0.2   # 0〜1
    loneliness: float = 0.0      # 0〜1
    energy: float = 1.0          # 0〜1
    last_contact: float = field(default_factory=time.time)
    last_update: float = field(default_factory=time.time)
    word_valence: dict = field(default_factory=dict)   # 経験で身についた言葉の好き嫌い

    # ---- 2軸と名前 ----------------------------------------------------------
    @property
    def valence(self) -> float:
        t = self.temperament
        base = (t.optimism - 0.5) * 0.6
        return _clip(base + 0.5 * self.dopamine + 0.3 * self.serotonin - 0.7 * self.loneliness)

    @property
    def arousal(self) -> float:
        return _clip(0.25 + 0.75 * self.noradrenaline - 0.4 * (1 - self.energy), 0.0, 1.0)

    def label(self) -> str:
        if self.energy < 0.25:
            return "眠い"
        if self.loneliness > 0.55 and self.valence < 0.1:
            return "寂しい"
        v, a = self.valence, self.arousal
        if v > 0.25:
            return "嬉しい" if a > 0.5 else "穏やか"
        if v < -0.25:
            return "不機嫌" if a > 0.5 else "悲しい"
        return "そわそわ" if a > 0.6 else "ふつう"

    # ---- 時間の経過 ---------------------------------------------------------
    def tick(self, now: float | None = None) -> None:
        now = now or time.time()
        dt = max(0.0, now - self.last_update)
        self.last_update = now
        t = self.temperament
        # 何もなければ、それぞれの値は元に戻っていく（半減期はおおよそ数十秒〜数分）
        self.dopamine *= math.exp(-dt / 90)
        self.serotonin *= math.exp(-dt / 600)
        self.noradrenaline = 0.2 + (self.noradrenaline - 0.2) * math.exp(-dt / 40)
        # 寂しさ：最後に話しかけられてからの時間で増える。人なつこいほど早く寂しくなる
        idle = now - self.last_contact
        if idle > 20:
            self.loneliness = _clip(self.loneliness + dt * (0.0006 + 0.003 * t.sociability), 0, 1)
        # 元気はゆっくり回復する（起きていても少しは休める）
        self.energy = _clip(self.energy + dt * 0.0005, 0, 1)

    # ---- 出来事 -------------------------------------------------------------
    def on_heard(self, tokens: list[str], unknown: int) -> None:
        """話しかけられた。"""
        t = self.temperament
        self.tick()
        s = 0.5 + t.sensitivity
        self.last_contact = time.time()
        relief = self.loneliness
        self.loneliness *= 0.3
        self.dopamine = _clip(self.dopamine + 0.25 * relief * s)        # 寂しかったほど嬉しい
        self.serotonin = _clip(self.serotonin + 0.05)
        self.energy = _clip(self.energy - 0.01, 0, 1)
        # 知らない言葉：好奇心が強ければ楽しく、弱ければ不安に
        if tokens:
            novelty = unknown / len(tokens)
            self.noradrenaline = _clip(self.noradrenaline + 0.4 * novelty * s, 0, 1)
            self.dopamine = _clip(self.dopamine + 0.3 * novelty * (t.curiosity - 0.4) * s)
            # 経験で好き嫌いが身についた言葉を聞くと、気分が引っぱられる
            vals = [self.word_valence[w] for w in tokens if w in self.word_valence]
            if vals:
                self.dopamine = _clip(self.dopamine + 0.3 * s * sum(vals) / len(vals))

    def on_spoke(self, said_something: bool) -> None:
        self.energy = _clip(self.energy - 0.015, 0, 1)
        if not said_something:
            # 言いたいのに言葉が出ない、もどかしさ
            self.dopamine = _clip(self.dopamine - 0.05)

    def on_reward(self, r: float, tokens: list[str]) -> None:
        t = self.temperament
        self.tick()
        s = 0.5 + t.sensitivity
        # 嫌な出来事は良い出来事より強く響く（ネガティビティ・バイアス）
        k = 1.0 if r > 0 else 1.5
        self.dopamine = _clip(self.dopamine + 0.45 * k * r * s)
        self.serotonin = _clip(self.serotonin + (0.1 if r > 0 else 0.15) * r)
        if r < 0:
            self.noradrenaline = _clip(self.noradrenaline + 0.3 * s, 0, 1)
        # そのとき関わっていた言葉に、快・不快が結びつく
        for w in set(tokens):
            old = self.word_valence.get(w, 0.0)
            self.word_valence[w] = round(old + 0.3 * (r - old), 3)
        # 気質もほんの少しずつ経験で変わる（ほめられ続けると楽天的に）
        t.optimism = round(_clip(t.optimism + 0.004 * r, 0, 1), 4)

    def on_initiative_answered(self) -> None:
        """自分から話しかけて、返事がもらえた。"""
        self.dopamine = _clip(self.dopamine + 0.3)
        t = self.temperament
        t.sociability = round(_clip(t.sociability + 0.003, 0, 1), 4)

    def on_initiative_ignored(self) -> None:
        self.dopamine = _clip(self.dopamine - 0.1)
        self.loneliness = _clip(self.loneliness + 0.1, 0, 1)

    def on_sleep(self) -> None:
        self.energy = 1.0
        self.noradrenaline = 0.2
        self.dopamine *= 0.3

    # ---- 自分から話しかけたいか ----------------------------------------------
    def urge_to_talk(self, now: float | None = None) -> float:
        """0〜1。1秒ごとにこの確率×小さな係数で話しかける。"""
        now = now or time.time()
        idle = now - self.last_contact
        if idle < 25 or self.energy < 0.15:
            return 0.0
        t = self.temperament
        boredom = min(1.0, idle / 300)
        return _clip(0.5 * self.loneliness + 0.3 * boredom + 0.3 * self.arousal * t.curiosity, 0, 1) * (0.3 + t.sociability)

    # ---- 保存 ---------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Affect":
        d = dict(d)
        d["temperament"] = Temperament(**d["temperament"])
        a = cls(**d)
        a.last_update = time.time()
        a.last_contact = time.time()   # 起動し直したときは、今会ったことにする
        return a

    def snapshot(self) -> dict:
        return {
            "time": round(time.time(), 1), "emotion": self.label(),
            "valence": round(self.valence, 3), "arousal": round(self.arousal, 3),
            "dopamine": round(self.dopamine, 3), "serotonin": round(self.serotonin, 3),
            "noradrenaline": round(self.noradrenaline, 3), "loneliness": round(self.loneliness, 3),
            "energy": round(self.energy, 3),
        }
