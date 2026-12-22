"""人間に近い1日の生活（2026-12-22 追加）。

1日 = 50ターン。時間帯ごとに、その時間らしい出来事を経験する。
会話はどの時間帯でも続く（学校では授業の合間、放課後は遊びながら、家では家族と話すつもりで）。

  ターン   時間帯     主な出来事
  0〜3     朝         起きる・朝ごはん・コーヒー・窓の光
  4〜27    学校       授業・勉強・実験（成功か失敗）・本（図書館はこの時間だけ開く）・昼ごはん
  28〜39   放課後     公園・散歩・犬や猫・雨の日は傘
  40〜44   家         夕ごはん・音楽・ひとりの時間
  45〜49   夜         星や月・布団・眠い
  そのあと 寝る前     その日の会話を思い返す（H15）→ 寝て疲れがとれる

体の状態（生まれつき）
  おなか   ターンごとに空いていく。食べると0に戻り、空いていたほど「おいしい」快が大きい
  疲れ     1日を通して少しずつたまり、寝ると0に戻る。たまっているほど眠ったときの快が大きい
  さみしさ 話しかけられないターンが続くとたまる。話しかけられると0に戻り、たまっていたほど快
  実験     成功すると快、失敗すると不快。成功しやすさは、それまでに本を読んだ量で上がる

快・不快（valence）が生まれると
  ・その出来事の言葉を好き／嫌いに寄せる（like を動かす）
  ・体からくる機嫌（body_mood）が動き、会話の機嫌と足し合わされる
  ・強い快・不快のときは半分の確率で、そばにいる人がその気持ちに名前をつける
    （出来事の最後に「嬉しい」「悔しい」「さみしい」などの言葉が一緒に入る）。
    子どもが親に「嬉しいね」「悔しかったね」と言われて気持ちの言葉を覚えるのと同じ扱い。
    気持ちの言葉そのものは、外から教わる（ここは作り込み）。どの気持ちのときにどの言葉が
    出てくるかを結びつけるのは、本人の連想の学習。
"""

from __future__ import annotations

import numpy as np

PHASES = [(0, "朝"), (4, "学校"), (28, "放課後"), (40, "家"), (45, "夜")]

MORNING = [["朝", "起きる", "眠い", "布団"], ["朝", "窓", "光", "まぶしい"], ["朝", "コーヒー", "苦い", "目が覚める"]]
BREAKFAST = [["朝", "パン", "食べる", "おいしい"], ["朝", "パン", "食べる"]]
SCHOOL = [["学校", "授業", "勉強"], ["授業", "難しい", "考える"], ["学校", "友達", "話す"],
          ["本", "読む", "知る", "新しい"], ["授業", "脳", "ニューロン", "発火"], ["授業", "コンピュータ", "計算", "速い"],
          ["学校", "名前", "覚える"], ["勉強", "疲れる", "休む"]]
LUNCH = [["プリン", "甘い", "食べる"], ["パン", "食べる", "おいしい"], ["魚", "食べる", "おいしい"]]
EXPERIMENT_OK = ["実験", "成功"]
EXPERIMENT_NG = ["実験", "失敗"]
PLAY_SUN = [["晴れ", "散歩", "公園", "風"], ["公園", "猫", "触る", "やわらかい"], ["犬", "散歩", "走る", "元気"],
            ["友達", "走る", "笑う"], ["公園", "花", "香り"], ["空", "鳥", "飛ぶ"]]
PLAY_RAIN = [["雨", "傘", "濡れる", "冷たい"], ["雨", "音", "静か"], ["雨", "窓", "一人"]]
HOME = [["音楽", "聞く", "落ち着く"], ["本", "読む", "考える"], ["一人", "静か", "考える"]]
DINNER = [["夜", "魚", "食べる", "おいしい"], ["夜", "パン", "食べる"]]
NIGHT = [["夜", "星", "空", "きれい"], ["夜", "月", "丸い", "静か"], ["布団", "眠い", "あたたかい"]]

POSITIVE = {"嬉しい", "楽しい", "気持ちいい", "おいしい", "笑う", "好き", "落ち着く"}
NEGATIVE = {"悲しい", "悔しい", "さみしい", "泣く", "怒る", "涙", "疲れる"}


def phase_of(t: int) -> str:
    name = PHASES[0][1]
    for start, nm in PHASES:
        if t >= start:
            name = nm
    return name


class Body:
    def __init__(self) -> None:
        self.hunger = 0.5
        self.fatigue = 0.0
        self.lonely = 0.0
        self.mood = 0.0          # 体からくる機嫌（快・不快の移動平均）
        self.log: list[tuple[int, int, str, float]] = []   # (日, ターン, 出来事, 快・不快)


class Life:
    """全員の1日を進める。world(who, t) を group_converse に渡して使う。"""

    def __init__(self, agents, seed: int = 0, eta_like: float = 0.1, tau: float = 10.0,
                 label_p: float = 0.5, enabled: bool = True) -> None:
        self.agents = agents
        self.rng = np.random.default_rng(seed + 777)
        self.bodies = [Body() for _ in agents]
        self.eta_like, self.tau, self.label_p = eta_like, tau, label_p
        self.enabled = enabled
        self.day = 0
        self.rain = False
        self.exp_result: list[tuple[int, str, bool]] = []
        self.addressed: set[str] = set()

    def new_day(self, day: int) -> None:
        self.day = day
        self.rain = bool(self.rng.random() < 0.3)
        for b in self.bodies:
            b.hunger = min(1.0, b.hunger + 0.4)   # 夜のあいだにおなかが空く

    def on_turn(self, t, turn) -> None:
        if turn.addressee:
            self.addressed.add(turn.addressee)

    # ---- 快・不快 --------------------------------------------------------------
    def _feel(self, k: int, ep: list[str], v: float, t: int, label: str | None) -> list[str]:
        ag, b = self.agents[k], self.bodies[k]
        b.mood += (v - b.mood) / self.tau
        ag.body_mood = b.mood
        ag.mood = ag.r_bar + ag.body_mood
        if ag.cfg.value and v != 0.0:
            for w in ep:
                i = ag.th.index[w]
                ag.like[i] = np.clip(ag.like[i] + self.eta_like * v, -ag.cfg.like_max, ag.cfg.like_max)
        b.log.append((self.day, t, " ".join(ep), round(float(v), 3)))
        if label and abs(v) >= 0.4 and self.rng.random() < self.label_p and label not in ep:
            ep = ep + [label]
        return ep

    def _pick(self, lst):
        return list(lst[int(self.rng.integers(len(lst)))])

    def world(self, who: int, t: int) -> list[str]:
        if not self.enabled:
            return []
        b, ag = self.bodies[who], self.agents[who]
        # 体の状態はターンごとに進む
        b.hunger = min(1.0, b.hunger + 0.03)
        b.fatigue = min(1.0, b.fatigue + 0.015)
        if ag.name in self.addressed:
            if b.lonely > 0.3:
                self._feel(who, ["友達", "話す"], b.lonely, t, "嬉しい")
            b.lonely = 0.0
        else:
            b.lonely = min(1.0, b.lonely + 0.05)
        if who == len(self.agents) - 1:
            self.addressed = set()
        ph = phase_of(t)
        ep: list[str] | None = None
        v = 0.0
        label = None
        if t == 1 or t == 16 or t == 41:          # 朝ごはん・昼ごはん・夕ごはん
            ep = self._pick(BREAKFAST if t == 1 else LUNCH if t == 16 else DINNER)
            v, label = b.hunger, "おいしい"
            b.hunger = 0.0
        elif t % 2:
            return []
        elif ph == "朝":
            ep = self._pick(MORNING)
        elif ph == "学校":
            if t == 20:                          # 実験の時間
                read = sum(ag.reading.values())
                ok = self.rng.random() < 0.3 + 0.5 * min(1.0, read / 60.0)
                ep = list(EXPERIMENT_OK if ok else EXPERIMENT_NG)
                v, label = (0.8, "嬉しい") if ok else (-0.8, "悔しい")
                self.exp_result.append((self.day, ag.name, bool(ok)))
            else:
                ep = self._pick(SCHOOL)
        elif ph == "放課後":
            ep = self._pick(PLAY_RAIN if self.rain else PLAY_SUN)
            if self.rain:
                v, label = -0.3, None
            else:
                v, label = 0.3, "楽しい"
        elif ph == "家":
            ep = self._pick(HOME)
            if b.lonely > 0.6:
                ep = ["一人", "さみしい"]
                v, label = -b.lonely, None
        else:
            ep = self._pick(NIGHT)
        # ずっとおなかが空いている・疲れているのは不快
        if b.hunger > 0.8:
            v -= 0.2
        if b.fatigue > 0.8 and v == 0.0:
            v, label = -0.3, "疲れる"
        if v < -0.3 and label is None:
            label = "悲しい"
        return self._feel(who, ep, v, t, label)

    def sleep(self) -> None:
        """寝ると疲れがとれる。疲れていたほど気持ちいい。"""
        if not self.enabled:
            return
        for k, (ag, b) in enumerate(zip(self.agents, self.bodies)):
            ep = self._feel(k, ["布団", "寝る", "夢"], b.fatigue, 50, "気持ちいい")
            ag.th.experience(ep)
            b.fatigue = 0.0
