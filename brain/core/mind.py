"""考え続けて、言いたくなったら自分から話す。

入力がないあいだ、Thinker は1つずつ考える（ponder）。考えた結果しだいで、次の3つのどれかになる。
  聞く   先が分からないことにたまった「聞きたい」がしきい値を超えた → その出来事について質問する
  話す   今日の出来事から、だれにも聞いていない先を思いついた → 予想として言う
  黙る   どちらでもない → 何も言わずに、次のことを考える
何について・いつ話すかの台本はない。文の形（〜そうです／〜たらどうなるの？）は、まわりの人の話し方を聞いて覚える。

人が決めているところ：聞く・話す・黙るの3つがあること、聞くしきい値、入力した文を語に分ける規則、なんで／どうなるの の見分け。
"""
from __future__ import annotations

import re

from .think import Thinker

FUNC = ["が", "に", "を", "まし", "た", "そう", "です", "たら", "どう", "なる", "の", "？", "。"]
TAIL = {"話す": ["まし", "た", "。"], "予想": ["そう", "です", "。"], "聞く": ["たら", "どう", "なる", "の", "？"]}
_END = r"(ました|そうです|たらどうなるの|たらどうなる|たの|た)[。？?!！]*$"


def parse(text):
    """「ニアが傘を忘れました」→（言いたいこと, 種類）。語に分ける規則だけは人が書いた。"""
    t = text.strip().replace(" ", "").replace("　", "")
    why = re.match(r"^(なんで|どうして|なぜ)、?", t)
    if why:
        t = t[why.end():]
    m = re.search(_END, t)
    if not m:
        return None, None
    end, body = m.group(1), t[: m.start()]
    msg = []
    while True:
        p = re.match(r"^(.+?)(が|に|を)(?=.)", body)
        if not p or any(f == p.group(2) for _, f in msg):
            break
        msg.append((p.group(1), p.group(2)))
        body = body[p.end():]
    if not body or not msg:
        return None, None
    msg.append((body, "まし"))
    return tuple(msg), "なんで" if why else "どうなる" if end.startswith("たら") else "出来事"


class Mind:
    def __init__(self, seed=0, spare=150, ask_at=2.0, n_real=4000, n_hyp=1000, will=None, **kw):
        # まだ名前のない語の細胞。はじめて聞いた語に、空いている細胞を1組ずつ割り当てる
        self.t = Thinker([f"＿{i}" for i in range(spare)], FUNC, seed=seed, n_real=n_real, n_hyp=n_hyp, **{"prune": 0.5, **kw})
        self.free, self.ask_at = 0, ask_at
        self.today: list = []
        self.told: set = set()
        self.waiting = None
        self.want: list = []
        self.will = will                      # あれば、聞く・話す・黙るを Will（反応から覚える回路）が決める

    def _words(self, msg):
        m = self.t.mem
        for w, _ in msg:
            if w not in m.content:
                old = m.names[self.free]
                m.content[w] = m.content.pop(old)
                m.names[self.free] = w
                self.free += 1

    @staticmethod
    def toks(msg, style="話す"):
        return [x for p in msg[:-1] for x in p] + [msg[-1][0], *TAIL[style]]

    def overhear(self, msg, style):
        """まわりの人が予想したり質問したりする話し方を聞く。覚えるのは文の形だけ。"""
        self._words(msg)
        self.t.learn_style(self.toks(msg, style), style)

    def see(self, msg, cont=False):
        """出来事を見聞きする。cont=True なら、ひとつ前の出来事の続き。思っていた先と違えば驚く。"""
        self._words(msg)
        surprised = bool(cont and self.today and self.t.notice(self.today[-1], msg))
        self.t.hear(self.toks(msg), not cont)
        self.today.append(msg)
        self.told.add(tuple(sorted(msg)))
        return surprised

    def answer(self, msg, back=False):
        """聞かれたことに答える：この先どうなるか（back なら、なんでそうなったか）。"""
        self._words(msg)
        return self.t.foresee(msg, back)

    def _by_will(self, q, scene, th):
        """予想があるか・知らないことがあるか・まわりの様子（scene）から、何をするかを Will が選ぶ。"""
        a = self.will.choose(["予想がある" if self.want else "予想がない", "知らないことがある" if q is not None else "知らないことがない", *scene])
        if a == "聞く" and q is not None:
            self.t.asked(q)
            self.waiting = q
            return a, "".join(self.t.say(q, "聞く")), th
        if a == "話す" and self.want:
            self.said = self.want.pop(0)
            return a, "".join(self.t.say(self.said, "予想")), th
        return "黙る", "", th                 # 言うことがないのに口を開こうとしたときも、何も出ない

    def live(self, scene=()):
        """入力なしで1つ考える。(したこと, 言った文, 頭の中)"""
        th = self.t.ponder()
        # 今日の出来事から2つ以上先を思いついたら、言いたいことになる。1度に1つずつ、すぐ言えなければあとで言う
        if th.get("はじまり") and any(sorted(th["はじまり"]) == sorted(m) for m in self.today):
            for new in th["先"][1:]:
                k = tuple(sorted(new))
                if k not in self.told:
                    self.told.add(k)
                    self.want.append(new)
        q = self.t.curious(self.ask_at)
        if self.will is not None:
            return self._by_will(q, scene, th)
        if q is not None and self.waiting is None:
            self.t.asked(q)
            self.waiting = q
            return "聞く", "".join(self.t.say(q, "聞く")), th
        if self.want:
            self.said = self.want.pop(0)
            return "話す", "".join(self.t.say(self.said, "予想")), th
        return "黙る", "", th

    def sleep(self):
        self.t.sleep()
        self.today, self.want, self.told = [], [], set()
        self.waiting = None
