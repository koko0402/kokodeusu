"""考える試験の世界：できごとのつながりを乱数で決める（常識では当てられない、作者も個体ごとの答えを書いていない）。"""
import numpy as np
PEOPLE = ["ノヴァ", "ニア", "ネオ", "シェエ", "母", "父", "兄", "妹"]
ONE = [("傘", "を", "忘れ"), ("雨", "に", "濡れ"), ("熱", "を", "出し"), ("薬", "を", "探し"), ("夜空", "を", "眺め"), ("星", "を", "見つけ"),
       ("鍵", "を", "落とし"), ("鍵", "を", "探し"), ("パン", "を", "食べ"), ("水", "を", "こぼし"), ("服", "を", "濡らし"), ("皿", "を", "壊し")]
TWO = [("本", "を", "貸し"), ("花", "を", "見せ"), ("お礼", "を", "伝え"), ("写真", "を", "見せ"), ("手紙", "を", "届け"), ("パン", "を", "分け"),
       ("傘", "を", "貸し"), ("道", "を", "教え")]
FUNC = ["が", "に", "を", "まし", "た", "そう", "です", "たら", "どう", "なる", "の", "？", "。"]
CONTENT = sorted(set(PEOPLE) | {w for o, _, v in ONE + TWO for w in (o, v)})


class World:
    """4つずつの鎖が5本（1人の出来事3本、2人の出来事2本）。並びは seed ごとに乱数で決まる。"""
    def __init__(self, seed):
        r = self.rng = np.random.default_rng(seed + 5000)
        one, two = [ONE[i] for i in r.permutation(12)], [TWO[i] for i in r.permutation(8)]
        self.chains = [one[i:i + 4] for i in (0, 4, 8)] + [two[i:i + 4] for i in (0, 4)]
        self.flip = {}                      # 2人の出来事では、次に動くのがどちらの人かもつながりごとに決まる
        self.next = {}
        for c in self.chains:
            for a, b in zip(c, c[1:]):
                self.next[a] = b
                self.flip[a] = bool(r.integers(2)) if a in TWO else False

    def step(self, ev):
        t, who = ev
        if t not in self.next:
            return None
        return self.next[t], (who[::-1] if self.flip[t] else who)

    @staticmethod
    def msg(ev):
        (o, p, v), who = ev
        m = [(who[0], "が")] + ([(who[1], "に")] if len(who) > 1 else []) + [(o, p), (v, "まし")]
        return tuple(m)

    @staticmethod
    def toks(ev, tail=("まし", "た", "。")):
        m = World.msg(ev)
        return [x for p in m[:-1] for x in p] + [m[-1][0], *tail]


class LoopWorld(World):
    """聞く試験の世界：4つの出来事が輪になったものが5本。どの出来事にも必ず「次」がある。"""
    def __init__(self, seed):
        super().__init__(seed)
        for c in self.chains:
            self.next[c[3]] = c[0]
            self.flip[c[3]] = bool(self.rng.integers(2)) if c[3] in TWO else False


def kind_of(msg):
    """文の中身から、どの出来事の種類かを調べる（採点用。脳には渡さない）。"""
    d = {f: w for w, f in msg}
    return next((t for t in ONE + TWO if t[2] == d.get("まし") and (t[0], t[1]) in msg), None)


def people(rng, t):
    return tuple(str(x) for x in rng.choice(PEOPLE, 2 if t in TWO else 1, replace=False))


def same(a, b):
    return a is not None and b is not None and sorted(a) == sorted(b)
