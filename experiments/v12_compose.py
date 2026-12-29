"""聞かせていない組み合わせを、文で言えるか（決めた小さな世界で）。

    python experiments/v12_compose.py

4つの形の文がある小さな世界を作る。
  渡す形   「A が B に C を 渡し まし た 。」（渡し・見せ・貸し）
  する形   「A が C を 食べ まし た 。」（食べ・買い・読み）
  行く形   「A が B と P に 行き まし た 。」
  好き形   「A は C が 好き です 。」
わざと聞かせない組み合わせを決めておく（ノヴァがニアに〜、ネオがシェエに〜、母が駅に行く、父が〜を読む、ニアは〜が好き）。
聞かせる文から N 個を1回ずつ聞かせ、聞かせていない組み合わせの場面を「言いたいこと」（語＋つなぎの語の組）として
渡して、文で言わせる。どれも聞いたことのない文になる。

比べるもの
  A 再生        ：言いたいことを手がかりに、いちばん近い出来事を思い出してそのまま言う（events.py＋replay.py）
  B 入れ替え    ：Aで思い出した文の、役の違う語だけを口に出すときに入れ替える（replay.py の swap）
  C 文法の細胞  ：固有の語を持たない文法の細胞がつなぎの語の順番を言い、語は言いたいことから入る（grammar.py）
  E 決まりで作る：4つの形を人が書いたもの（神経回路ではない。上限の目安）
乱数を5通り変えて、平均と標準偏差を出す。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
PEOPLE = ["ノヴァ", "ニア", "ネオ", "シェエ", "母", "父"]
THINGS = ["本", "パン", "コップ", "花", "手紙", "写真"]
GIVE, DO, PLACES = ["渡し", "見せ", "貸し"], ["食べ", "買い", "読み"], ["公園", "学校", "駅"]
FUNC = ["が", "に", "を", "と", "は", "まし", "た", "です", "。"]


def world():
    s = []
    for a, b in itertools.permutations(PEOPLE, 2):
        for c in THINGS:
            for v in GIVE:
                s.append(("渡す形", (a, b, c, v), [a, "が", b, "に", c, "を", v, "まし", "た", "。"]))
        for p in PLACES:
            s.append(("行く形", (a, b, p), [a, "が", b, "と", p, "に", "行き", "まし", "た", "。"]))
    for a in PEOPLE:
        for c in THINGS:
            for v in DO:
                s.append(("する形", (a, c, v), [a, "が", c, "を", v, "まし", "た", "。"]))
            s.append(("好き形", (a, c), [a, "は", c, "が", "好き", "です", "。"]))
    return s


def held(kind, k):
    return (kind == "渡す形" and k[:2] in (("ノヴァ", "ニア"), ("ネオ", "シェエ"))) or \
           (kind == "行く形" and k[0] == "母" and k[2] == "駅") or (kind == "する形" and k[0] == "父" and k[2] == "読み") or \
           (kind == "好き形" and k[0] == "ニア")


def rule(kind, msg):
    w = {f: x for x, f in msg}
    if kind == "渡す形":
        return [w["が"], "が", w["に"], "に", w["を"], "を", w["まし"], "まし", "た", "。"]
    if kind == "行く形":
        return [w["が"], "が", w["と"], "と", w["に"], "に", w["まし"], "まし", "た", "。"]
    if kind == "する形":
        return [w["が"], "が", w["を"], "を", w["まし"], "まし", "た", "。"]
    return [w["は"], "は", w["が"], "が", w["です"], "です", "。"]


def run(args):
    from brain.core.events import EventMemory
    from brain.core.grammar import GrammarSpeaker
    from brain.core.replay import SeqReplay
    n, seed = args
    rng = np.random.default_rng(seed)
    allw = world()
    train = [x for x in allw if not held(x[0], x[1])]
    test = [x for x in allw if held(x[0], x[1])]
    train = [train[i] for i in rng.permutation(len(train))[:n]]
    test = [test[i] for i in rng.permutation(len(test))[:40]]
    content = sorted({w for _, _, s in allw for w in s if w not in FUNC})
    m = EventMemory(content, FUNC, seed=seed)
    rp = SeqReplay(sorted({w for _, _, s in allw for w in s}), m.ne, seed=seed, func=FUNC)
    gs = GrammarSpeaker(FUNC, seed=seed)
    for _, _, s in train:
        m.listen(s)
        rp.learn(s, m.last)
        gs.learn(s)
    heard = {tuple(s) for _, _, s in train}
    out = {k: [] for k in ("A 再生", "B 入れ替え", "C 文法の細胞", "E 決まりで作る")}
    ex = []
    for kind, key, s in test:
        _, msg = GrammarSpeaker.parse(s, set(FUNC))
        cue = [w for p in msg for w in p]
        ed, _ = m.recall(cue)
        ev = np.nonzero(ed > 0)[0]
        a = rp.say(ev)
        want = {f: w for w, f in msg}
        plain = GrammarSpeaker.parse(a, set(FUNC))[1]
        swap = {w: want[f] for w, f in plain if f in want and want[f] != w}
        b = rp.say(ev, swap=swap) if swap else a
        c = gs.say(msg)
        e = rule(kind, msg)
        for k, got in zip(out, (a, b, c, e)):
            out[k].append(got == s)
        if len(ex) < 6:
            ex.append({"言いたいこと": " ".join(f"{w}+{f}" for w, f in msg), "正しい文": "".join(s),
                       "A": "".join(a), "B": "".join(b), "C": "".join(c)})
    assert not any(tuple(s) in heard for _, _, s in test)
    return n, seed, {k: float(np.mean(v)) for k, v in out.items()}, ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="5,10,20,40,80,160")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = [(int(n), s) for n in a.ns.split(",") for s in range(a.seeds)]
    t = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, jobs))
    print(f"{time.time() - t:.0f}秒")
    summ = {}
    for n in sorted({r[0] for r in res}):
        rs = [r[2] for r in res if r[0] == n]
        summ[n] = {k: [float(np.mean([x[k] for x in rs])), float(np.std([x[k] for x in rs]))] for k in rs[0]}
        print(n, "文聞いたとき", {k: f"{v[0]*100:.0f}±{v[1]*100:.0f}%" for k, v in summ[n].items()})
    big = max(summ)
    for e in [r[3] for r in res if r[0] == big][0]:
        print(e)
    (R / "v12_compose.json").write_text(json.dumps({"まとめ": summ, "例": [r[3] for r in res if r[0] == big][0]},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
