"""「誰が・何を・どうした」を1回聞いて覚えられるか。

    python experiments/who_did_what.py        # → results/who_did_what.json（約2分）

出来事を N 個、1回ずつ聞かせてから「誰が猫を追いかけた？」「犬が何を追いかけた？」と聞く。
出来事は「犬が猫を／猫が鳥を／鳥が犬を 追いかけた」のように、3つで輪になる組で入れる。
「誰が猫を追いかけた？」に、言葉の集まりとしてしか覚えられない回路は「犬」と「鳥」を
区別できず、半分しか当たらない。
並びを入れかえた言い方（猫を犬が追いかけた）も半分混ぜる。
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.events import EventMemory  # noqa: E402

NOUNS = "犬 猫 鳥 兄 妹 先生 友達 母 父 子供 医者 店長".split()
VERBS = "追いかけ 呼ん 助け 見つけ 待っ 褒め 誘っ 叱っ".split()
FUNC = "が を た だ".split()
COND = {"全部あり": {}, "結びつきなし（言葉の集まり）": {"binding": False},
        "語順なし": {"order": False}, "学習なし": {"stdp": False}}


def past(v):
    return "だ" if v == "呼ん" else "た"


def say(s, v, o, flip):
    a, b = [s, "が"], [o, "を"]
    return (b + a if flip else a + b) + [v, past(v)]


def trial(args):
    cond, n, seed = args
    rng = np.random.default_rng(1000 * n + seed)
    m = EventMemory(NOUNS + VERBS, FUNC, seed=seed, **COND[cond])
    ev = []
    used = set()
    while len(ev) < n:
        a, b, c = (str(x) for x in rng.choice(NOUNS, 3, replace=False))
        v = str(rng.choice(VERBS))
        if any((x, v) in used for x in (a, b, c)):
            continue
        used |= {(a, v), (b, v), (c, v)}
        ev += [(a, v, b), (b, v, c), (c, v, a)]
    for i in rng.permutation(len(ev)):
        m.listen(say(*ev[i], flip=rng.random() < 0.5))
    ok = 0
    for s, v, o in ev:
        a, _ = m.ask([o, "を", v, past(v)], "が")
        b, _ = m.ask([s, "が", v, past(v)], "を")
        ok += (a == s) + (b == o)
    return cond, n, seed, ok / (2 * len(ev))


def main():
    jobs = [(c, n, s) for c in COND for n in (3, 6, 12, 24) for s in range(6)]
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(trial, jobs))
    res = {c: {n: [r for cc, nn, _, r in out if cc == c and nn == n] for n in (3, 6, 12, 24)} for c in COND}
    for c in res:
        print(c, {n: round(float(np.mean(v)), 3) for n, v in res[c].items()})
    (ROOT / "results" / "who_did_what.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
