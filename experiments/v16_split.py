"""Codex の指摘（2回目の相談）に答える追加試験：推論する所と、覚える所を分けて測る。合格ラインは決めていない（調べるための試験）。

    python experiments/v16_split.py --seeds 0-19 --jobs 4

v14 と同じ世界・同じ質問で、仮説をまだ1つも書いていない脳に、途中の B も使わせて「2つ先」をその場で考えさせる。
同時に、先がない出来事を「分からない」と言えるかを見る。
比べるもの：記憶の見比べをしない／見比べる（200回）／関係のない「次」と見比べる（200回）
"""
from __future__ import annotations
import argparse, copy, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from think_world import CONTENT, FUNC, ONE, PEOPLE, TWO, World, people, same
CONDS = {"見比べない": (0, False), "見比べる": (200, False), "関係ない次と見比べる": (200, True)}


def run(seed):
    from brain.core.think import Thinker
    W, r = World(seed), np.random.default_rng(seed)
    T = Thinker(CONTENT, FUNC, seed=seed)
    scenes = [(a, people(r, a)) for a in W.next for _ in range(3)]
    for i in r.permutation(len(scenes)):
        e = scenes[i]
        T.hear(W.toks(e), True)
        T.hear(W.toks(W.step(e)))
    res = {"seed": seed}
    for name, (n, sh) in CONDS.items():
        S = copy.deepcopy(T)
        S.compare(n, shuffle=sh)
        q = np.random.default_rng(seed + 77)
        one, two, unk = [], [], []
        for a in ONE + TWO:
            while True:
                who = people(q, a)
                if (a, who) not in set(scenes):
                    break
            e = (a, who)
            b = W.step(e)
            c = W.step(b) if b else None
            got = S.chain(W.msg(e), 2)
            if b:
                one.append(same(got[0]["msg"], W.msg(b)))
            else:
                unk.append(got[0]["msg"] is None)
            if c:
                two.append(len(got) > 1 and same(got[1]["msg"], W.msg(c)))
        g = lambda ps: float(np.mean([S.gain[S.cells(p)].mean() for p in ps]))
        res[name] = {"次": float(np.mean(one)), "その場で考えた2つ先": float(np.mean(two)), "先がないと分かる": float(np.mean(unk)),
                     "効き：人": g([(p, f) for p in PEOPLE for f in "がに"]), "効き：物と動き": g([(o, f) for o, f, _ in ONE + TWO] + [(v, "まし") for *_, v in ONE + TWO])}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v16_split.json")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, range(lo, hi + 1)))
    (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
