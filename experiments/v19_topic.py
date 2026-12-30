"""仮説30：考えて「新しく分かった」話題ほどまた考えたくなれば、答えの出ない話題に時間を使わなくなる。

    python experiments/v19_topic.py --seeds 60-79 --jobs 4

参考：Oudeyer, Kaplan, Hafner 2007（予想外れの大きさではなく、学びの進みを好奇心にする）、
      Mattar & Daw 2018（思い出す順番は「どれだけ良くなるか」で決まる）。
世界：鎖5本のうち1本（1人の出来事）は「でたらめ」で、次が毎回変わる。よく起きるので気になるが、考えても先は分からない。
脳は入力なしで60回だけ考える。どの話題がでたらめかは教えない。
比べるもの：進み／気になる（いままでの版：新しさと驚き）／でたらめに選ぶ／進みを無関係に流す（対照）
"""
from __future__ import annotations
import argparse, copy, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from think_world import CONTENT, FUNC, ONE, TWO, World, kind_of, people
from v14_think import probe, rate
N = 60
CONDS = {"進み": dict(drive="進み"), "気になる": dict(drive="気になる"), "でたらめ": dict(drive="でたらめ"), "進みを無関係に": dict(drive="進み", worth_random=True)}


def run(seed):
    from brain.core.think import Thinker
    W, r = World(seed), np.random.default_rng(seed)
    T = Thinker(CONTENT, FUNC, seed=seed)
    noisy = set(W.chains[0])
    scenes = [(a, people(r, a)) for a in W.next if a not in noisy for _ in range(3)] + [(a, people(r, a)) for a in W.chains[0] for _ in range(5)]
    seen, book = set(scenes), []
    for i in r.permutation(len(scenes)):
        a, who = scenes[i]
        nx = (ONE[int(r.integers(len(ONE)))], who) if a in noisy else W.step((a, who))
        book.append((T.hear(W.toks((a, who)), True), a))
        book.append((T.hear(W.toks(nx)), nx[0]))
    T.compare(200)
    learn = {"".join(a) for a in W.next if a not in noisy}
    res = {"seed": seed}
    for name, kw in CONDS.items():
        S = copy.deepcopy(T)
        for k, v in kw.items():
            setattr(S, k, v)
        log = [S.ponder() for _ in range(N)]
        waste = [kind_of(l["話題"]) in noisy if l["話題"] else True for l in log]
        res[name] = {"答えのない話題（前半）": float(np.mean(waste[:N // 2])), "答えのない話題（後半）": float(np.mean(waste[N // 2:])),
                     "2つ先": rate(probe(S, W, book, seen, seed), "two", learn), "話題の種類": len({kind_of(l["話題"]) for l in log if l["話題"]})}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="60-79")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v19_topic.json")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    res = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for x in ex.map(run, range(lo, hi + 1)):
            res.append(x)
            (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
