"""仮説28：外れた予想の記憶だけをその場で弱めれば、「古さの見分け方」を人が書かなくても、古い考えを捨てられる。

    python experiments/v17_prune.py --seeds 60-79 --jobs 4

参考：Kim, Lewis-Peacock, Norman, Turk-Browne 2014 (PNAS)。人は、予想したのに現れなかったものほど忘れる。
世界と質問は v14 の試験2と同じ（鎖の3本で B の先が変わり、新しい場面を3回見る）。
比べるもの
  似た記憶を探す     これまでの版（revise_all）。人が書いた「似た出来事の仮説も取り下げる」手順
  外れた予想を弱める 今回の版。予想が外れた瞬間に燃えていた結合だけを弱める。取り下げの手順は使わない
  関係ない所を弱める 対照。同じ回数だけ、関係のない結合を弱める
"""
from __future__ import annotations
import argparse, copy, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from think_world import CONTENT, FUNC, ONE, TWO, World, people
from v14_think import probe, rate, summary, hear_scene
N1, N2 = 120, 120
CONDS = {"似た記憶を探す": dict(revise_all=True, prune=0.0), "外れた予想を弱める": dict(prune=0.5), "関係ない所を弱める": dict(prune=0.5, prune_random=True)}


def run(seed):
    from brain.core.think import Thinker
    W, r = World(seed), np.random.default_rng(seed)
    T = Thinker(CONTENT, FUNC, seed=seed)
    scenes = [(a, people(r, a)) for a in W.next for _ in range(3)]
    seen, book = set(scenes), []
    for i in r.permutation(len(scenes)):
        hear_scene(T, W, *scenes[i], book)
    T.compare(200)
    for _ in range(N1):
        T.ponder()
    first = probe(T, W, book, seen, seed)
    W2, changed = copy.deepcopy(W), {}
    ch = [int(x) for x in r.permutation(3)[:2]] + [3 + int(r.integers(2))]
    for c in ch:
        a, b, old, _ = W.chains[c]
        pool = [t for t in (ONE if c < 3 else TWO) if t not in W.chains[c]]
        W2.next[b] = pool[int(r.integers(len(pool)))]
        changed["".join(a)] = ("".join(old), "".join(W2.next[b]))
    T.sleep()
    news = []
    for c in ch:
        for _ in range(3):
            news.append((W.chains[c][1], people(r, W.chains[c][1])))
    seen |= set(news)
    keep = {"".join(t) for t in W.next if W.next[t] in W.next and W2.next.get(t) == W.next[t]
            and W2.next.get(W2.next[t]) == W.next[W.next[t]] and "".join(t) not in changed}
    res = {"seed": seed, "変わる前": summary(first)}
    for name, kw in CONDS.items():
        S, bk = copy.deepcopy(T), list(book)
        for k, v in kw.items():
            setattr(S, k, v)
        surprised = 0
        for e in news:
            bk.append((S.hear(W2.toks(e), True), e[0]))
            surprised += S.notice(W2.msg(e), W2.msg(W2.step(e)))
            bk.append((S.hear(W2.toks(W2.step(e))), W2.step(e)[0]))
        res[name] = {"弱めた数": getattr(S, "pruned", 0)}
        for when, n in (("見た直後", 0), ("考えたあと", N2)):
            for _ in range(n):
                S.ponder()
            rows = probe(S, W2, bk, seen, seed)
            res[name][when] = {"新しい先": rate(rows, "two", changed), "古い先": float(np.mean([x["kind"] == changed[x["a"]][0] for x in rows if x["a"] in changed])),
                         "変わらない所": rate(rows, "two", keep), "となり": rate(rows, "direct"), "勘違い": rate(rows, "false"), "驚いた回数": surprised}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="60-79")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v17_prune.json")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    res = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for x in ex.map(run, range(lo, hi + 1)):
            res.append(x)
            (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
