"""考える回路（Thinker）と、話す・聞く・黙るを覚える回路（Will）をつないで、通しで動かす（合格ラインは決めていない）。

    python experiments/v18_live.py --seeds 200-201 --jobs 2   # 40分ほど

1日に新しい出来事を4つ見て、そのあと入力なしで25回考える。毎日、相手が入れかわる（好みとだめな合図は v18_will と同じ決め方）。
予想を言ったら、当たっていて予想好きなら +1、外れか、予想が好きでない相手なら −0.3。質問には相手が本当の「次」を見せて答える。
Will は、つなぐ前に v18_will と同じやり方で相手と1200回やりとりして覚えてある（つないだあとも覚え続ける）。
比べるもの：覚える／決まりどおり（いままでの版）
"""
from __future__ import annotations
import argparse, copy, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from think_world import ONE, PEOPLE, TWO, World, kind_of, people
from v18_will import FEAT, Partners, one
DAYS, THINK = 8, 25


def truth(W, m):
    t = kind_of(m)
    who = tuple(w for f in ("が", "に") for w, g in m if g == f and w in PEOPLE)
    return (t, who) if t and len(who) == (2 if t in TWO else 1) else None


def life(M, W, P, seed, learn):
    r, log = np.random.default_rng(seed + 9), []
    starts = [t for t in ONE + TWO if t in W.next]
    for day in range(DAYS):
        p, ok = day % 2, set()
        for _ in range(4):
            e = (starts[int(r.integers(len(starts)))], None)
            e = (e[0], people(r, e[0]))
            M.see(W.msg(e))
            while e:
                ok.add(tuple(sorted(W.msg(e))))
                e = W.step(e)
        for _ in range(THINK):
            cue = int(r.integers(3))
            can = bool(M.want), M.t.curious(M.ask_at) is not None
            if learn:
                act, text, th = M.live([FEAT[4 + cue], FEAT[7 + p]])
            else:
                act, text, th = M.live()
            said = act if text else None
            good = True
            if act == "話す":
                good = tuple(sorted(M.said)) in ok
            rew = P.react(p, cue, said)
            if rew > 0 and not good:
                rew = -0.3
            if act == "聞く":
                e = truth(W, M.waiting)
                b = W.step(e) if e else None
                if b:
                    M.t.hear(M.toks(W.msg(e)), True)
                    M.t.hear(M.toks(W.msg(b)))
                elif e:
                    M.t.nothing_after(M.waiting)
                M.waiting = None
            if learn:
                M.will.feel(rew, int(r.integers(200, 1000)))
            log.append({"日": day, "相手": p, "合図": cue, "だめな合図": cue == P.bad[p], "言えた": can, "したこと": act, "文": text, "当たり": good, "反応": rew})
        M.sleep()
    return log


def run(seed):
    from brain.core.mind import Mind
    W, r, P = World(seed), np.random.default_rng(seed), Partners(seed)
    M = Mind(seed=seed, n_real=9000, prune=0.5, revise_all=False)
    for s in ("予想", "聞く"):
        for t in (ONE[0], TWO[0]):
            for _ in range(6):
                M.overhear(W.msg((t, people(r, t))), s)
    sc = [(a, people(r, a)) for a in W.next if W.next[a] != W.chains[0][3] for _ in range(3)]
    for i in r.permutation(len(sc)):
        M.see(W.msg(sc[i]))
        M.see(W.msg(W.step(sc[i])), True)
    M.t.compare(200)
    M.sleep()
    res = {"seed": seed, "好み": P.like, "だめな合図": P.bad}
    for name in ("覚える", "決まりどおり"):
        S = copy.deepcopy(M)
        S.will = one(seed, "覚える", brain=True) if name == "覚える" else None
        res[name] = life(S, W, P, seed, name == "覚える")
    f = lambda L: (round(sum(x["反応"] for x in L), 1), sum(bool(x["文"]) for x in L), round(float(np.mean([x["だめな合図"] for x in L if x["文"]] or [0])), 2))
    print(seed, {n: f(res[n]) for n in ("覚える", "決まりどおり")}, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="200-201")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v18_live.json")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, range(lo, hi + 1)))
    (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
