"""「知らない」と自分で気づいて、聞く価値のあることを聞けるか。

    python experiments/v15_ask.py --seeds 0-19 --jobs 4

世界：4つの出来事が輪になったものが5本（どの出来事にも次がある）。並びは個体ごとに乱数。
  知っている   12本の輪のつながりのうち、3回ずつ聞いた 10本
  変わった     3回聞いたあと、夜をはさんで1回だけ違う「次」を見たもの 2本
  知らない     出来事は何度も聞いたのに、その次だけ聞いたことがない 4本（聞けば役に立つ）
  一度きり     1回だけ聞いた出来事 4つ（次は知らないが、めったに起きない）
脳は入力なしで考え続け、自分で「聞きたい」と思ったら質問する。相手は、その出来事の本当の次を1場面だけ見せて答える。
比べるもの：考えて聞く／でたらめに選んで聞く（同じ数だけ、覚えている出来事から選ぶ）
見るもの：最初の6問のうち「知らない」「変わった」を聞いた割合。6問のあとの、ふだん起きる16種類の「次」の正答率。
"""
from __future__ import annotations
import argparse, copy, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from think_world import CONTENT, FUNC, ONE, PEOPLE, TWO, LoopWorld, kind_of, people, same
N_Q, MAX_PONDER = 6, 300


def probe(T, W, common, seen, seed):
    r = np.random.default_rng(seed + 78)
    out = {}
    for a in common:
        for _ in range(200):
            who = people(r, a)
            if (a, who) not in seen:
                break
        out["".join(a)] = same(T.foresee(W.msg((a, who)))["msg"], W.msg(W.step((a, who))))
    return out


def run(seed):
    from brain.core.think import Thinker
    W, r = LoopWorld(seed), np.random.default_rng(seed)
    T = Thinker(CONTENT, FUNC, seed=seed)
    rare_c = int(r.integers(5))
    label, scenes, seen = {}, [], set()
    for c, ch in enumerate(W.chains):
        for k, t in enumerate(ch):
            label[t] = "一度きり" if c == rare_c else ("知らない" if k == 3 else "知っている")
    known = [t for t in label if label[t] == "知っている"]
    changed = [known[int(i)] for i in r.permutation(len(known))[:2]]
    for t in label:
        if label[t] == "知っている":
            scenes += [(t, people(r, t)) for _ in range(3)]
        elif label[t] == "一度きり":
            scenes.append((t, people(r, t)))
    for i in r.permutation(len(scenes)):
        t, who = scenes[i]
        seen.add((t, who))
        T.hear(W.toks((t, who)), True)
        if label[t] == "知っている":
            T.hear(W.toks(W.step((t, who))))
    T.compare(200)
    T.sleep()
    for t in changed:                                   # 世界が変わり、1回だけ違う「次」を見る
        same_n = [x for x in (ONE if t in ONE else TWO) if x != t and x != W.next[t] and label[x] != "一度きり"]
        W.next[t] = same_n[int(r.integers(len(same_n)))]
        label[t] = "変わった"
        e = (t, people(r, t))
        seen.add(e)
        T.hear(W.toks(e), True)
        T.notice(W.msg(e), W.msg(W.step(e)))
        T.hear(W.toks(W.step(e)))
    common = [t for t in label if label[t] != "一度きり"]
    res = {"seed": seed, "聞く前": probe(T, W, common, seen, seed), "種類": {"".join(t): v for t, v in label.items()}}
    for cond in ("考えて聞く", "でたらめに聞く"):
        S = copy.deepcopy(T)
        rr = np.random.default_rng(seed + 31)
        asked, sn = [], set(seen)
        for step in range(MAX_PONDER):
            if len(asked) >= N_Q:
                break
            if cond == "考えて聞く":
                S.ponder()
                q = S.curious()
                if q is None:
                    continue
                S.asked(q)
            else:
                q = S.read(S._settle(rr.random(S.mem.ne), 0.1, S.real))
            t = kind_of(q)
            who = tuple(w for f in ("が", "に") for w, g in q if g == f and w in PEOPLE)
            if t is None or len(who) != (2 if t in TWO else 1):
                asked.append({"種類": "通じない質問", "文": "".join(w + f for w, f in q), "step": step})
                continue
            asked.append({"種類": label[t], "何": "".join(t), "文": "".join(S.say(q, "聞く")) if S.last_role.get("聞く") else "", "step": step})
            e = (t, who)
            sn.add(e)
            S.hear(W.toks(e), True)
            S.hear(W.toks(W.step(e)))
        res[cond] = {"質問": asked, "正答": probe(S, W, common, sn, seed)}
    f = lambda q: np.mean([x["種類"] in ("知らない", "変わった") for x in q]) if q else 0
    print(seed, "前", np.mean(list(res["聞く前"].values())).round(2), {c: ([x["種類"] for x in res[c]["質問"]], round(float(f(res[c]["質問"])), 2),
          round(float(np.mean(list(res[c]["正答"].values()))), 2)) for c in ("考えて聞く", "でたらめに聞く")}, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v15_ask.json")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    t = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = []
        for x in ex.map(run, range(lo, hi + 1)):          # 1個体終わるごとに書き出す
            res.append(x)
            (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"{time.time() - t:.0f}秒")
