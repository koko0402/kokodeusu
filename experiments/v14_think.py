"""自分で考えて、聞いたことのない「2つ先」を新しい記憶にできるか。まちがいと分かったら取り下げられるか。

    python experiments/v14_think.py --seeds 0-19 --jobs 4

世界：4つの出来事の鎖が5本。どの出来事が何につながるかは個体ごとに乱数。となり合う2つ（A→B, B→C）だけを、
毎回ちがう人の場面として3回ずつ聞かせる。A と C がつながることは一度も聞かせない。
試験1：入力なしで考えたあと、**途中の B の記憶を止めて**「A の2つ先」を聞く（聞いたことのない人で）。
      選択肢は渡さず、誰が・誰に・何を・どうした が全部そろって正解。
      負例：2つ先がない出来事（鎖の3つ目・4つ目）で、何か答えてしまったら勘違い。
試験2：夜のあと、3本の鎖で B の先が別の出来事に変わる（新しい場面を3回聞く）。もう一度考えさせて、
      古い考えを取り下げて新しい考えに置きかえられるか。
比べるもの：考える／結合を変えずに考える／発火数は同じで時刻の関係だけ崩す
"""
from __future__ import annotations
import argparse, copy, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from think_world import CONTENT, FUNC, ONE, PEOPLE, TWO, World, kind_of, people, same
N_COMPARE, N_PONDER = 200, 240
CONDS = {"考える": {}, "結合を変えない": {"plastic": False}, "時刻を崩す": {"timing": False}}


def hear_scene(T, W, a, who, book):
    for k, e in enumerate([(a, who), W.step((a, who))]):
        book.append((T.hear(W.toks(e), k == 0), e[0]))


def probe(T, W, book, seen, seed, stop_b=True):
    """全20種類の出来事について、聞いたことのない人で「次」と「2つ先」を聞く。"""
    r = np.random.default_rng(seed + 77)
    out = []
    for a in ONE + TWO:
        while True:
            who = people(r, a)
            if (a, who) not in seen:
                break
        e = (a, who)
        b = W.step(e)
        c = W.step(b) if b else None
        row = {"a": "".join(a), "direct": None, "two": None, "false": None, "said": None}
        if b:
            row["direct"] = same(T.foresee(W.msg(e))["msg"], W.msg(b))
            if stop_b:
                for ev, t in book:
                    if t == b[0]:
                        T.block[ev] = True
        x = T.two_ahead(W.msg(e))
        T.block[:] = False
        if c:
            row["two"] = same(x, W.msg(c))
        else:
            row["false"] = x is not None
        row["said"] = None if x is None else "".join(w + f for w, f in x)
        row["kind"] = None if x is None else "".join(kind_of(x) or ("?",))
        out.append(row)
    return out


def rate(rows, k, only=None):
    v = [r[k] for r in rows if r[k] is not None and (only is None or r["a"] in only)]
    return float(np.mean(v)) if v else None


def summary(rows):
    return {k: rate(rows, k) for k in ("direct", "two", "false")}


def run(seed):
    from brain.core.think import Thinker
    W, r = World(seed), np.random.default_rng(seed)
    T = Thinker(CONTENT, FUNC, seed=seed, revise_all='--revise-all' in sys.argv)
    scenes = [(a, people(r, a)) for a in W.next for _ in range(3)]
    seen, book = set(scenes), []
    for i in r.permutation(len(scenes)):
        hear_scene(T, W, *scenes[i], book)
    T.compare(N_COMPARE)
    res = {"seed": seed, "考える前": summary(probe(T, W, book, seen, seed))}
    states = {}
    for name, kw in list(CONDS.items())[: 1 if '--fast' in sys.argv else 3]:
        S = copy.deepcopy(T)
        for k, v in kw.items():
            setattr(S, k, v)
        log = [S.ponder() for _ in range(N_PONDER)]
        rows = probe(S, W, book, seen, seed)
        ok = [same(l["仮説"], l["先"][1]) and W.next.get(W.next.get(kind_of(l["はじまり"]))) == kind_of(l["仮説"]) for l in log if l["仮説"]]
        res[name] = {**summary(rows), "仮説の数": len(ok), "仮説の正しさ": float(np.mean(ok)) if ok else None, "rows": rows}
        states[name] = S
    # --- 試験2：世界が変わる ---
    S = states["考える"]
    W2 = copy.deepcopy(W)
    changed = {}
    ch = [int(x) for x in r.permutation(3)[:2]] + [3 + int(r.integers(2))]       # 1人の鎖2本と、2人の鎖1本
    for c in ch:
        a, b, old, _ = W.chains[c]
        pool = [t for t in (ONE if c < 3 else TWO) if t not in W.chains[c]]
        W2.next[b] = pool[int(r.integers(len(pool)))]
        changed["".join(a)] = ("".join(old), "".join(W2.next[b]))
    S.sleep()
    for c in ch:
        for _ in range(3):
            b = W.chains[c][1]
            who = people(r, b)
            seen.add((b, who))
            hear_scene(S, W2, b, who, book)
    keep = {"".join(a) for a in W.next if W.next[a] in W.next and "".join(a) not in changed}
    # 変わったつながりより先（B の2つ先、変わった先の2つ先）も正解が変わるので、変わっていないものだけを「前の記憶」として見る
    keep = {k for k in keep if all("".join(t) != k or (W2.step((t, ("x", "y")[: 2 if t in TWO else 1])) and W2.next.get(W2.next[t]) == W.next[W.next[t]]) for t in W.next)}
    res["考える"]["変わらない所（世界が変わる前）"] = rate(res["考える"]["rows"], "two", keep)
    for name, n in (("考え直さない", 0), ("考え直す", N_PONDER)):
        Z = copy.deepcopy(S) if n else S
        if n:
            log = [Z.ponder() for _ in range(n)]
        rows = probe(Z, W2, book, seen, seed)
        old = [r_["kind"] == changed[r_["a"]][0] for r_ in rows if r_["a"] in changed]
        res[name] = {"新しい先を答えた": rate(rows, "two", changed), "古い先を答えた": float(np.mean(old)), "変わっていない所": rate(rows, "two", keep),
                     "取り下げた数": sum(bool(l["取り下げ"]) for l in log) if n else 0}
        if not n:
            S = copy.deepcopy(S)
    print(seed, json.dumps({k: ({a: b for a, b in v.items() if a != "rows"} if isinstance(v, dict) else v) for k, v in res.items()}, ensure_ascii=False), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v14_think.json")
    ap.add_argument("--fast", action="store_true", help="比べるものを省く（試し用）")
    ap.add_argument("--revise-all", action="store_true", help="直した版：1つ外れたら、似た出来事の仮説も取り下げる")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    t = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = []
        for x in ex.map(run, range(lo, hi + 1)):          # 1個体終わるごとに書き出す
            res.append(x)
            (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{time.time() - t:.0f}秒")
