"""仮説29：いつ話し、いつ聞き、いつ黙るかを、決まりを書かなくても相手の反応だけで覚える。

    python experiments/v18_will.py --seeds 0-19 --jobs 4

相手が2人いる。1人は予想を聞くのが好き、もう1人は質問されるのが好き（どちらがどちらかは個体ごとに乱数）。
どちらにも「いまは話しかけないで」の合図が1つある（3つの合図のどれかは相手ごと・個体ごとに乱数）。脳にはどれも教えない。
反応：好きなことを言われた +1／好きでないことを言われた −0.3／だめな合図のとき −1／黙っていれば何も起きない。
50回ごとに相手が入れかわり、全部で1200回。最後の200回で、取れるはずの「うれしい」のうち何割を取れたかを見る。
頭の中の様子（予想があるか・知らないことがあるか）は、この試験では乱数で作る。考える回路とつないだ試験は v18_live.py。
比べるもの：覚える／退屈なし（黙り続けても疲れない）／他の個体の反応（反応の量は同じで、自分の行動とは無関係）／決まりどおり（いままでの版）
"""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FEAT = ["予想がある", "予想がない", "知らないことがある", "知らないことがない", "合図1", "合図2", "合図3", "相手1", "相手2"]
N, BLOCK, LAST = 1200, 50, 200


class Partners:
    def __init__(self, seed):
        r = np.random.default_rng(seed + 31000)
        self.like = ["話す", "聞く"] if r.integers(2) else ["聞く", "話す"]
        self.bad = [int(x) for x in r.permutation(3)[:2]]

    def react(self, p, cue, act):
        """act：実際に口に出したこと（話す・聞く・None）"""
        if act is None:
            return 0.0
        return -1.0 if cue == self.bad[p] else 1.0 if act == self.like[p] else -0.3


def state(idea, gap, cue, p):
    return [FEAT[0 if idea else 1], FEAT[2 if gap else 3], FEAT[4 + cue], FEAT[7 + p]]


def one(seed, cond, yoke=None, brain=False):
    from brain.core.will import Will
    P, r = Partners(seed), np.random.default_rng(seed)
    W = Will(FEAT, seed, **({"bore": 0.0} if cond == "退屈なし" else {}))
    got = np.zeros((N, 5))
    for t in range(N):
        p = (t // BLOCK) % 2
        idea, gap, cue = r.random() < 0.5, r.random() < 0.5, int(r.integers(3))
        if cond == "決まりどおり":                       # いままでの版：知らないことがあれば聞く、予想があれば話す
            a = "聞く" if gap else "話す" if idea else "黙る"
        else:
            a = W.choose(state(idea, gap, cue, p))
        said = a if (a == "話す" and idea) or (a == "聞く" and gap) else None
        rew = P.react(p, cue, said)
        best = float(cue != P.bad[p] and (idea if P.like[p] == "話す" else gap))
        if cond != "決まりどおり":
            W.feel(rew if yoke is None else yoke[t], int(r.integers(200, 1000)))
        got[t] = rew, best, cue == P.bad[p] and (idea or gap), cue == P.bad[p] and said is not None, p
    return W if brain else got


def score(g):
    return {"取れた割合": g[:, 0].sum() / g[:, 1].sum(), "だめな合図で話した": g[:, 3].sum() / max(g[:, 2].sum(), 1)}


def run(seed):
    res, raw = {"seed": seed}, {}
    other = one(seed + 500, "覚える")[:, 0]
    for c in ("覚える", "退屈なし", "他の個体の反応", "決まりどおり"):
        g = one(seed, c, other if c == "他の個体の反応" else None)
        res[c] = {**score(g[-LAST:]), "相手ごと": [score(g[-LAST:][g[-LAST:, 4] == p])["取れた割合"] for p in (0, 1)],
                  "経過": [score(g[i:i + 100])["取れた割合"] for i in range(0, N, 100)]}
    print(seed, {c: round(res[c]["取れた割合"], 2) for c in res if c != "seed"}, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v18_will.json")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, range(lo, hi + 1)))
    (ROOT / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for c in ("覚える", "退屈なし", "他の個体の反応", "決まりどおり"):
        print(c, *(round(float(np.mean([x[c][k] for x in res])), 3) for k in ("取れた割合", "だめな合図で話した")))
