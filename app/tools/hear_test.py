"""聞いた言葉を考える回路に入れると、考えの舞台がそれに反応するかを測る。

    python app/tools/hear_test.py app/individuals/main/thinker.npz --trials 40

手順（1試行）
  1. 学習ずみの連想を持つ考える回路を、入力なしで1.5秒動かす（考えが流れている状態にする）
  2. ランダムに選んだ概念を、アプリと同じ強さで250ms入れる（入れない対照も同じ乱数で行う）
  3. 測るもの
     ・その概念が3秒以内に舞台で燃えたか（40Hz以上）
     ・入れ終わって0.3秒後から3秒後まで、その概念の連想上位5つが舞台で燃えていた時間の割合
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent))
sys.path.insert(0, str(APP))
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402
from core.mind import HEAR_CORTEX_MV, HEAR_MS, HEAR_STAGE, HEAR_SUPPRESS  # noqa: E402


def trial(d, A, c: int, inject: bool, seed: int) -> tuple[bool, float]:
    th = Thinker(list(d["concepts"]), ThinkerConfig(seed=seed))
    th.assoc.w[:] = d["w"]
    th.run(1500)
    rel = set(np.argsort(-A[c])[:5].tolist())
    hit, rel_win, n = False, 0, 0
    acc = np.zeros(th.m)
    for ms in range(3000):
        ext = 0.0
        if inject and ms < HEAR_MS:
            ext = np.where(th.of_c == c, HEAR_CORTEX_MV, 0.0).astype(np.float32)
            sup = -HEAR_SUPPRESS if ms < 100 else 0.0
            th.G.receive(np.where(th.of_g == c, HEAR_STAGE, sup).astype(np.float32))
        _, sg = th.step(ext)
        acc += np.bincount(th.of_g[sg], minlength=th.m)
        if ms % 20 == 19:
            on = set(np.flatnonzero(acc / th.cfg.kg / 20 * 1000 >= 40).tolist())
            acc[:] = 0
            hit |= c in on
            if ms > HEAR_MS + 300:
                n += 1
                rel_win += bool(on & rel)
    return hit, rel_win / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("assoc", help="学習ずみの連想（app/individuals/<名前>/thinker.npz）")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    d = np.load(a.assoc)
    base = Thinker(list(d["concepts"]), ThinkerConfig(seed=0))
    base.assoc.w[:] = d["w"]
    A = base.concept_assoc()
    rng = np.random.default_rng(a.seed)
    res = {True: [], False: []}
    for k in range(a.trials):
        c, s = int(rng.integers(len(d["concepts"]))), int(rng.integers(1000))
        for inj in (True, False):
            res[inj].append(trial(d, A, c, inj, s))
        print(f"  {k + 1}/{a.trials}", end="\r")
    out = {}
    for inj, name in ((True, "入れた"), (False, "入れない（対照）")):
        r = np.array(res[inj])
        out[name] = {"燃えた割合": round(float(r[:, 0].mean()), 3), "その後に連想が燃えていた時間": round(float(r[:, 1].mean()), 3)}
    print(json.dumps({"試行数": a.trials, **out}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
