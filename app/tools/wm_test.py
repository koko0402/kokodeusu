"""作業記憶（聞いた話題を数秒覚えておく）で、考えが話題に沿って続くかを測る。

    python app/tools/wm_test.py app/individuals/main/thinker.npz --trials 40

3つの条件を、同じ乱数・同じ概念で比べる。
  ・対照         何も入れない
  ・聞くだけ     聞いた概念を250ms入れる（アプリの「聞く → 考える」）
  ・聞く＋記憶   さらに作業記憶で、その概念の連想に近い概念をひいきする（強さは4秒で1/e）

測るもの：0.5秒ごとに、「聞いた概念とその連想上位5つ」のうち2つ以上が舞台で
同時に燃えていた時間の割合（＝その話題について考えている時間）。
あわせて、6秒間に舞台で燃えた概念の種類（同じ考えに張りついていないか）。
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
from core.mind import (HEAR_CORTEX_MV, HEAR_MS, HEAR_STAGE, HEAR_SUPPRESS,  # noqa: E402
                       WM_GAIN, WM_TAU_MS)

SPAN_MS = 6000


def trial(d, A_norm, groups, c: int, mode: str, seed: int) -> np.ndarray:
    th = Thinker(list(d["concepts"]), ThinkerConfig(seed=seed))
    th.assoc.w[:] = d["w"]
    th.run(1500)
    grp = groups[c]
    mc = (th.of_c == c).astype(np.float32)
    mg = th.of_g == c
    bins = np.zeros(SPAN_MS // 500)
    seen: set[int] = set()
    acc = np.zeros(th.m)
    for ms in range(SPAN_MS):
        ext = 0.0
        if mode != "control" and ms < HEAR_MS:
            ext = mc * HEAR_CORTEX_MV
            th.G.receive(np.where(mg, HEAR_STAGE, -HEAR_SUPPRESS if ms < 100 else 0.0).astype(np.float32))
        if mode == "wm":
            st = float(np.exp(-ms / WM_TAU_MS))
            if st > 0.05:
                cc = np.bincount(th.of_c[th.C.spikes], minlength=th.m).astype(np.float32)
                th.G.receive((WM_GAIN * cc * st * A_norm[c])[th.of_g])
        _, sg = th.step(ext)
        acc += np.bincount(th.of_g[sg], minlength=th.m)
        if ms % 20 == 19:
            on = set(np.flatnonzero(acc / th.cfg.kg / 20 * 1000 >= 40).tolist())
            acc[:] = 0
            bins[ms // 500] += len(on & grp) >= 2
            seen |= on
    return np.append(bins / 25, len(seen))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("assoc", help="学習ずみの連想（app/individuals/<名前>/thinker.npz）")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    d = np.load(a.assoc)
    base = Thinker(list(d["concepts"]), ThinkerConfig(seed=0))
    base.assoc.w[:] = d["w"]
    A = base.concept_assoc()
    A_norm = A / np.maximum(A.max(axis=1, keepdims=True), 1e-6)
    np.fill_diagonal(A_norm, 1.0)
    groups = {c: set(np.argsort(-A[c])[:5].tolist()) | {c} for c in range(len(A))}
    rng = np.random.default_rng(a.seed)
    cases = [(int(rng.integers(len(A))), int(rng.integers(1000))) for _ in range(a.trials)]
    out = {"試行数": a.trials}
    for mode, name in (("control", "対照"), ("hear", "聞くだけ"), ("wm", "聞く＋記憶")):
        r = np.array([trial(d, A_norm, groups, c, mode, s) for c, s in cases])
        m = r.mean(axis=0)
        out[name] = {"0.5秒ごとの話題の割合": [round(float(x), 2) for x in m[:-1]],
                     "0〜3秒の平均": round(float(m[:6].mean()), 3),
                     "3〜6秒の平均": round(float(m[6:-1].mean()), 3),
                     "6秒で燃えた概念の種類": round(float(m[-1]), 1)}
        print(f"  {name} 終わり", file=sys.stderr)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
