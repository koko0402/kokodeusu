"""実験C：体験で記憶ができ、その記憶で行動が変わるか（考える回路・感情をつないだ身体）。

手順（動物実験の「条件づけ → 選好テスト」と同じ）
  1. 体験   2.2m 四方の部屋（赤い箱2・青い箱2）で4分間すごす。
            赤は硬い（ぶつかるとバンパーが押されて痛い）、青は柔らかい（感圧センサーで心地よい）
  2. テスト 目の前 約60cm に赤か青の箱を1つだけ置き、8秒で触れるか・どこまで近づくかを見る。
            赤6回・青6回。テスト中は学習を止める
  3. 目を閉じて考える  感覚を切って考える回路だけを30秒動かし、〈赤〉の次に〈痛い〉を考えるかを見る

    python experiments/sim_life.py           # 本番（5条件 × 6個体、4並列で約30分）
    python experiments/sim_life.py --quick   # 動作確認（2条件 × 1個体、体験30秒）

結果は results/life.json と results/life_raw_*.npz。図は plot_life.py。
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW))
from body.mind import CONCEPTS, Mind, MindSwitches, approach_test, contact_events, live  # noqa: E402
from body.world import World  # noqa: E402

RES = HW / "results"
SWAP = {"red": "soft", "blue": "hard"}
CONDS = {
    "学習なし": ({"learn": False}, None),
    "全部あり": ({}, None),
    "思い出しなし": ({"recall": False}, None),
    "考えの舞台なし": ({"think": False}, None),
    "色の入れ替え": ({}, SWAP),
}
KEYS = {"学習なし": "nolearn", "全部あり": "full", "思い出しなし": "norecall",
        "考えの舞台なし": "nows", "色の入れ替え": "swap"}


def free_think(mind: Mind, ms: int = 30000) -> dict:
    """感覚を切って考える回路だけを動かす。舞台で燃えた概念の並び（移り変わり）を数える。"""
    th = mind.th
    th.reset_activity()
    th.workspace = True
    o = th.run(ms)
    seq = [int(x) for x in o["winner"] if x >= 0]
    runs = [seq[0]] if seq else []
    for x in seq[1:]:
        if x != runs[-1]:
            runs.append(x)
    trans = np.zeros((th.m, th.m))
    for a, b in zip(runs[:-1], runs[1:]):
        trans[a, b] += 1
    return {"order": runs, "trans": trans}


def one(args):
    name, seed, life_s, n_test = args
    sw, ck = CONDS[name]
    world = World(seed=seed, size=2.2, n_boxes=0, with_person=False, n_colored=2, color_kind=ck)
    mind = Mind(MindSwitches(**sw), seed=seed)
    o = live(world, mind, life_s)
    half = len(o["t"]) // 2
    life = {"hard_per_min": [len(contact_events(o["contact"][sl], 1)) / (life_s / 2 / 60)
                             for sl in (slice(0, half), slice(half, None))],
            "soft_per_min": [len(contact_events(o["contact"][sl], 2)) / (life_s / 2 / 60)
                             for sl in (slice(0, half), slice(half, None))],
            "learn_s": mind.learning_ms / 1000}
    tests = {}
    traj = {}
    for col in ("red", "blue"):
        rs = [approach_test(mind, col, t, color_kind=ck) for t in range(n_test)]
        tests[col] = {"touch": float(np.mean([r["touched"] for r in rs])),
                      "min_dist": float(np.mean([r["min_dist"] for r in rs])),
                      "fear": float(np.mean([r["fear"] for r in rs])),
                      "joy": float(np.mean([r["joy"] for r in rs]))}
        traj[col] = [(r["x"], r["y"], r["box"]) for r in rs[:3]]
    th = free_think(mind)
    A = mind.th.concept_assoc()
    m = {"life": life, "test": tests, "assoc": A.tolist(), "think_trans": th["trans"].tolist(),
         "think_len": len(th["order"]), "wall_s": o["wall_s"]}
    if seed == 0:
        np.savez_compressed(RES / f"life_raw_{KEYS[name]}.npz", t=o["t"], x=o["x"], y=o["y"],
                            fear=o["fear"], joy=o["joy"], contact=o["contact"], c_rate=o["c_rate"],
                            boxes=np.array(world.boxes), colors=np.array(world.box_color), size=world.size,
                            assoc=A, think_order=np.array(th["order"]),
                            **{f"tr_{c}_{i}_{k}": v for c, lst in traj.items()
                               for i, (x, y, b) in enumerate(lst) for k, v in (("x", x), ("y", y), ("box", np.array(b)))})
    print(f"{name} seed{seed}: life {life} test {tests}", flush=True)
    return name, seed, m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        names, seeds, life_s, n_test = ["学習なし", "全部あり"], [0], 30.0, 2
    else:
        names, seeds, life_s, n_test = list(CONDS), list(range(6)), 240.0, 6
    jobs = [(n, s, life_s, n_test) for n in names for s in seeds]
    RES.mkdir(exist_ok=True)
    with Pool(4) as p:
        out = p.map(one, jobs)
    res = {"life_s": life_s, "n_test": n_test, "concepts": CONCEPTS, "conds": {}}
    for name, seed, m in out:
        res["conds"].setdefault(name, {})[str(seed)] = m
    summ = {}
    for name, per in res["conds"].items():
        ms = list(per.values())
        f = lambda g: [g(m) for m in ms]  # noqa: E731
        summ[name] = {
            "red_touch": f(lambda m: m["test"]["red"]["touch"]),
            "blue_touch": f(lambda m: m["test"]["blue"]["touch"]),
            "red_dist": f(lambda m: m["test"]["red"]["min_dist"]),
            "blue_dist": f(lambda m: m["test"]["blue"]["min_dist"]),
            "red_fear": f(lambda m: m["test"]["red"]["fear"]),
            "blue_joy": f(lambda m: m["test"]["blue"]["joy"]),
            "hard_late": f(lambda m: m["life"]["hard_per_min"][1]),
            "hard_early": f(lambda m: m["life"]["hard_per_min"][0]),
        }
    res["summary"] = summ
    (RES / ("life_quick.json" if a.quick else "life.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for name, s in summ.items():
        print(name, {k: round(float(np.mean(v)), 2) for k, v in s.items()})


if __name__ == "__main__":
    main()
