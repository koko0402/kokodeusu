"""実験A：仮想の部屋を歩き回らせ、ぶつかる回数と動き回れた広さを比べる。

    python experiments/sim_explore.py            # 本番（7条件 × 5シード × 120秒、4並列で約8分）
    python experiments/sim_explore.py --quick    # 動作確認（2条件 × 1シード × 20秒）

結果は results/explore.json と results/explore_raw_*.npz に保存し、plot_results.py で図にする。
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
from body.brainstem import Brainstem, Switches  # noqa: E402
from body.simrun import coverage, run  # noqa: E402
from body.world import World  # noqa: E402

RES = HW / "results"
CONDS = {
    "全部あり": {},
    "前の超音波なし": {"body_sonar": False},
    "超音波なし": {"sonar": False, "body_sonar": False},
    "バンパーなし": {"bumper": False},
    "超音波もバンパーもなし": {"sonar": False, "body_sonar": False, "bumper": False},
    "首を固定": {"scan": False, "orient": False},
    "随伴発射なし": {"efference_copy": False},
}


def one(args):
    name, seed, seconds = args
    world = World(seed=seed)
    brain = Brainstem(Switches(**CONDS[name]), seed=seed)
    o = run(world, brain, seconds, raster_s=3.0 if seed == 0 else 0.0)
    speed = (np.abs(o["u_l"]) + np.abs(o["u_r"])) / 2
    m = {
        "collisions_per_min": o["collisions"] / (seconds / 60),
        "coverage": coverage(o["x"], o["y"], world.size),
        "stopped_frac": float(np.mean(speed < 0.05)),
        "touching_frac": float(np.mean(o["touch"])),
        "startle_hz": float(np.mean(o["rates"]["驚き"])),
        "wall_s": o["wall_s"],
    }
    if seed == 0:
        np.savez_compressed(RES / f"explore_raw_{CONDS_KEYS[name]}.npz", x=o["x"], y=o["y"], t=o["t"],
                            pan=o["pan"], sonar=o["sonar"], u_l=o["u_l"], u_r=o["u_r"],
                            boxes=np.array(world.boxes), size=world.size,
                            raster_t=o["raster_t"], raster_i=o["raster_i"],
                            **{f"rate_{k}": v for k, v in o["rates"].items()})
    print(f"{name} seed{seed}: {m}", flush=True)
    return name, seed, m


CONDS_KEYS = {k: f"c{i}" for i, k in enumerate(CONDS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    if a.quick:
        jobs = [(n, 0, 20.0) for n in list(CONDS)[:2]]
    else:
        jobs = [(n, s, 120.0) for n in CONDS for s in range(5)]
    with Pool(4) as pool:
        out = pool.map(one, jobs)
    summary = {}
    for name, seed, m in out:
        summary.setdefault(name, {})[f"seed{seed}"] = m
    for name, d in summary.items():
        keys = next(iter(d.values())).keys()
        d["mean"] = {k: float(np.mean([v[k] for s, v in d.items() if s.startswith("seed")])) for k in keys}
    summary["_meta"] = {"seconds": jobs[0][2], "keys": CONDS_KEYS}
    (RES / ("explore_quick.json" if a.quick else "explore.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=1))
    for name in CONDS:
        if name in summary:
            m = summary[name]["mean"]
            print(f"{name:12s} ぶつかり {m['collisions_per_min']:.2f}回/分  触れたまま {m['touching_frac']*100:.0f}%  広さ {m['coverage']*100:.1f}%  "
                  f"止まっていた時間 {m['stopped_frac']*100:.0f}%  驚き {m['startle_hz']:.1f}Hz")


if __name__ == "__main__":
    main()
