"""実験B：その場に止まったまま、歩き回る人の方へ首を向けられるか（定位反射）。

車輪は止め、首だけ動かす。人が視野（左右 33°）の中にいた時間の割合と、
視野にいたときの首の向きと人の方向のずれを比べる。

    python experiments/sim_orient.py           # 本番（4条件 × 3シード × 60秒）
    python experiments/sim_orient.py --quick   # 動作確認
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
from body.simrun import run  # noqa: E402
from body.world import CAM_FOV, World  # noqa: E402

RES = HW / "results"
CONDS = {
    "全部あり": {"wheels": False},
    "上丘なし（首振りだけ）": {"wheels": False, "orient": False},
    "前庭の抑制なし": {"wheels": False, "vestibular_gate": False},
    "首振りなし（上丘だけ）": {"wheels": False, "scan": False},
}
KEYS = {k: f"o{i}" for i, k in enumerate(CONDS)}


def one(args):
    name, seed, seconds = args
    world = World(seed=100 + seed)
    # 箱のない部屋の左寄りにロボットを置き、人はロボットの前（右側の半分）だけを歩く。
    # ロボットは体の向きを変えられないので、後ろに回られると原理的に見えないため
    world.boxes = []
    world.segs, world.shade = world.segs[:4], world.shade[:4]
    world.robot.x, world.robot.y, world.robot.th = 0.6, world.size / 2, 0.0
    rng = np.random.default_rng(seed)

    def front_point(away_from=None):
        return float(rng.uniform(1.3, world.size - 0.3)), float(rng.uniform(0.3, world.size - 0.3))
    world._free_point = front_point
    world.person.x, world.person.y = front_point()
    world.person.target = front_point()
    brain = Brainstem(Switches(**CONDS[name]), seed=seed)
    o = run(world, brain, seconds)
    b = o["bearing"]
    half = np.rad2deg(CAM_FOV / 2)
    vis = np.abs(b) < half
    m = {"visible_frac": float(np.mean(vis)),
         "abs_err_deg_when_visible": float(np.mean(np.abs(b[vis]))) if vis.any() else float("nan"),
         "abs_err_deg_all": float(np.mean(np.abs(b))),
         "sc_hz": float(np.mean(o["rates"]["上丘"]))}
    if seed == 0:
        np.savez_compressed(RES / f"orient_raw_{KEYS[name]}.npz", t=o["t"], bearing=b, pan=o["pan"],
                            sc=o["rates"]["上丘"], talking=o["talking"])
    print(f"{name} seed{seed}: {m}", flush=True)
    return name, seed, m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    jobs = ([(n, 0, 15.0) for n in CONDS] if a.quick
            else [(n, s, 60.0) for n in CONDS for s in range(3)])
    with Pool(4) as pool:
        out = pool.map(one, jobs)
    summary: dict = {}
    for name, seed, m in out:
        summary.setdefault(name, {})[f"seed{seed}"] = m
    for name, d in summary.items():
        keys = next(iter(d.values())).keys()
        d["mean"] = {k: float(np.nanmean([v[k] for s, v in d.items() if s.startswith("seed")])) for k in keys}
    summary["_meta"] = {"seconds": jobs[0][2], "keys": KEYS, "chance_visible": float("nan")}
    (RES / ("orient_quick.json" if a.quick else "orient.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=1))
    for name in CONDS:
        m = summary[name]["mean"]
        print(f"{name}: 視野に入っていた時間 {m['visible_frac']*100:.0f}%  "
              f"ずれ（視野内） {m['abs_err_deg_when_visible']:.1f}°  上丘 {m['sc_hz']:.1f}Hz")


if __name__ == "__main__":
    main()
