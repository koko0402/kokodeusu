"""実験D：隠れた物を覚えて探す（遅延反応課題）。考えの舞台は「見えない物を覚えておく」役に立つか。

サルの作業記憶の実験（遅延反応課題）と同じ手順にした。
  1. 見せる   ロボットの左前か右前（±25°、約60cm）に青い箱を 0.6 秒だけ見せる
  2. 隠す     箱の前に灰色の板を下ろす（色が見えなくなる）。待ち時間 D 秒。この間は車輪を止めておく
             （体の向きで覚えてしまうのを防ぐため）
  3. 探す     車輪を動かしてよい合図。0.8 秒のあいだに体が左右どちらへ 10° 以上向いたかで答えとする
             10° 未満なら「答えなし」（正解には数えない）

覚えておく手がかりは〈左〉〈右〉の概念（色の付いた物が画面の左端・右端にあると発火）だけ。
皮質の概念集団は自分だけでは数十ミリ秒で静まるので、待ち時間のあいだ覚えていられるかは
考えの舞台（燃え続ける集団）しだい、というのが試したいこと。

    python experiments/sim_hidden.py          # 本番（4条件 × 3個体 × 待ち時間5段階 × 20回、約15分）
    python experiments/sim_hidden.py --quick  # 動作確認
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
from body.mind import Mind, MindSwitches  # noqa: E402
from body.world import World  # noqa: E402

RES = HW / "results"
DELAYS = [0.2, 0.5, 1.0, 2.0, 4.0]
CONDS = {"舞台なし": {"think": False}, "舞台あり": {"think": True},
         "ゲート（入れ直しなし）": {"think": True, "hold": True, "hold_refresh": False},
         "ゲート＋入れ直し": {"think": True, "hold": True}}


def trial(mind: Mind, side: int, delay: float, k: int, cue_s: float = 0.6, go_s: float = 0.8) -> dict:
    """side=+1 なら左、-1 なら右に箱を見せる。"""
    w = World(seed=20_000 + k, size=2.2, n_boxes=0, with_person=False)
    r = w.robot
    r.x, r.y, r.th = 0.6, 1.1, 0.0
    a = np.deg2rad(25.0) * side
    cx, cy = r.x + 0.6 * np.cos(a), r.y + 0.6 * np.sin(a)
    w.add_box(cx - 0.11, cy - 0.11, 0.22, "blue")
    mind.th.reset_activity()
    mind._seen_ms, mind._hold_ms = 1, -1
    mind.g_rate[:] = 0
    mind.c_rate[:] = 0
    mind.drive[:] = 0
    mind.bs.left.speed = mind.bs.right.speed = 0.0
    mind.bs.sw.wheels = False
    n_cue, n_hide = int(cue_s * 1000), int((cue_s + delay) * 1000)
    n_all = n_hide + int(go_s * 1000)
    th0 = None
    trace = []
    side_rate = []
    for ms in range(n_all):
        if ms == n_cue:   # 灰色の板で隠す
            w.rgb[-4:] = 110.0
            w.shade[-4:] = 110.0
        if ms == n_hide:
            mind.bs.sw.wheels = True
            th0 = r.th
        if ms % 60 == 0:
            mind.ping(w.sonar())
        if ms % 60 == 30:
            mind.ping_body(w.sonar(on_head=False))
        if ms % 33 == 0:
            mind.see(w.camera_rgb())
        if ms % 5 == 0:
            mind.touch(*w.bumpers(), w.soft_touch())
        mind.step()
        if ms % 20 == 0:
            b = mind.bs
            w.set_servos(b.pan_servo.angle, b.left.speed, b.right.speed)
        if ms % 5 == 4:
            w.step(0.005)
        if ms % 50 == 0:
            side_rate.append((float(mind.c_rate[mind.ci["左"]]), float(mind.c_rate[mind.ci["右"]])))
            trace.append(r.th)
    dth = float(np.rad2deg(r.th - th0))
    choice = 1 if dth > 10 else (-1 if dth < -10 else 0)
    return {"side": side, "delay": delay, "dth": dth, "choice": choice, "correct": choice == side,
            "side_rate": side_rate}


def one(args):
    name, seed, delays, n = args
    mind = Mind(MindSwitches(learn=False, **CONDS[name]), seed=seed, side_memory=True)
    out = {}
    raw = {}
    for d in delays:
        rs = [trial(mind, 1 if i % 2 == 0 else -1, d, k=seed * 1000 + i) for i in range(n)]
        out[str(d)] = {"correct": float(np.mean([x["correct"] for x in rs])),
                       "none": float(np.mean([x["choice"] == 0 for x in rs])),
                       "wrong": float(np.mean([x["choice"] == -x["side"] for x in rs]))}
        raw[str(d)] = [x["side_rate"] for x in rs[:2]]
    print(name, seed, {d: round(v["correct"], 2) for d, v in out.items()}, flush=True)
    return name, seed, out, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    delays, n, seeds = (([0.2, 2.0], 4, [0]) if a.quick else (DELAYS, 20, [0, 1, 2]))
    jobs = [(c, s, delays, n) for c in CONDS for s in seeds]
    with Pool(4) as p:
        res = p.map(one, jobs)
    out = {"delays": delays, "n": n, "conds": {}, "raw": {}}
    for c, s, o, raw in res:
        out["conds"].setdefault(c, {})[str(s)] = o
        out["raw"].setdefault(c, {})[str(s)] = raw
    RES.mkdir(exist_ok=True)
    (RES / ("hidden_quick.json" if a.quick else "hidden.json")).write_text(json.dumps(out, ensure_ascii=False))
    for c, per in out["conds"].items():
        print(c, {d: round(float(np.mean([per[s][str(d)]["correct"] for s in per])), 2) for d in delays})


if __name__ == "__main__":
    main()
