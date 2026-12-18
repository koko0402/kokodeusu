"""仮想の部屋で回路を動かす（実機の main ループと同じ時間割）。

  ・回路         1ms ごと
  ・サーボ命令   20ms ごと（サーボの PWM は 50Hz）
  ・マイク       16ms ごと（256 サンプル @16kHz）
  ・カメラ       33ms ごと（30 コマ/秒）
  ・超音波       60ms ごと（HC-SR04 は 60ms 以上あけて測るのが推奨）。2個目は 30ms ずらす
  ・部屋の物理・バンパー   5ms ごと
"""

from __future__ import annotations

import time

import numpy as np

from .brainstem import Brainstem
from .world import World

REC_GROUPS = ["CPG左", "CPG右", "首左", "首右", "上丘", "危険", "曲がる左", "曲がる右", "下がる", "前進", "驚き"]


def run(world: World, brain: Brainstem, seconds: float, raster_s: float = 0.0,
        log_every_ms: int = 20) -> dict:
    n_ms = int(seconds * 1000)
    log = {k: [] for k in ["t", "x", "y", "th", "pan", "u_l", "u_r", "sonar", "bearing", "talking", "touch"]}
    rates = {k: [] for k in REC_GROUPS}
    counts = {k: 0 for k in REC_GROUPS}
    raster_t, raster_i = [], []
    t0 = time.perf_counter()
    d = None
    for ms in range(n_ms):
        if ms % 60 == 0:
            d = world.sonar()
            brain.ping(d)
        if ms % 60 == 30:   # 2個の超音波は 30ms ずらして鳴らす（同時だと互いの音を拾う）
            brain.ping_body(world.sonar(on_head=False))
        if ms % 33 == 0:
            brain.see(world.camera())
        if ms % 16 == 0:
            brain.hear(world.microphone())
        if ms % 5 == 0:
            brain.touch(*world.bumpers())
        s = brain.step(0.001)
        for k in REC_GROUPS:
            counts[k] += int(brain.c.get(k, s).sum())
        if ms < raster_s * 1000:
            idx = np.flatnonzero(s)
            raster_t.extend([ms] * idx.size)
            raster_i.extend(idx.tolist())
        if ms % 20 == 0:
            world.set_servos(brain.pan_servo.angle, brain.left.speed, brain.right.speed)
        if ms % 5 == 4:
            world.step(0.005)
        if ms % log_every_ms == 0:
            r = world.robot
            log["t"].append(ms / 1000)
            log["x"].append(r.x)
            log["y"].append(r.y)
            log["th"].append(r.th)
            log["pan"].append(brain.pan_servo.angle)
            log["u_l"].append(brain.left.speed)
            log["u_r"].append(brain.right.speed)
            log["sonar"].append(np.nan if d is None else d)
            b = world.person_bearing()
            log["bearing"].append(np.nan if b is None else np.rad2deg(b))
            log["talking"].append(bool(world.person.talking) if world.person else False)
            log["touch"].append(bool(r.touching))
            for k in REC_GROUPS:
                sl = brain.c.slices[k]
                rates[k].append(counts[k] / (sl.stop - sl.start) / (log_every_ms / 1000))
                counts[k] = 0
    wall = time.perf_counter() - t0
    out = {k: np.asarray(v) for k, v in log.items()}
    out["rates"] = {k: np.asarray(v) for k, v in rates.items()}
    out["raster_t"] = np.asarray(raster_t)
    out["raster_i"] = np.asarray(raster_i)
    out["wall_s"] = wall
    out["collisions"] = world.robot.collisions
    return out


def coverage(x: np.ndarray, y: np.ndarray, size: float, cell: float = 0.1) -> float:
    """ロボットの中心が通ったマスの割合（10cm 四方のマス、行ける場所に限らず全体で割る）。"""
    n = int(round(size / cell))
    ix = np.clip((x / cell).astype(int), 0, n - 1)
    iy = np.clip((y / cell).astype(int), 0, n - 1)
    return len(set(zip(ix.tolist(), iy.tolist()))) / (n * n)
