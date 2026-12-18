"""P0 の関門：何個のLIFニューロンまで実時間（1秒の脳活動を1秒以内）で回せるか。

ランダムにつながった興奮80%・抑制20%のネットワーク（大脳皮質でよく使う
「バランス型」の形）を作り、1秒ぶん（1000ステップ, dt=1ms）動かして時間を測る。
1ニューロンあたりの出力先の数（out）を変えて2通り測る。

    python experiments/bench_speed.py
    python experiments/bench_speed.py --sizes 1000 5000 10000 --out 100
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain.engine.lif import LIF, LIFParams  # noqa: E402


def run(n: int, out: int, steps: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n_exc = int(n * 0.8)
    targets = rng.integers(0, n, size=(n, out), dtype=np.int64)
    w = np.where(np.arange(n)[:, None] < n_exc, 0.6, -2.4).astype(np.float32)
    w = np.broadcast_to(w, (n, out)) * np.float32(100 / out)  # 入力の総量を out によらずそろえる
    pop = LIF(n, LIFParams(noise=3.0), rng=rng)
    drive = np.float32(14.0)
    spikes_total = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        idx = np.flatnonzero(pop.spikes)
        if idx.size:
            cur = np.bincount(targets[idx].ravel(), weights=w[idx].ravel(), minlength=n)
            pop.receive(cur.astype(np.float32))
        s = pop.step(drive)
        spikes_total += int(s.sum())
    wall = time.perf_counter() - t0
    sim_s = steps / 1000.0
    return {"neurons": n, "out_per_neuron": out, "wall_s_per_sim_s": wall / sim_s,
            "realtime": wall <= sim_s, "mean_rate_hz": spikes_total / n / sim_s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 3000, 10000, 30000, 100000])
    ap.add_argument("--out", type=int, nargs="+", default=[100, 1000])
    ap.add_argument("--save", default="results/bench_speed.json")
    a = ap.parse_args()
    rows = []
    print(f"計算機: {platform.machine()} / {platform.processor() or platform.platform()}")
    print(f"{'ニューロン数':>10} {'出力先':>6} {'1秒ぶんにかかった時間':>14} {'実時間?':>6} {'平均発火率':>8}")
    for out in a.out:
        for n in a.sizes:
            if n * out > 3e7:  # メモリと時間の都合で、大きすぎる組み合わせは飛ばす
                continue
            r = run(n, out)
            rows.append(r)
            print(f"{n:>10,} {out:>6} {r['wall_s_per_sim_s']:>12.2f}秒 {'はい' if r['realtime'] else 'いいえ':>6} {r['mean_rate_hz']:>7.1f}Hz")
    Path(a.save).parent.mkdir(parents=True, exist_ok=True)
    Path(a.save).write_text(json.dumps({"machine": platform.platform(), "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
