"""【Mac で動かす】脳の係。Pi から届く感覚で反射の回路を動かし、サーボへの命令を返す。

    python3 pi/brain_host.py --body 192.168.1.30            # Pi の IP アドレス
    python3 pi/brain_host.py --body 127.0.0.1 --seconds 30  # 同じ機械で試すとき

1秒ごとに、各集団の発火率と「遅れ」（実時間からどれだけ遅れたか）を表示する。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.brainstem import Brainstem  # noqa: E402
from body.link import BrainClient, brain_loop  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True, help="身体（Raspberry Pi）の IP アドレス")
    ap.add_argument("--seconds", type=float, default=600.0)
    a = ap.parse_args()
    client = BrainClient(a.body)
    brain = Brainstem()

    def show(tick: int) -> None:
        if tick % 50 == 0:
            r = brain.rates()
            keys = ["前進", "危険", "曲がる左", "曲がる右", "下がる", "上丘", "驚き"]
            print(f"{tick * 0.02:6.1f}s 首 {brain.pan_servo.angle:6.1f}°  " +
                  "  ".join(f"{k} {r[k]:4.0f}" for k in keys), flush=True)

    try:
        res = brain_loop(client, brain, a.seconds, on_tick=show)
        print(f"おわり：最大の遅れ {res['worst_lag_ms']:.1f}ms、実時間の {res['speed_x']:.2f} 倍で回りました")
    finally:
        client.set_pulses({"pan": 1450.0, "left": 1500.0, "right": 1500.0})
        client.close()


if __name__ == "__main__":
    main()
