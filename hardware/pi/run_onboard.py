"""【Raspberry Pi で動かす】脳も身体も Pi 1台で動かす（Mac なしで走らせたいとき）。

    python3 pi/run_onboard.py --seconds 60

最後に「実時間の何倍で回ったか」を表示する。1.0 倍を下回るなら Pi では計算が間に合っていない
（そのときは脳を Mac に置く分離型 = body_server.py + brain_host.py を使う）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.brainstem import Brainstem  # noqa: E402
from body.hal import PiBody  # noqa: E402
from body.link import brain_loop  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()
    body = PiBody()
    try:
        res = brain_loop(body, Brainstem(), a.seconds)
        print(f"最大の遅れ {res['worst_lag_ms']:.1f}ms、実時間の {res['speed_x']:.2f} 倍")
    finally:
        body.close()


if __name__ == "__main__":
    main()
