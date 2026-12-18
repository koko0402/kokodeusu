"""【Raspberry Pi で動かす】センサーが動いているかの確認（10秒間、値を表示する）。

    python3 pi/sensor_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.hal import PiBody  # noqa: E402


def main() -> None:
    body = PiBody()
    t0 = time.time()
    n = {"frame": 0, "sonar": 0, "audio": 0}
    try:
        while time.time() - t0 < 10:
            s = body.poll()
            if "frame" in s:
                n["frame"] += 1
            for key, label in (("sonar", "首"), ("sonar_body", "前")):
                if key in s:
                    n["sonar"] += 1
                    d = s[key]
                    print(f"{label}の距離 {'測れない' if d is None else f'{d:5.1f}cm'}", end="  ")
            for a in s["audio"]:
                n["audio"] += 1
                if n["audio"] % 30 == 0:
                    print(f"音の大きさ {20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-9):5.1f}dB")
            time.sleep(0.01)
    finally:
        body.close()
    print(f"\n10秒間に届いた数：カメラ {n['frame']}（目安 300）、超音波 {n['sonar']}（2個合わせて目安 330）、"
          f"音 {n['audio']}（目安 625）")


if __name__ == "__main__":
    main()
