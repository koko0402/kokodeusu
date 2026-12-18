"""【Raspberry Pi で動かす】サーボの調整。最初に必ずこれで1台ずつ確かめる。

    python3 pi/servo_test.py pan 1450     # 首を真ん中（パルス幅 µs）
    python3 pi/servo_test.py left 1500    # 左車輪が止まるか（回るなら trim を調整）
    python3 pi/servo_test.py sweep        # 首を左右にゆっくり振る

FS90R は 1500µs 前後で止まるが、個体差で少し回ることがある。止まる値を探して
body/brainstem.py の ContinuousServo(FS90R, trim_us=...) に書く。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    from adafruit_servokit import ServoKit
    kit = ServoKit(channels=16, frequency=50)
    ch = {"pan": 0, "left": 1, "right": 2}
    for c in ch.values():
        kit.servo[c].set_pulse_width_range(500, 2500)
    to_angle = lambda us: (us - 500) / 2000 * 180  # noqa: E731
    if sys.argv[1] == "sweep":
        for us in list(range(900, 2001, 50)) + list(range(2000, 899, -50)):
            kit.servo[ch["pan"]].angle = to_angle(us)
            time.sleep(0.05)
        kit.servo[ch["pan"]].angle = to_angle(1450)
        return
    name, us = sys.argv[1], float(sys.argv[2])
    kit.servo[ch[name]].angle = to_angle(us)
    print(f"{name} に {us:.0f}µs を出しています。3秒後に止めます")
    time.sleep(3)
    if name != "pan":
        kit.servo[ch[name]].angle = to_angle(1500)


if __name__ == "__main__":
    main()
