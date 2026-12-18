"""【Raspberry Pi で動かす】身体の係。センサーを Mac に送り、Mac からの命令でサーボを動かす。

    python3 pi/body_server.py --brain 192.168.1.20      # Mac の IP アドレス
    python3 pi/body_server.py --brain 127.0.0.1 --sim  # 実機なしで試す（仮想の身体）

止めるときは Ctrl+C。命令が 0.5 秒来ないと車輪は自動で止まる。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.link import BodyServer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", required=True, help="脳（Mac）の IP アドレス")
    ap.add_argument("--sim", action="store_true", help="仮想の身体を使う")
    a = ap.parse_args()
    if a.sim:
        from body.hal import SimBody
        body = SimBody()
    else:
        from body.hal import PiBody
        body = PiBody()
    print(f"身体の係を始めます。センサーの値を {a.brain} に送ります（Ctrl+C で止める）")
    BodyServer(body, a.brain).serve_forever()


if __name__ == "__main__":
    main()
