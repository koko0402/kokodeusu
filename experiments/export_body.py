"""脳が体を動かしているようすを記録し、箱庭（hakoniwa/body.js）で再生できる形にする。

    python experiments/export_body.py --minutes 40 --seed 11

1箱（4体）を暮らさせ、はじめの4分（覚える前）と最後の4分（覚えた後）を0.2秒ごとに残す。
位置・向き・歩数・発火率・欲求・ドーパミンは計算の値そのまま（表示用に丸めるだけ）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain.core.body_drive import NEEDS, BodyBrains, DriveConfig  # noqa: E402
from brain.core.garden import PLACES, Garden  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["ノヴァ", "ニア", "シェエ", "ネオ"]
HZ = 5


def snap(b: BodyBrains) -> np.ndarray:
    frac = np.minimum(b.last_step / b.step_ms, 0.98)
    return np.concatenate([
        np.round(np.stack([b.x, b.z], 1) * 100), np.round(np.degrees(b.yaw))[:, None],
        np.round((b.steps + frac) * 50)[:, None], b.doing[:, None], np.round(b.r_act), np.round(b.level * 100),
        np.round(b.r_mot), np.round(b.dop * 1000)[:, None], np.round(b.r_need)], axis=1).astype(int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--clip", type=float, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, default=ROOT / "hakoniwa/body-data.js")
    a = ap.parse_args()
    b = BodyBrains(Garden(), 1, a.seed, DriveConfig())
    n, c = int(a.minutes * 60), int(a.clip * 60)
    clips = []
    for label, start in (("覚える前", 0), ("覚えた後", n - c)):
        clips.append({"label": label, "from": start, "rows": [[] for _ in NAMES], "w": []})
    for s in range(n):
        cur = [k for k in clips if k["from"] <= s < k["from"] + c]
        for i in range(HZ):
            for _ in range(1000 // HZ):
                b.step()
            for k in cur:
                for m, r in enumerate(snap(b)):
                    k["rows"][m].append(r.tolist())
        if s % 5 == 0:
            for k in cur:
                k["w"].append(np.round(b.weights() * 100).astype(int).tolist())
        if s % 60 == 59:
            print((s + 1) // 60, "分", b.level.mean().round(3), flush=True)
    data = {"hz": HZ, "names": NAMES, "needs": NEEDS, "places": PLACES, "wmax": b.cfg.w_max, "w0": b.cfg.w0,
            "seed": a.seed, "clips": clips}
    a.out.write_text("window.HAKONIWA_BODY=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(a.out, a.out.stat().st_size)


if __name__ == "__main__":
    main()
