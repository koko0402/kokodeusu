"""仮説H17：体の欲求と行動の結びつきは、箱庭で暮らすうちに自分で覚えられるか（2026-12-22）。

予定表も「空腹なら食卓へ」という決まりも与えない。4体1組を箱庭で暮らさせ、次の条件を比べる。

  learn     学習あり
  nolearn   学習なし（欲求→行動の結合は初めの、全部同じ強さのまま）
  shuffle   ドーパミンを別の組の個体のものと入れ替える（量は同じで、自分の行動と関係がない）
  rule      人が書いた決まり（いちばん強い欲求の場所へ、いちばん濃いにおいをたどって歩く）。比べる目安

使い方：
  python experiments/body_life.py learn --minutes 40 --boxes 8 --seed 0
結果は results/body_life/条件_seed.npz（1秒ごとの記録）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain.core.body_drive import A, BOOK, CAT, EAT, FRIEND, SLEEP, BodyBrains, DriveConfig  # noqa: E402
from brain.core.garden import Garden  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/body_life"
SERVES = {0: (EAT,), 1: (SLEEP,), 2: (FRIEND,), 3: (CAT, BOOK)}   # 欲求 → それを満たせる場所


class RuleBrains(BodyBrains):
    """神経回路の代わりに決まりで動く体。体と箱庭の計算は同じものを使う。"""

    def step(self) -> None:
        if self.t % 20 == 0:
            self.sense()
            if self.t == 0:
                self.goal = np.full(self.M, -1)
            m = np.arange(self.M)
            q = self.level.argmax(1)
            want = np.where(q < 3, q, np.where(self.dist[:, CAT] < self.dist[:, BOOK], CAT, BOOK))
            served = np.array([0, 1, 2, 3, 3])
            # 着いて満たされるか、歩き始めるまでは決め直さない（途中で迷わない）
            done = (self.goal < 0) | (self.level[m, served[self.goal]] < 0.05)
            self.goal = np.where(done, want, self.goal)
            self.r_act[:] = 0
            self.r_act[m, self.goal] = 80
            here = self.here[m, self.goal]
            self.r_arr[:] = 0
            self.r_arr[m, self.goal] = np.where(here, 80.0, 0.0)
            a = np.where(here, 0.0, self.ang[m, self.goal])
            self.r_mot[:, 0], self.r_mot[:, 1] = np.clip(a / 0.5, 0, 1) * 60, np.clip(-a / 0.5, 0, 1) * 60
            self.walk = ~here
        self.last_step += 1
        if self.t % 10 == 9:
            half = (self.t // 350) % 2
            self.r_cpg[:, 0] = np.where(self.walk & (half == 0), 60, 0)
            self.r_cpg[:, 1] = np.where(self.walk & (half == 1), 60, 0)
            self._body(0.010)
        self.t += 1


def make(cond: str, garden: Garden, boxes: int, seed: int) -> BodyBrains:
    if cond == "rule":
        return RuleBrains(garden, boxes, seed, DriveConfig(learn=False))
    return BodyBrains(garden, boxes, seed, DriveConfig(learn=cond != "nolearn", shuffle=cond == "shuffle"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cond", choices=["learn", "nolearn", "shuffle", "rule"])
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--boxes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    b = make(a.cond, Garden(), a.boxes, a.seed)
    if a.lr is not None:
        b.cfg.lr = a.lr
    log: dict[str, list] = {k: [] for k in ("level", "act", "doing", "xz", "w")}
    n = int(a.minutes * 60)
    t0 = time.time()
    for s in range(n):
        for _ in range(1000):
            b.step()
        log["level"].append(b.level.copy())
        log["act"].append(np.where(b.r_act.max(1) > 15, b.r_act.argmax(1), -1).astype(np.int8))
        log["doing"].append(b.doing.astype(np.int8))
        log["xz"].append(np.stack([b.x, b.z], 1).astype(np.float32))
        if s % 60 == 59:
            log["w"].append(b.weights())
        if s % 60 == 59 or s == n - 1:
            a.out.mkdir(parents=True, exist_ok=True)
            tmp = a.out / f".{a.cond}_{a.seed}.npz"
            np.savez_compressed(tmp, **{k: np.array(v) for k, v in log.items() if v}, blocked=b.blocked, steps=b.steps,
                                minutes=(s + 1) / 60)
            tmp.replace(a.out / f"{a.cond}_{a.seed}.npz")
        if s % 300 == 299:
            print(f"{a.cond} {(s + 1) // 60}分 欲求の平均 {np.mean(log['level'][-300:]):.3f}  計算 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
