"""追試の判定。計算を始める前（2026-12-23）に決めた方法だけで比べる。

最初の2組（seed 0, 1）を60日動かして見つけた2つの差が、新しい6組（seed 2〜7）でも出るかを見る。
最初の2組は差を見つけるのに使ったので、判定には入れない。

  期間     1〜30日目（最初の2組で、伝わり方の伸びが約30日で頭打ちになったため）
  感情     同じ人・同じ日の中で、明るい言葉を言ったときの機嫌 − 暗い言葉を言ったときの機嫌
           （明るい言葉と暗い言葉を両方含むひと言は使わない。発言をまとめて1組1つの値にする）
  接続語   1日ごとの接続語の種類の多さ（ビット）の平均
  判定     1組を1つの値として、「生活あり > 生活なし」の並べ替え検定（6組対6組の全924通り）。
           2つを調べるので、p が 0.025 以下なら再現、それ以外は再現せずとする

    python experiments/life_replicate.py                    # 追試の判定
    python experiments/life_replicate.py --set life --seeds 0 1   # 最初の2組の値
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.life import NEGATIVE, POSITIVE  # noqa: E402


def emotion(turns: list[dict], days: int) -> float:
    groups = defaultdict(list)
    for t in turns:
        if t["kind"] != "say" or t["mood"] is None or t["day"] > days:
            continue
        w = set(t["words"])
        p, n = bool(w & POSITIVE), bool(w & NEGATIVE)
        if p != n:
            groups[t["speaker"], t["day"]].append((t["mood"], p))
    pos, neg = [], []
    for g in groups.values():
        if len({p for _, p in g}) < 2:
            continue
        m = np.mean([x for x, _ in g])
        for x, p in g:
            (pos if p else neg).append(x - m)
    return float(np.mean(pos) - np.mean(neg)) if pos and neg else float("nan")


def connective(days_: list[dict], days: int) -> float:
    return float(np.mean([m["conn_entropy"] for m in days_[:days]]))


def perm_p(a: list[float], b: list[float]) -> float:
    x = np.array(a + b)
    obs = np.mean(a) - np.mean(b)
    diffs = [x[list(c)].mean() - np.delete(x, c).mean() for c in combinations(range(len(x)), len(a))]
    return float(np.mean(np.array(diffs) >= obs - 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="life_rep")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7])
    ap.add_argument("--days", type=int, default=30)
    args = ap.parse_args()
    val = {"感情": {}, "接続語": {}}
    for c in ("life", "nolife"):
        ds = [json.loads(Path(f"/mnt/project-files/{args.set}/{c}_seed{s}.json").read_text(encoding="utf-8"))
              for s in args.seeds]
        short = [s for s, d in zip(args.seeds, ds) if d["days_done"] < args.days]
        if short:
            print(f"注意: {c} の組 {short} は{args.days}日に届いていない（途中経過）")
        val["感情"][c] = [emotion(d["turns"], args.days) for d in ds]
        val["接続語"][c] = [connective(d["days"], args.days) for d in ds]
    for k, v in val.items():
        a, b = v["life"], v["nolife"]
        print(f"{k}: 生活あり {np.round(a, 3).tolist()} / なし {np.round(b, 3).tolist()}"
              f"  差 {np.mean(a) - np.mean(b):+.3f}  p={perm_p(a, b):.3f}")


if __name__ == "__main__":
    main()
