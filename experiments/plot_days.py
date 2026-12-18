"""何日も暮らす実験（days.py）の図（results/days_summary.png）。

    python experiments/plot_days.py            # 既定: 睡眠中の学習を海馬の再生に限った版（_gate）
    python experiments/plot_days.py --tag _v2  # 限らない版
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
for f in ["Hiragino Sans", "IPAGothic", "Noto Sans CJK JP", "Yu Gothic"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
INK, QUIET, ACCENT, GREY = "#222222", "#777777", "#2f6fdf", "#b8b8b8"
DAY_COLORS = ["#1f3f8f", "#2f6fdf", "#5f9fef", "#8fbff5", "#bcd8f8"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_gate")
    a = ap.parse_args()
    logs = [json.loads(p.read_text()) for p in sorted(RES.glob(f"days_seed*{a.tag}.json"))]
    n_days = len(logs[0])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    for k in range(n_days):
        xs = np.arange(k + 1, n_days + 1)
        ys = np.mean([[log[d - 1]["recall_by_day"][k] for d in xs] for log in logs], axis=0) * 100
        ax.plot(xs, ys, marker="o", color=DAY_COLORS[k % 5], lw=2, label=f"{k + 1}日目の出来事")
    ax.set_xticks(range(1, n_days + 1), [f"{d}日目の翌朝" for d in range(1, n_days + 1)], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("思い出せた割合（%）")
    ax.set_title("毎日の出来事は、何日たっても思い出せるか", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    xs = np.arange(1, n_days + 1)
    for key, color, label in [("old_alone_cue", ACCENT, "手がかりの語が新しい日に出てこない"),
                              ("old_shared_cue", GREY, "手がかりの語が新しい日にも出てくる")]:
        ys = np.mean([[r[key] for r in log] for log in logs], axis=0) * 100
        ax.plot(xs, ys, marker="o", color=color, lw=2, label=label)
    ax.set_xticks(xs, [f"{d}日目" for d in xs], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title("昔の出来事（新しい日の記憶に手がかりを取られると落ちる）", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"5日間、起きる→経験→考える→眠るをくり返した脳（{len(logs)}個体の平均）",
                 x=0.06, ha="left", fontsize=13, y=1.02)
    out = RES / f"days_summary{a.tag}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
