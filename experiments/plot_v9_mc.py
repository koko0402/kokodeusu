"""残響の層が何語前まで覚えているかの図 → results/v9_memory_capacity.png"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.plot_v3 import INK, MUTED  # noqa: E402
from experiments.plot_v4 import BLUE, GRAY, frame  # noqa: E402


def main():
    d = json.loads((ROOT / "results" / "v9_memory_capacity.json").read_text())
    lines = [("時間を刻まない層 g=0.0", "時間を刻まない・つながりなし", "#c9c8c3", (0, (3, 3))),
             ("時間を刻まない層 g=0.8", "時間を刻まない（v8 の残響の層）", GRAY, "-"),
             ("時間を刻むLIFの層 ρ=0.0", "1ms刻みのLIF・つながりなし", "#9cbfe8", (0, (3, 3))),
             ("時間を刻むLIFの層 ρ=0.95", "1ms刻みのLIF・ρ=0.95", BLUE, "-")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(top=0.8, bottom=0.2, left=0.08, right=0.68)
    fig.text(0.02, 0.92, "時間を刻んでも、覚えているのは2〜3語前まで", fontsize=14, color=INK)
    lags = [0, 1, 2, 3, 4]
    for key, lab, col, ls in lines:
        y = [d[key][str(k)] for k in lags]
        ax.plot(lags, y, color=col, lw=2, ls=ls, marker="o", ms=6, label=lab)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9.5)
    ax.set_xticks(lags, ["いまの語", "1語前", "2語前", "3語前", "4語前"])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    ax.grid(axis="y", color="#eeeeee")
    frame(ax, "いまの層の活動だけから、何語前の語を当てられるか", "細胞2,000個、よく出る200語を線形に読み出す（でたらめは0.5%）。\n"
          "つながりなしでも1語前が当たるのは、語どうしの出やすさと、発火のなごりのため")
    fig.savefig(ROOT / "results" / "v9_memory_capacity.png", dpi=150)


if __name__ == "__main__":
    main()
