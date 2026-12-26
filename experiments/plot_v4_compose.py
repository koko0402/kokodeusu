"""自分で組み立てた文の結果の図 → results/v4_compose.png"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.plot_v3 import INK, MUTED  # noqa: E402
from experiments.plot_v4 import BLUE, GRAY, PALE, frame  # noqa: E402

DARK = "#555555"


def bars(ax, labels, vals, colors, fmt, xmax):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.56)
    for i, v in zip(y, vals):
        ax.text(v + xmax * 0.015, i, fmt.format(v), va="center", fontsize=11, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax)
    ax.set_xticks([])


def main():
    R = ROOT / "results"
    c = json.loads((R / "v4_compose.json").read_text(encoding="utf-8"))
    key = [ln.split("\t")[1] for ln in (R / "v4_compose_blind_key.tsv").read_text(encoding="utf-8").split("\n")[1:]]
    val = [int(x) for x in (R / "v4_compose_blind_rating.txt").read_text().split()]
    ok = {s: np.mean([v for v, k in zip(val, key) if k == s]) for s in ("でたらめ", "第3版", "第4版", "人")}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.9))
    fig.subplots_adjust(wspace=0.5, top=0.8, bottom=0.2, left=0.15, right=0.97)
    fig.text(0.02, 0.92, "自分で組み立てた文：意味の場の後押しで「場が感じる合い方」は上がったが、人が読んで噛み合う割合は変わらなかった",
             fontsize=14, color=INK)
    bars(axs[0], ["第3版の組み立て", "第4版・後押しなし", "第4版・後押しあり", "人の本当の返事"],
         [c[k]["話への合い方"] for k in ("第3版", "第4版・後押しなし", "第4版・後押しあり", "人の本当の返事")],
         [GRAY, PALE, BLUE, DARK], "{:.2f}", 0.55)
    frame(axs[0], "意味の場で見た、相手の話への合い方",
          "試験の会話120場面。脳の中のものさしなので、\n後押しはこの値を直接押し上げる（人の返事より高くなる）")
    bars(axs[1], ["でたらめな人の発言", "第3版の組み立て", "第4版・後押しあり", "人の本当の返事"],
         [ok["でたらめ"], ok["第3版"], ok["第4版"], ok["人"]], [GRAY, GRAY, BLUE, DARK], "{:.0%}", 1.1)
    frame(axs[1], "読んで話が噛み合った割合（各50場面）",
          "4つを混ぜて出どころを隠し、Claude が1件ずつ判定。\n崩れた文は第3版か第4版と分かるので、完全な目隠しではない")
    fig.savefig(R / "v4_compose.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
