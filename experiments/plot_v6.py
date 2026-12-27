"""返事を選ぶ力（難しい10択）と教材の量の図 → results/v6_field.png"""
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
    R = ROOT / "results"
    q = json.loads((R / "v6_field_d256_e3_frac0.25.json").read_text())
    h = json.loads((R / "v6_field_d256_e3_frac0.5.json").read_text())
    b = json.loads((R / "v6_field_d512_e6.json").read_text())
    rel = json.loads((R / "v6_relation.json").read_text())
    x = [0.25, 0.5, 1.0]
    y = [q["d256_e3_frac0.25"]["試験"], h["d256_e3_frac0.5"]["試験"], q["第4版"]["試験"]]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.9))
    fig.subplots_adjust(wspace=0.45, top=0.8, bottom=0.2, left=0.08, right=0.97)
    fig.text(0.02, 0.92, "返事を選ぶ力は、仕組みを足しても大きくしても変わらず、教材の量でだけ上がった", fontsize=14, color=INK)
    ax = axs[0]
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=8)
    for xi, yi in zip(x, y):
        ax.text(xi, yi + 0.012, f"{yi:.0%}", ha="center", fontsize=11, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, ["1/4", "1/2", "全部（1.3万会話）"])
    ax.set_ylim(0.3, 0.52)
    ax.set_yticks([])
    frame(ax, "教材の量と難しい10択", "試験の会話3,000場面。本当の返事を、同じ会話のほかの発言9つと比べて選ぶ。\nでたらめに選ぶと10%")
    labels = ["第4版の意味の場", "＋つながりの細胞", "意味の場を2倍の大きさ・2倍の回数"]
    vals = [rel["試験"]["w=0.0"], rel["試験"][f"w={rel['選んだ w']}"], b["d512_e6"]["試験"]]
    ax = axs[1]
    yy = [2, 1, 0]
    ax.barh(yy, vals, color=[GRAY, BLUE, BLUE], height=0.56)
    for i, v in zip(yy, vals):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=11, color=INK)
    ax.set_yticks(yy, labels)
    ax.set_xlim(0, 0.6)
    ax.set_xticks([])
    frame(ax, "仕組みを変えたときの難しい10択", "どれも教材は同じ（全部）")
    fig.savefig(R / "v6_field.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
