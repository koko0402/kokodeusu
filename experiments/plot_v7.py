"""教材を足した結果と、意味の場をいくつも育てて点を足した結果の図 → results/v7_vote.png"""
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
    more = json.loads((R / "v7_more_data_jmrd_jdd.json").read_text())
    base = json.loads((R / "v7_vote_base.json").read_text())["試験"]
    plus = json.loads((R / "v7_vote_jmrd_jdd.json").read_text())["試験"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.9))
    fig.subplots_adjust(wspace=0.4, top=0.8, bottom=0.27, left=0.08, right=0.97)
    fig.text(0.02, 0.92, "別の会話データを足しても変わらず、意味の場を5つ並べて点を足すと約3点上がった", fontsize=14, color=INK)
    ax = axs[0]
    labels = ["元の教材だけ\n（1.3万会話）", "＋映画の会話・日常会話\n（＋1万会話）"]
    vals = [more["第4版（元の教材だけ）"]["試験"], more["+jmrd+jdd"]["試験"]]
    ax.bar([0, 1], vals, width=0.5, color=[GRAY, BLUE])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.008, f"{v:.1%}", ha="center", fontsize=12, color=INK)
    ax.set_xticks([0, 1], labels)
    ax.set_ylim(0, 0.55)
    ax.set_yticks([])
    frame(ax, "教材を足す", "\n\n難しい10択（試験の会話3,000場面）。でたらめは10%")
    ax = axs[1]
    k = sorted(int(x) for x in base)
    ax.plot(k, [base[str(i)] for i in k], color=BLUE, lw=2, marker="o", ms=7, label="元の教材だけ")
    kp = sorted(int(x) for x in plus)
    ax.plot(kp, [plus[str(i)] for i in kp], color=GRAY, lw=2, marker="o", ms=7, label="＋映画・日常会話")
    for i in (1, 5):
        ax.text(i, base[str(i)] + 0.004, f"{base[str(i)]:.1%}", ha="center", fontsize=11, color=INK)
    ax.set_xticks(k)
    ax.set_ylim(0.43, 0.49)
    ax.set_yticks([])
    ax.legend(frameon=False, loc="lower right")
    frame(ax, "意味の場をいくつも育てて点を足す", "横軸：足し合わせる意味の場の数。それぞれ最初のつながりと聞く順番だけが違う。\n5つ以上は変わらない")
    fig.savefig(R / "v7_vote.png", dpi=150)


if __name__ == "__main__":
    main()
