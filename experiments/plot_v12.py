"""聞かせていない組み合わせを文で言えた割合と、聞いた文の数 → results/v12_compose.png"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.plot_v3 import INK  # noqa: E402

LINES = [("C 文法の細胞", "#2a6fd0", "文法の細胞"), ("B 入れ替え", "#d9722b", "思い出した文の語を入れ替える"),
         ("A 再生", "#8a8f99", "思い出した文をそのまま言う")]


def main():
    R = ROOT / "results"
    s = json.loads((R / "v12_compose.json").read_text())["まとめ"]
    ns = sorted(int(n) for n in s)
    fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.74, top=0.8, bottom=0.13)
    fig.text(0.02, 0.93, "聞いた文が増えるほど、聞いたことのない文を正しく言えるようになった", fontsize=14, color=INK)
    fig.text(0.02, 0.875, "小さな世界で、わざと聞かせなかった組み合わせ（例：ノヴァがニアに〜を見せる）を文で言わせた。乱数5通りの平均と標準偏差",
             fontsize=9, color="#666666")
    ax.axhline(100, color="#bbbbbb", lw=1, ls=(0, (4, 3)))
    ax.text(ns[0], 101.5, "人が書いた決まりで作る（100%）", fontsize=9, color="#777777")
    for k, c, lab in LINES:
        m = [s[str(n)][k][0] * 100 for n in ns]
        sd = [s[str(n)][k][1] * 100 for n in ns]
        ax.fill_between(ns, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=c, alpha=0.13, lw=0)
        ax.plot(ns, m, color=c, lw=2, marker="o", ms=5)
        y = {"B 入れ替え": 16, "A 再生": -1}.get(k, m[-1])
        ax.text(ns[-1] * 1.12, y, f"{lab} {m[-1]:.0f}%", color=INK, fontsize=10, va="center")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("聞かせた文の数（1文1回ずつ）", color=INK)
    ax.set_ylabel("狙った文をそのまま言えた割合（%）", color=INK)
    ax.set_ylim(-3, 108)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    out = R / "v12_compose.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
