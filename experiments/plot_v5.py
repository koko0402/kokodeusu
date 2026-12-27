"""第5版の話す野の結果の図 → results/v5_speak.png"""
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
from experiments.plot_v3 import INK  # noqa: E402
from experiments.plot_v4 import BLUE, GRAY, PALE, frame  # noqa: E402
from experiments.plot_v4_compose import DARK, bars  # noqa: E402


def main():
    R = ROOT / "results"
    c = json.loads((R / "v5_speak_compare.json").read_text())
    names = ["いまの話す野", "細胞を増やしただけ", "言いかけの記憶あり", "語順の細胞", "語順の細胞＋結びつき", "語順の細胞＋細胞を増やす"]
    labels = ["いま（第4版）", "細胞を増やしただけ", "言いかけの記憶（案1）", "語順の細胞（案2）", "語順＋結びつき", "語順＋細胞を増やす"]
    key = [ln.split("\t")[1] for ln in (R / "v5_compose_blind_key.tsv").read_text(encoding="utf-8").split("\n")[1:]]
    val = [int(x) for x in (R / "v5_compose_blind_rating.txt").read_text().split()]
    ok = {s: np.mean([v for v, k in zip(val, key) if k == s]) for s in ("でたらめ", "第4版", "第5版", "人")}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.subplots_adjust(wspace=0.55, top=0.8, bottom=0.18, left=0.17, right=0.97)
    fig.text(0.02, 0.92, "話す野に語順の細胞をつなぐと、人の文の次の語を当てやすくなった", fontsize=14, color=INK)
    v = [c[k]["当てにくさ"] for k in names]
    y = np.arange(len(names))[::-1]
    col = [GRAY, PALE, PALE, BLUE, BLUE, BLUE]
    axs[0].barh(y, v, color=col, height=0.56)
    for i, x in zip(y, v):
        axs[0].text(x + 0.005, i, f"{x:.2f}", va="center", fontsize=11, color=INK)
    axs[0].set_yticks(y, labels)
    axs[0].set_xlim(3.4, 3.8)
    axs[0].set_xticks([])
    frame(axs[0], "次の語の当てにくさ（小さいほどよい）",
          "試験の会話の人の文、約4.6万語。どれも教材の1/3で学ばせた。\n横軸は3.4から始まる")
    bars(axs[1], ["でたらめな人の発言", "第4版の組み立て", "第5版の組み立て", "人の本当の返事"],
         [ok["でたらめ"], ok["第4版"], ok["第5版"], ok["人"]], [GRAY, PALE, BLUE, DARK], "{:.0%}", 1.1)
    frame(axs[1], "組み立てた文が噛み合った割合（各50場面）",
          "4つを混ぜて出どころを隠し、Claude が判定（完全な目隠しではない）。\n第4版と第5版の差は、50場面ではまだ偶然の範囲（p=0.17）")
    fig.savefig(R / "v5_speak.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
