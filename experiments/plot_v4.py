"""第4版の結果の図 → results/v4_summary.png"""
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
from experiments.plot_v3 import GRID, INK, MUTED  # noqa: E402  （日本語フォントの設定もここで済む）

BLUE, PALE, GRAY, RED = "#2a78d6", "#9ec5f4", "#c9c8c3", "#e34948"


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def frame(ax, title, note):
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(length=0, labelsize=10, colors=INK)
    ax.set_axisbelow(True)
    ax.text(0, -0.09, note, transform=ax.transAxes, fontsize=9, color=MUTED, va="top", linespacing=1.5)


def hbars(ax, labels, vals, colors, chance, note, xmax=0.8, fmt="{:.0%}"):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.56)
    for i, v in zip(y, vals):
        ax.text(v + 0.012, i, fmt.format(v), va="center", fontsize=11, color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=3)
    ax.plot([chance] * 2, [-0.6, len(labels) - 0.58], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=2)
    ax.text(chance, len(labels) - 0.52, note, fontsize=8.5, color=MUTED, ha="center", va="bottom")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(labels) - 0.15)
    ax.set_xticks([])


def main():
    e, w, m = load("v4_eval.json"), load("who_did_what.json"), load("v4_mood.json")
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.2))
    fig.subplots_adjust(hspace=0.48, wspace=0.42, top=0.88, bottom=0.11, left=0.135, right=0.975)
    fig.text(0.02, 0.955, "第4版：語順と「誰が何をした」を持つ脳にしたら、相手の話をつかめるようになったか",
             fontsize=15.5, color=INK)

    names = [("第3版", "改善前（第3版）", GRAY), ("words", "学び方だけ変更", PALE), ("shuffle", "＋細胞を増やす\n（語順はでたらめ）", PALE),
             ("order", "＋語順", PALE), ("full", "＋語順＋結びつき\n（第4版）", BLUE)]
    for ax, key, title, note, xmax in (
            (axs[0, 0], "4000場面", "本当の返事を10個から選べた割合",
             "はずれの9つは、ほかの会話の返事。学習に使っていない会話の4000場面。\n話し方や話題の違いでも当てられる試験。改善後は学習3回の平均", 0.8),
            (axs[0, 1], "同じ人の別の発言", "同じ人の発言10個から選べた割合（難しい試験）",
             "はずれの9つは、同じ会話で同じ人が言った別の発言。話し方では見分けられないので、\n直前の話の中身をつかんでいないと当たらない", 0.8)):
        hbars(ax, [n[1] for n in names], [np.mean([r[key] for r in e["成績"][n[0]]]) for n in names],
              [n[2] for n in names], 0.10, "でたらめ 10%", xmax=xmax)
        frame(ax, title, note)

    ax = axs[1, 0]
    conds = [("全部あり", "第4版の回路", BLUE), ("語順なし", "語順を区別しない", PALE),
             ("結びつきなし（言葉の集まり）", "言葉の集まりで覚える\n（第3版と同じ見方）", GRAY), ("学習なし", "シナプスが変わらない", GRAY)]
    hbars(ax, [c[1] for c in conds], [np.mean(w[c[0]]["24"]) for c in conds], [c[2] for c in conds], 0.5, "2択のでたらめ 50%", xmax=1.15,
          fmt="{:.1%}")
    frame(ax, "「誰が猫を追いかけた？」に正しく答えた割合",
          "「犬が猫を／猫が鳥を／鳥が犬を 追いかけた」のような出来事を24個、\n1回ずつ聞かせたあとに質問。6個体の平均")

    ax = axs[1, 1]
    x = np.arange(3)
    for off, only, label in ((-0.19, "思い出し", "記憶から選んだ返事"), (0.19, "組み立て", "自分で組み立てた返事")):
        v = [np.mean(m["機嫌を変えた返事"][f"{only}|{k}"]["返事の快・不快"]) for k in (-0.8, 0.0, 0.8)]
        full = only == "思い出し"
        ax.bar(x + off, v, width=0.34, color=BLUE if full else PALE, label=label)
        for i, a in enumerate(v):
            ax.text(i + off, a + (0.04 if a >= 0 else -0.04), f"{a:+.2f}", ha="center",
                    va="bottom" if a >= 0 else "top", fontsize=10.5, color=INK)
    ax.axhline(0, color="#bbbbbb", lw=1)
    ax.set_ylim(-1.05, 1.25)
    ax.set_yticks([-1, 0, 1], ["不快", "0", "快"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xticks(x, ["機嫌が悪い", "ふつう（機嫌の回路なしと同じ）", "機嫌がいい"])
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", labelcolor=INK)
    frame(ax, "同じ話しかけでも、機嫌で返事の言葉が変わるか",
          "同じ150場面に、機嫌だけを変えて返事をさせた。縦は返事に含まれる言葉の快・不快")
    ax.spines["bottom"].set_visible(False)
    out = ROOT / "results" / "v4_summary.png"
    fig.savefig(out, dpi=170, facecolor="white")
    print("保存:", out)


if __name__ == "__main__":
    main()
