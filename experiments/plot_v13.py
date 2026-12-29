"""箱庭の出来事について話す力が、日が経つとどう変わったか → results/v13_event_talk.png"""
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

COND = [("全部あり", "#2a6fd0", 2.4), ("夜に記憶が薄れない", "#d9722b", 1.6), ("質問の種類を文法に入れない", "#2f9a6a", 1.6),
        ("出来事のつながりなし", "#9a7bd1", 1.6), ("言葉の集まりとして覚える", "#8a8f99", 1.6)]
PANELS = [("答えの文がまったく正しい（誰・何・どこ）", "「誰が？」「何を？」に正しい文で答えた"),
          ("なんで？に正しい文で答えた", "「なんで？」に正しい文で答えた"),
          ("自分から足した一言が正しい", "答えのあと、自分から足した一言が正しい")]


def main():
    R = ROOT / "results"
    s = json.loads((R / "v13_event_talk.json").read_text())["まとめ"]
    days = sorted(int(d) for d in s["全部あり"])
    fig, axs = plt.subplots(1, 3, figsize=(14, 5.2), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.8, top=0.78, bottom=0.14, wspace=0.12)
    fig.text(0.02, 0.93, "箱庭の出来事について文で答え、一言足せる。「なんで？」の答え方は日が経つにつれて覚えた", fontsize=14.5, color=INK)
    fig.text(0.02, 0.875, "1日4場面（わけ→出来事→そのあと）を見聞きし、その日の終わりに質問する。乱数3通りの平均。答えはどれも、脳が自分の記憶から選んで文にしたもの",
             fontsize=9, color="#666666")
    for ax, (key, title) in zip(axs, PANELS):
        for c, col, lw in COND[::-1]:            # 全部ありをいちばん上に描く（左の図は「つながりなし」と重なる）
            ax.plot(days, [s[c][str(d)][key] * 100 for d in days], color=col, lw=lw, marker="o", ms=4)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xscale("log")
        ax.set_xticks(days)
        ax.set_xticklabels([f"{d}日目" for d in days], fontsize=8.5)
        ax.set_ylim(-4, 104)
        ax.grid(axis="y", color="#eeeeee")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("正しかった割合（%）", color=INK)
    for c, col, lw in COND:
        axs[-1].plot([], [], color=col, lw=lw, label=c)
    axs[-1].legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(1.03, 0.5), labelcolor=INK)
    out = R / "v13_event_talk.png"
    fig.savefig(out)
    print(out)


def widen():
    """17日目から「出かける」場面を足したときの変化 → results/v13_widen.png"""
    R = ROOT / "results"
    f = R / "v13_widen.json"
    if not f.exists():
        return
    s = json.loads(f.read_text())["まとめ"]["全部あり"]
    days = sorted(int(d) for d in s)
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.68, top=0.8, bottom=0.12)
    fig.text(0.02, 0.93, "新しい話題を足すと、はじめは語順がくずれ、日が経つと答えられるようになっていく", fontsize=13.5, color=INK)
    fig.text(0.02, 0.875, "16日目までは3種類の場面だけ。17日目から「出かける」場面（誰と・どこに）が混ざる。乱数3通りの平均", fontsize=9, color="#666666")
    ax.axvspan(16.5, max(days) + 1, color="#f3f6fb")
    lines = [("前からの話題の答えの文が正しい", "前からの話題（なんで？も含む）", "#2a6fd0", "-"),
             ("広げた話題（出かける）：語順は違っても正しい", "出かける：語順は違っても正しい文", "#d9722b", "-"),
             ("広げた話題（出かける）の答えの文が正しい", "出かける：聞いた文とまったく同じ", "#d9722b", "--")]
    for key, label, col, ls in lines:
        xs = [d for d in days if s[str(d)].get(key) is not None]
        ax.plot(xs, [s[str(d)][key] * 100 for d in xs], color=col, ls=ls, lw=2, marker="o", ms=4, label=label)
    ax.set_xticks(days)
    ax.set_xticklabels([f"{d}" for d in days], fontsize=8.5)
    ax.set_xlabel("日目", color=INK)
    ax.set_ylabel("正しかった割合（%）", color=INK)
    ax.set_ylim(-4, 104)
    ax.grid(axis="y", color="#eeeeee")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(1.02, 0.5), labelcolor=INK)
    fig.savefig(R / "v13_widen.png")
    print(R / "v13_widen.png")


if __name__ == "__main__":
    main()
    widen()
