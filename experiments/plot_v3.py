"""第3版の結果の図 → results/v3_summary.png"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for f in font_manager.findSystemFonts():
    if "ipag" in f.lower() or "noto" in f.lower() and "cjk" in f.lower():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break

INK, MUTED, GRID = "#222222", "#777777", "#e6e6e6"
C = {"全部あり": "#2f6db5", "欲求なし": "#d08a2a", "学び直しなし": "#9a9a9a", "夜なし": "#5aa36b"}


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bars(ax, labels, vals, colors, fmt="{:.0%}"):
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, fmt.format(v), ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(x, labels, fontsize=9.5, color=INK)


def main():
    e = json.loads((ROOT / "results" / "v3_stage1_eval.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "results" / "v3_stage2.json").read_text(encoding="utf-8"))
    rating = list(map(int, (ROOT / "results" / "v3_blind_rating.txt").read_text().split()))
    key = [ln.split("\t")[1] for ln in (ROOT / "results" / "v3_blind_key.tsv").read_text(encoding="utf-8").split("\n")[1:]]
    fit = {k: np.mean([r for r, kk in zip(rating, key) if kk == k]) for k in ("でたらめ", "脳", "人")}

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.subplots_adjust(hspace=0.55, wspace=0.28, top=0.88, bottom=0.08, left=0.07, right=0.98)
    fig.suptitle("第3版：手本の会話を真似して覚え（1段目）、知らない相手と話して自分で学ぶ（2段目）",
                 x=0.07, ha="left", fontsize=13.5, color=INK)

    t = e["10択"]
    ax = axs[0, 0]
    bars(ax, ["でたらめ", "語の重なり\nだけ", "予想野\n（名残なし）", "予想野\n＋名残"],
         [0.10, t["語の重なりだけ"], t["名残なし 予想だけ"], t["予想だけ"]],
         ["#cccccc", "#cccccc", "#8fb3dd", "#2f6db5"])
    ax.set_ylim(0, 0.6)
    style(ax, "1段目：人の本当の返事を10個から選べた割合")
    ax.text(0, -0.30, "学習に使っていない会話400本から600場面。名残＝聞いたばかりの言葉が頭に残る分",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)

    ax = axs[0, 1]
    bars(ax, ["でたらめな発言", "第3版の脳", "人の本当の返事"], [fit["でたらめ"], fit["脳"], fit["人"]],
         ["#cccccc", "#2f6db5", "#555555"])
    ax.set_ylim(0, 1.05)
    style(ax, "1段目：返事が話として噛み合った割合（各60場面）")
    ax.text(0, -0.30, "3つを混ぜて出どころを隠し、1件ずつ「噛み合う/噛み合わない」を判定（判定は Claude）",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)

    base = {r["相手"]: r["日ごと"][0]["相手の話題の予想"] for r in s2 if r["条件"] == "学び直しなし"}

    def mean_by_day(cond, key):
        runs = [r for r in s2 if r["条件"] == cond]
        return np.mean([[d[key] / base[r["相手"]] for d in r["日ごと"]] for r in runs], axis=0)

    days = np.arange(1, len(s2[0]["日ごと"]) + 1)
    ax = axs[1, 0]
    for cond, col in C.items():
        y = mean_by_day(cond, "相手の話題の予想")
        ax.plot(days, y, color=col, lw=2, marker="o", ms=3.5, label=cond)
        off = {"欲求なし": 0.25, "夜なし": -0.1, "学び直しなし": -0.1}.get(cond, 0)
        ax.text(days[-1] + 0.15, y[-1] + off, f"{cond} {y[-1]:.1f}倍", color=col, fontsize=8.8, va="center")
    ax.set_xlim(0.8, days[-1] + 2.4)
    ax.set_xticks(days)
    ax.set_xlabel("日", color=MUTED, fontsize=9)
    style(ax, "2段目：相手の好きな話題をどれだけ予想するようになったか")
    ax.text(0, -0.30, "話し始める前を1とした倍率。相手3人（釣り・ピアノ・キャンプ好き）の平均。好みは教えていない",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)

    ax = axs[1, 1]
    conds = list(C)
    def later(c, k):
        v = [d[k] for r in s2 if r["条件"] == c for d in r["日ごと"][len(days) // 2:]]
        return float(np.mean([x for x in v if isinstance(x, (int, float))]))
    after = [later(c, "聞く_驚いた後") for c in conds]
    usual = [later(c, "聞く_ふだん") for c in conds]
    x = np.arange(len(conds))
    ax.bar(x - 0.18, after, width=0.34, color=[C[c] for c in conds], label="驚いたあと")
    ax.bar(x + 0.18, usual, width=0.34, color=[C[c] for c in conds], alpha=0.35, label="ふだん")
    for i in range(len(conds)):
        ax.text(i - 0.18, after[i] + 0.01, f"{after[i]:.0%}", ha="center", fontsize=8.5, color=INK)
        ax.text(i + 0.18, usual[i] + 0.01, f"{usual[i]:.0%}", ha="center", fontsize=8.5, color=MUTED)
    ax.set_xticks(x, conds, fontsize=9.5, color=INK)
    ax.set_ylim(0, max(after + usual) * 1.35 + 0.02)
    style(ax, "2段目：聞き返す割合（後半4日。濃い＝驚いたあと、薄い＝ふだん）")
    ax.text(0, -0.30, "「？」で終わる返事を数えた。聞くことは教えていない",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    out = ROOT / "results" / "v3_summary.png"
    fig.savefig(out, dpi=150)
    print("保存:", out)


if __name__ == "__main__":
    main()
