"""R1 の結果を1枚の図にまとめる（results/r1_summary.png）。

    python experiments/plot_r1.py
"""

from __future__ import annotations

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

NAMES = ["完全版", "ループなし", "舞台なし", "疲れなし", "ゆらぎなし"]
INK, QUIET, ACCENT, GREY = "#222222", "#777777", "#2f6fdf", "#b8b8b8"


def main() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(RES.glob("r1_seed*.json"))]
    raw = np.load(RES / "r1_raw_seed0.npz")

    fig = plt.figure(figsize=(11, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.9], hspace=0.35, wspace=0.28)

    # 1. 経験どおりの連想になっている割合
    ax = fig.add_subplot(gs[0, 0])
    vals = np.array([[r[n]["follow_experience"] for n in NAMES] for r in runs]) * 100
    chance = np.mean([r["完全版"]["chance_experience"] for r in runs]) * 100
    colors = [ACCENT] + [GREY] * 4
    tpm_all = np.array([[r[n]["thoughts_per_min"] for n in NAMES] for r in runs]).mean(0)
    shown = np.where(tpm_all >= 5, vals.mean(0), 0)  # 考えがほとんど動かない条件は割合を出さない
    ax.bar(NAMES, shown, color=colors, width=0.6)
    for i in range(len(NAMES)):
        if tpm_all[i] >= 5:
            ax.scatter([i] * len(runs), vals[:, i], color=INK, s=10, zorder=3)
        else:
            ax.text(i, 8, "考えが\n動かない", ha="center", fontsize=8.5, color=QUIET)
    ax.axhline(chance, color=QUIET, ls="--", lw=1)
    ax.text(1, chance + 4, f"偶然なら {chance:.0f}%", ha="center", color=QUIET, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("%")
    ax.set_title("次の考えが、経験で一緒だったものになる割合", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    # 2. 考えが燃えていた時間と、1分あたりの考えの数
    ax = fig.add_subplot(gs[0, 1])
    ign = np.array([[r[n]["ignited_fraction"] for n in NAMES] for r in runs]) * 100
    ax.bar(NAMES, ign.mean(0), color=colors, width=0.6)
    ax.set_ylim(0, 115)
    ax.set_ylabel("%")
    ax.set_title("舞台で何かの考えが燃えていた時間の割合", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    # 3. 完全版の考えの流れ（最初の3秒）
    ax = fig.add_subplot(gs[1, :])
    hz = raw["full_g_hz"][:150]  # 20ms × 150 = 3秒
    concepts = list(raw["concepts"])
    used = np.flatnonzero(hz.max(axis=0) >= 40)
    order = used[np.argsort([np.argmax(hz[:, j] >= 40) for j in used])]
    ax.imshow(hz[:, order].T, aspect="auto", cmap="Blues", vmin=0, vmax=250,
              extent=[0, 3000, len(order) - 0.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([concepts[j] for j in order], fontsize=7.5)
    ax.set_xlabel("時間 [ms]（入力なし）")
    ax.set_title("完全版の「考えの流れ」：舞台で燃えている概念。関係する数個が一緒に燃え、話題ごとに切り替わる", loc="left", fontsize=11)

    fig.suptitle("R1：入力がなくても、経験に沿った連想が止まらずに続く（3個体の平均、点は各個体）",
                 x=0.06, ha="left", fontsize=13)
    fig.savefig(RES / "r1_summary.png", dpi=140, bbox_inches="tight")
    print(RES / "r1_summary.png")


if __name__ == "__main__":
    main()
