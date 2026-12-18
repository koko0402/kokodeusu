"""P2 の結果の図（results/p2_summary.png）。

    python experiments/plot_p2.py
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
INK, QUIET, ACCENT, GREY = "#222222", "#777777", "#2f6fdf", "#b8b8b8"


def main() -> None:
    rows = []
    for p in sorted(RES.glob("p2_sleep_seed*.json")):
        rows += json.loads(p.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"wspace": 0.3})

    ax = axes[0]
    keys = ["直後（海馬あり）", "睡眠なし・翌日（海馬なし）", "睡眠あり・翌日（海馬なし）", "交互睡眠・翌日（海馬なし）"]
    labels = ["覚えた直後\n（海馬あり）", "翌日\n睡眠なし", "翌日\n睡眠あり", "翌日\n交互睡眠"]
    v = np.array([[r[k] for k in keys] for r in rows]) * 100
    ax.bar(labels, v.mean(0), color=[GREY, GREY, ACCENT, ACCENT], width=0.6)
    for i in range(len(keys)):
        ax.scatter([i] * len(rows), v[:, i], color=INK, s=10, zorder=3)
    ch = np.mean([r["chance"] for r in rows]) * 100
    ax.axhline(ch, color=QUIET, ls="--", lw=1)
    ax.text(1, ch + 3, f"偶然なら {ch:.0f}%", ha="center", color=QUIET, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("今日の出来事を、最初の1語から思い出せた割合", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    keys = ["昔の出来事・直後", "昔の出来事・睡眠なし", "昔の出来事・睡眠あり", "昔の出来事・交互睡眠"]
    labels = ["今日の前", "翌日\n睡眠なし", "翌日\n睡眠あり", "翌日\n交互睡眠"]
    v = np.array([[r[k] for k in keys] for r in rows]) * 100
    ax.bar(labels, v.mean(0), color=[GREY, GREY, ACCENT, ACCENT], width=0.6)
    for i in range(len(keys)):
        ax.scatter([i] * len(rows), v[:, i], color=INK, s=10, zorder=3)
    ax.set_ylim(0, 105)
    ax.set_title("昔の出来事の思い出しやすさ（睡眠で壊れていないか）", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"P2：眠ると、海馬が覚えた今日の出来事が皮質に移る（{len(rows)}個体、点は各個体）",
                 x=0.06, ha="left", fontsize=13, y=1.02)
    fig.savefig(RES / "p2_summary.png", dpi=140, bbox_inches="tight")
    print(RES / "p2_summary.png")


if __name__ == "__main__":
    main()
