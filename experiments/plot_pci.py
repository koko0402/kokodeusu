"""意識レベル計の結果を2軸の図にまとめる（results/pci_map.png）。

縦軸 PCI（刺激が全体に広がって複雑な反応になるか＝統合）
横軸 多様さ（刺激なしで考えがいろいろに移るか＝分化）
両方が高いのは完全版だけ、を1枚で見せる。

    python experiments/plot_pci.py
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
for f in ["Hiragino Sans", "IPAGothic", "Noto Sans CJK JP", "Yu Gothic", "WenQuanYi Zen Hei"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

INK, QUIET, ACCENT, GREY = "#222222", "#777777", "#2f6fdf", "#9a9a9a"
LABEL = {
    "完全版": ("完全版", (10, 6)),
    "疲れなし": ("疲れなし\n（1つの考えに固まる）", (10, -4)),
    "ループなし": ("ループなし\n（考えが経験と無関係に飛ぶ）", (10, 10)),
    "舞台なし": ("舞台なし", (10, 12)),
    "ゆらぎ1/3": ("ゆらぎ1/3", (10, -16)),
}


def main() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(RES.glob("pci_strong240_seed*.json"))]
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)
    for name, (label, off) in LABEL.items():
        xs = np.array([r[name]["diversity"] for r in runs])
        ys = np.array([r[name]["pci"] for r in runs])
        col = ACCENT if name == "完全版" else GREY
        ax.scatter(xs, ys, s=22, color=col, alpha=0.45, linewidths=0)
        ax.scatter(xs.mean(), ys.mean(), s=70, color=col, zorder=3)
        ax.annotate(label, (xs.mean(), ys.mean()), xytext=off, textcoords="offset points",
                    fontsize=9.5, color=INK if name == "完全版" else QUIET, va="center")
    ax.axhline(0.4, color="#dddddd", lw=1, zorder=0)
    ax.axvline(0.15, color="#dddddd", lw=1, zorder=0)
    ax.text(0.345, 0.98, "広がる・流れる", ha="right", va="top", fontsize=9, color=ACCENT)
    ax.set_xlim(-0.02, 0.36)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("多様さ：刺激なしで考えがどれだけいろいろに移るか（LZ複雑度）", color=INK)
    ax.set_ylabel("PCI：刺激への反応の広がりと複雑さ", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("両方が高いのは完全版だけ（強い刺激 240mV、3個体。小さい点が各個体、大きい点が平均）",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "pci_map.png")


if __name__ == "__main__":
    main()
