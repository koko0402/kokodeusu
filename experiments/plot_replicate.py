"""追試（life_rep）の判定に使った値と、伝わり方の変化を1枚の図にまとめる。

    python experiments/plot_replicate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from life_replicate import connective, emotion, perm_p  # noqa: E402
from plot_life import COL, LAB  # noqa: E402

SHARE = Path("/mnt/project-files")
OUT = SHARE / "life_rep" / "report" / "replicate.png"
CONDS = ("life", "nolife")
INK, SUB = "#222222", "#666666"


def load(set_: str, cond: str, seeds: range) -> list[dict]:
    return [json.loads((SHARE / set_ / f"{cond}_seed{s}.json").read_text(encoding="utf-8")) for s in seeds]


def understood(d: dict, lo: int, hi: int) -> float:
    return float(np.mean([m["understood"] for m in d["days"][lo - 1: hi]]))


def main() -> None:
    new = {c: load("life_rep", c, range(2, 8)) for c in CONDS}
    old = {c: load("life", c, range(2)) for c in CONDS}
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), gridspec_kw={"wspace": 0.28})
    panels = [
        ("気持ちの言葉と機嫌の一致", "明るい言葉のときの機嫌 − 暗い言葉のとき", lambda d: emotion(d["turns"], 30)),
        ("接続語の種類の多さ", "1〜30日目の平均（ビット）", lambda d: connective(d["days"], 30)),
    ]
    for ax, (title, unit, fn) in zip(axes, panels):
        val = {c: [fn(d) for d in new[c]] for c in CONDS}
        for i, c in enumerate(CONDS):
            ax.scatter(i + np.linspace(-0.14, 0.14, 6), val[c], s=70, color=COL[c], edgecolor="white", lw=1.5, zorder=3)
            ax.scatter([i + 0.3] * 2, [fn(d) for d in old[c]], s=60, facecolor="none", edgecolor=COL[c], lw=1.6, zorder=3)
            m = float(np.mean(val[c]))
            ax.plot([i - 0.22, i + 0.22], [m, m], color=INK, lw=2, zorder=2)
            ax.text(i - 0.25, m, f"平均 {m:.3f}" if abs(m) < 0.1 else f"平均 {m:.2f}", ha="right", va="center", fontsize=10, color=INK)
        p = perm_p(val["life"], val["nolife"])
        ax.set_title(f"{title}\n再現せず（p={p:.2f}、基準は0.025以下）", fontsize=12.5, color=INK, loc="left")
        ax.set_ylabel(unit, fontsize=10, color=SUB)
        ax.set_xticks([0, 1], [LAB[c] for c in CONDS], fontsize=11)
        ax.set_xlim(-0.95, 1.5)
    axes[0].axhline(0, color="#999999", lw=1)
    axes[1].set_ylim(0, None)
    ax = axes[2]
    up = 0
    for c in CONDS:
        ab = np.array([(understood(d, 1, 5), understood(d, 26, 30)) for d in new[c]])
        up += int((ab[:, 1] > ab[:, 0]).sum())
        dx = {"life": -0.02, "nolife": 0.02}[c]
        for a, b in ab:
            ax.plot([dx, 1 + dx], [a, b], color=COL[c], lw=1.2, alpha=0.4)
        m = ab.mean(0)
        ax.plot([dx, 1 + dx], m, color=COL[c], lw=2.6, marker="o", ms=8, label=f"{LAB[c]}の平均 {m[0]:.2f} → {m[1]:.2f}")
        print("伝わり方", c, np.round(ab, 2).tolist())
    ax.set_title(f"「わかってもらえた」度合い\n12本中{up}本で上がった", fontsize=12.5, color=INK, loc="left")
    ax.set_xticks([0, 1], ["1〜5日目", "26〜30日目"], fontsize=11)
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e8e8e8", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=SUB)
    fig.text(0.125, 0.0, "● 今回の新しい6組　　○ 最初の2組（差を見つけるのに使ったので判定には入れない）　　横線は6組の平均", fontsize=10, color=SUB)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
