"""実験D（隠れた物を覚えて探す）の図。

    python experiments/plot_hidden.py   → results/hidden_summary.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HW = Path(__file__).resolve().parents[1]
RES = HW / "results"
for f in ["Hiragino Sans", "IPAGothic", "Noto Sans CJK JP", "Yu Gothic"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5})
INK, QUIET = "#222222", "#777777"
STYLE = {"舞台なし": ("#b8b8b8", "o"), "舞台あり": ("#7a9ad8", "s"),
         "ゲート（入れ直しなし）": ("#e0a060", "^"), "ゲート＋入れ直し": ("#2f5fd0", "D")}


def main() -> None:
    r = json.loads((RES / "hidden.json").read_text())
    delays = r["delays"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.4})
    ax = axs[0]
    for name, per in r["conds"].items():
        c, mk = STYLE.get(name, ("#444444", "o"))
        m = np.array([[per[s][str(d)]["correct"] for d in delays] for s in per]) * 100
        ax.plot(delays, m.mean(0), color=c, marker=mk, lw=2, label=name)
        for row in m:
            ax.scatter(delays, row, color=c, s=8, alpha=0.5)
        ax.text(delays[-1] * 1.1, m.mean(0)[-1] + (3 if name.startswith("ゲート（") else 0), f"{m.mean(0)[-1]:.0f}%", va="center", fontsize=9.5, color=c)
    ax.axhline(50, color=QUIET, lw=0.8, ls="--")
    ax.text(delays[-1], 52, "必ずどちらかを選ぶあてずっぽうなら 50%", fontsize=8.5, color=QUIET, ha="right")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(delays)
    ax.set_xticklabels([f"{d:g}" for d in delays])
    ax.set_xlabel("隠してから探し始めるまでの待ち時間 [秒]")
    ax.set_ylabel("正しい側へ向かった割合 [%]")
    ax.set_ylim(-3, 105)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
    ax.set_title(f"1. 覚えていられる時間（線＝3個体の平均、点＝各個体、各 {r['n']} 回）", loc="left", fontsize=11.5)

    ax = axs[1]
    names = list(r["conds"])
    for i, name in enumerate(names):
        per = r["conds"][name]
        y = len(names) - 1 - i
        vals = [np.mean([per[s_][str(dd)][k] for dd in delays for s_ in per]) * 100
                for k in ("correct", "wrong", "none")]
        left = 0.0
        for v, col, lab in zip(vals, ("#2f5fd0", "#d4660f", "#cfcfcf"), ("正しい側", "反対側", "どちらにも向かない")):
            ax.barh(y, v, left=left, color=col, height=0.6, label=lab if i == 0 else None)
            if v >= 8:
                ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if col != "#cfcfcf" else INK)
            left += v
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_xlim(0, 100)
    ax.set_xlabel("割合 [%]（待ち時間5段階をまとめた）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title("2. 答えの内訳：舞台ありは「反対側」が多い", loc="left", fontsize=11.5)
    fig.savefig(RES / "hidden_summary.png", dpi=110, bbox_inches="tight")
    print("saved", RES / "hidden_summary.png")


if __name__ == "__main__":
    main()
