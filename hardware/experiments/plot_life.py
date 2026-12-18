"""実験C（体験 → テスト）の結果を図にする。

    python experiments/plot_life.py
    → results/life_summary.png（テストの成績・軌跡・覚えた連想）
      results/life_timeline.png（4分間の体験で、怖さ・喜びとぶつかりがどう変わったか）
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HW = Path(__file__).resolve().parents[1]
RES = HW / "results"
for f in ["Hiragino Sans", "IPAGothic", "Noto Sans CJK JP", "Yu Gothic"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5})
INK, QUIET, GREY = "#222222", "#777777", "#b8b8b8"
RED, BLUE = "#c8372d", "#2f5fd0"
KEYS = {"学習なし": "nolearn", "全部あり": "full", "思い出しなし": "norecall",
        "考えの舞台なし": "nows", "色の入れ替え": "swap"}


def paired_bars(ax, res, names, key, scale, xlabel, title):
    h = 0.36
    top = 0.0
    for i, n in enumerate(names):
        y = len(names) - 1 - i
        for j, (col, c) in enumerate((("red", RED), ("blue", BLUE))):
            vals = [m["test"][col][key] * scale for m in res["conds"][n].values()]
            yy = y + (0.19 if j == 0 else -0.19)
            ax.barh(yy, np.mean(vals), height=h, color=c, alpha=0.85)
            ax.scatter(vals, np.full(len(vals), yy), s=9, color=INK, zorder=3)
            top = max(top, max(vals))
            ax.text(0, 0, "")
            ax._mean_labels = getattr(ax, "_mean_labels", []) + [(yy, np.mean(vals))]
    for yy, v in ax._mean_labels:
        ax.text(top * 1.03, yy, f"{v:.0f}" if scale >= 10 else f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1], fontsize=9.5)
    ax.set_xlim(0, top * 1.18)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=11.5)


def traj(ax, name, col, title):
    p = RES / f"life_raw_{KEYS[name]}.npz"
    if not p.exists():
        ax.axis("off")
        return
    z = np.load(p)
    c = RED if col == "red" else BLUE
    for i in range(3):
        if f"tr_{col}_{i}_x" not in z:
            break
        x, y, b = z[f"tr_{col}_{i}_x"], z[f"tr_{col}_{i}_y"], z[f"tr_{col}_{i}_box"]
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], color=c, alpha=0.25 + 0.2 * i, lw=0))
        ax.plot(x, y, color=INK, lw=1.1, alpha=0.5 + 0.2 * i)
        ax.plot(x[0], y[0], "o", color=INK, ms=4)
    ax.set_xlim(0.3, 1.6)
    ax.set_ylim(0.55, 1.65)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GREY)
    ax.set_title(title, fontsize=10, loc="left")


def heat(ax, A, concepts, title):
    im = ax.imshow(A, cmap="Greys", vmin=0, vmax=max(25.0, A.max()))
    ax.set_xticks(range(len(concepts)))
    ax.set_xticklabels(concepts, fontsize=8.5, rotation=45, ha="right")
    ax.set_yticks(range(len(concepts)))
    ax.set_yticklabels(concepts, fontsize=8.5)
    for i in range(len(concepts)):
        for j in range(len(concepts)):
            if A[i, j] >= 8:
                ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if A[i, j] > 15 else INK)
    ax.set_xlabel("後（思い出される側）", fontsize=9)
    ax.set_ylabel("前（見ている側）", fontsize=9)
    ax.set_title(title, fontsize=10.5, loc="left")
    return im


def summary(res):
    names = [n for n in KEYS if n in res["conds"]]
    concepts = res["concepts"]
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 1, 1], hspace=0.5, wspace=0.45)
    paired_bars(fig.add_subplot(gs[0, 0:2]), res, names, "touch", 100, "テストで箱に触れた割合 [%]（上の棒＝赤、下の棒＝青）",
                "1. 目の前の箱に触れたか（赤・青 各6回、棒＝6個体の平均、点＝各個体）\n"
                "   「色の入れ替え」は赤が柔らかく青が硬い部屋で体験した個体")
    paired_bars(fig.add_subplot(gs[0, 2:4]), res, names, "min_dist", 100, "箱にいちばん近づいた距離 [cm]（大きいほど避けた）",
                "2. どこまで近づいたか（0cm＝触れた）")
    traj(fig.add_subplot(gs[1, 0]), "学習なし", "red", "3. 軌跡：学習なし × 赤（3回）")
    traj(fig.add_subplot(gs[1, 1]), "全部あり", "red", "4. 全部あり × 赤")
    traj(fig.add_subplot(gs[1, 2]), "学習なし", "blue", "5. 学習なし × 青")
    traj(fig.add_subplot(gs[1, 3]), "全部あり", "blue", "6. 全部あり × 青")
    for k, (n, t) in enumerate((("全部あり", "7. 覚えた連想（全部あり, 個体0）"),
                                ("色の入れ替え", "8. 覚えた連想（色の入れ替え, 個体0）"))):
        if n in res["conds"]:
            A = np.array(res["conds"][n]["0"]["assoc"])
            heat(fig.add_subplot(gs[2, k]), A, concepts, t)
    # 目を閉じて考えたときの移り変わり
    ax = fig.add_subplot(gs[2, 2:4])
    ci = {c: i for i, c in enumerate(concepts)}
    pairs = [("赤", "痛い", RED), ("青", "うれしい", BLUE), ("赤", "うれしい", "#999999"), ("青", "痛い", "#999999")]
    w = 0.18
    for j, (a, b, c) in enumerate(pairs):
        vals = []
        think = json.loads((RES / "life_think.json").read_text())["trans"] if (RES / "life_think.json").exists() \
            else {n: {s: m["think_trans"] for s, m in res["conds"][n].items()} for n in names}
        for n in names:
            ps = []
            for T in think[n].values():
                T = np.array(T)
                row = T[ci[a]]
                if row.sum() > 0:
                    ps.append(row[ci[b]] / row.sum() * 100)
            vals.append(np.mean(ps) if ps else np.nan)
        ax.bar(np.arange(len(names)) + (j - 1.5) * w, vals, width=w, color=c, alpha=0.9 if j < 2 else 0.5,
               label=f"〈{a}〉の次に〈{b}〉")
    ax.axhline(100 / (len(concepts) - 1), color=QUIET, lw=0.8, ls="--")
    ax.text(len(names) - 0.5, 100 / (len(concepts) - 1) + 1.5, "でたらめなら 17%", fontsize=8.5, color=QUIET, ha="right")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("割合 [%]")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8)
    ax.set_title("9. 体験のあと目を閉じて3分考えたとき、ある考えの次に何を考えたか（6個体の平均）", fontsize=10.5, loc="left")
    fig.savefig(RES / "life_summary.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def timeline():
    p = RES / "life_raw_full.npz"
    if not p.exists():
        return
    z = np.load(p)
    t = z["t"]
    k = 40   # 2秒でならす
    sm = lambda v: np.convolve(v, np.ones(k) / k, mode="same")  # noqa: E731
    fig, axs = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax = axs[0]
    ax.plot(t, sm(z["fear"]), color=RED, lw=1.2, label="怖さ（〈痛い〉の発火）")
    ax.plot(t, sm(z["joy"]), color=BLUE, lw=1.2, label="喜び（〈うれしい〉の発火）")
    c = z["contact"]
    on = np.flatnonzero((c > 0) & ~np.concatenate([[False], c[:-1] > 0]))
    for i in on:
        ax.axvline(t[i], color=RED if c[i] == 1 else BLUE, lw=0.6, alpha=0.5, ymin=0.92, ymax=1.0)
    ax.set_ylabel("強さ（2秒平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("体験の4分間（全部あり, 個体0）。上の短い線＝触れた瞬間（赤＝硬い箱で痛い、青＝柔らかい箱で心地よい）",
                 loc="left", fontsize=11)
    ax = axs[1]
    cr = z["c_rate"]
    for j, (name, col) in enumerate((("赤", RED), ("青", BLUE), ("近い", "#888888"))):
        ax.plot(t, sm(cr[:, j if j < 2 else 3]), color=col, lw=1.0, label=f"〈{name}〉")
    ax.set_ylabel("皮質の発火率 [Hz]")
    ax.set_xlabel("時間 [秒]")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    fig.savefig(RES / "life_timeline.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    p = RES / "life.json"
    if not p.exists():
        p = RES / "life_quick.json"
    res = json.loads(p.read_text())
    summary(res)
    timeline()
    print("saved", RES / "life_summary.png", RES / "life_timeline.png")


if __name__ == "__main__":
    main()
